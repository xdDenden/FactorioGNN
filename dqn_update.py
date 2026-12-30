"""
One gradient step of the learner: n-step double DQN on a batch of replay sequences (R2D2 style).

    pack_batch(...)               lays the sequences out on one time axis, on the CPU
    start_update(...)             the whole step on the GPU, called by train_dqn.learner_loop
      build_sequence_batch(...)   all graphs in one padded tensor batch
      unroll(...)                 graph encoder on every graph at once, then the LSTM over the whole sequence
      masked_greedy_value(...)    the bootstrap value: policy net picks a LEGAL action, target net scores it
    sequence_update(...)          both, and waits for the result

The CPU only hands the GPU its work and never waits for it in between: start_update returns while the GPU is still busy, and its
result() is read once the next update is on its way (train_dqn.learner_loop packs it meanwhile). Until Dec 25 2026 the CPU stopped ~25 times per update for an answer, and
the A100 had nothing to do for more than half of the time. So nothing in here may ask the GPU for a value: no .item(), .tolist(),
int(tensor), x[bool mask] (its size is a question too) or a copy without non_blocking. tools/test_learner.py notices.

The action is chosen by four heads one after another (action -> item -> cell -> rotation), so a "Q-value" here
is the mean over the heads an action actually uses (branching-DQN style), and each head is trained only on
the rows that use it.
With prioritized replay (replay.SequenceReplay) every row's loss is scaled by its sequence's importance weight,
and the update hands back a new priority per sequence from the same TD errors.
With Config.VALUE_RESCALE the heads learn a squeezed version of the value (squeeze / unsqueeze below).
"""
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from FactorioHGNN import hypergraph_adjacency, hypergraph_adjacency_sparse
from mappings import MOVETO, WAIT, ITEM_ACTIONS, ROTATION_ACTIONS, NO_MAP_ACTIONS, ACTION_MAP
from replay import MaskBatch, flatten_sequence

# Which heads each action uses, one row per action id: (uses_item, uses_rot, uses_map), as 0/1 floats
_HEAD_USAGE = torch.tensor([[float(a in ITEM_ACTIONS), float(a in ROTATION_ACTIONS), float(a not in NO_MAP_ACTIONS)]
                            for a in range(max(ACTION_MAP.values()) + 1)], dtype=torch.float32)
_head_usage_on = {}  # the same table per device, so it's copied over once and not every update


# Value rescaling (Pohlen et al. 2018, arXiv 1805.11593, also in R2D2). With a longer view (GAMMA 0.998) a running plant is
# worth ~85 instead of ~35, and the errors the learner has to correct grow with it. So the heads learn
#   squeeze(v) = sign(v) * (sqrt(|v| + 1) - 1) + 0.001 * v        85 -> 8.4, 35 -> 5.0, 1 -> 0.42
# The order of the values stays the same, so which action is best doesn't change and playing needs none of this. Only the
# target has to go back to real points before the rewards are added: squeeze(rewards + gamma^n * unsqueeze(next value))
SQUEEZE_EPS = 1e-3


def squeeze(v):
    return torch.sign(v) * (torch.sqrt(v.abs() + 1.0) - 1.0) + SQUEEZE_EPS * v


def unsqueeze(q):
    """The exact inverse of squeeze, written without a difference of two nearly equal numbers (float32)."""
    z = q.abs() + 1.0 + SQUEEZE_EPS
    root = 2.0 * z / (torch.sqrt(1.0 + 4.0 * SQUEEZE_EPS * z) + 1.0)
    return torch.sign(q) * (root * root - 1.0)


def head_usage(act_idx, item_idx=None, walk_to=False):
    """
    Float masks (uses_item, uses_rot, uses_map) for a tensor of action indices.
    walk_to (Config.WALK_TO_PLACES): MOVETO always picks an item then, 0 = a cell in view, else the place to go to. By name
    there is no cell to choose, so the cell head stays out of its value and its loss.
    """
    table = _head_usage_on.get(act_idx.device)
    if table is None:
        table = _head_usage_on[act_idx.device] = _HEAD_USAGE.to(act_idx.device)
    u = table[act_idx]
    uses_item, uses_rot, uses_map = u[:, 0], u[:, 1], u[:, 2]
    if walk_to:
        walk = act_idx == MOVETO
        uses_item = uses_item + walk
        uses_map = uses_map * ~(walk & (item_idx > 0))
    return uses_item, uses_rot, uses_map


def to_device(t, device):
    """
    A CPU tensor to the learner's device. On CUDA without waiting: from pinned memory (PyTorch only hands that out again once
    the copy is done). Not on MPS, where such a copy can read memory that's already used for something else.
    """
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def pack_batch(seqs, cfg, weights=None):
    """
    Everything of a batch of sequences that the CPU has to do: a common time axis of length BURN_IN + SEQ_LEN + N_STEP, what's
    where in the padded graphs, the n-step returns and the masks. Sequences with a shorter burn-in (episode start) are
    left-padded, so every trained window starts at index BURN_IN. The result goes to start_update.
    weights: importance weight per sequence (prioritized replay), None = all 1.
    """
    B, n = cfg.BURN_IN, cfg.N_STEP
    seqs = [flatten_sequence(sq) for sq in seqs]  # (what comes from the replay already is)
    S = len(seqs)
    burn = [sq["burn_in"] for sq in seqs]
    rows = [sq["train_len"] for sq in seqs]
    states = [len(sq["n_nodes"]) for sq in seqs]
    offsets = [B - b for b in burn]

    # Every graph of every sequence, as slices of states. The trained window's first: only those can get a gradient, so unroll
    # runs the encoder's backward on just that part (a view, no copy) instead of on all of them. Then the look-ahead, then the
    # burn-in, which doesn't need a cell grid
    slices = [(i, b, b + r) for i, (b, r) in enumerate(zip(burn, rows))]
    n_grad = sum(rows)
    slices += [(i, b + r, L) for i, (b, r, L) in enumerate(zip(burn, rows, states))]
    n_grid = sum(states) - sum(burn)
    slices += [(i, 0, b) for i, b in enumerate(burn)]
    slices = [(seqs[i], i, a, b) for i, a, b in slices if b > a]

    def join(key, at=None):
        """One kind of entry of all graphs in this order (at: the array that says where each state's entries are)."""
        if at is None:
            return np.concatenate([sq[key][a:b] for sq, _, a, b in slices])
        return np.concatenate([sq[key][sq[at][a]:sq[at][b]] for sq, _, a, b in slices])

    def lengths(at):
        return np.concatenate([np.diff(sq[at][a:b + 1]) for sq, _, a, b in slices])
    n_nodes = join("n_nodes")

    # Trained rows: positions B .. B+train_len-1 of every sequence. For each one: the discounted reward of the next n steps, and
    # where to bootstrap from (fewer than n steps left at the end of an episode)
    disc = cfg.GAMMA ** np.arange(n + 1)
    rows_p, boot_p, returns, discounts, mask_at, mask_from = [], [], [], [], [], 0
    for sq, b, r, L in zip(seqs, burn, rows, states):
        j = np.arange(b, b + r)                     # the states of the rows, counted in this sequence
        n_eff = np.minimum(n, L - 1 - j)            # shorter look-ahead at the end of an episode
        reward = np.zeros(L + n)
        reward[:L - 1] = sq["rewards"][:L - 1]      # (nothing after the last stored state)
        returns.append(sum(disc[k] * reward[j + k] for k in range(n)))
        discounts.append(disc[n_eff])
        rows_p.append(j - b)                        # unroll's output starts at position B
        boot_p.append(j - b + n_eff)
        mask_at.append(mask_from + sq["m_at"][j + n_eff])
        mask_from += len(sq["m"])
    acts = np.concatenate([sq["actions"][b:b + r].numpy() for sq, b, r in zip(seqs, burn, rows)])

    ints = {"n_nodes": n_nodes, "x_len": lengths("x_at"), "h_len": lengths("h_at"),
            "flat_i": np.concatenate([np.full(b - a, i) for _, i, a, b in slices]),
            "flat_p": np.concatenate([np.arange(a, b) + offsets[i] for _, i, a, b in slices]),
            "rows_i": np.repeat(np.arange(S), rows), "rows_p": np.concatenate(rows_p), "boot_p": np.concatenate(boot_p),
            "act": acts[:, 0], "item": acts[:, 1], "rot": acts[:, 2], "cell": acts[:, 3], "mask_at": np.concatenate(mask_at)}
    floats = {"returns": np.concatenate(returns), "discounts": np.concatenate(discounts),
              "weights": np.ones(S) if weights is None else np.asarray(weights),
              "h0": torch.cat([sq["h0"].view(1, -1) for sq in seqs]).numpy().ravel(),
              "c0": torch.cat([sq["c0"].view(1, -1) for sq in seqs]).numpy().ravel()}
    return {
        "S": S, "T": B + cfg.SEQ_LEN + n, "R": n_grad, "offsets": offsets, "n_grad": n_grad, "n_grid": n_grid,
        "graph_shape": (len(n_nodes), int(n_nodes.max()), max(sq["n_edges"] for sq in seqs)), "feat": seqs[0]["feat"],
        "pairs": int(join("pairs").sum()), "most_items": -(-max(sq["m_most"][0] for sq in seqs) // 16) * 16,
        "most_rotations": -(-max(sq["m_most"][1] for sq in seqs) // 16) * 16,  # (rounded up: steady shapes)
        # The big ones go over in the small types they are stored in, the rest as one tensor per type: six copies to the GPU
        # instead of twenty
        "x": torch.from_numpy(join("x", "x_at")), "x_val": torch.from_numpy(join("x_val", "x_at")),
        "h": torch.from_numpy(join("h", "h_at")), "masks": torch.from_numpy(np.concatenate([sq["m"] for sq in seqs])),
        "ints": _one(ints, np.int32), "floats": _one(floats, np.float32),
    }


def _one(arrays, dtype):
    """(names, lengths, all of them behind each other as one tensor)"""
    lengths = [len(v) for v in arrays.values()]
    return list(arrays), lengths, torch.from_numpy(np.concatenate(list(arrays.values()), dtype=dtype, casting="unsafe"))


def _graph_of(lengths, total):
    """
    Which graph each of `total` entries belongs to, if graph g has lengths[g] of them: the graphs that end before it, counted.
    (What repeat_interleave does, but that crashes Python without a word on Macs: PyTorch 2.8, MPS, Dec 2026.)
    """
    ends = torch.zeros(total + 1, dtype=torch.int32, device=lengths.device)  # (MPS can't add up int64)
    ends.index_add_(0, torch.cumsum(lengths, 0), torch.ones_like(lengths, dtype=torch.int32))
    return torch.cumsum(ends, 0)[:total].long()


def build_sequence_batch(packed, device):
    """pack_batch's result on the device: all graphs of all sequences padded into ONE batch for the graph encoder."""
    d = {}
    for kind in ("ints", "floats"):
        names, lengths, flat = packed[kind]
        flat = to_device(flat, device)
        d.update(zip(names, (flat.long() if kind == "ints" else flat).split(lengths)))
    G, max_n, max_e = packed["graph_shape"]
    # MPS compiles a kernel for every new tensor shape, and how many entries there are changes with every batch (that took longer
    # than the update itself). So the Mac lays the graphs out on the CPU, and what its GPU gets has steady shapes
    mps = device.type == "mps"
    on, m = torch.device("cpu") if mps else device, packed["masks"]
    if mps:
        m = nn.functional.pad(m, (0, -len(m) % 2 ** 17))
    x, x_val, h, m = *(to_device(packed[k], on) for k in ("x", "x_val", "h")), to_device(m, device)
    xi, xf, hn, he = *x.long().unbind(1), *h.long().unbind(1)
    xg, hg = _graph_of(d["x_len"].to(on), len(x)), _graph_of(d["h_len"].to(on), len(h))
    # Padded ON THE DEVICE: only the non-zero entries (pack_sparse) are copied over. Building the padded tensors on the CPU and
    # copying them meant ~300 MB per update for a big factory
    X = torch.zeros(G, max_n, packed["feat"], device=on)
    X[xg, xi, xf] = x_val.float()
    X = X.to(device)
    node_mask = torch.arange(max_n, device=device).unsqueeze(0) < d["n_nodes"].unsqueeze(1)
    # The conv layers only need the adjacency, the same for both nets, so it's built once here. Straight from the
    # incidence list where possible (the dense (graphs, nodes, hyperedges) H is never built). Not on MPS, again because of the
    # shapes: the Mac pads H and multiplies it out (~1-20 ms there).
    if mps:
        Hb = torch.zeros(G, max_n, max_e)
        Hb[hg, hn, he] = 1.0
        A = hypergraph_adjacency(Hb.to(device))
        del Hb
    else:
        A = hypergraph_adjacency_sparse(hg, hn, he, G, max_n, max_e, pairs=packed["pairs"])
    S = packed["S"]
    masks = MaskBatch(m, d["mask_at"], packed["most_items"], packed["most_rotations"])
    return {**{k: packed[k] for k in ("S", "T", "R", "offsets", "n_grad", "n_grid", "graph_shape")},
            **{k: d[k] for k in ("flat_i", "flat_p", "rows_i", "rows_p", "boot_p", "act", "item", "rot", "cell", "returns",
                                 "discounts", "weights")},
            "X": X, "A": A, "node_mask": node_mask, "masks": masks, "h0": d["h0"].view(S, -1), "c0": d["c0"].view(S, -1)}


# cuDNN wants the LSTM's 4 weight tensors in one block (_one_block). If they ever aren't, it copies them on every call and warns
warnings.filterwarnings("ignore", message="RNN module weights are not part of single contiguous chunk")


def _one_block(cell):
    """Moves an LSTMCell's weights into one block of GPU memory, like nn.LSTM does. They stay the same parameters."""
    if not getattr(cell, "in_one_block", False):
        with torch.no_grad():
            torch._cudnn_rnn_flatten_weight([cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh], 4, cell.input_size,
                                            2, cell.hidden_size, 0, 1, True, False)  # (2: LSTM)
        cell.in_one_block = True


def _lstm(cell, x, h, c, lengths=None):
    """
    Runs an nn.LSTMCell over a whole (batch, time, features) sequence in ONE fused call (cuDNN on CUDA) instead of
    one cell call per step: same weights, same maths, a handful of kernels instead of a handful PER STEP (the
    step loop was most of the learner's kernel launches). Same function nn.LSTM itself calls.
    On CUDA it has to run with TF32 off, see sequence_update.
    lengths (CPU, each >= 1): sequence i only runs its first lengths[i] steps.
    Returns (outputs, h, c) at the end; outputs is None with lengths.
    """
    if x.is_cuda:
        _one_block(cell)
    params = [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh]
    train = torch.is_grad_enabled()  # cuDNN only keeps what backward needs in "train" mode (there's no dropout)
    hx = (h.unsqueeze(0), c.unsqueeze(0))
    if lengths is None:
        out, hn, cn = torch._VF.lstm(x, hx, params, True, 1, 0.0, train, False, True)
        return out, hn[0], cn[0]
    # Longest first, as cuDNN wants it. Sorted here and not in pack_padded_sequence: that one waits for the GPU
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    back = sorted(range(len(order)), key=order.__getitem__)
    order, back = to_device(torch.tensor([order, back]), x.device)
    pk = pack_padded_sequence(x[order], sorted(lengths, reverse=True), batch_first=True, enforce_sorted=True)
    hx = (hx[0][:, order], hx[1][:, order])
    _, hn, cn = torch._VF.lstm(pk.data, pk.batch_sizes, hx, params, True, 1, 0.0, train, False)
    return None, hn[0][back], cn[0][back]


def unroll(net, batch, burn_in):
    """
    Graph encoder on every graph at once, then the LSTM from each sequence's stored state.
    Burn-in steps run without gradient: they only warm up the recurrent state, so the stored (stale) start
    state matters less.
    Returns (h, grid) for positions burn_in .. T-1 of every sequence: h (S, T - burn_in, lstm_hidden) and the cell
    grids (S, T - burn_in, cell_channels, GRID, GRID), so position p is at index p - burn_in (the burn-in outputs
    were never used, so they aren't kept).
    """
    X, A, mask, k, n_grid = batch["X"], batch["A"], batch["node_mask"], batch["n_grad"], batch["n_grid"]
    if torch.is_grad_enabled() and k < X.shape[0]:
        # Burn-in and look-ahead graphs never get a gradient (the first run without one, the second are only
        # bootstrapped from, detached), so they skip the backward: pack_batch put the others first
        part = lambda t, sl: None if t is None else t[sl]
        g_grad, grid_grad = net.embed_graphs(X[:k], None, mask=mask[:k], A=part(A, slice(None, k)))
        with torch.no_grad():
            g_rest, grid_rest = net.embed_graphs(X[k:], None, mask=mask[k:], A=part(A, slice(k, None)),
                                               n_grid=n_grid - k)
        g_flat, grid_flat = torch.cat([g_grad, g_rest]), torch.cat([grid_grad, grid_rest])
    else:
        g_flat, grid_flat = net.embed_graphs(X, None, mask=mask, A=A, n_grid=n_grid)
    S, T = batch["S"], batch["T"]
    g = torch.zeros(S, T, g_flat.shape[-1], device=g_flat.device, dtype=g_flat.dtype)
    g = g.index_put((batch["flat_i"], batch["flat_p"]), g_flat)
    # The cell grids (FactorioHGNN.get_map_q) the same way, but only from burn_in on: the heads never look at
    # burn-in states (which come last)
    grid = torch.zeros(S, T - burn_in, *grid_flat.shape[1:], device=grid_flat.device, dtype=grid_flat.dtype)
    grid = grid.index_put((batch["flat_i"][:n_grid], batch["flat_p"][:n_grid] - burn_in), grid_flat)

    h, c = batch["h0"], batch["c0"]
    with torch.no_grad():
        offs = batch["offsets"]
        if all(o == 0 for o in offs):
            if burn_in > 0:
                _, h, c = _lstm(net.lstm, g[:, :burn_in], h, c)
        else:
            # Left-padded sequences (episode start) only run from their first real state: each one's burn-in
            # is moved to the front and runs for its own length; one without any burn-in keeps its start state
            run = [i for i, o in enumerate(offs) if o < burn_in]
            if run:
                dev = g.device
                idx, first = to_device(torch.tensor([run, [offs[i] for i in run]]), dev)
                t_idx = (first.unsqueeze(1) + torch.arange(burn_in, device=dev)).clamp(max=T - 1)
                _, h_run, c_run = _lstm(net.lstm, g[idx.unsqueeze(1), t_idx], h[idx], c[idx],
                                        lengths=[burn_in - offs[i] for i in run])
                h, c = h.clone(), c.clone()
                h[idx], c[idx] = h_run, c_run

    # Trained window + look-ahead, with gradient from the (detached) burn-in state. Every sequence has a real
    # state at every position from burn_in up to its last one. A short sequence (episode end) keeps running on
    # zero input after that, but those positions are never read (sequence_update never looks past `last`).
    out, _, _ = _lstm(net.lstm, g[:, burn_in:], h.detach(), c.detach())
    return out, grid


@torch.no_grad()
def masked_greedy_value(policy_net, target_net, p_h, t_h, p_grid, t_grid, masks, walk_to=False):
    """
    Masked double-DQN value of a batch of states: the policy net picks the (legal) action head by head, exactly
    like train_dqn.select_action does when playing, and the target net evaluates that choice.
    p_grid / t_grid: each net's cell grids of the same states (FactorioHGNN.get_map_q). masks: replay.MaskBatch of them.
    walk_to: see head_usage.
    Value = mean over the heads that action uses.
    """
    R = p_h.shape[0]
    ar = torch.arange(R, device=p_h.device)

    def legal(m, fallback):  # Guard against all-False rows so argmax always lands on a legal index
        m[:, fallback] |= ~m.any(dim=1)
        return m

    q_act = policy_net.get_action_q(p_h)
    actions = masks.actions()[:, :q_act.shape[1]]  # (the replay always has a place for connect, the network may not)
    next_act = q_act.masked_fill(~legal(actions, WAIT), -1e9).argmax(dim=1)  # wait: always legal
    next_item = policy_net.get_item_q(p_h, next_act).masked_fill(~legal(masks.items(next_act), 0), -1e9).argmax(dim=1)

    # Cells: per-action default, overridden by the item-specific mask (build placement, insert targets)
    p_map, p_feats = policy_net.get_map_q(p_h, next_act, next_item, p_grid)
    next_map = p_map.view(R, -1).masked_fill(~legal(masks.cells(next_act, next_item), 0), -1e9).argmax(dim=1)
    p_rot = policy_net.get_rot_q(p_h, next_act, next_item, p_feats, next_map)

    # Rotation last, like select_action: only rotations that fit on the chosen cell (actions without one have no mask for it)
    next_rot = p_rot.masked_fill(~masks.rotations(next_act, next_item, next_map), -1e9).argmax(dim=1)

    t_act = target_net.get_action_q(t_h)
    t_item = target_net.get_item_q(t_h, next_act)
    t_map, t_feats = target_net.get_map_q(t_h, next_act, next_item, t_grid)
    t_rot = target_net.get_rot_q(t_h, next_act, next_item, t_feats, next_map)

    uses_item, uses_rot, uses_map = head_usage(next_act, next_item, walk_to)
    q = (t_act[ar, next_act]
         + t_item[ar, next_item] * uses_item
         + t_rot[ar, next_rot] * uses_rot
         + t_map.view(R, -1)[ar, next_map] * uses_map)
    return q / (1.0 + uses_item + uses_rot + uses_map)


class Update:
    """A gradient step the GPU is working on. result() waits for it: (loss, trained rows, new priority per sequence, stats)."""
    def __init__(self, out, rows):
        self.rows, self.done = rows, None
        if out.device.type == "cuda":  # the numbers are on their way back before anybody asks for them
            self.out = torch.empty(out.shape, dtype=out.dtype, pin_memory=True).copy_(out, non_blocking=True)
            self.done = torch.cuda.Event()
            self.done.record()
        else:
            self.out = out

    def result(self):
        if self.done is not None:
            self.done.synchronize()
        out, k = self.out.cpu().numpy(), len(UPDATE_STATS) + 1
        return float(out[0]), self.rows, out[k:].copy(), dict(zip(UPDATE_STATS, out[1:k].tolist()))


def sequence_update(policy_net, target_net, optimizer, seqs, cfg, device, weights=None):
    """
    One gradient step on a batch of sequences with n-step double-DQN targets, start to end.
    weights: importance weight per sequence (prioritized replay), None = all 1.
    Returns (loss, number of trained rows, new priority per sequence as a numpy array, stats), stats being a dict
    of floats for learner.csv (UPDATE_STATS).
    """
    return start_update(policy_net, target_net, optimizer, pack_batch(seqs, cfg, weights), cfg, device).result()


def start_update(policy_net, target_net, optimizer, packed, cfg, device):
    """Hands the GPU a whole gradient step (packed: pack_batch) and returns it as an Update, without waiting for it."""
    # cuDNN (the fused LSTM in unroll) is allowed to use TF32 by default, i.e. ~3 significant digits on an A100.
    # The step-by-step LSTMCell it replaced ran in full fp32 (plain matmuls don't use TF32 by default), so it's
    # switched off for the whole update: the backward runs inside, and it reads the flag again.
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        return _start_update(policy_net, target_net, optimizer, packed, cfg, device)
    finally:
        torch.backends.cudnn.allow_tf32 = tf32


def _start_update(policy_net, target_net, optimizer, packed, cfg, device):
    B = cfg.BURN_IN
    walk_to = bool(getattr(cfg, "WALK_TO_PLACES", False))
    rescale = bool(getattr(cfg, "VALUE_RESCALE", False))
    batch = build_sequence_batch(packed, device)

    h_online, grid_online = unroll(policy_net, batch, B)  # with gradient on the trained window
    with torch.no_grad():
        h_target, grid_target = unroll(target_net, batch, B)

    ri, rp, bp = batch["rows_i"], batch["rows_p"], batch["boot_p"]  # the trained rows and where they bootstrap from
    R = batch["R"]
    ar = torch.arange(R, device=device)

    # Target: n-step return + discounted masked double-DQN value of the state n steps later
    with torch.no_grad():
        boot_value = masked_greedy_value(policy_net, target_net,
                                         h_online[ri, bp].detach(), h_target[ri, bp],
                                         grid_online[ri, bp].detach(), grid_target[ri, bp], batch["masks"], walk_to)
        if rescale:  # the networks talk in squeezed values, the rewards are real points
            boot_value = unsqueeze(boot_value)
        target_vals = batch["returns"] + batch["discounts"] * boot_value
        if rescale:
            target_vals = squeeze(target_vals)

    act_idx, item_idx, rot_idx, map_idx = batch["act"], batch["item"], batch["rot"], batch["cell"]

    # Online Q-values conditioned on the action/item that was ACTUALLY taken
    h = h_online[ri, rp]
    q_act = policy_net.get_action_q(h)
    q_item = policy_net.get_item_q(h, act_idx)
    q_map, cell_feats = policy_net.get_map_q(h, act_idx, item_idx, grid_online[ri, rp])
    q_rot = policy_net.get_rot_q(h, act_idx, item_idx, cell_feats, map_idx)

    uses_item, uses_rot, uses_map = head_usage(act_idx, item_idx, walk_to)
    sel_act = q_act[ar, act_idx]
    sel_item = q_item[ar, item_idx]
    sel_rot = q_rot[ar, rot_idx]
    sel_map = q_map.view(R, -1)[ar, map_idx]

    # Importance weight of each row's sequence (prioritized replay); all 1 for uniform replay
    S = batch["S"]
    w = batch["weights"][ri]

    # Each head's loss is averaged over the rows that use it, so e.g. the rotation head (build and connect
    # only) isn't diluted by all the walking and mining
    def masked_mean(per_row, used):
        return (per_row * w * used).sum() / used.sum().clamp(min=1.0)

    def huber(q):
        return nn.functional.smooth_l1_loss(q, target_vals, reduction='none')

    loss_act = (huber(sel_act) * w).mean()
    if walk_to:
        # Every walk picks an item too then (0 = a cell in view), and walking is about a third of all steps. In one mean
        # with the others, a craft, build or insert would count only a third of what it did before, so the walks get a
        # mean of their own next to it
        walk = (act_idx == MOVETO).float()
        loss_item = masked_mean(huber(sel_item), uses_item - walk) + masked_mean(huber(sel_item), walk)
    else:
        loss_item = masked_mean(huber(sel_item), uses_item)
    loss_rot = masked_mean(huber(sel_rot), uses_rot)
    loss_map = masked_mean(huber(sel_map), uses_map)
    loss = loss_act + loss_item + loss_rot + loss_map

    optimizer.zero_grad()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=1.0)  # the norm BEFORE clipping
    optimizer.step()

    # New priorities (R2D2): eta * max + (1 - eta) * mean of |TD error| over each sequence's trained rows. The TD
    # error is that of the action's Q-value as masked_greedy_value scores it: the mean over the heads it uses
    with torch.no_grad():
        q_taken = (sel_act + uses_item * sel_item + uses_rot * sel_rot + uses_map * sel_map) / \
                  (1.0 + uses_item + uses_rot + uses_map)
        td = (q_taken - target_vals).abs()
        td_max = torch.zeros(S, device=device).scatter_reduce_(0, ri, td, reduce="amax", include_self=False)
        td_mean = torch.zeros(S, device=device).index_add_(0, ri, td) / \
                  torch.zeros(S, device=device).index_add_(0, ri, torch.ones_like(td)).clamp(min=1.0)
        eta = float(getattr(cfg, "PRIORITY_ETA", 0.9))
        priorities = eta * td_max + (1.0 - eta) * td_mean
        if rescale:  # learner.csv in real points, so runs with and without it can be compared
            q_taken, target_vals = unsqueeze(q_taken), unsqueeze(target_vals)
            td = (q_taken - target_vals).abs()
        # Everything for learner.csv in the same single copy as the priorities
        stats = torch.stack([loss.detach(), loss_act.detach(), loss_item.detach(), loss_rot.detach(),
                             loss_map.detach(), grad_norm.detach().float(), q_taken.mean(), target_vals.mean(),
                             boot_value.mean(), td.mean(), torch.quantile(td, 0.95)])
        return Update(torch.cat([stats, priorities]), R)


# What sequence_update reports per update besides the loss (in this order), averaged per learner.csv row:
# the four heads' losses (loss_item since Dec 23 2026: the mean of crafts, builds and inserts + the mean of the walks),
# the gradient norm before clipping (1.0 = clipped), the mean Q of the actions taken, of
# their n-step targets and of the bootstrap value, and the mean / 95th percentile |TD error|. A Q that keeps
# climbing while the return doesn't is overestimation; a grad norm that is always clipped is a learning rate
# that's too high; a p95 far above the mean is what prioritized replay chases.
# With VALUE_RESCALE the Q's and TD errors are in real points here too, the losses and priorities are of the squeezed values.
UPDATE_STATS = ("loss_act", "loss_item", "loss_rot", "loss_map", "grad_norm", "q_taken", "q_target", "q_boot",
                "td_abs_mean", "td_abs_p95")
