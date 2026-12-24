"""
One gradient step of the learner: n-step double DQN on a batch of replay sequences (R2D2 style).

    sequence_update(...)          the whole step, called by train_dqn.learner_loop
      build_sequence_batch(...)   lays the sequences out on one time axis, all graphs in one padded tensor batch
      unroll(...)                 graph encoder on every graph at once, then the LSTM over the whole sequence
      masked_greedy_value(...)    the bootstrap value: policy net picks a LEGAL action, target net scores it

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
from mappings import BUILD, MOVETO, WAIT, ITEM_ACTIONS, NO_MAP_ACTIONS, ACTION_MAP
from replay import packed_rotations, sparse_values, masks_fixed, masks_cells, masks_rotations

# Which heads each action uses, one row per action id: (uses_item, uses_rot, uses_map), as 0/1 floats
_HEAD_USAGE = torch.tensor([[float(a in ITEM_ACTIONS), float(a == BUILD), float(a not in NO_MAP_ACTIONS)]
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


def build_sequence_batch(seqs, cfg, device):
    """
    Lays a batch of sequences out on a common time axis of length BURN_IN + SEQ_LEN + N_STEP.
    Sequences with a shorter burn-in (episode start) are left-padded, so every trained window starts at
    index BURN_IN. All graphs of all sequences are padded into ONE tensor batch for the graph encoder.
    """
    B, n = cfg.BURN_IN, cfg.N_STEP
    T = B + cfg.SEQ_LEN + n
    S = len(seqs)

    offsets = [B - sq["burn_in"] for sq in seqs]
    # Every graph of every sequence, the trained window's first: only those can get a gradient, so unroll runs
    # the encoder's backward on just that slice (a view, no copy) instead of on all of them
    trained, rest = [], []
    for i, sq in enumerate(seqs):
        for j in range(len(sq["nodes"])):
            p = offsets[i] + j
            (trained if B <= p < B + sq["train_len"] else rest).append((i, j, p))
    order = trained + rest
    nodes = [seqs[i]["nodes"][j] for i, j, _ in order]
    Hs = [seqs[i]["H"][j] for i, j, _ in order]

    # Padded into one (graphs, max nodes, ...) batch ON THE DEVICE: only the non-zero entries (pack_sparse) are
    # copied over. Building the padded tensors on the CPU and copying them meant ~300 MB per update for a big
    # factory (and a CPU fill of the same size); a GPU with its own memory has to pull that over PCIe.
    # All the index vectors go over in ONE copy (it used to be ~10 copies and ~1300 tiny CPU ops per update).
    G = len(order)
    n_nodes = [nd[0] for nd in nodes]
    max_n = max(n_nodes)
    max_e = max(H[1] for H in Hs)
    feat = nodes[0][1]
    xi = torch.from_numpy(np.concatenate([nd[3] for nd in nodes]).astype(np.int64))
    hi = torch.from_numpy(np.concatenate([H[3] for H in Hs]).astype(np.int64))
    graph_ids = torch.arange(G)
    xg = graph_ids.repeat_interleave(torch.tensor([len(nd[3]) for nd in nodes]))
    hg = graph_ids.repeat_interleave(torch.tensor([len(H[3]) for H in Hs]))
    flat_ip = torch.tensor([(i, p) for i, _, p in order])
    parts = [xg, xi[:, 0], xi[:, 1], hg, hi[:, 0], hi[:, 1], torch.tensor(n_nodes), flat_ip[:, 0], flat_ip[:, 1]]
    xg, xi0, xi1, hg, hi0, hi1, n_nodes_d, flat_i, flat_p = \
        torch.cat(parts).to(device).split([len(t) for t in parts])

    X = torch.zeros(G, max_n, feat, device=device)
    X[xg, xi0, xi1] = torch.from_numpy(np.concatenate([sparse_values(nd) for nd in nodes])).to(device).float()
    node_mask = torch.arange(max_n, device=device).unsqueeze(0) < n_nodes_d.unsqueeze(1)
    # The conv layers only need the adjacency, the same for both nets, so it's built once here. Straight from the
    # incidence list where possible (the dense (graphs, nodes, hyperedges) H is never built). Not on MPS: it
    # compiles a kernel for every new tensor shape, and the sparse build's shapes change with every batch
    # (~25 ms of compiling per update), so the Mac pads H and multiplies it out like before (~1-20 ms there).
    if device.type == "mps":
        Hb = torch.zeros(G, max_n, max_e, device=device)
        Hb[hg, hi0, hi1] = 1.0
        A = hypergraph_adjacency(Hb)
        del Hb
    else:
        A = hypergraph_adjacency_sparse(hg, hi0, hi1, G, max_n, max_e)
    hc = torch.cat([torch.cat([sq["h0"].view(1, -1) for sq in seqs]),
                    torch.cat([sq["c0"].view(1, -1) for sq in seqs])]).to(device)

    return {
        "S": S, "T": T, "offsets": offsets,
        "flat_i": flat_i, "flat_p": flat_p, "n_grad": len(trained),
        "X": X, "A": A, "node_mask": node_mask, "graph_shape": (G, max_n, max_e),
        "h0": hc[:S], "c0": hc[S:],
    }


# _lstm passes the LSTMCell's own 4 weight tensors to the fused kernel; cuDNN wants them in one block and warns
# that it copies them over on every call. That's ~1 MB, nothing next to the rest of an update.
warnings.filterwarnings("ignore", message="RNN module weights are not part of single contiguous chunk")


def _lstm(cell, x, h, c, lengths=None):
    """
    Runs an nn.LSTMCell over a whole (batch, time, features) sequence in ONE fused call (cuDNN on CUDA) instead of
    one cell call per step: same weights, same maths, a handful of kernels instead of a handful PER STEP (the
    step loop was most of the learner's kernel launches). Same function nn.LSTM itself calls.
    On CUDA it has to run with TF32 off, see sequence_update.
    lengths (CPU, each >= 1): sequence i only runs its first lengths[i] steps.
    Returns (outputs, h, c) at the end; outputs is None with lengths.
    """
    params = [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh]
    train = torch.is_grad_enabled()  # cuDNN only keeps what backward needs in "train" mode (there's no dropout)
    hx = (h.unsqueeze(0), c.unsqueeze(0))
    if lengths is None:
        out, hn, cn = torch._VF.lstm(x, hx, params, True, 1, 0.0, train, False, True)
        return out, hn[0], cn[0]
    pk = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    hx = (hx[0][:, pk.sorted_indices], hx[1][:, pk.sorted_indices])
    _, hn, cn = torch._VF.lstm(pk.data, pk.batch_sizes, hx, params, True, 1, 0.0, train, False)
    return None, hn[0][pk.unsorted_indices], cn[0][pk.unsorted_indices]


def unroll(net, batch, burn_in):
    """
    Graph encoder on every graph at once, then the LSTM from each sequence's stored state.
    Burn-in steps run without gradient: they only warm up the recurrent state, so the stored (stale) start
    state matters less.
    Returns (h, grid) for positions burn_in .. T-1 of every sequence: h (S, T - burn_in, lstm_hidden) and the cell
    grids (S, T - burn_in, cell_channels, GRID, GRID), so position p is at index p - burn_in (the burn-in outputs
    were never used, so they aren't kept).
    """
    X, A, mask, k = batch["X"], batch["A"], batch["node_mask"], batch["n_grad"]
    if torch.is_grad_enabled() and k < X.shape[0]:
        # Burn-in and look-ahead graphs never get a gradient (the first run without one, the second are only
        # bootstrapped from, detached), so they skip the backward: build_sequence_batch put the others first
        part = lambda t, sl: None if t is None else t[sl]
        g_grad, grid_grad = net.embed_graphs(X[:k], None, mask=mask[:k], A=part(A, slice(None, k)))
        with torch.no_grad():
            g_rest, grid_rest = net.embed_graphs(X[k:], None, mask=mask[k:], A=part(A, slice(k, None)))
        g_flat, grid_flat = torch.cat([g_grad, g_rest]), torch.cat([grid_grad, grid_rest])
    else:
        g_flat, grid_flat = net.embed_graphs(X, None, mask=mask, A=A)
    S, T = batch["S"], batch["T"]
    g = torch.zeros(S, T, g_flat.shape[-1], device=g_flat.device, dtype=g_flat.dtype)
    g = g.index_put((batch["flat_i"], batch["flat_p"]), g_flat)
    # The cell grids (FactorioHGNN.get_map_q) the same way, but only from burn_in on: the heads never look at
    # burn-in states
    keep = batch["flat_p"] >= burn_in
    grid = torch.zeros(S, T - burn_in, *grid_flat.shape[1:], device=grid_flat.device, dtype=grid_flat.dtype)
    grid = grid.index_put((batch["flat_i"][keep], batch["flat_p"][keep] - burn_in), grid_flat[keep])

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
                idx = torch.tensor(run, device=dev)
                t_idx = (torch.tensor([offs[i] for i in run], device=dev).unsqueeze(1)
                         + torch.arange(burn_in, device=dev)).clamp(max=T - 1)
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
def masked_greedy_value(policy_net, target_net, p_h, t_h, p_grid, t_grid, masks, device, walk_to=False):
    """
    Masked double-DQN value of a batch of states: the policy net picks the (legal) action head by head, exactly
    like train_dqn.select_action does when playing, and the target net evaluates that choice.
    p_grid / t_grid: each net's cell grids of the same states (FactorioHGNN.get_map_q). walk_to: see head_usage.
    Value = mean over the heads that action uses.
    """
    R = p_h.shape[0]
    ar = torch.arange(R, device=device)
    acts, items = masks_fixed(masks)  # replay.pack_masks arrays
    act_m = torch.as_tensor(acts, device=device)
    item_m_all = torch.as_tensor(items, device=device)

    # Guard against all-False rows so argmax always lands on a legal index
    act_m[~act_m.any(dim=1), WAIT] = True  # wait is always legal
    next_act = policy_net.get_action_q(p_h).masked_fill(~act_m, -1e9).argmax(dim=1)

    item_m = item_m_all[ar, next_act]
    item_m[~item_m.any(dim=1), 0] = True
    next_item = policy_net.get_item_q(p_h, next_act).masked_fill(~item_m, -1e9).argmax(dim=1)

    # Cells: per-action default, overridden by the item-specific mask (build placement, insert targets)
    # (built on the CPU and copied once: a copy per row was ~120 tiny transfers per update)
    na, ni = next_act.tolist(), next_item.tolist()
    space_m = torch.as_tensor(np.stack([masks_cells(masks[r], na[r], ni[r]) for r in range(R)]), device=device)
    space_m[~space_m.any(dim=1), 0] = True

    p_map, p_feats = policy_net.get_map_q(p_h, next_act, next_item, p_grid)
    next_map = p_map.view(R, -1).masked_fill(~space_m, -1e9).argmax(dim=1)
    p_rot = policy_net.get_rot_q(p_h, next_act, next_item, p_feats, next_map)

    # Rotation last, like select_action: only rotations that fit on the chosen cell
    rot_m = np.ones((R, 4), dtype=np.bool_)
    for r, cell in enumerate(next_map.tolist()):
        packed = masks_rotations(masks[r], ni[r]) if na[r] == BUILD else None
        if packed is not None:
            allowed = packed_rotations(packed, cell)
            if allowed.any():
                rot_m[r] = allowed
    next_rot = p_rot.masked_fill(~torch.as_tensor(rot_m, device=device), -1e9).argmax(dim=1)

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


def sequence_update(policy_net, target_net, optimizer, seqs, cfg, device, weights=None):
    """
    One gradient step on a batch of sequences with n-step double-DQN targets.
    weights: importance weight per sequence (prioritized replay), None = all 1.
    Returns (loss, number of trained rows, new priority per sequence as a numpy array, stats), stats being a dict
    of floats for learner.csv (UPDATE_STATS).
    """
    # cuDNN (the fused LSTM in unroll) is allowed to use TF32 by default, i.e. ~3 significant digits on an A100.
    # The step-by-step LSTMCell it replaced ran in full fp32 (plain matmuls don't use TF32 by default), so it's
    # switched off for the whole update: the backward runs inside, and it reads the flag again.
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        return _sequence_update(policy_net, target_net, optimizer, seqs, cfg, device, weights)
    finally:
        torch.backends.cudnn.allow_tf32 = tf32


def _sequence_update(policy_net, target_net, optimizer, seqs, cfg, device, weights=None):
    B, n, gamma = cfg.BURN_IN, cfg.N_STEP, cfg.GAMMA
    walk_to = bool(getattr(cfg, "WALK_TO_PLACES", False))
    rescale = bool(getattr(cfg, "VALUE_RESCALE", False))
    batch = build_sequence_batch(seqs, cfg, device)

    h_online, grid_online = unroll(policy_net, batch, B)  # with gradient on the trained window
    with torch.no_grad():
        h_target, grid_target = unroll(target_net, batch, B)

    # Trained rows: positions B .. B+train_len-1 of every sequence. For each one: the discounted reward of the
    # next n steps, and where to bootstrap from (fewer than n steps left at the end of an episode)
    rows_i, rows_p, boot_p, returns, discounts, actions, boot_masks = [], [], [], [], [], [], []
    disc = [gamma ** k for k in range(n + 1)]
    for i, sq in enumerate(seqs):
        off = batch["offsets"][i]
        last = off + len(sq["nodes"]) - 1           # last stored state of this sequence
        rewards = sq["rewards"].tolist()
        for p in range(B, B + sq["train_len"]):
            j = p - off
            n_eff = min(n, last - p)                # shorter look-ahead at the end of an episode
            ret = sum(disc[k] * rewards[j + k] for k in range(n_eff))
            rows_i.append(i)
            rows_p.append(p - B)                    # unroll's output starts at position B
            boot_p.append(p + n_eff - B)
            returns.append(ret)
            discounts.append(disc[n_eff])
            boot_masks.append(sq["masks"][j + n_eff])
        actions.append(sq["actions"][B - off:B - off + sq["train_len"]])  # the same rows, one slice per sequence

    # One copy each for the indices and the targets' constants (was one per list)
    ri, rp, bp = torch.tensor([rows_i, rows_p, boot_p]).to(device)
    ret_t, disc_t = torch.tensor([returns, discounts], dtype=torch.float32).to(device)
    R = len(rows_i)
    ar = torch.arange(R, device=device)

    # Target: n-step return + discounted masked double-DQN value of the state n steps later
    with torch.no_grad():
        boot_value = masked_greedy_value(policy_net, target_net,
                                         h_online[ri, bp].detach(), h_target[ri, bp],
                                         grid_online[ri, bp].detach(), grid_target[ri, bp], boot_masks, device, walk_to)
        if rescale:  # the networks talk in squeezed values, the rewards are real points
            boot_value = unsqueeze(boot_value)
        target_vals = ret_t + disc_t * boot_value
        if rescale:
            target_vals = squeeze(target_vals)

    actions_t = torch.cat(actions).to(device)
    act_idx, item_idx, rot_idx, map_idx = actions_t[:, 0], actions_t[:, 1], actions_t[:, 2], actions_t[:, 3]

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
    S = len(seqs)
    w = torch.ones(R, device=device) if weights is None else torch.as_tensor(weights, dtype=torch.float32).to(device)[ri]

    # Each head's loss is averaged over the rows that use it, so e.g. the rotation head (build only) isn't
    # diluted by all the walking and mining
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
        # Everything for learner.csv in the same single copy as the priorities (every .item() waits for the GPU)
        stats = torch.stack([loss.detach(), loss_act.detach(), loss_item.detach(), loss_rot.detach(),
                             loss_map.detach(), grad_norm.detach().float(), q_taken.mean(), target_vals.mean(),
                             boot_value.mean(), td.mean(), torch.quantile(td, 0.95)])
        out = torch.cat([stats, priorities]).cpu().numpy()
    k = len(UPDATE_STATS) + 1
    return float(out[0]), R, out[k:], dict(zip(UPDATE_STATS, out[1:k].tolist()))


# What sequence_update reports per update besides the loss (in this order), averaged per learner.csv row:
# the four heads' losses (loss_item since Dec 23 2026: the mean of crafts, builds and inserts + the mean of the walks),
# the gradient norm before clipping (1.0 = clipped), the mean Q of the actions taken, of
# their n-step targets and of the bootstrap value, and the mean / 95th percentile |TD error|. A Q that keeps
# climbing while the return doesn't is overestimation; a grad norm that is always clipped is a learning rate
# that's too high; a p95 far above the mean is what prioritized replay chases.
# With VALUE_RESCALE the Q's and TD errors are in real points here too, the losses and priorities are of the squeezed values.
UPDATE_STATS = ("loss_act", "loss_item", "loss_rot", "loss_map", "grad_norm", "q_taken", "q_target", "q_boot",
                "td_abs_mean", "td_abs_p95")
