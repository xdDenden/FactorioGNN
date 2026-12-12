"""
One gradient step of the learner: n-step double DQN on a batch of replay sequences (R2D2 style).

    sequence_update(...)          the whole step, called by train_dqn.learner_loop
      build_sequence_batch(...)   lays the sequences out on one time axis, all graphs in one padded tensor batch
      unroll(...)                 graph encoder on every graph at once, then the LSTM step by step
      masked_greedy_value(...)    the bootstrap value: policy net picks a LEGAL action, target net scores it

The action is chosen by four heads one after another (action -> item -> rotation + cell), so a "Q-value" here
is the mean over the heads an action actually uses (branching-DQN style), and each head is trained only on
the rows that use it.
"""
import numpy as np
import torch
import torch.nn as nn

from mappings import BUILD, WAIT, ITEM_ACTIONS, NO_MAP_ACTIONS
from replay import packed_rotations


def head_usage(act_idx):
    """Float masks (uses_item, uses_rot, uses_map) for a tensor of action indices."""
    uses_item = torch.zeros_like(act_idx, dtype=torch.float32)
    for a in ITEM_ACTIONS:
        uses_item += (act_idx == a).float()
    uses_rot = (act_idx == BUILD).float()
    uses_map = torch.ones_like(act_idx, dtype=torch.float32)
    for a in NO_MAP_ACTIONS:
        uses_map -= (act_idx == a).float()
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
    valid = torch.zeros(S, T, dtype=torch.bool)
    flat = []  # (seq, pos, nodes, H)
    for i, sq in enumerate(seqs):
        for j in range(len(sq["nodes"])):
            p = offsets[i] + j
            valid[i, p] = True
            flat.append((i, p, sq["nodes"][j], sq["H"][j]))

    # Padded into one (graphs, max nodes, ...) batch ON THE DEVICE: only the non-zero entries (pack_sparse) are
    # copied over. Building the padded tensors on the CPU and copying them meant ~300 MB per update for a big
    # factory (and a CPU fill of the same size); a GPU with its own memory has to pull that over PCIe.
    G = len(flat)
    n_nodes = torch.tensor([f[2][0] for f in flat])
    max_n = int(n_nodes.max())
    max_e = max(f[3][1] for f in flat)
    feat = flat[0][2][1]
    xg, xi, xv, hg, hi = [], [], [], [], []
    for g, (_, _, nodes, H) in enumerate(flat):  # both pack_sparse()
        xg.append(torch.full((len(nodes[2]),), g)); xi.append(nodes[2]); xv.append(nodes[3])
        hg.append(torch.full((len(H[2]),), g)); hi.append(H[2])
    xi, hi = torch.cat(xi).long().to(device), torch.cat(hi).long().to(device)
    X = torch.zeros(G, max_n, feat, device=device)
    X[torch.cat(xg).to(device), xi[:, 0], xi[:, 1]] = torch.cat(xv).to(device).float()
    Hb = torch.zeros(G, max_n, max_e, device=device)
    Hb[torch.cat(hg).to(device), hi[:, 0], hi[:, 1]] = 1.0
    node_mask = torch.arange(max_n, device=device).unsqueeze(0) < n_nodes.to(device).unsqueeze(1)

    return {
        "S": S, "T": T, "offsets": offsets,
        "valid": valid.to(device),
        "flat_i": torch.tensor([f[0] for f in flat], device=device),
        "flat_p": torch.tensor([f[1] for f in flat], device=device),
        "X": X, "H": Hb, "node_mask": node_mask,
        "h0": torch.cat([sq["h0"].view(1, -1) for sq in seqs]).to(device),
        "c0": torch.cat([sq["c0"].view(1, -1) for sq in seqs]).to(device),
    }


def unroll(net, batch, burn_in):
    """
    Graph encoder on every graph at once, then the LSTM step by step from each sequence's stored state.
    Burn-in steps run without gradient: they only warm up the recurrent state, so the stored (stale) start
    state matters less.
    Returns h for every (sequence, time) position: (S, T, lstm_hidden).
    """
    g_flat = net.embed_graphs(batch["X"], batch["H"], mask=batch["node_mask"])
    g = torch.zeros(batch["S"], batch["T"], g_flat.shape[-1], device=g_flat.device, dtype=g_flat.dtype)
    g = g.index_put((batch["flat_i"], batch["flat_p"]), g_flat)

    h, c = batch["h0"], batch["c0"]
    outs = []
    for t in range(batch["T"]):
        v = batch["valid"][:, t].unsqueeze(1)
        if t < burn_in:
            with torch.no_grad():
                nh, nc = net.lstm(g[:, t], (h, c))
        else:
            if t == burn_in:
                h, c = h.detach(), c.detach()
            nh, nc = net.lstm(g[:, t], (h, c))
        # Padded positions keep the previous state (left padding keeps the stored start state)
        h = torch.where(v, nh, h)
        c = torch.where(v, nc, c)
        outs.append(h)
    return torch.stack(outs, dim=1)


@torch.no_grad()
def masked_greedy_value(policy_net, target_net, p_h, t_h, masks, device):
    """
    Masked double-DQN value of a batch of states: the policy net picks the (legal) action head by head, exactly
    like train_dqn.select_action does when playing, and the target net evaluates that choice.
    Value = mean over the heads that action uses.
    """
    R = p_h.shape[0]
    ar = torch.arange(R, device=device)
    act_m = torch.as_tensor(np.stack([m[0] for m in masks]), dtype=torch.bool, device=device)
    item_m_all = torch.as_tensor(np.stack([m[1] for m in masks]), dtype=torch.bool, device=device)

    # Guard against all-False rows so argmax always lands on a legal index
    act_m[~act_m.any(dim=1), WAIT] = True  # wait is always legal
    next_act = policy_net.get_action_q(p_h).masked_fill(~act_m, -1e9).argmax(dim=1)

    item_m = item_m_all[ar, next_act]
    item_m[~item_m.any(dim=1), 0] = True
    next_item = policy_net.get_item_q(p_h, next_act).masked_fill(~item_m, -1e9).argmax(dim=1)

    # Cells: per-action default, overridden by the item-specific mask (build placement, insert targets)
    # (built on the CPU and copied once: a copy per row was ~120 tiny transfers per update)
    na, ni = next_act.tolist(), next_item.tolist()
    space_m = torch.as_tensor(np.stack([masks[r][3].get((na[r], ni[r]), masks[r][2][na[r]]) for r in range(R)]),
                              dtype=torch.bool, device=device)
    space_m[~space_m.any(dim=1), 0] = True

    p_rot, p_map = policy_net.get_rot_and_map_q(p_h, next_act, next_item)
    next_map = p_map.view(R, -1).masked_fill(~space_m, -1e9).argmax(dim=1)

    # Rotation last, like select_action: only rotations that fit on the chosen cell
    rot_m = torch.ones(R, 4, dtype=torch.bool)
    for r, cell in enumerate(next_map.tolist()):
        packed = masks[r][4].get(ni[r]) if na[r] == BUILD else None
        if packed is not None:
            allowed = packed_rotations(packed, cell)
            if allowed.any():
                rot_m[r] = torch.from_numpy(allowed)
    next_rot = p_rot.masked_fill(~rot_m.to(device), -1e9).argmax(dim=1)

    t_act = target_net.get_action_q(t_h)
    t_item = target_net.get_item_q(t_h, next_act)
    t_rot, t_map = target_net.get_rot_and_map_q(t_h, next_act, next_item)

    uses_item, uses_rot, uses_map = head_usage(next_act)
    q = (t_act[ar, next_act]
         + t_item[ar, next_item] * uses_item
         + t_rot[ar, next_rot] * uses_rot
         + t_map.view(R, -1)[ar, next_map] * uses_map)
    return q / (1.0 + uses_item + uses_rot + uses_map)


def sequence_update(policy_net, target_net, optimizer, seqs, cfg, device):
    """
    One gradient step on a batch of sequences with n-step double-DQN targets.
    Returns (loss, number of trained rows).
    """
    B, n, gamma = cfg.BURN_IN, cfg.N_STEP, cfg.GAMMA
    batch = build_sequence_batch(seqs, cfg, device)

    h_online = unroll(policy_net, batch, B)          # with gradient on the trained window
    with torch.no_grad():
        h_target = unroll(target_net, batch, B)

    # Trained rows: positions B .. B+train_len-1 of every sequence. For each one: the discounted reward of the
    # next n steps, and where to bootstrap from (fewer than n steps left at the end of an episode)
    rows_i, rows_p, boot_p, returns, discounts, actions, boot_masks = [], [], [], [], [], [], []
    for i, sq in enumerate(seqs):
        off = batch["offsets"][i]
        last = off + len(sq["nodes"]) - 1           # last stored state of this sequence
        rewards = sq["rewards"].tolist()
        for p in range(B, B + sq["train_len"]):
            j = p - off
            n_eff = min(n, last - p)                # shorter look-ahead at the end of an episode
            ret = sum((gamma ** k) * rewards[j + k] for k in range(n_eff))
            rows_i.append(i)
            rows_p.append(p)
            boot_p.append(p + n_eff)
            returns.append(ret)
            discounts.append(gamma ** n_eff)
            actions.append(sq["actions"][j])
            boot_masks.append(sq["masks"][j + n_eff])

    ri = torch.tensor(rows_i, device=device)
    rp = torch.tensor(rows_p, device=device)
    bp = torch.tensor(boot_p, device=device)
    R = len(rows_i)
    ar = torch.arange(R, device=device)

    # Target: n-step return + discounted masked double-DQN value of the state n steps later
    with torch.no_grad():
        boot_value = masked_greedy_value(policy_net, target_net,
                                         h_online[ri, bp].detach(), h_target[ri, bp], boot_masks, device)
        target_vals = (torch.tensor(returns, dtype=torch.float32, device=device)
                       + torch.tensor(discounts, dtype=torch.float32, device=device) * boot_value)

    actions_t = torch.stack(actions).to(device)
    act_idx, item_idx, rot_idx, map_idx = actions_t[:, 0], actions_t[:, 1], actions_t[:, 2], actions_t[:, 3]

    # Online Q-values conditioned on the action/item that was ACTUALLY taken
    h = h_online[ri, rp]
    q_act = policy_net.get_action_q(h)
    q_item = policy_net.get_item_q(h, act_idx)
    q_rot, q_map = policy_net.get_rot_and_map_q(h, act_idx, item_idx)

    uses_item, uses_rot, uses_map = head_usage(act_idx)

    # Each head's loss is averaged over the rows that use it, so e.g. the rotation head (build only) isn't
    # diluted by all the walking and mining
    def masked_mean(per_row, used):
        return (per_row * used).sum() / used.sum().clamp(min=1.0)

    loss_act = nn.functional.smooth_l1_loss(q_act[ar, act_idx], target_vals)
    loss_item = masked_mean(nn.functional.smooth_l1_loss(q_item[ar, item_idx], target_vals, reduction='none'), uses_item)
    loss_rot = masked_mean(nn.functional.smooth_l1_loss(q_rot[ar, rot_idx], target_vals, reduction='none'), uses_rot)
    loss_map = masked_mean(nn.functional.smooth_l1_loss(q_map.view(R, -1)[ar, map_idx], target_vals,
                                                        reduction='none'), uses_map)
    loss = loss_act + loss_item + loss_rot + loss_map

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.item(), R
