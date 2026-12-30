"""
What the replay stores and how an episode becomes replay data (R2D2-style sequence replay).

Actor side:   SequenceBuilder cuts an episode into overlapping sequences while it is being played, RareMarker sends
              the ones around a rare moment twice.
Learner side: SequenceReplay holds them and hands out batches (dqn_update.py trains on them), the surprising
              ones more often (prioritized replay, see SequenceReplay). RareMoments keeps the second copies.

Everything here is about keeping that data small: node features and incidence matrices are almost all zeros,
so they are stored sparse (pack_sparse), and masks as one bit-packed array per state (pack_masks).
If you change the layout of a stored sequence, bump SEQ_FORMAT_VERSION: old checkpoints then drop their
buffer instead of feeding the learner something it can't read.
"""
import random
import time
from collections import deque

import numpy as np
import torch

from mappings import ACTION_MAP, ITEM_MAP, GRID_CELLS, BUILD, CONNECT

# 6: node features: drills/furnaces report rotation/energy/recipe/products, floor coordinates, status
#    waiting_for_space_in_destination (FEATURE_DIM 173), masks gated on power; compact storage (numpy, ones
#    without values, masks as one bit-packed array)
# 5: node features have a real "not reported" slot (index 0) for status / mining target / recipe
# 4: sparse H + working-edge reward
# 3: rotation masks + new reward
# 7: kit curriculum (Dec 2026): milestones on gain, fuel isn't feeding, craft masks with intermediates, belts craftable,
#    player slot 3 = crafting queue; sequences may carry "kit". Older buffers paid other rewards, so they're dropped
# 8: DECONSTRUCT (9 actions, so the packed masks got longer), surplus_mine / deconstruct costs, chain bonuses,
#    no craft reward for power items
# 9: stages (Dec 18 2026): the task block (stage, progress, next missing item) on every node, FEATURE_DIM 233, and the
#    stage rewards
# 10: MOVETO can go to a place by name (Dec 23 2026, Config.WALK_TO_PLACES), so it has an item like CRAFT does
# 11: stage 4, the factory pay and more rungs in between (Dec 24 2026), so the restarts' PER groups got new numbers
# 12: room for CONNECT in the packed masks, used or not (Dec 29 2026)
SEQ_FORMAT_VERSION = 12


# ---------------------------------------------------------------- sparse tensors
def _index_dtype(n):
    """The smallest integer type that holds 0 .. n - 1."""
    return np.uint8 if n <= 256 else np.int16 if n <= 32768 else np.int32


def pack_sparse(t, values=True):
    """
    Sparse copy of a 2-D tensor for the replay: (rows, cols, n_ones, positions [nnz, 2], other values or None).
    Both things stored per state are almost all zeros:
      - node features: 8 continuous values + a few one-hot entries out of FEATURE_DIM (233) per node
      - incidence matrix [nodes, hyperedges]: every node sits in only a few hyperedges (values=False, all ones)
    Stored densely they grew with the size of the factory and made each autosave ~20 GB, which filled the disk
    and crashed Docker ("no space left on device", Dec 2026) >_<
    Compact since Dec 2026 (run 20261214_234326_linux used 20 GiB of the learner's 32 for 15k sequences): numpy
    instead of torch tensors (a tensor costs ~10x the bytes of a small array just in bookkeeping), positions in
    the smallest type that fits (uint8 below 256 rows/cols), and entries that are exactly 1 (every one-hot, every
    incidence) stored as positions only: the first n_ones positions are ones, values (float16) are only kept for
    the rest. pack_H keeps no values at all.
    """
    a = t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
    rows, cols = int(a.shape[0]), int(a.shape[1])
    dt = _index_dtype(max(rows, cols))
    if not values:
        return rows, cols, None, np.argwhere(a != 0).astype(dt), None
    ones = np.argwhere(a == 1)
    rest = np.argwhere((a != 0) & (a != 1))
    vals = a[rest[:, 0], rest[:, 1]].astype(np.float16) if len(rest) else None
    return rows, cols, len(ones), np.concatenate([ones, rest]).astype(dt), vals


def sparse_values(packed):
    """The values of pack_sparse's positions, in the same order (float16)."""
    _, _, n_ones, idx, vals = packed
    if n_ones is None:  # pack_H: all ones
        return np.ones(len(idx), dtype=np.float16)
    out = np.ones(len(idx), dtype=np.float16)
    if vals is not None:
        out[n_ones:] = vals
    return out


def unpack_into(dst, packed):
    """Writes a pack_sparse() result into the top-left corner of the (zeroed) 2-D tensor `dst`."""
    idx = packed[3]
    if len(idx):
        idx = torch.from_numpy(idx.astype(np.int64))
        dst[idx[:, 0], idx[:, 1]] = torch.from_numpy(sparse_values(packed)).to(dst.dtype)


def pack_H(H):
    """An incidence matrix is all ones where it isn't zero, so only the positions are kept."""
    return pack_sparse(H, values=False)


# ---------------------------------------------------------------- masks
# pack_masks turns get_action_masks' output into ONE uint8 array per state (it used to be ~15 numpy arrays and two
# dicts: 6 KB of a 9.5 KB state, 65% of the replay). Fixed part first, so a batch's can be unpacked in one go:
#   [actions: ceil(N_ACT / 8) bytes, 2 since DECONSTRUCT][items: N_ACT x 7 bytes][cells per action: N_ACT x 37 bytes]
# then the variable part:
#   [K][Rr][K x (action, item)][Rr x (action, item)][K x 37 bytes: cells of that (action, item)][Rr x 4 x 37: rotations]
# (rotations: how a building may face for BUILD, the sides of the machine for CONNECT)
# Every row of bits is packed on its own (np.packbits, 289 cells -> 37 bytes), so packed_rotations still works.
_N_ACT = max(ACTION_MAP.values()) + 1
_N_ITEMS = max(ITEM_MAP.values()) + 1
_ACT_B = (_N_ACT + 7) // 8
_ITEM_B = (_N_ITEMS + 7) // 8
_CELL_B = (GRID_CELLS + 7) // 8
_FIXED = _ACT_B + _N_ACT * _ITEM_B + _N_ACT * _CELL_B


def pack_masks(masks):
    """Compact copy of get_action_masks' output for the replay (see the layout above)."""
    act_mask, item_mask, space_mask, *extra = masks
    item_spatial = extra[0] if extra else {}
    rotations = {(BUILD, item): m for item, m in (extra[1] if len(extra) > 1 else {}).items()}
    rotations.update({(CONNECT, item): m for item, m in (extra[2] if len(extra) > 2 else {}).items()})
    keys, rot_keys = sorted(item_spatial), sorted(rotations)
    missing = _N_ACT - len(act_mask)  # without connect there's a row less, in here it's an empty one
    parts = [
        np.packbits(np.asarray([*act_mask, *[0] * missing], dtype=np.bool_)),
        np.packbits(np.asarray(item_mask, dtype=np.bool_), axis=1).ravel(), np.zeros(missing * _ITEM_B, dtype=np.uint8),
        np.packbits(np.asarray(space_mask, dtype=np.bool_), axis=1).ravel(), np.zeros(missing * _CELL_B, dtype=np.uint8),
        np.array([len(keys), len(rot_keys)], dtype=np.uint8),
        np.array(keys, dtype=np.uint8).ravel(),
        np.array(rot_keys, dtype=np.uint8).ravel(),
        *[np.packbits(np.asarray(item_spatial[k], dtype=np.bool_)) for k in keys],
        *[np.packbits(np.asarray(rotations[k], dtype=np.bool_), axis=1).ravel() for k in rot_keys],
    ]
    return np.concatenate(parts).astype(np.uint8, copy=False)


def masks_fixed(packed_list):
    """(actions [B, N_ACT], items [B, N_ACT, N_ITEMS]) as bools, for a list of pack_masks arrays at once."""
    fixed = np.stack([m[:_FIXED] for m in packed_list])
    acts = np.unpackbits(fixed[:, :_ACT_B], axis=1, count=_N_ACT).astype(np.bool_)
    items = np.unpackbits(fixed[:, _ACT_B:_ACT_B + _N_ACT * _ITEM_B].reshape(len(fixed), _N_ACT, _ITEM_B),
                          axis=2, count=_N_ITEMS).astype(np.bool_)
    return acts, items


def _variable(m):
    K, Rr = int(m[_FIXED]), int(m[_FIXED + 1])
    start = _FIXED + 2 + 2 * (K + Rr)
    keys = m[_FIXED + 2:start].reshape(K + Rr, 2)
    return K, keys[:K], keys[K:], start


def masks_cells(m, action, item):
    """Legal cells [289] for this action and item: the item's own mask if there is one, else the action's."""
    K, keys, _, start = _variable(m)
    hit = np.flatnonzero((keys[:, 0] == action) & (keys[:, 1] == item)) if K else ()
    if len(hit):
        o = start + int(hit[0]) * _CELL_B
    else:
        o = _ACT_B + _N_ACT * _ITEM_B + action * _CELL_B
    return np.unpackbits(m[o:o + _CELL_B], count=GRID_CELLS).astype(np.bool_)


def masks_rotations(m, action, item):
    """The bit-packed rotation masks [4, 37] of this action and item (for packed_rotations), or None."""
    K, _, rot_keys, start = _variable(m)
    hit = np.flatnonzero((rot_keys[:, 0] == action) & (rot_keys[:, 1] == item))
    if not len(hit):
        return None
    o = start + K * _CELL_B + int(hit[0]) * 4 * _CELL_B
    return m[o:o + 4 * _CELL_B].reshape(4, _CELL_B)


def packed_rotations(packed, cell):
    """Which of the 4 rotations fit on `cell` (from a bit-packed [4, 37] array, see masks_rotations)."""
    return ((packed[:, cell >> 3] >> (7 - (cell & 7))) & 1).astype(np.bool_)


class MaskBatch:
    """
    The packed masks of many states on the learner's device: the same lookups as masks_fixed, masks_cells and masks_rotations,
    but for all states at once and without asking the GPU first which action it picked. (That question came up three times per
    update, and every time the GPU ran dry while the CPU waited for the answer and unpacked 500 masks one by one.)
    flat: all pack_masks arrays in one uint8 tensor, starts (long): where each of them begins, most_items / most_rotations: the
    highest K and Rr in there (see the layout above).
    """
    def __init__(self, flat, starts, most_items, most_rotations):
        self.flat, self.starts, dev = flat, starts, flat.device
        self.K = self._byte(starts + _FIXED).long()
        Rr = self._byte(starts + _FIXED + 1).long()
        keys = starts + _FIXED + 2
        rot_keys = keys + 2 * self.K
        self.variable = rot_keys + 2 * Rr  # where the cells of the (action, item) pairs begin
        slot = torch.arange(max(1, most_items), device=dev)
        self.has_key = slot < self.K[:, None]
        self.key_act, self.key_item = self._byte(keys[:, None] + 2 * slot), self._byte(keys[:, None] + 2 * slot + 1)
        slot = torch.arange(max(1, most_rotations), device=dev)
        self.has_rot = slot < Rr[:, None]
        self.rot_act, self.rot_item = self._byte(rot_keys[:, None] + 2 * slot), self._byte(rot_keys[:, None] + 2 * slot + 1)

    def _byte(self, where):
        return self.flat[where.clamp(max=self.flat.shape[0] - 1)]  # (the clamp is only for slots that has_* leaves out)

    def _bits(self, start, count):
        """`count` bits from the byte `start` on, first one highest (np.packbits)."""
        dev = self.flat.device
        rows = self._byte(start[:, None] + torch.arange((count + 7) // 8, device=dev))
        bits = (rows.unsqueeze(-1) >> torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)) & 1
        return bits.flatten(1)[:, :count].bool()

    def actions(self):
        return self._bits(self.starts, _N_ACT)

    def items(self, act):
        return self._bits(self.starts + _ACT_B + act * _ITEM_B, _N_ITEMS)

    def cells(self, act, item):
        hit = self.has_key & (self.key_act == act[:, None]) & (self.key_item == item[:, None])
        own = self.variable + hit.int().argmax(1) * _CELL_B
        default = self.starts + _ACT_B + _N_ACT * _ITEM_B + act * _CELL_B
        return self._bits(torch.where(hit.any(1), own, default), GRID_CELLS)

    def rotations(self, act, item, cell):
        """(states, 4): which rotations of this action and item fit on the cell, all of them if they don't have a mask of their own."""
        hit = self.has_rot & (self.rot_act == act[:, None]) & (self.rot_item == item[:, None])
        start = self.variable + self.K * _CELL_B + hit.int().argmax(1) * 4 * _CELL_B + (cell >> 3)
        rows = self._byte(start[:, None] + _CELL_B * torch.arange(4, device=cell.device))
        fits = ((rows >> (7 - (cell & 7)).to(torch.uint8)[:, None]) & 1).bool()
        return fits | ~(hit.any(1) & fits.any(1))[:, None]


# ---------------------------------------------------------------- a sequence in one piece
def flatten_sequence(seq):
    """
    The learner's form of a stored sequence: each kind of array of all its states behind each other in ONE array, instead of ~5
    small arrays per state. An update needs 25 sequences = 875 states, and collecting those from thousands of little arrays
    took the CPU longer than anything else, every time a sequence was drawn. Now it's done once, when it arrives (SequenceReplay.push).
    What the actors send stays as it is, and so do the values. "at" arrays have one entry more than there are states: state j
    has the entries at[j]:at[j + 1].
    """
    if "nodes" not in seq:
        return seq
    nodes, Hs, masks = seq["nodes"], seq["H"], seq["masks"]
    out = {k: v for k, v in seq.items() if k not in ("nodes", "H", "masks")}

    def at(lengths):
        return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    out["n_nodes"], out["n_edges"] = np.array([x[0] for x in nodes], np.int32), max(H[1] for H in Hs)
    out["x"], out["x_at"] = np.concatenate([x[3] for x in nodes]), at([len(x[3]) for x in nodes])
    out["x_val"], out["feat"] = np.concatenate([sparse_values(x) for x in nodes]), nodes[0][1]
    out["h"], out["h_at"] = np.concatenate([H[3] for H in Hs]), at([len(H[3]) for H in Hs])
    # Pairs of nodes that share a hyperedge, per state (hypergraph_adjacency_sparse has to know how many there will be)
    out["pairs"] = np.array([int((np.bincount(H[3][:, 1]) ** 2).sum()) if len(H[3]) else 0 for H in Hs], np.int64)
    out["m"], out["m_at"] = np.concatenate(masks), at([len(m) for m in masks])
    out["m_most"] = max(int(m[_FIXED]) for m in masks), max(int(m[_FIXED + 1]) for m in masks)
    return out


# ---------------------------------------------------------------- the replay itself
class SequenceReplay:
    """
    Replay of fixed-length step sequences instead of single transitions, so the LSTM gets gradients through
    time. Each sequence = burn-in states + trained states + up to N_STEP look-ahead states.

    PRIORITIZED (R2D2 / Ape-X): a sequence is sampled with probability priority ** alpha, where its priority is
    eta * max|TD error| + (1 - eta) * mean|TD error| over its trained steps (dqn_update returns them after
    every update). The bias that comes with it is corrected by importance weights (N * P(i)) ** -beta, scaled to
    max 1. alpha = 0 is the old uniform replay (all weights 1).
    Why: run 20261214_184036_linux had 22 automated episodes in 1380. A furnace fed by a drill pays ~40 per
    episode against ~6 for the rest, but uniform sampling replayed those sequences as often as any idle walk.
    What gets a high priority is what the net predicted badly: a first working machine, a new edge record, a
    sudden stream of production. Not "anything with a big reward": once the net predicts it, it's ordinary.

    PER KIT (stratify, Dec 2026): TD errors come in reward units, and those aren't comparable between kits. In run
    20261216_024615_linux the full kit earned 0.13 reward per step, the others 0.0005-0.0025, so its TD errors and
    priorities were bigger across the board: it got 52% of the samples with 19% of the buffer (and the share kept
    growing), every other kit ~0.6x its share. Since then each kit (the sequence's "kit" level) has its own sum
    tree: a batch is split over the kits by their share of the buffer (what uniform replay would do), and only
    WITHIN a kit the priorities decide. So a surprise counts against the same kit's sequences, never against
    another kit's reward scale. P(i) = (n_kit / N) * p_i ** alpha / sum over the kit, which is what the importance
    weights correct. Sequences without a kit are one more group of their own. Since Dec 23 2026 the sequences of
    restarts are grouped the same way, by the rung they started from (restarts.GROUP_BASE).

    NEW sequences get the highest priority among the sequences of their kit that have been TRAINED on, so each
    one comes up soon. Until Dec 2026 it was the highest in the whole buffer, newcomers included: one that hadn't
    been sampled yet always held that max and handed it on to the next one, so it never went down (run
    20261216_024615_linux: priority_max rose to 30.65 and never dropped in 774 learner.csv rows, against a p99
    of ~5), i.e. it was the all-time max after all. A kit with nothing trained yet starts at 1.0.

    Storage is a ring (the oldest sequence is overwritten, like the deque before) plus a sum tree per kit over
    the priorities, so sampling and updating are O(log N).
    """
    def __init__(self, capacity_seqs, alpha=0.0, beta=0.0, eta=0.9, stratify=True):
        self.capacity = max(1, int(capacity_seqs))
        self.alpha, self.beta, self.eta = float(alpha), float(beta), float(eta)
        self.stratify = bool(stratify)
        self.data = [None] * self.capacity
        self.priorities = np.zeros(self.capacity, dtype=np.float64)   # raw priorities (before ** alpha)
        self.trained = np.zeros(self.capacity, dtype=np.bool_)        # sampled at least once (or loaded with one)
        self.reward_sums = np.zeros(self.capacity, dtype=np.float64)  # telemetry: what a sequence paid
        self.kits = np.full(self.capacity, -1, dtype=np.int8)         # its kit level (-1 = unknown), or for a
        #                                                               restart 10 + its rung (restarts.GROUP_BASE)
        # telemetry: when a sequence got here (time.time()), for ages in real minutes. Loaded ones get the load
        # time, so right after a resume the buffer looks younger than it is
        self.push_time = np.zeros(self.capacity, dtype=np.float64)
        self._leaves = 1
        while self._leaves < self.capacity:
            self._leaves *= 2
        self._trees = {}     # group -> sum tree [2 * leaves]: node i = tree[2i] + tree[2i+1], root 1
        self._group_n = {}   # group -> sequences of it in the buffer
        self.next = 0   # where the next sequence goes
        self.size = 0

    # -------------------------------------------------- sum trees, one per group
    def _group(self, i):
        """Which tree slot i belongs to: its kit, or one tree for everything when not stratified."""
        return int(self.kits[i]) if self.stratify else 0

    def _tree(self, g):
        if g not in self._trees:
            self._trees[g] = np.zeros(2 * self._leaves, dtype=np.float64)
        return self._trees[g]

    def _set(self, g, i, p):
        tree = self._tree(g)
        j = i + self._leaves
        tree[j] = p
        j //= 2
        while j:
            tree[j] = tree[2 * j] + tree[2 * j + 1]
            j //= 2

    def _find(self, tree, u):
        """The leaf whose cumulative range holds u (0 <= u < total)."""
        j = 1
        while j < self._leaves:
            left = tree[2 * j]
            if u < left:
                j = 2 * j
            else:
                u -= left
                j = 2 * j + 1
        return j - self._leaves

    # -------------------------------------------------- the replay
    def push(self, seq, priority=None):
        """priority=None: a new sequence (see NEW above). A given one (a loaded buffer) counts as trained on."""
        i = self.next
        if i < self.size:  # overwriting the oldest: take it out of its kit's tree (and out of the max below)
            g_old = self._group(i)
            self._set(g_old, i, 0.0)
            self._group_n[g_old] -= 1
            self.trained[i] = False
        self.kits[i] = int(seq.get("kit", -1))
        g = self._group(i)
        trained = priority is not None
        if priority is None:
            n = self.size
            known = self.priorities[:n][self.trained[:n] & ((self.kits[:n] == self.kits[i]) if self.stratify else True)]
            priority = known.max() if known.size else 1.0
        p = max(float(priority), 1e-6)
        self.data[i] = flatten_sequence(seq)
        self.priorities[i] = p
        self.trained[i] = trained
        self.reward_sums[i] = float(seq["rewards"].sum()) if "rewards" in seq else 0.0
        self.push_time[i] = time.time()
        self._set(g, i, p ** self.alpha)
        self._group_n[g] = self._group_n.get(g, 0) + 1
        self.next = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, k):
        """(indices, sequences, importance weights [k] float32). The same sequence can come up twice."""
        if self.alpha == 0.0:  # uniform: per kit by buffer share would be the same thing
            idx = random.sample(range(self.size), k)
            return idx, [self.data[i] for i in idx], np.ones(k, dtype=np.float32)
        groups = [g for g, n in self._group_n.items() if n > 0]
        counts = np.array([self._group_n[g] for g in groups], dtype=np.float64)
        bounds = np.cumsum(counts) / counts.sum()
        # How many of the k each kit gets: stratified over the buffer shares, so a kit with 20% of the buffer gets
        # ~20% of every batch (not just on average)
        picks = np.minimum(np.searchsorted(bounds, (np.arange(k) + np.random.random(k)) / k, side="right"),
                           len(groups) - 1)
        idx, scaled = [], []
        for gi, m in zip(*np.unique(picks, return_counts=True)):
            g = groups[gi]
            tree = self._trees[g]
            total = tree[1]
            seg = total / m
            for j in range(m):  # stratified within the kit too: one draw per slice of its total
                i = self._find(tree, random.uniform(j * seg, (j + 1) * seg)) if total > 0 else -1
                if not (0 <= i < self.size) or tree[i + self._leaves] <= 0.0:  # float rounding ran off the end
                    i = random.randrange(self.size)
                g_i = self._group(i)
                t_i = self._trees[g_i]
                idx.append(i)
                # N * P(i) = N * (n_kit / N) * p_i^alpha / total_kit
                scaled.append(self._group_n[g_i] * t_i[i + self._leaves] / t_i[1])
        w = np.asarray(scaled) ** -self.beta
        return idx, [self.data[i] for i in idx], (w / w.max()).astype(np.float32)

    def update_priorities(self, idx, priorities, seqs=None):
        """seqs: the sequences that were drawn. A slot that got a new one in the meantime keeps the new one's priority."""
        for k, (i, p) in enumerate(zip(idx, priorities)):
            if seqs is not None and self.data[i] is not seqs[k]:
                continue
            p = max(float(p), 1e-6)
            self.priorities[i] = p
            self.trained[i] = True
            self._set(self._group(i), i, p ** self.alpha)

    def kit_priority_means(self):
        """{kit level: mean raw priority of its trained-on sequences} (learner.csv: how far apart the kits are)."""
        n = self.size
        kits, pr, tr = self.kits[:n], self.priorities[:n], self.trained[:n]
        return {int(g): float(pr[(kits == g) & tr].mean()) for g in np.unique(kits[tr])}

    def items(self):
        """
        (sequence, priority) pairs, oldest first (the order push() would restore them in). Priority None = never
        trained on yet: push(seq, None) then treats it as new again, instead of a loaded buffer counting the max
        it inherited as a trained priority (and handing that on to every newcomer after a restart).
        """
        start = (self.next - self.size) % self.capacity
        for k in range(self.size):
            i = (start + k) % self.capacity
            yield self.data[i], (self.priorities[i] if self.trained[i] else None)

    def clear(self):
        self.__init__(self.capacity, self.alpha, self.beta, self.eta, self.stratify)

    def __len__(self):
        return self.size


class RareMoments:
    """
    The memory for rare moments (Config.RARE_SHARE): a small store next to the replay with the steps around what he hardly
    ever manages. That's every new rung from an assembler with power on (restarts.RARE_FROM), and the first inserter that
    stands right between a furnace and an assembler ("connection", environment._is_connected). Those sequences reach the
    learner twice (RareMarker), so the replay itself works as if this wasn't here.

    Why: in the replay such a moment is 5 sequences of 75,000, and gone after ~25 minutes. In the made up world
    (tools/factory_world.py) the reward for the connection hardly taught him to aim that way: he rated the right tile above
    69% of the others, 43% without the reward, 50% is chance. With a store like this it was 95%, in situations he hadn't
    seen (docs/next_steps_v2.md, He doesn't aim his inserters yet).

    Every kind gets the same part of it, however common it is by now: in that test he had power in thousands of games and the
    right connection in 20. A quarter is the most, or early in a run power alone would get all of it. Of each kind the newest
    KEEP sequences stay, and one of them comes up in every PACE-th update at most, or the very first lucky hit would be trained
    on several times a second. So a kind only gets its whole part once there's enough of it (8 kinds, 25 sequences per batch:
    ~13 moments). Within a kind it's plain luck which one is drawn, there are no priorities, and they count in full: importance
    weight 1, where a normal sequence has ~0.45 on average. So 20% of the sequences are about a third of the training.

    Demonstrations in the replay work like that too (DQfD, Hester 2018, and R2D3, Paine 2019), only that these are from his
    own games.
    """
    KEEP = 400   # sequences per kind, that's 80 moments. All kinds together are about 1 GB at most, normally half of that
    PACE = 100

    def __init__(self, share):
        self.share = float(share or 0)
        self.kinds = {}  # what it was -> its sequences, the oldest one first

    def push(self, seq):
        self.kinds.setdefault(seq["rare"], deque(maxlen=self.KEEP)).append(flatten_sequence(seq))

    def sample(self, k):
        """The rare part of a batch of k sequences: share * k of them on average, fewer while there isn't much in here."""
        out = []
        for seqs in self.kinds.values() if self.share > 0 else ():
            part = min(self.share * k / max(4, len(self.kinds)), len(seqs) / self.PACE)
            out += random.sample(seqs, int(part + random.random()))  # (0.6 of a sequence: one in 60% of the batches)
        random.shuffle(out)
        return out[:k // 2]  # half of a batch at most, whatever the settings say

    def __len__(self):
        return sum(map(len, self.kinds.values()))


class RareMarker:
    """
    The actor's side of RareMoments: when he has just managed something rare, the last BEFORE sequences and the next AFTER ones
    go out a second time, marked with what it was. The one with the moment itself is always among the next ones, a sequence
    only goes out a few steps after its last one.
    """
    BEFORE, AFTER = 3, 2

    def __init__(self):
        self.last = deque(maxlen=self.BEFORE)  # the sequences that went out last
        self.open = []                         # (kind, how many of the next ones still belong to it)

    def mark(self, seqs, new=()):
        """The marked copies to send along. seqs: what goes out now, new: what he has managed in this step."""
        copies = [{**seq, "rare": kind} for kind in new for seq in self.last]
        self.open += [(kind, self.AFTER) for kind in new]
        for seq in seqs:
            copies += [{**seq, "rare": kind} for kind, _ in self.open]
            self.open = [(kind, n - 1) for kind, n in self.open if n > 1]
            self.last.append(seq)
        return copies


class SequenceBuilder:
    """
    Collects one episode step by step on the actor and cuts it into overlapping replay sequences.

    Train windows are [k*L, (k+1)*L). Window k's sequence starts BURN_IN steps earlier (clipped at the episode
    start) and runs N_STEP states past the window, so every trained step has its n-step target.
    Window k is emitted as soon as state (k+1)*L + N_STEP - 1 exists. At the episode end the remaining windows
    are flushed with a shorter look-ahead (the target then bootstraps from the last state).
    A state is stored once even when two windows overlap on it, as sparse float16 node features and a sparse
    incidence matrix.
    """
    def __init__(self, burn_in, seq_len, n_step, kit=None):
        self.B, self.L, self.n = int(burn_in), int(seq_len), int(n_step)
        self.kit = kit    # the episode's starting kit level (rcon_bridge.KIT_LEVEL): its PER group + learner telemetry
        self.states = []  # per state: nodes, H, masks, h, c (LSTM state BEFORE this state), action, reward
        self.base = 0     # episode index of self.states[0]
        self.k = 0        # next window to emit

    @property
    def count(self):
        return self.base + len(self.states)

    def add_state(self, nodes, H, packed_masks, hidden):
        # A state that never got an action (env.step raised) is replaced by the new one
        if self.states and self.states[-1]["action"] is None:
            self.states.pop()
        self.states.append({
            "nodes": pack_sparse(nodes),
            "H": pack_H(H),
            "masks": packed_masks,
            "h": hidden[0].detach().cpu(),
            "c": hidden[1].detach().cpu(),
            "action": None,
            "reward": 0.0,
        })

    def set_action(self, action, reward):
        self.states[-1]["action"] = tuple(int(a) for a in action)
        self.states[-1]["reward"] = float(reward)

    def tail(self, k):
        """
        The last (up to) k states he acted on, packed, and the LSTM state before the first of them. Goes along with a
        saved game state (restarts.py), so the next one to play it can warm up its LSTM (train_dqn.warm_up).
        """
        last = [st for st in self.states if st["action"] is not None][-k:]
        return {"h": last[0]["h"], "c": last[0]["c"], "states": [(st["nodes"], st["H"]) for st in last]} \
            if last else None

    def _emit(self, k, end):
        start = max(0, k * self.L - self.B)
        win_start = k * self.L
        win_end = min((k + 1) * self.L, end - 1)  # every trained step needs at least one next state
        if win_end <= win_start:
            return None
        sl = self.states[start - self.base:end - self.base]
        return {
            "v": SEQ_FORMAT_VERSION,
            "nodes": [st["nodes"] for st in sl],
            "H": [st["H"] for st in sl],
            "masks": [st["masks"] for st in sl],
            "actions": torch.tensor([st["action"] or (0, 0, 0, 0) for st in sl], dtype=torch.long),
            "rewards": torch.tensor([st["reward"] for st in sl], dtype=torch.float32),
            "h0": sl[0]["h"],
            "c0": sl[0]["c"],
            "burn_in": win_start - start,
            "train_len": win_end - win_start,
            # optional (older sequences don't have it): the episode's kit level. Picks the sequence's PER group
            # (SequenceReplay, PRIORITY_PER_KIT) and learner.csv's per-kit shares
            **({"kit": int(self.kit)} if self.kit is not None else {}),
        }

    def pop_ready(self, final=False):
        """Every window that can be emitted now (final=True: also the incomplete ones at the episode end)."""
        out = []
        while True:
            win_start = self.k * self.L
            if final:
                if win_start >= self.count - 1:
                    break
                end = min(self.count, (self.k + 1) * self.L + self.n)
            else:
                end = (self.k + 1) * self.L + self.n
                if self.count < end:
                    break
            seq = self._emit(self.k, end)
            if seq is not None:
                out.append(seq)
            self.k += 1
            # Drop states the next window doesn't need anymore (keep from its burn-in start)
            drop = max(0, self.k * self.L - self.B) - self.base
            if drop > 0:
                del self.states[:drop]
                self.base += drop
        return out
