"""
What the replay stores and how an episode becomes replay data (R2D2-style sequence replay).

Actor side:   SequenceBuilder cuts an episode into overlapping sequences while it is being played.
Learner side: SequenceReplay holds them and hands out batches (dqn_update.py trains on them), the surprising
              ones more often (prioritized replay, see SequenceReplay).

Everything here is about keeping that data small: node features and incidence matrices are almost all zeros,
so they are stored sparse (pack_sparse), and masks as one bit-packed array per state (pack_masks).
If you change the layout of a stored sequence, bump SEQ_FORMAT_VERSION: old checkpoints then drop their
buffer instead of feeding the learner something it can't read.
"""
import random
from collections import deque

import numpy as np
import torch

from mappings import ACTION_MAP, ITEM_MAP, GRID_CELLS

# 6: node features: drills/furnaces report rotation/energy/recipe/products, floor coordinates, status
#    waiting_for_space_in_destination (FEATURE_DIM 173), masks gated on power; compact storage (numpy, ones
#    without values, masks as one bit-packed array)
# 5: node features have a real "not reported" slot (index 0) for status / mining target / recipe
# 4: sparse H + working-edge reward
# 3: rotation masks + new reward
# 7: kit curriculum (Dec 2026): milestones on gain, fuel isn't feeding, craft masks with intermediates, belts craftable,
#    player slot 3 = crafting queue; sequences may carry "kit". Older buffers paid other rewards, so they're dropped
SEQ_FORMAT_VERSION = 7


# ---------------------------------------------------------------- sparse tensors
def _index_dtype(n):
    """The smallest integer type that holds 0 .. n - 1."""
    return np.uint8 if n <= 256 else np.int16 if n <= 32768 else np.int32


def pack_sparse(t, values=True):
    """
    Sparse copy of a 2-D tensor for the replay: (rows, cols, n_ones, positions [nnz, 2], other values or None).
    Both things stored per state are almost all zeros:
      - node features: 8 continuous values + a few one-hot entries out of FEATURE_DIM (173) per node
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
#   [actions: 1 byte][items: N_ACT x 7 bytes][cells per action: N_ACT x 37 bytes]
# then the variable part:
#   [K][Rr][K x (action, item)][Rr x item][K x 37 bytes: cells of that (action, item)][Rr x 4 x 37: rotations]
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
    item_rotations = extra[1] if len(extra) > 1 else {}
    keys = sorted(item_spatial)
    rot_items = sorted(item_rotations)
    parts = [
        np.packbits(np.asarray(act_mask, dtype=np.bool_)),
        np.packbits(np.asarray(item_mask, dtype=np.bool_), axis=1).ravel(),
        np.packbits(np.asarray(space_mask, dtype=np.bool_), axis=1).ravel(),
        np.array([len(keys), len(rot_items)], dtype=np.uint8),
        np.array(keys, dtype=np.uint8).ravel(),
        np.array(rot_items, dtype=np.uint8),
        *[np.packbits(np.asarray(item_spatial[k], dtype=np.bool_)) for k in keys],
        *[np.packbits(np.asarray(item_rotations[i], dtype=np.bool_), axis=1).ravel() for i in rot_items],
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
    keys = m[_FIXED + 2:_FIXED + 2 + 2 * K].reshape(K, 2)
    rot_items = m[_FIXED + 2 + 2 * K:_FIXED + 2 + 2 * K + Rr]
    return K, keys, rot_items, _FIXED + 2 + 2 * K + Rr


def masks_cells(m, action, item):
    """Legal cells [289] for this action and item: the item's own mask if there is one, else the action's."""
    K, keys, _, start = _variable(m)
    hit = np.flatnonzero((keys[:, 0] == action) & (keys[:, 1] == item)) if K else ()
    if len(hit):
        o = start + int(hit[0]) * _CELL_B
    else:
        o = _ACT_B + _N_ACT * _ITEM_B + action * _CELL_B
    return np.unpackbits(m[o:o + _CELL_B], count=GRID_CELLS).astype(np.bool_)


def masks_rotations(m, item):
    """This building's bit-packed rotation masks [4, 37] (for packed_rotations), or None."""
    K, _, rot_items, start = _variable(m)
    hit = np.flatnonzero(rot_items == item)
    if not len(hit):
        return None
    o = start + K * _CELL_B + int(hit[0]) * 4 * _CELL_B
    return m[o:o + 4 * _CELL_B].reshape(4, _CELL_B)


def packed_rotations(packed, cell):
    """Which of the 4 rotations fit on `cell` (from a bit-packed [4, 37] array, see masks_rotations)."""
    return ((packed[:, cell >> 3] >> (7 - (cell & 7))) & 1).astype(np.bool_)


# ---------------------------------------------------------------- the replay itself
class SequenceReplay:
    """
    Replay of fixed-length step sequences instead of single transitions, so the LSTM gets gradients through
    time. Each sequence = burn-in states + trained states + up to N_STEP look-ahead states.

    PRIORITIZED (R2D2 / Ape-X): a sequence is sampled with probability priority ** alpha, where its priority is
    eta * max|TD error| + (1 - eta) * mean|TD error| over its trained steps (dqn_update returns them after
    every update). New sequences get the highest priority in the buffer right now, so each one is trained on
soon (the highest EVER seen would let one early outlier put every later sequence above everything else).
    The bias that comes with it is corrected by importance weights (N * P(i)) ** -beta, scaled to max 1.
    alpha = 0 is the old uniform replay (all weights 1).
    Why: run 20261214_184036_linux had 22 automated episodes in 1380. A furnace fed by a drill pays ~40 per
    episode against ~6 for the rest, but uniform sampling replayed those sequences as often as any idle walk.
    What gets a high priority is what the net predicted badly: a first working machine, a new edge record, a
    sudden stream of production. Not "anything with a big reward": once the net predicts it, it's ordinary.

    Storage is a ring (the oldest sequence is overwritten, like the deque before) plus a sum tree over the
    priorities, so sampling and updating are O(log N).
    """
    def __init__(self, capacity_seqs, alpha=0.0, beta=0.0, eta=0.9):
        self.capacity = max(1, int(capacity_seqs))
        self.alpha, self.beta, self.eta = float(alpha), float(beta), float(eta)
        self.data = [None] * self.capacity
        self.priorities = np.zeros(self.capacity, dtype=np.float64)   # raw priorities (before ** alpha)
        self.reward_sums = np.zeros(self.capacity, dtype=np.float64)  # telemetry: what a sequence paid
        self.kits = np.full(self.capacity, -1, dtype=np.int8)         # telemetry: its kit level (-1 = unknown)
        self._leaves = 1
        while self._leaves < self.capacity:
            self._leaves *= 2
        self._tree = np.zeros(2 * self._leaves, dtype=np.float64)    # node i = tree[2i] + tree[2i+1], root 1
        self.next = 0   # where the next sequence goes
        self.size = 0

    # -------------------------------------------------- sum tree
    def _set(self, i, p):
        j = i + self._leaves
        self._tree[j] = p
        j //= 2
        while j:
            self._tree[j] = self._tree[2 * j] + self._tree[2 * j + 1]
            j //= 2

    def _find(self, u):
        """The leaf whose cumulative range holds u (0 <= u < total)."""
        j = 1
        while j < self._leaves:
            left = self._tree[2 * j]
            if u < left:
                j = 2 * j
            else:
                u -= left
                j = 2 * j + 1
        return j - self._leaves

    # -------------------------------------------------- the replay
    def push(self, seq, priority=None):
        i = self.next
        if priority is None:
            priority = self.priorities[:self.size].max() if self.size else 1.0
        p = max(float(priority), 1e-6)
        self.data[i] = seq
        self.priorities[i] = p
        self.reward_sums[i] = float(seq["rewards"].sum()) if "rewards" in seq else 0.0
        self.kits[i] = int(seq.get("kit", -1))
        self._set(i, p ** self.alpha)
        self.next = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, k):
        """(indices, sequences, importance weights [k] float32). The same sequence can come up twice."""
        if self.alpha == 0.0:
            idx = random.sample(range(self.size), k)
            return idx, [self.data[i] for i in idx], np.ones(k, dtype=np.float32)
        total = self._tree[1]
        seg = total / k
        idx = []
        for j in range(k):  # stratified: one draw per slice of the total, so a batch is spread over the buffer
            i = self._find(random.uniform(j * seg, (j + 1) * seg))
            if i >= self.size or self._tree[i + self._leaves] <= 0.0:  # float rounding ran off the end
                i = random.randrange(self.size)
            idx.append(i)
        probs = self._tree[np.asarray(idx) + self._leaves] / total
        w = (self.size * probs) ** -self.beta
        return idx, [self.data[i] for i in idx], (w / w.max()).astype(np.float32)

    def update_priorities(self, idx, priorities):
        for i, p in zip(idx, priorities):
            p = max(float(p), 1e-6)
            self.priorities[i] = p
            self._set(i, p ** self.alpha)

    def items(self):
        """(sequence, priority) pairs, oldest first (the order push() would restore them in)."""
        start = (self.next - self.size) % self.capacity
        for k in range(self.size):
            i = (start + k) % self.capacity
            yield self.data[i], self.priorities[i]

    def clear(self):
        self.__init__(self.capacity, self.alpha, self.beta, self.eta)

    def __len__(self):
        return self.size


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
        self.kit = kit    # the episode's starting kit level (rcon_bridge.KIT_LEVEL), learner telemetry only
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
            # optional (older sequences don't have it): the episode's kit level, for learner.csv's per-kit shares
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
