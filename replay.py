"""
What the replay stores and how an episode becomes replay data (R2D2-style sequence replay).

Actor side:   SequenceBuilder cuts an episode into overlapping sequences while it is being played.
Learner side: SequenceReplay holds them and hands out random batches (dqn_update.py trains on them).

Everything here is about keeping that data small: node features and incidence matrices are almost all zeros,
so they are stored sparse (pack_sparse), and masks are stored as bools / packed bits (pack_masks).
If you change the layout of a stored sequence, bump SEQ_FORMAT_VERSION: old checkpoints then drop their
buffer instead of feeding the learner something it can't read.
"""
import random
from collections import deque

import numpy as np
import torch

# 5: node features have a real "not reported" slot (index 0) for status / mining target / recipe
# 4: sparse H + working-edge reward
# 3: rotation masks + new reward
SEQ_FORMAT_VERSION = 5


# ---------------------------------------------------------------- sparse tensors
def pack_sparse(t, values=True):
    """
    Sparse copy of a 2-D tensor for the replay: (rows, cols, [nnz, 2] positions, float16 values or None).
    Both things stored per state are almost all zeros:
      - node features: 8 continuous values + a few one-hot entries out of FEATURE_DIM (172) per node
      - incidence matrix [nodes, hyperedges]: every node sits in only a few hyperedges (values=False, all ones)
    Stored densely they grew with the size of the factory and made each autosave ~20 GB, which filled the disk
    and crashed Docker ("no space left on device", Dec 2026) >_<
    """
    t = t.detach().cpu()
    rows, cols = int(t.shape[0]), int(t.shape[1])
    idx = (t != 0).nonzero()
    vals = t[idx[:, 0], idx[:, 1]].to(torch.float16) if values else None
    idx = idx.to(torch.int16 if max(rows, cols) < 32767 else torch.int32)
    return rows, cols, idx, vals


def unpack_into(dst, packed):
    """Writes a pack_sparse() result into the top-left corner of the (zeroed) 2-D tensor `dst`."""
    _, _, idx, vals = packed
    if len(idx):
        dst[idx[:, 0].long(), idx[:, 1].long()] = 1.0 if vals is None else vals.to(dst.dtype)


def pack_H(H):
    """An incidence matrix is all ones where it isn't zero, so only the positions are kept."""
    return pack_sparse(H, values=False)


# ---------------------------------------------------------------- masks
def pack_masks(masks):
    """
    Compact copy of get_action_masks' output for the replay: bools instead of float32, and the per-building
    rotation masks [4, 289] bit-packed (the learner only ever asks "does rotation r fit on cell c").
    """
    act_mask, item_mask, space_mask, *extra = masks
    item_spatial = extra[0] if extra else {}
    item_rotations = extra[1] if len(extra) > 1 else {}
    return (
        np.asarray(act_mask, dtype=np.bool_),
        np.asarray(item_mask, dtype=np.bool_),
        np.asarray(space_mask, dtype=np.bool_),
        {(int(a), int(i)): np.asarray(v, dtype=np.bool_) for (a, i), v in item_spatial.items()},
        {int(i): np.packbits(np.asarray(v, dtype=np.bool_), axis=1) for i, v in item_rotations.items()},
    )


def packed_rotations(packed, cell):
    """Which of the 4 rotations fit on `cell` (from pack_masks' bit-packed [4, 289] array)."""
    return ((packed[:, cell >> 3] >> (7 - (cell & 7))) & 1).astype(np.bool_)


# ---------------------------------------------------------------- the replay itself
class SequenceReplay:
    """
    Replay of fixed-length step sequences instead of single transitions, so the LSTM gets gradients through
    time. Each sequence = burn-in states + trained states + up to N_STEP look-ahead states. Sampling is uniform.
    """
    def __init__(self, capacity_seqs):
        self.buffer = deque(maxlen=max(1, capacity_seqs))

    def push(self, seq):
        self.buffer.append(seq)

    def sample(self, k):
        return random.sample(self.buffer, k)

    def __len__(self):
        return len(self.buffer)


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
    def __init__(self, burn_in, seq_len, n_step):
        self.B, self.L, self.n = int(burn_in), int(seq_len), int(n_step)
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
