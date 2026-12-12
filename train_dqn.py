import shutil
import time
import platform
from dataclasses import asdict
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque, defaultdict
from tqdm import tqdm
import os
import traceback
import json
import Actor
from RunConfig import Config
from OrePatchDetector import OrePatchDetector
from environment import FactorioEnv
from FactorioHGNN import FactorioHGNN
from mappings import get_available_items
from plotting import TrainingLogger
from rcon_bridge.rcon_bridge import Rcon_reciever
from ActionMasking import get_action_masks
import timeit
import torch.multiprocessing as mp
import glob
import queue
import pickle
import csv
import re

STOP_TRAIN_FILE = ".stop_train"

# Initialize config globally so helper functions have access
cfg = Config()

# Make sure our save folder exists
os.makedirs(cfg.SAVE_FOLDER, exist_ok=True)

class TimingTracker:
    """Tracks timing statistics for different operations."""
    def __init__(self):
        self.totals = defaultdict(float)
        self.counts = defaultdict(int)
        self.last = {}

    def record(self, name, duration):
        self.totals[name] += duration
        self.counts[name] += 1
        self.last[name] = duration

    def reset(self):
        self.totals = defaultdict(float)
        self.counts = defaultdict(int)
        self.last = {}

    def print_report(self, step_count):
        print("\n" + "="*70)
        print(f"TIMING REPORT (Last {step_count} steps)")
        print("="*70)

        # Sort by total time descending
        sorted_ops = sorted(self.totals.items(), key=lambda x: -x[1])

        for name, total in sorted_ops:
            count = self.counts[name]
            avg_ms = (total / count * 1000) if count > 0 else 0
            print(f"  {name:<24}: avg={avg_ms:>8.2f}ms, total={total:>8.2f}s, count={count}")

        total_time = sum(self.totals.values())
        print("-"*70)
        print(f"  {'TOTAL':<24}: total={total_time:>8.2f}s")
        print("="*70 + "\n")


SEQ_FORMAT_VERSION = 4  # 4: sparse H + working-edge reward; 3: rotation masks + new reward; bump when the stored sequence layout changes (old checkpoints' buffers get dropped)

# Which Q-heads an action uses (craft has no target cell, wait has no item/target)
ITEM_ACTIONS = (2, 3, 4, 6)   # craft, build, insert_into, change_recipe
NO_MAP_ACTIONS = (2, 7)       # craft, wait
BUILD_ACTION = 3


def head_usage(act_idx):
    """Float masks (uses_item, uses_rot, uses_map) for a tensor of action indices."""
    uses_item = torch.zeros_like(act_idx, dtype=torch.float32)
    for a in ITEM_ACTIONS:
        uses_item += (act_idx == a).float()
    uses_rot = (act_idx == BUILD_ACTION).float()
    uses_map = torch.ones_like(act_idx, dtype=torch.float32)
    for a in NO_MAP_ACTIONS:
        uses_map -= (act_idx == a).float()
    return uses_item, uses_rot, uses_map


def pack_sparse(t, values=True):
    """
    Sparse copy of a 2-D tensor for the replay: (rows, cols, [nnz, 2] positions, float16 values or None).
    Both things stored per state are almost all zeros:
      - node features: 8 continuous values + a few one-hot entries out of FEATURE_DIM (172) per node
      - incidence matrix [nodes, hyperedges]: every node sits in only a few hyperedges (values=False, all ones)
    Stored densely they grew with the size of the factory and made each autosave ~20 GB, which filled the disk
    and crashed Docker ("no space left on device", Dec 2026).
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
    return pack_sparse(H, values=False)


class SequenceReplay:
    """
    Replay of fixed-length step sequences (R2D2 style) instead of single transitions, so the LSTM gets
    gradients through time. Each sequence = burn-in states + trained states + up to N_STEP look-ahead states.
    Sampling is uniform.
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

    Train windows are [k*L, (k+1)*L). Window k's sequence starts BURN_IN steps earlier (clipped at the
    episode start) and runs N_STEP states past the window, so every trained step has its n-step target.
    Window k is emitted as soon as state (k+1)*L + N_STEP - 1 exists; at the episode end the remaining
    windows are flushed with a shorter look-ahead (the target then bootstraps from the last state).
    States are stored once per window overlap as sparse float16 node features and a sparse incidence matrix
    (pack_sparse: only the non-zero positions; dense copies made autosaves ~20 GB).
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


def apply_mask_to_logits(logits, mask):
    """
    Sets logits to -inf where mask is 0.
    logits: Tensor
    mask: Numpy array or Tensor (0/1)
    """
    # Create a tensor mask on the same device
    if not isinstance(mask, torch.Tensor):
        mask_t = torch.tensor(mask, device=logits.device, dtype=torch.bool)
    else:
        mask_t = mask.bool()

    # Fill illegal actions with -inf
    # clone to avoid in-place modification errors if needed
    masked_logits = logits.clone()
    masked_logits[~mask_t] = -1e9
    return masked_logits


def select_action(model, node_feats, H, hidden_state, epsilon, device, masks):
    """
    Epsilon-Greedy with Action Masking and Item conditioned Build Spatial Masking.
    Always advances the LSTM hidden_state even on random exploratory steps.
    """
    act_mask, item_mask, space_mask, *extra = masks
    item_spatial = extra[0] if extra else {}  # {(action, item): cells legal for that item}
    item_rotations = extra[1] if len(extra) > 1 else {}  # {building: [4, 289] rotations that fit}

    with torch.no_grad():
        h_n, h_next = model.encode(node_feats, H, hidden_state)
        q_act = model.get_action_q(h_n)

    if random.random() < epsilon:
        valid_actions = np.nonzero(act_mask)[0]
        act = int(random.choice(valid_actions)) if len(valid_actions) > 0 else 0

        # 2. Select Item from valid indices FOR THAT ACTION
        # item_mask is [num_actions, num_items]
        valid_items = np.nonzero(item_mask[act])[0]
        item = int(random.choice(valid_items)) if len(valid_items) > 0 else 0

        active_space_mask = item_spatial.get((act, item), space_mask[act])
        valid_locs = np.nonzero(active_space_mask)[0]
        heatmap_idx = int(random.choice(valid_locs)) if len(valid_locs) > 0 else 0

        # 3. Rotation last: only ones that fit on the chosen cell
        rot = random.randint(0, 3)
        if act == BUILD_ACTION and item in item_rotations:
            valid_rots = np.nonzero(item_rotations[item][:, heatmap_idx])[0]
            rot = int(random.choice(valid_rots)) if len(valid_rots) > 0 else rot
        return act, item, rot, heatmap_idx, h_next

    # Greedy autoregressive selection with masking at each stage
    act = apply_mask_to_logits(q_act.view(-1), act_mask).argmax().item()
    act_t = torch.tensor([act], dtype=torch.long, device=device)

    q_item = model.get_item_q(h_n, act_t)
    item = apply_mask_to_logits(q_item.view(-1), item_mask[act]).argmax().item()
    item_t = torch.tensor([item], dtype=torch.long, device=device)

    q_rot, q_map = model.get_rot_and_map_q(h_n, act_t, item_t)

    active_space_mask = item_spatial.get((act, item), space_mask[act])
    heatmap_idx = apply_mask_to_logits(q_map.view(-1), active_space_mask).argmax().item()

    if act == BUILD_ACTION and item in item_rotations:
        q_rot = apply_mask_to_logits(q_rot.view(-1), item_rotations[item][:, heatmap_idx])
    rot = q_rot.view(-1).argmax().item()

    return act, item, rot, heatmap_idx, h_next

def dump_dashboard_state(state_dict):
    """Safely write state to JSON so Streamlit can read it."""
    try:
        with open(cfg.STATE_FILE, 'w') as f:
            json.dump(state_dict, f)
    except Exception:
        pass # Ignore write collisions

def dump_actor_state(link, actor_id, current_map, epsilon, step, episode_reward, total_actor_steps, steps_per_sec,
                     reward_breakdown=None, episode=1, episodes_completed=0):
    """Live status of one actor for the dashboard's actor tabs (written by the learner's side of `link`)."""
    state_dict = {
        "actor_id": actor_id,
        "current_map": current_map,
        "epsilon": epsilon,
        "step": step,
        "episode": episode,  # 1-based number of the episode currently being played
        "episodes_completed": episodes_completed,
        "episode_reward": episode_reward,
        "total_actor_steps": total_actor_steps,
        "steps_per_sec": round(steps_per_sec, 2),
        "reward_breakdown": reward_breakdown or {}
    }
    try:
        link.report_state(actor_id, state_dict)
    except Exception as e:  # the dashboard missing one update is no reason to stop playing
        print(f"[Actor {actor_id}] Could not report status: {e}")


def write_actor_state(actor_id, state_dict):
    """actor_<id>_state.json in the working folder, read by the dashboard."""
    try:
        with open(f"actor_{actor_id}_state.json", 'w') as f:
            json.dump(state_dict, f)
    except Exception:
        pass


class LocalLink:
    """
    An actor's connection to the learner on the same machine (Mac, Windows, one pod): the experience mp.Queue,
    the policy in shared memory, and the metrics files written directly. cluster.RemoteLink does the same over
    the network (CLUSTER_MODE: learner and actors in different pods)
    """

    def __init__(self, exp_queue, shared_policy):
        self.exp_queue, self.shared_policy = exp_queue, shared_policy

    def is_evaluator(self, actor_id):
        return actor_id == 0  # actor 0 plays the greedy evaluation episodes

    def send(self, blob):
        self.exp_queue.put(blob)

    def sync(self, model):
        model.load_state_dict(self.shared_policy.state_dict())

    def start_episode(self, actor_id):
        return True  # each actor counts its own NUM_EPISODES

    def episode_aborted(self, actor_id):
        pass

    def report_episode(self, actor_id, row, kind):
        append_episode_metrics(actor_id, row, kind)

    def report_state(self, actor_id, state):
        write_actor_state(actor_id, state)

    def done(self, actor_id):
        pass


def run_metrics_dir():
    """
    metrics/runs/<run_id>/ of the current training run (metrics/ itself if no run id is set).
    One folder per training run, so a run can be copied to another machine as a whole (export = copy the
    folder, import = put it into that machine's metrics/runs/) and nothing of another run is ever touched.
    """
    run_id = os.environ.get("FACTORIO_RUN_ID", "")
    return os.path.join("metrics", "runs", run_id) if run_id else "metrics"


def write_run_info(run_id, device):
    """
    metrics/runs/<run_id>/run_info.json: which machine and settings produced the run, so an exported run stays
    readable on its own (the dashboard labels runs with it, e.g. "Windows · CUDA"). No host name and no RCON
    settings (password), because these folders are meant to be passed around.
    """
    if device.type == "cuda":
        accel = f"CUDA ({torch.cuda.get_device_name(0)})"
    else:
        accel = {"mps": "MPS", "cpu": "CPU"}.get(device.type, device.type)
    os_name = {"Darwin": "macOS"}.get(platform.system(), platform.system())
    info = {
        "run_id": run_id,
        "experiment": cfg.EXPERIMENT_NAME,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "machine": f"{os_name} · {accel.split(' (')[0]}",
        "os": f"{os_name} {platform.release()}",
        "learner_device": accel,
        "torch": torch.__version__,
        "config": {k: v for k, v in asdict(cfg).items() if not k.upper().startswith("RCON_")},
    }
    try:
        folder = run_metrics_dir()
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "run_info.json"), "w") as f:
            json.dump(info, f, indent=2, default=str)
    except Exception as e:
        print(f"Could not write run_info.json: {e}")


def append_episode_metrics(actor_id, row, kind="episodes"):
    """
    One CSV row per finished episode (per-actor file, so processes never write to the same file),
    in the run's own folder (run_metrics_dir).
    kind="episodes": training episodes, kind="eval": greedy evaluation episodes on held-out maps.
    """
    _append_csv_row(f"{kind}_actor_{actor_id}.csv", row, f"[Actor {actor_id}] Could not write episode metrics")


def append_learner_metrics(row):
    """
    learner.csv in the run's folder: one row every LEARNER_LOG_SEC with the learner's pace (UTD ratio, time per
    update, waiting share). The dashboard's Health preset shows it next to the episode metrics, so a run whose
    GPU got slower (e.g. a shared GPU that someone else started using) can be recognised afterwards.
    """
    _append_csv_row("learner.csv", row, "[Learner] Could not write learner metrics")


def _append_csv_row(filename, row, error_text):
    folder = run_metrics_dir()
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    new_file = not os.path.exists(path)
    if not new_file:
        # If the columns changed (new metrics added), start a fresh file instead of appending misaligned rows
        with open(path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != list(row.keys()):
            os.replace(path, path.replace(".csv", f"_old_{time.strftime('%Y%m%d_%H%M%S')}.csv"))
            new_file = True
    try:
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
    except Exception as e:
        print(f"{error_text}: {e}")


def _atomic_torch_save(obj, target_path):
    """Writes to a .tmp file first and atomically renames so interrupted saves never corrupt existing files.
    A failed write (e.g. disk full) removes its .tmp instead of leaving a half-written file behind."""
    tmp_path = f"{target_path}.tmp"
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, target_path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def _prune_old_files(pattern, max_keep):
    """Keeps only the `max_keep` most recent files matching `pattern`."""
    if max_keep <= 0:
        return
    files = sorted(glob.glob(pattern), key=os.path.getmtime)
    while len(files) > max_keep:
        oldest = files.pop(0)
        try:
            os.remove(oldest)
        except OSError:
            pass


MIN_FREE_DISK_GB = 5.0  # never let an autosave take the disk below this (Docker/Factorio need space too)


def _free_gb(path):
    try:
        return shutil.disk_usage(os.path.dirname(os.path.abspath(path)) or ".").free / 1e9
    except OSError:
        return float("inf")


def save_checkpoint(base_path, policy_net, target_net, optimizer, memory, total_steps_ingested, updates_done, cfg):
    """
    - autosave.pth                   : networks + optimizer + REPLAY BUFFER (only the newest copy has the buffer)
    - autosave_u<updates>_<time>.pth : networks + optimizer, rolling (NUM_AUTOSAVES), ~20 MB each
    - jimbo_dqn_weights[_u...].pth   : policy weights only, rolling (NUM_WEIGHTAUTOSAVE)
    The buffer is the big part, so keeping it in every rolling copy multiplied the disk use.
    Before writing the buffer the free disk space is checked; if it is short, the buffer is skipped with a
    warning instead of filling the disk. A failed save never stops training.
    """
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    stem, ext = os.path.splitext(base_path)
    nets = {
        'policy_net': policy_net.state_dict(),
        'target_net': target_net.state_dict(),
        'optimizer': optimizer.state_dict(),
        'total_steps_ingested': total_steps_ingested,
        'updates_done': updates_done,
    }

    # 1. Rolling small checkpoints (no buffer)
    rolling_ckpt_path = f"{stem}_u{updates_done}_{timestamp}{ext}"
    print(f"\n[Autosave] Saving rolling checkpoint to {rolling_ckpt_path}...")
    try:
        _atomic_torch_save(nets, rolling_ckpt_path)
        _prune_old_files(f"{stem}_u*{ext}", getattr(cfg, 'NUM_AUTOSAVES', 2))
    except Exception as e:
        print(f"[Autosave] WARNING: rolling checkpoint failed: {e}")

    # 2. Newest full checkpoint with the replay buffer (overwritten each time)
    #    Needs room for the new copy next to the old one until the rename, plus the safety margin.
    old_size = os.path.getsize(base_path) / 1e9 if os.path.exists(base_path) else 0.0
    free = _free_gb(base_path)
    if free - max(old_size, 1.0) < MIN_FREE_DISK_GB:
        print(f"[Autosave] WARNING: only {free:.1f} GB free, replay buffer NOT saved "
              f"(needs ~{max(old_size, 1.0):.1f} GB + {MIN_FREE_DISK_GB:.0f} GB margin). Networks are saved.")
    else:
        try:
            _atomic_torch_save({**nets, 'memory': memory.buffer}, base_path)
        except Exception as e:
            print(f"[Autosave] WARNING: full checkpoint failed: {e}")

    # 3. Rolling weights-only files
    weights_base = getattr(cfg, 'WEIGHTS_PATH', 'jimbo_dqn_weights.pth')
    w_stem, w_ext = os.path.splitext(weights_base)
    rolling_weights_path = f"{w_stem}_u{updates_done}_{timestamp}{w_ext}"
    print(f"[Autosave] Saving rolling weights to {rolling_weights_path}...")
    try:
        cpu_weights = {k: v.cpu() for k, v in policy_net.state_dict().items()}
        _atomic_torch_save(cpu_weights, rolling_weights_path)
        _atomic_torch_save(cpu_weights, weights_base)
        _prune_old_files(f"{w_stem}_u*{w_ext}", getattr(cfg, 'NUM_WEIGHTAUTOSAVE', 2))
    except Exception as e:
        print(f"[Autosave] WARNING: weights export failed: {e}")

    print("[Autosave] Rolling autosave & weights export complete.\n")


def load_checkpoint(base_path, policy_net, target_net, optimizer, memory):
    """
    Loads the newest valid checkpoint. autosave.pth (with the replay buffer) is preferred unless a rolling
    checkpoint is newer (e.g. the buffer was skipped for lack of disk space); a rolling one restores the
    networks and optimizer with an empty buffer. Falls back to older files if one is corrupted.
    """
    stem, ext = os.path.splitext(base_path)
    candidates = glob.glob(f"{stem}_u*{ext}")
    if os.path.exists(base_path):
        candidates.append(base_path)
    # newest first: save_checkpoint writes autosave.pth after the rolling file, so it wins unless it was skipped
    candidates.sort(key=os.path.getmtime, reverse=True)

    if not candidates:
        return 0, 0

    for path in candidates:
        print(f"Attempting to load checkpoint from {path}...")
        try:
            checkpoint = torch.load(path, weights_only=False)
            policy_net.load_state_dict(checkpoint['policy_net'])
            target_net.load_state_dict(checkpoint['target_net'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            # Drop transitions from older checkpoints that were stored without next_masks (5-tuples).
            # Mixing 5- and 6-tuples makes zip(*transitions) in the learner fail.
            # Only sequences in the current format; older single-transition buffers are dropped.
            old_buf = checkpoint.get('memory', [])
            memory.buffer.clear()
            memory.buffer.extend(t for t in old_buf if isinstance(t, dict) and t.get("v") == SEQ_FORMAT_VERSION)
            if len(memory.buffer) < len(old_buf):
                print(f"Dropped {len(old_buf) - len(memory.buffer)} replay entries in an old format.")
            print(f"Successfully loaded checkpoint: {path}")
            return checkpoint.get('total_steps_ingested', 0), checkpoint.get('updates_done', 0)
        except Exception as e:
            print(f"Warning: Failed to load {path} (Error: {e}). Trying previous backup...")

    print("All checkpoint candidates failed or were corrupted. Starting with fresh weights.")
    return 0, 0


class MapScheduler:
    def __init__(self, pool_path, maps=None):
        self.pool_path = pool_path
        self.maps = list(maps) if maps is not None else None  # fixed subset (train or eval maps)
        self.queue = []

    def get_next_map(self):
        # Refill and shuffle if empty
        if not self.queue:
            print("Map queue empty. Refilling and shuffling...")
            # Filter for .zip to avoid system files like .DS_Store
            self.queue = list(self.maps) if self.maps is not None else \
                [f for f in os.listdir(self.pool_path) if f.endswith('.zip')]
            random.shuffle(self.queue)

        return self.queue.pop()


def _natural_key(name):
    """AiPlayground2 < AiPlayground10 (plain sorting would put 10 first)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', name)]


def split_maps(cfg):
    """
    (train_maps, eval_maps). When evaluation is on, the last EVAL_HOLDOUT_MAPS maps (natural sort order)
    are held out and never trained on, so the eval curve measures generalisation, not memorisation.
    """
    maps = sorted((f for f in os.listdir(cfg.SAVES_POOL) if f.endswith('.zip')), key=_natural_key)
    k = int(getattr(cfg, 'EVAL_HOLDOUT_MAPS', 0))
    if int(getattr(cfg, 'EVAL_EVERY_EPISODES', 0)) <= 0 or k <= 0 or k >= len(maps):
        return maps, []
    return maps[:-k], maps[-k:]


def actor_epsilon(cfg, actor_id, actor_steps):
    """
    Linear decay from EPSILON_START to this actor's floor over EPSILON_DECAY steps.
    Floor: Ape-X per-actor epsilon (PER_ACTOR_EPSILON) or the shared EPSILON_END.
    """
    if getattr(cfg, 'PER_ACTOR_EPSILON', False):
        if getattr(cfg, 'CLUSTER_MODE', False):
            # Actors come and go, so N is unknown: the goldenratio sequence spreads ANY number of actors evenly
            # over [0, 1) (actor 0 -> 0, the most exploring floor, like in the local formula)
            # really cool if this works lowkey
            frac = (actor_id * 0.6180339887498949) % 1.0
        else:
            n = max(1, int(cfg.NUM_ACTORS))
            frac = actor_id / (n - 1) if n > 1 else 0.0
        floor = cfg.EPSILON_BASE ** (1.0 + cfg.EPSILON_ALPHA * frac)
    else:
        floor = cfg.EPSILON_END
    start = max(cfg.EPSILON_START, floor)
    return max(floor, start - (start - floor) * (actor_steps / max(1, cfg.EPSILON_DECAY)))



def should_stop():
    """Checks if the Streamlit UI requested a graceful stop."""
    return os.path.exists(STOP_TRAIN_FILE)

def pack_masks(masks):
    """Compact (bool) copy of get_action_masks' output for the replay buffer."""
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

# 1. THE ACTOR LOOP (Runs in multiple processes)

def run_episode(actor_id, actor, local_policy, link, device, cfg, target_save,
                epsilon_fn, collect=True, on_step=None):
    """
    Plays one episode on `target_save`.
    collect=True : training episode, steps are cut into replay sequences and sent to the learner.
    collect=False: evaluation episode, nothing is sent (pass epsilon_fn=lambda t: 0.0).
    Returns (steps, episode_reward, last_epsilon, task_metrics) or None if the episode could not start.
    """
    actor.prepare_map_and_ores(os.path.join(cfg.SAVES_POOL, target_save))
    if should_stop():
        return None

    env = actor.env
    obs = env.reset()
    if obs is None:
        return None

    hidden_state = (torch.zeros(1, cfg.LSTM_HIDDEN_DIM, device=device),
                    torch.zeros(1, cfg.LSTM_HIDDEN_DIM, device=device))
    builder = SequenceBuilder(cfg.BURN_IN, cfg.SEQ_LEN, cfg.N_STEP) if collect else None
    pending, pending_steps = [], 0

    def send(seqs, force=False):
        nonlocal pending, pending_steps
        pending.extend(seqs)
        pending_steps += sum(sq["train_len"] for sq in seqs)
        if pending and (force or pending_steps >= cfg.CHUNK_SIZE):
            # Sent as plain bytes, not as torch tensors: torch would move every tensor of the chunk into its own
            # shared memory segment, and the learner keeps one memory mapping per segment alive for as long as
            # the sequence sits in the replay (~100 per sequence). On Linux that runs into the per-process map
            # limit (vm.max_map_count, 65530) after a few thousand sequences: "unable to mmap ... Cannot
            # allocate memory" (Kubeflow, 38 actors, Dec 2026). Bytes are copied through the queue's pipe instead.
            link.send(pickle.dumps(pending, protocol=pickle.HIGHEST_PROTOCOL))
            pending, pending_steps = [], 0

    link.sync(local_policy)
    steps_since_sync = 0
    episode_reward = 0.0
    valid_items = []
    epsilon = epsilon_fn(0)
    t = 0

    for t in range(cfg.MAX_TIMESTEPS):
        if should_stop():
            print(f"[Actor {actor_id}] Stop signal detected. Aborting episode cleanly...")
            break

        if t > 0:
            obs = env._last_obs

        if steps_since_sync >= cfg.SYNC_INTERVAL:
            link.sync(local_policy)
            steps_since_sync = 0

        node_feats, H = obs
        node_feats, H = node_feats.to(device), H.to(device)

        # 1. Protect scan_research RCON call
        if t == 0 or t % 50 == 0:
            try:
                valid_items = get_available_items(env.receiver.scan_research())
            except Exception as res_err:
                print(f"\n[Actor {actor_id}] scan_research failed at step {t}: {res_err}. Reconnecting RCON...")
                try:
                    env.receiver.disconnect()
                    time.sleep(1.0)
                    env.receiver.connect()
                    valid_items = get_available_items(env.receiver.scan_research())
                except Exception as recon_err:
                    print(f"[Actor {actor_id}] RCON reconnect failed ({recon_err}), aborting episode.")
                    break

        masks = get_action_masks(**env.mask_kwargs(valid_items))
        epsilon = epsilon_fn(t)

        if builder is not None:
            # Stored with the LSTM state BEFORE this observation (the sequence's starting state)
            builder.add_state(node_feats, H, pack_masks(masks), hidden_state)

        act, item, rot, map_idx, next_hidden = select_action(
            local_policy, node_feats, H, hidden_state, epsilon, device, masks
        )

        y_grid, x_grid = map_idx // 17, map_idx % 17
        x_norm = -1.0 + (x_grid / 16.0) * 2.0
        y_norm = -1.0 + (y_grid / 16.0) * 2.0

        # 2. Protect env.step RCON call
        try:
            next_obs, reward, done, info = env.step(act, item, rot, x_norm, y_norm)
        except Exception as step_err:
            print(f"\n[Actor {actor_id}] Transient error at step {t}: {step_err}. Reconnecting RCON...")
            traceback.print_exc()
            try:
                env.receiver.disconnect()
                time.sleep(1.0)
                env.receiver.connect()
            except Exception as recon_err:
                print(f"[Actor {actor_id}] RCON reconnect failed ({recon_err}), aborting episode.")
                break
            continue

        episode_reward += reward

        if next_obs is not None:
            if builder is not None:
                builder.set_action((act, item, rot, map_idx), reward)
                send(builder.pop_ready())
            hidden_state = next_hidden

        steps_since_sync += 1
        if on_step is not None:
            on_step(t, epsilon, episode_reward, info, done)

        if done or should_stop():
            break

    if builder is not None:
        # The state after the last action: bootstrap target for the final n-step returns
        if builder.states and builder.states[-1]["action"] is not None and env._last_obs is not None:
            try:
                final_masks = pack_masks(get_action_masks(**env.mask_kwargs(valid_items)))
                builder.add_state(env._last_obs[0], env._last_obs[1], final_masks, hidden_state)
            except Exception as e:
                print(f"[Actor {actor_id}] Could not add final state ({e}); last steps bootstrap one step earlier.")
        send(builder.pop_ready(final=True), force=True)

    return t + 1, episode_reward, epsilon, env.task_metrics()


def actor_loop(actor_id, link, device, cfg, initial_steps=0, slot=None):
    """
    One actor: plays episodes and hands replay data, episode rows and its live status to `link`.
    One machine: link = LocalLink, actor_id given, NUM_EPISODES episodes per actor.
    Cluster worker (worker.py): link = cluster.RemoteLink and actor_id=None: the learner hands out the id (and the
    start of the epsilon decay), `slot` numbers the actors inside the worker (ports, folders), and the actors play
    until the run's RUN_TOTAL_EPISODES are handed out.
    """
    remote = actor_id is None
    if remote:
        actor_id, initial_steps = link.join(slot)
        print(f"[Worker] Slot {slot} is actor {actor_id}" + (" (plays the greedy evaluations)"
                                                            if link.is_evaluator(actor_id) else "")
              + (f", continues at {initial_steps:,} steps of epsilon decay" if initial_steps else ""))
    print(f"[Actor {actor_id}] Booting up on {device}...")
    # One CPU thread per actor. PyTorch defaults to one thread per core in EVERY process, so N actors meant
    # N x cores threads fighting over the same cores (plus N Factorio servers and the learner). An actor runs the
    # network on one small graph per step, which gains nothing from more threads.
    torch.set_num_threads(1)

    train_maps, eval_maps = split_maps(cfg)
    map_scheduler = MapScheduler(cfg.SAVES_POOL, maps=train_maps)
    actor = Actor.ActorWorker(slot if remote else actor_id)  # ports and folders are per machine
    local_policy = FactorioHGNN(hidden_dim=cfg.HIDDEN_DIM, lstm_hidden_dim=cfg.LSTM_HIDDEN_DIM).to(device)
    local_policy.eval()

    # Greedy evaluation: only one actor (actor 0, or the cluster's evaluator), on the held-out maps
    eval_every = int(getattr(cfg, 'EVAL_EVERY_EPISODES', 0)) if link.is_evaluator(actor_id) else 0
    eval_scheduler = MapScheduler(cfg.SAVES_POOL, maps=eval_maps) if (eval_every > 0 and eval_maps) else None
    if eval_every and eval_scheduler is not None:
        print(f"[Actor {actor_id}] Greedy eval every {eval_every} episodes on held-out maps: {', '.join(eval_maps)}")
    train_episodes_since_eval = 0

    actor_steps = initial_steps
    episodes_completed = 0
    # Each actor runs cfg.NUM_EPISODES episodes (matches StreamlitUpdate.py telemetry)
    max_episodes = getattr(cfg, 'NUM_EPISODES', 2)

    try:
        while (remote or episodes_completed < max_episodes) and not should_stop():
            is_eval = eval_scheduler is not None and train_episodes_since_eval >= eval_every
            counted = False  # this training episode was counted against the run's budget (cluster)
            try:
                if not is_eval:
                    if not link.start_episode(actor_id):
                        print(f"[Actor {actor_id}] All episodes of the run are handed out. Done.")
                        break
                    counted = True
                target_save = (eval_scheduler if is_eval else map_scheduler).get_next_map()
                if should_stop():
                    break

                steps_at_start = actor_steps
                log = {"time": time.time(), "steps": actor_steps}

                def on_step(t, epsilon, episode_reward, info, done):
                    # Calculate Iterations / Sec and update dashboard
                    if t % 50 == 0 or done:
                        now = time.time()
                        cur = steps_at_start + t + 1
                        elapsed = now - log["time"]
                        steps_per_sec = (cur - log["steps"]) / elapsed if elapsed > 0 else 0.0
                        dump_actor_state(link, actor_id, target_save, epsilon, t, episode_reward, cur, steps_per_sec,
                                         reward_breakdown=info.get("reward_breakdown", {}),
                                         episode=episodes_completed + 1,
                                         episodes_completed=episodes_completed)
                        log["time"], log["steps"] = now, cur

                if is_eval:
                    result = run_episode(actor_id, actor, local_policy, link, device, cfg,
                                         target_save, epsilon_fn=lambda t: 0.0, collect=False, on_step=on_step)
                else:
                    result = run_episode(actor_id, actor, local_policy, link, device, cfg,
                                         target_save,
                                         epsilon_fn=lambda t: actor_epsilon(cfg, actor_id, steps_at_start + t),
                                         collect=True, on_step=on_step)
                if result is None:
                    if counted:
                        link.episode_aborted(actor_id)
                    continue
                steps, episode_reward, epsilon, metrics = result

                if not is_eval:
                    actor_steps += steps

                # Unshaped task metrics: these (not the shaped return) are what RQ1 variants are compared on
                counted = False  # played: it counts even if something below fails
                link.report_episode(actor_id, {
                    "experiment": getattr(cfg, "EXPERIMENT_NAME", "default"),
                    "run_id": os.environ.get("FACTORIO_RUN_ID", ""),
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "actor_id": actor_id,
                    "episode": episodes_completed + (0 if is_eval else 1),
                    "map": target_save,
                    "steps": steps,
                    "total_actor_steps": actor_steps,
                    "epsilon": round(epsilon, 4),
                    "episode_reward": round(episode_reward, 4),
                    **metrics,
                }, "eval" if is_eval else "episodes")
                tag = "EVAL (greedy, held-out map)" if is_eval else f"Episode {episodes_completed + 1}"
                print(f"[Actor {actor_id}] {tag} done: reward={episode_reward:.2f}, "
                      f"working={metrics['working_machines_final']}, edges={metrics['functional_edges_final']}, "
                      f"production={metrics['production_weighted']}, failed={metrics['failed_action_rate']:.2%}, "
                      f"ticks/step={metrics['ticks_per_step_mean']} (min {metrics['ticks_per_step_min']}, "
                      f"max {metrics['ticks_per_step_max']})\n    top failures: {metrics['top_failure_reasons']}")

                if is_eval:
                    train_episodes_since_eval = 0
                else:
                    episodes_completed += 1
                    train_episodes_since_eval += 1
                dump_actor_state(link, actor_id, target_save, epsilon, 0, 0.0, actor_steps, 0.0,
                                 reward_breakdown={},
                                 episode=episodes_completed + 1,
                                 episodes_completed=episodes_completed)

            except Exception as e:
                if counted:
                    link.episode_aborted(actor_id)  # give the episode back to the run's budget
                if should_stop():
                    break
                if is_eval:
                    train_episodes_since_eval = 0  # don't retry a crashing eval map forever
                print(f"\n[Actor {actor_id}] CRASHED: {e}")
                traceback.print_exc()
                if actor.container is not None:
                    try:
                        print(actor.container.logs(tail=20).decode('utf-8'))
                    except Exception:
                        pass
                print(f"[Actor {actor_id}] Restarting environment...\n")
                time.sleep(5)
    except KeyboardInterrupt:
        print(f"[Actor {actor_id}] Received shutdown signal.")
    finally:
        actor.stop()
        link.done(actor_id)

#TODO: Readd comments from earlier commit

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
    Burn-in steps run without gradient (they only warm up the recurrent state, R2D2).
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
    Masked Double-DQN value of a batch of states: the policy net picks the (legal) action branch by branch,
    the target net evaluates it. Branching-style value = mean over the heads that action uses.
    """
    R = p_h.shape[0]
    ar = torch.arange(R, device=device)
    act_m = torch.as_tensor(np.stack([m[0] for m in masks]), dtype=torch.bool, device=device)
    item_m_all = torch.as_tensor(np.stack([m[1] for m in masks]), dtype=torch.bool, device=device)

    # Guard against all-False rows so argmax always lands on a legal index
    act_m[~act_m.any(dim=1), 7] = True  # wait is always legal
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
        packed = masks[r][4].get(ni[r]) if na[r] == BUILD_ACTION else None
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
    """One gradient step on a batch of sequences with n-step double-DQN targets. Returns the loss."""
    B, n, gamma = cfg.BURN_IN, cfg.N_STEP, cfg.GAMMA
    batch = build_sequence_batch(seqs, cfg, device)

    h_online = unroll(policy_net, batch, B)          # with gradient on the trained window
    with torch.no_grad():
        h_target = unroll(target_net, batch, B)

    # Trained rows: positions B .. B+train_len-1 of every sequence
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

    # Masked losses normalised by the number of rows that use each head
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


# 2. THE LEARNER LOOP (Runs on Main Thread)
def learner_loop(shared_policy, exp_queue, device, cfg, actor_processes, hub=None):
    """
    Trains on what the actors send. One machine: exp_queue is the actors' mp.Queue and the run ends when all
    actor processes have ended. Cluster (hub = cluster.Hub): exp_queue is hub.chunks, new weights are also
    published to the workers, and the run ends when RUN_TOTAL_EPISODES are played (or on Stop).
    """
    print(f"[Learner] Starting up on {device}...")

    policy_net = FactorioHGNN(hidden_dim=cfg.HIDDEN_DIM, lstm_hidden_dim=cfg.LSTM_HIDDEN_DIM).to(device)
    policy_net.load_state_dict(shared_policy.state_dict())

    target_net = FactorioHGNN(hidden_dim=cfg.HIDDEN_DIM, lstm_hidden_dim=cfg.LSTM_HIDDEN_DIM).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=cfg.LR)
    # Capacity and batch are configured in trained steps; sequences hold SEQ_LEN trained steps each
    memory = SequenceReplay(cfg.BUFFER_SIZE // cfg.SEQ_LEN)
    seqs_per_batch = max(1, cfg.BATCH_SIZE // cfg.SEQ_LEN)
    min_seqs = max(seqs_per_batch * 5, cfg.MIN_BUFFER_SIZE // cfg.SEQ_LEN)
    print(f"[Learner] Sequence replay: {memory.buffer.maxlen} sequences x {cfg.SEQ_LEN} steps "
          f"(burn-in {cfg.BURN_IN}, {cfg.N_STEP}-step returns), {seqs_per_batch} sequences per update.")

    total_steps_ingested, updates_done = load_checkpoint(
        cfg.AUTOSAVE_PATH, policy_net, target_net, optimizer, memory
    )
    if updates_done > 0:
        shared_policy.load_state_dict({k: v.cpu() for k, v in policy_net.state_dict().items()})
    else:
        policy_net.load_state_dict(shared_policy.state_dict())
        target_net.load_state_dict(policy_net.state_dict())
    if hub is not None:
        import cluster
        hub.set_weights(cluster.weights_to_bytes(shared_policy))  # workers are let in from here on

    target_net.eval()

    last_json_update = time.time()
    last_autosave_time = time.time()
    autosave_interval = getattr(cfg, 'AUTOSAVE_INTERVAL_SEC', 1800.0)
    last_updates_count = updates_done
    start_time_total = time.time()
    last_steps_ingested = total_steps_ingested
    rows_since_log = 0
    current_loss = 0.0
    # learner.csv (append_learner_metrics): its own interval, longer than the dashboard's, so the rates are steady
    learner_log_sec = float(getattr(cfg, 'LEARNER_LOG_SEC', 30.0))
    log = {"t": time.time(), "steps": total_steps_ingested, "rows": 0, "updates": 0, "update_s": 0.0, "waited": 0.0,
           "get_s": 0.0, "unpack_s": 0.0, "seqs": 0}
    pod = PodStats()

    # Replay ratio cap: trained steps per NEW step from the actors. Without it the learner trains as fast as the
    # GPU allows; with 15 actors on an RTX 3080 that was 40 trained steps per new step, i.e. the whole replay
    # (only ~6k steps early on) every few seconds -> overfitting to a handful of episodes. Classic DQN uses ~8.
    # Counted from the start of this process (a resumed buffer gives no credit: the learner waits for new data).
    ratio_cap = float(getattr(cfg, 'MAX_REPLAY_RATIO', 0) or 0)
    steps_at_start = total_steps_ingested
    rows_trained_session = 0
    waited_since_log = 0.0

    hyperparameters = {k: v for k, v in vars(cfg).items() if not k.startswith('_')}

    try:
        while not should_stop():
            chunks_unrolled = 0
            max_chunks_per_step = 40
            while not exp_queue.empty() and chunks_unrolled < max_chunks_per_step:
                t_get = time.perf_counter()
                try:
                    blob = exp_queue.get_nowait()
                except queue.Empty:
                    break
                t_unpack = time.perf_counter()
                chunk = pickle.loads(blob)  # see run_episode.send: bytes, not shared tensors
                # Deliberately NOT inside the try: a malformed transition must crash loudly,
                # not silently drop the chunk.
                for seq in chunk:
                    memory.push(seq)
                    total_steps_ingested += seq["train_len"]
                chunks_unrolled += 1
                # learner.csv: time the learner spends receiving data instead of training
                log["get_s"] += t_unpack - t_get
                log["unpack_s"] += time.perf_counter() - t_unpack
                log["seqs"] += len(chunk)

            finished = hub.all_done() if hub is not None else not any(p.is_alive() for p in actor_processes)
            if exp_queue.empty() and finished:
                print("\n[Learner] All actors have finished their episodes and queue is drained. Finishing training...")
                break

            ahead_of_data = ratio_cap > 0 and rows_trained_session >= ratio_cap * (total_steps_ingested - steps_at_start)
            if len(memory) >= min_seqs and not ahead_of_data:
                t_update = time.perf_counter()
                current_loss, rows_trained = sequence_update(
                    policy_net, target_net, optimizer, memory.sample(seqs_per_batch), cfg, device
                )
                # loss.item() at the end of sequence_update waits for the GPU, so this includes the GPU's work
                log["update_s"] += time.perf_counter() - t_update
                log["updates"] += 1
                log["rows"] += rows_trained
                rows_since_log += rows_trained
                rows_trained_session += rows_trained

                updates_done += 1

                # The caching allocator keeps freed GPU memory reserved; with variable-size padded batches it
                # keeps growing (on Apple Silicon that is shared system RAM). Hand the unused part back now and then.
                empty_every = getattr(cfg, 'EMPTY_CACHE_EVERY', 100)
                if empty_every and updates_done % empty_every == 0:
                    if device.type == "mps":
                        torch.mps.empty_cache()
                    elif device.type == "cuda":
                        torch.cuda.empty_cache()

                if updates_done % cfg.TARGET_UPDATE == 0:
                    target_net.load_state_dict(policy_net.state_dict())
                    shared_policy.load_state_dict({k: v.cpu() for k, v in policy_net.state_dict().items()})
                    if hub is not None:
                        hub.set_weights(cluster.weights_to_bytes(shared_policy))
                    print(f"[Learner] Target updated & weights synced to CPU at {updates_done} updates. Loss: {current_loss:.4f}")
            else:
                time.sleep(0.05)
                if ahead_of_data:
                    waited_since_log += 0.05
                    log["waited"] += 0.05

            # Telemetry and autosave on a timer (not tied to updates: with the replay cap updates can be slow)
            current_time = time.time()
            if current_time - last_json_update > cfg.UPDATE_INTERVAL_SEC:
                elapsed_interval = current_time - last_json_update
                elapsed_tot = current_time - start_time_total

                updates_in_interval = updates_done - last_updates_count
                updates_per_sec = updates_in_interval / elapsed_interval

                steps_in_interval = total_steps_ingested - last_steps_ingested
                ingestion_rate = steps_in_interval / elapsed_interval

                training_rate = rows_since_log / elapsed_interval  # trained steps per second
                rows_since_log = 0
                utd_ratio = training_rate / ingestion_rate if ingestion_rate > 0 else 0.0
                waiting_share = min(1.0, waited_since_log / elapsed_interval)
                waited_since_log = 0.0

                try:
                    current_qsize = exp_queue.qsize()
                except NotImplementedError:
                    current_qsize = "N/A on Mac"

                state_dict = {
                    "steps_ingested": total_steps_ingested,
                    "updates_done": updates_done,
                    "buffer_size": len(memory),
                    "queue_size": current_qsize,
                    "current_loss": round(current_loss, 4),
                    "updates_per_sec": round(updates_per_sec, 2),
                    "ingestion_rate": round(ingestion_rate, 2),
                    "training_rate": round(training_rate, 2),
                    "utd_ratio": round(utd_ratio, 2),
                    "replay_ratio_cap": ratio_cap,
                    "learner_waiting_share": round(waiting_share, 3),  # time the learner waited for actor data
                    "elapsed_total": elapsed_tot,
                    "hyperparameters": hyperparameters,
                    "num_actors": hub.running_actors() if hub is not None else cfg.NUM_ACTORS,
                    "cluster": hub.status() if hub is not None else None,
                }
                dump_dashboard_state(state_dict)
                last_json_update = current_time
                last_updates_count = updates_done
                last_steps_ingested = total_steps_ingested

            if current_time - log["t"] >= learner_log_sec:
                span = current_time - log["t"]
                new_steps = total_steps_ingested - log["steps"]
                try:
                    qsize = exp_queue.qsize()
                except NotImplementedError:  # macOS
                    qsize = ""
                append_learner_metrics({
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "run_id": os.environ.get("FACTORIO_RUN_ID", ""),
                    "interval_sec": round(span, 1),
                    "steps_ingested": total_steps_ingested,
                    "updates_done": updates_done,
                    "buffer_seqs": len(memory),
                    "queue_size": qsize,
                    "ingestion_rate": round(new_steps / span, 2),            # new actor steps per second
                    "training_rate": round(log["rows"] / span, 2),           # trained steps per second
                    "utd_ratio": round(log["rows"] / new_steps, 3) if new_steps > 0 else "",
                    "replay_ratio_cap": ratio_cap,
                    "updates_per_sec": round(log["updates"] / span, 3),
                    "update_ms": round(1000 * log["update_s"] / log["updates"], 1) if log["updates"] else "",
                    "waiting_share": round(min(1.0, log["waited"] / span), 3),  # learner idle because of the cap
                    "loss": round(current_loss, 5),
                    # Where the learner's time went (shares of the interval; the rest is telemetry, autosaves, ...)
                    "update_share": round(min(1.0, log["update_s"] / span), 3),
                    "receive_share": round(min(1.0, log["get_s"] / span), 3),    # taking chunks off the queue
                    "unpack_share": round(min(1.0, log["unpack_s"] / span), 3),  # unpickling + pushing into the replay
                    "ingest_ms_per_seq": round(1000 * (log["get_s"] + log["unpack_s"]) / log["seqs"], 2) if log["seqs"] else "",
                    "batch_size": cfg.BATCH_SIZE,
                    "buffer_capacity_seqs": memory.buffer.maxlen,
                    **pod.sample(),  # CPU in use / limit / throttling and memory of the whole pod
                })
                log.update(t=current_time, steps=total_steps_ingested, rows=0, updates=0, update_s=0.0, waited=0.0,
                           get_s=0.0, unpack_s=0.0, seqs=0)

            if updates_done > 0 and time.time() - last_autosave_time >= autosave_interval:
                save_checkpoint(
                    cfg.AUTOSAVE_PATH, policy_net, target_net, optimizer,
                    memory, total_steps_ingested, updates_done, cfg
                )
                last_autosave_time = time.time()

    finally:
        if updates_done > 0:
            print("\n[Learner] Shutting down — saving final rolling checkpoint and weights...")
            save_checkpoint(
                cfg.AUTOSAVE_PATH, policy_net, target_net, optimizer,
                memory, total_steps_ingested, updates_done, cfg
            )


# this line should make sure that any not implemented MPS operations will throw CPU fallback errors instead of crashing the process
# this should make it carry on the operation on the cpu
# since i dont know what specific operation might happen and cant fix a not implemented error cus im NOT like that
# we just use this line instead
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

def container_cpu_limit():
    """
    CPUs this process may really use: the cgroup quota inside a container/pod (Kubernetes CPU limit), else
    os.cpu_count(). In a pod, os.cpu_count() reports the whole node (e.g. 128) although the pod may only get 40.
    """
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            with open(path) as f:
                parts = f.read().split()
            if path.endswith("cpu.max"):
                quota, period = parts[0], int(parts[1])
            else:
                with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
                    quota, period = parts[0], int(f.read())
            if quota not in ("max", "-1"):
                return max(1, int(int(quota) / period))
        except (OSError, ValueError, IndexError):
            continue
    return os.cpu_count() or 1


class PodStats:
    """
    CPU and memory of this pod/container from its cgroup (v2), as differences between two calls: CPUs in use, how
    often the CPU limit throttled it, and memory against the limit. Every process of the pod shares one cgroup, so
    when 100 actors and their servers use up the quota, the learner is frozen too until the next period.
    Without a cgroup v2 (Mac, Windows) every value is "" (empty in learner.csv).
    """
    CG = "/sys/fs/cgroup"

    def __init__(self):
        self.last = self._cpu()

    def _read(self, name):
        try:
            with open(os.path.join(self.CG, name)) as f:
                return f.read()
        except OSError:
            return None

    def _cpu(self):
        text = self._read("cpu.stat")
        if text is None:
            return None
        stat = dict(line.split() for line in text.splitlines() if len(line.split()) == 2)
        return time.time(), int(stat.get("usage_usec", 0)), int(stat.get("nr_periods", 0)), int(stat.get("nr_throttled", 0))

    def sample(self):
        out = {"cpu_used": "", "cpu_limit": "", "cpu_throttled_share": "", "mem_working_set_gib": "", "mem_limit_gib": ""}
        now = self._cpu()
        if now is not None and self.last is not None:
            dt = max(1e-6, now[0] - self.last[0])
            periods = now[2] - self.last[2]
            out["cpu_used"] = round((now[1] - self.last[1]) / 1e6 / dt, 2)
            out["cpu_throttled_share"] = round((now[3] - self.last[3]) / periods, 3) if periods > 0 else 0.0
        self.last = now
        quota = (self._read("cpu.max") or "").split()
        if len(quota) == 2 and quota[0] != "max":
            out["cpu_limit"] = round(int(quota[0]) / int(quota[1]), 2)
        current, limit, stat = self._read("memory.current"), self._read("memory.max"), self._read("memory.stat")
        if current is not None:
            # Working set = what Kubernetes compares with the limit before it kills the pod (page cache it can drop
            # without killing, such as autosave files just written, is left out)
            inactive = 0
            for line in (stat or "").splitlines():
                if line.startswith("inactive_file "):
                    inactive = int(line.split()[1])
            out["mem_working_set_gib"] = round((int(current) - inactive) / 2**30, 2)
        if limit is not None and limit.strip() != "max":
            out["mem_limit_gib"] = round(int(limit) / 2**30, 2)
        return out


def limit_threads_to_container(learner_only=False):
    """
    Only when a CPU quota is smaller than the machine (pods): every actor and Factorio server would otherwise size
    its thread pools to all cores of the node (BLAS in numpy/scikit-learn, torch), and 30 actors x 128 threads
    under a 40-CPU quota just get throttled. Children inherit these variables (set before the actors start).
    Mac/Windows without a quota are unchanged.
    """
    limit, machine = container_cpu_limit(), os.cpu_count() or 1
    if limit >= machine:
        return
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    # The learner runs in this process and builds batches on the CPU: give it a few threads, not the node's 128.
    # Cluster learner pod (no actors in it): all but ~2 CPUs (server threads, dashboard).
    torch.set_num_threads(max(1, min(8, limit - 2)) if learner_only else max(1, min(4, limit // 4)))
    print(f"[Master] CPU limit {limit} of {machine} cores: actors 1 thread each, learner {torch.get_num_threads()}.")


def run_cluster_learner(cfg, shared_policy_net, gpu_device):
    """
    CLUSTER_MODE: this process only learns. Actors run in worker notebooks (worker.py) that connect over the
    network, see cluster.py. Ends when RUN_TOTAL_EPISODES are played, or on Stop (dashboard / .stop_train)
    """
    import cluster
    for path in glob.glob("actor_*_state.json"):  # the dashboard's actor tabs of an earlier run
        try:
            os.remove(path)
        except OSError:
            pass
    hub = cluster.Hub(cfg, os.environ["FACTORIO_RUN_ID"], append_episode_metrics, write_actor_state)
    cluster.start_server(hub, cfg.LEARNER_PORT, cluster.load_or_create_key(cfg))
    print(f"[Cluster] Run length: " + (f"{hub.budget} training episodes in total." if hub.budget
                                        else "until Stop (RUN_TOTAL_EPISODES = 0)."))
    try:
        learner_loop(shared_policy_net, hub.chunks, gpu_device, cfg, [], hub=hub)
        print("[Master] Learner finished.")
    except KeyboardInterrupt:
        print("\n[Master] Ctrl+C detected.")
    finally:
        # Workers hear it with their next heartbeat and stop their actors; give them a moment to say goodbye
        hub.request_stop()
        deadline = time.time() + 3 * cluster.HEARTBEAT_SEC
        while time.time() < deadline and hub.running_actors() > 0:
            time.sleep(1)
        if os.path.exists(STOP_TRAIN_FILE):
            try:
                os.remove(STOP_TRAIN_FILE)
            except OSError:
                pass
        print(f"[Master] Shutdown complete ({hub.running_actors()} actors still reported running).")


def main():
    mp.set_start_method('spawn', force=True)

    global cfg
    cfg = Config()  # Reload fresh config from user_config.json
    os.makedirs(cfg.SAVE_FOLDER, exist_ok=True)

    if os.path.exists(STOP_TRAIN_FILE):
        try:
            os.remove(STOP_TRAIN_FILE)
        except OSError:
            pass

    # Same id in every actor's CSV rows and the name of the run's metrics folder (inherited by spawn).
    # The OS tag keeps runs started at the same second on two machines apart once they are copied together.
    os_tag = {"Darwin": "mac"}.get(platform.system(), platform.system().lower())
    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{os_tag}"
    os.environ["FACTORIO_RUN_ID"] = run_id
    limit_threads_to_container(learner_only=bool(getattr(cfg, "CLUSTER_MODE", False)))

    cpu_device = torch.device("cpu")
    if torch.cuda.is_available():
        gpu_device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        gpu_device = torch.device("mps")
    else:
        gpu_device = torch.device("cpu")

    print(f"Master process starting. Learner on: {gpu_device}, Actors on: {cpu_device}")
    write_run_info(run_id, gpu_device)
    print(f"Metrics of this run: {run_metrics_dir()}")
    if gpu_device.type == "cpu":
        # On Windows/Linux, `pip install torch` gives a CPU-only build unless the CUDA index is used, so an NVIDIA
        # card sits idle and the learner runs several times slower (no error, just slow).
        build = f"CUDA {torch.version.cuda}" if torch.version.cuda else "CPU-only build"
        print("\n" + "!" * 100 + f"\n!! The learner is running on the CPU (torch {torch.__version__}, {build}).\n"
              "!! With an NVIDIA GPU install a CUDA build, e.g.:\n"
              "!!   pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128\n"
              "!! and check:  python -c \"import torch; print(torch.cuda.is_available())\"\n" + "!" * 100 + "\n")

    shared_policy_net = FactorioHGNN(hidden_dim=cfg.HIDDEN_DIM, lstm_hidden_dim=cfg.LSTM_HIDDEN_DIM).to(cpu_device)
    shared_policy_net.share_memory()

    if getattr(cfg, "CLUSTER_MODE", False):
        run_cluster_learner(cfg, shared_policy_net, gpu_device)
        return

    experience_queue = mp.Queue(maxsize=5000)
    link = LocalLink(experience_queue, shared_policy_net)

    actor_processes = []

    # Start ALL actor processes based on Config
    for i in range(cfg.NUM_ACTORS):
        p = mp.Process(target=actor_loop, args=(i, link, cpu_device, cfg))
        p.start()
        actor_processes.append(p)

    # 2. THEN start the learner loop on the main thread
    try:
        learner_loop(shared_policy_net, experience_queue, gpu_device, cfg, actor_processes)
        print("[Master] Learner finished.")
    except KeyboardInterrupt:
        print("\n[Master] Ctrl+C detected. Signaling Actors to pack up and delete their containers...")
        with open(STOP_TRAIN_FILE, "w") as f:
            f.write("stop")
    finally:
        print("[Master] Waiting for Actor processes to clean up containers...")
        for p in actor_processes:
            p.join(timeout=15)

        # If any actor is totally frozen and didn't shut down after 15 seconds, force terminate
        for p in actor_processes:
            if p.is_alive():
                print(f"[Master] Force terminating stuck process: {p.name}")
                p.terminate()

        if os.path.exists(STOP_TRAIN_FILE):
            try:
                os.remove(STOP_TRAIN_FILE)
            except OSError:
                pass
        print("[Master] All containers deleted. Shutdown complete.")

if __name__ == '__main__':
    main()