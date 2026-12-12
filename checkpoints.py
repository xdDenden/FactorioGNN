"""
Autosaves of the learner: what is written, how it's kept from filling the disk, and how a run resumes.

    autosave.pth                     networks + optimizer + REPLAY BUFFER (only the newest copy has the buffer)
    autosave_u<updates>_<time>.pth   networks + optimizer, rolling (NUM_AUTOSAVES), ~20 MB each
    jimbo_dqn_weights[_u...].pth     policy weights only, rolling (NUM_WEIGHTAUTOSAVE)

Every file is written to <name>.tmp first and renamed, so a crash mid-save never corrupts the last good one.
(A leftover *.pth.tmp is such an interrupted save. Nothing reads it, it's safe to delete.)
"""
import glob
import os
import shutil
import time

import torch

from replay import SEQ_FORMAT_VERSION

MIN_FREE_DISK_GB = 5.0  # never let an autosave take the disk below this (Docker/Factorio need space too)


def _atomic_torch_save(obj, target_path):
    """Writes to a .tmp file first and atomically renames, so an interrupted save never corrupts an existing file.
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


def _free_gb(path):
    try:
        return shutil.disk_usage(os.path.dirname(os.path.abspath(path)) or ".").free / 1e9
    except OSError:
        return float("inf")


def save_checkpoint(base_path, policy_net, target_net, optimizer, memory, total_steps_ingested, updates_done, cfg):
    """
    Writes all three kinds of file (see the module docstring). The buffer is the big part, so it only goes into
    autosave.pth: keeping it in every rolling copy too multiplied the disk use.
    Before the buffer is written, the free disk space is checked; if it's short, the buffer is skipped with a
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
    Loads the newest valid checkpoint. Returns (total_steps_ingested, updates_done), (0, 0) for a fresh start.
    autosave.pth (with the replay buffer) wins unless a rolling checkpoint is newer (e.g. the buffer was skipped
    for lack of disk space); a rolling one restores the networks and optimizer with an empty buffer.
    Falls back to older files if one is corrupted.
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
            # Only sequences in the current format survive; older layouts (and the even older single-transition
            # buffers) would crash or silently confuse the learner, see replay.SEQ_FORMAT_VERSION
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
