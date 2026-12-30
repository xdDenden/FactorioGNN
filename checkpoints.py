"""
Autosaves of the learner: what is written, how it's kept from filling the disk, and how a run resumes.

    autosave.pth                     networks + optimizer of the newest full save
    autosave_buffer/part_*.pth       ... and its REPLAY BUFFER, in parts of BUFFER_PART_SEQS sequences
    autosave_buffer/priorities.pth   ... and the buffer's replay priorities, oldest sequence first
    autosave_buffer/rare_<kind>.pth  ... and the memory for rare moments (replay.RareMoments), a file per kind
    autosave_u<updates>_<time>.pth   networks + optimizer, rolling (NUM_AUTOSAVES), ~20 MB each
    jimbo_dqn_weights[_u...].pth     weights only, to play with: the averaged network (weight_average.py), or the policy if
                                     averaging is off. Rolling (NUM_WEIGHTAUTOSAVE)
    autosave_run.json                which run the autosave belongs to (run id, updates, when), small enough for the
                                     dashboard to read on every refresh

Starting a run and resuming one are two different things since Dec 20 2026 (dashboard: Start Train / Resume,
train_dqn.py --resume). Start Train always starts fresh with the settings of the moment and moves the autosave of
the run before into old_runs/<its run id>/ (archive_autosaves; nothing is deleted). Resume finishes the run the
autosave belongs to: its weights, replay buffer, run id, settings and episode count (autosave_info,
train_dqn.resume_plan). Before, Start Train quietly continued from whatever autosave was lying around, so a new
run could be a continuation and a crashed run could restart from zero without anyone noticing.

Every file is written to <name>.tmp first and renamed, so a crash mid-save never corrupts the last good one.
(A leftover *.pth.tmp or autosave_buffer.tmp/ is such an interrupted save. Nothing reads it, it's safe to delete.)

Why the buffer is in parts: torch.save pickles everything that isn't a tensor (the masks are numpy arrays) into
one bytes object in RAM and then copies it. The masks are about half the buffer, so saving it in one go needed
about the buffer's own size again ON TOP of it (measured: 0.48 GiB pickled per 0.95 GiB of buffer, held twice).
Dec 14 2026 (BUFFER_SIZE 250000, ~15 GiB of buffer): the first autosave pushed the learner pod past its
32 GiB and the OOM killer took the learner, and the hub with it, so every worker died with EOFError. The memory
metric (every 30 s) never saw the spike, it was at 18 GiB. In parts the extra RAM is one part's worth.
Older autosave.pth files with the buffer inside ('memory') still load.
"""
import glob
import json
import os
import shutil
import time

import torch

from mappings import CONNECT
from replay import SEQ_FORMAT_VERSION

MIN_FREE_DISK_GB = 5.0  # never let an autosave take the disk below this (Docker/Factorio need space too)
BUFFER_PART_SEQS = 250  # sequences per buffer part: ~0.3 GB each, so saving needs ~0.6 GB extra RAM, not ~15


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


def _buffer_dir(base_path):
    return f"{os.path.splitext(base_path)[0]}_buffer"


def _size_gb(path):
    """A file's or a whole folder's size in GB (0 if it isn't there)."""
    if os.path.isfile(path):
        return os.path.getsize(path) / 1e9
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 1e9


def _save_buffer(memory, base_path, rare=None):
    """
    The replay buffer as <stem>_buffer/part_00000.pth, ... (BUFFER_PART_SEQS sequences each), and rare (replay.RareMoments)
    next to it. Written into <stem>_buffer.tmp/ and swapped in at the end, so a crash mid-save leaves the last complete
    buffer alone. Returns how many sequences of the buffer were saved.
    """
    import numpy as np
    final = _buffer_dir(base_path)
    tmp, old = f"{final}.tmp", f"{final}.old"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        part, n, prios = [], 0, []
        for seq, prio in memory.items():
            part.append(seq)
            prios.append(prio)
            if len(part) == BUFFER_PART_SEQS:
                torch.save(part, os.path.join(tmp, f"part_{n // BUFFER_PART_SEQS:05d}.pth"))
                n += len(part)
                part = []
        if part:
            torch.save(part, os.path.join(tmp, f"part_{n // BUFFER_PART_SEQS:05d}.pth"))
            n += len(part)
        # NaN = never trained on yet (items() gives None), so it loads as a new sequence again
        torch.save(torch.from_numpy(np.asarray([np.nan if p is None else p for p in prios], dtype=np.float64)),
                   os.path.join(tmp, "priorities.pth"))
        for kind, seqs in rare.kinds.items() if rare is not None else ():
            torch.save(list(seqs), os.path.join(tmp, f"rare_{kind}.pth"))
        with open(os.path.join(tmp, "complete"), "w") as f:  # load_checkpoint ignores a folder without this
            f.write(str(n))
        # Swap: two renames, the old buffer is only deleted once the new one is in place
        shutil.rmtree(old, ignore_errors=True)
        if os.path.exists(final):
            os.replace(final, old)
        os.replace(tmp, final)
        shutil.rmtree(old, ignore_errors=True)
        return n
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _load_buffer(base_path):
    """(sequences, priorities or None) as _save_buffer wrote them, or None if there is no complete buffer folder."""
    folder = _buffer_dir(base_path)
    try:
        with open(os.path.join(folder, "complete")) as f:
            expected = int(f.read())
        out = []
        for part in sorted(glob.glob(os.path.join(folder, "part_*.pth"))):
            out.extend(torch.load(part, weights_only=False))
        prio_path = os.path.join(folder, "priorities.pth")
        prios = torch.load(prio_path).tolist() if os.path.exists(prio_path) else None
    except Exception as e:  # damaged files raise all sorts of things (KeyError, UnpicklingError), the networks are fine
        if os.path.exists(folder):
            print(f"Replay buffer in {folder} unreadable ({e}), starting with an empty buffer.")
        return None
    if len(out) != expected:
        print(f"Replay buffer in {folder} has {len(out)} of {expected} sequences, starting with an empty buffer.")
        return None
    return out, (prios if prios is not None and len(prios) == len(out) else None)


def _load_rare(base_path, rare):
    """Fills rare (replay.RareMoments) from the files next to the buffer. A broken one costs only its own kind."""
    rare.kinds.clear()
    for path in sorted(glob.glob(os.path.join(_buffer_dir(base_path), "rare_*.pth"))):
        try:
            for seq in torch.load(path, weights_only=False):
                if seq.get("v") == SEQ_FORMAT_VERSION:
                    rare.push(seq)
        except Exception as e:
            print(f"{path} unreadable ({e}), these rare moments are gone.")


def _free_gb(path):
    try:
        return shutil.disk_usage(os.path.dirname(os.path.abspath(path)) or ".").free / 1e9
    except OSError:
        return float("inf")


def save_checkpoint(base_path, policy_net, target_net, optimizer, memory, total_steps_ingested, updates_done, cfg,
                    average=None, rare=None):
    """
    average: the run's weight_average.WeightAverage or None. It goes into the autosave and is what the weights files hold.
    rare: its replay.RareMoments or None, saved next to the buffer.
    Writes all three kinds of file (see the module docstring). The buffer is the big part, so it only goes into
    autosave.pth (in parts, see the module docstring): keeping it in every rolling copy too multiplied the disk use.
    Before the buffer is written, the free disk space is checked; if it's short, the buffer is skipped with a
    warning instead of filling the disk. A failed save never stops training.
    """
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    stem, ext = os.path.splitext(base_path)
    run_id = os.environ.get("FACTORIO_RUN_ID", "")
    nets = {
        'policy_net': policy_net.state_dict(),
        'target_net': target_net.state_dict(),
        'optimizer': optimizer.state_dict(),
        'total_steps_ingested': total_steps_ingested,
        'updates_done': updates_done,
        'run_id': run_id,
        **({'average': average.state_dict()} if average is not None else {}),
    }

    # 1. Rolling small checkpoints (no buffer)
    rolling_ckpt_path = f"{stem}_u{updates_done}_{timestamp}{ext}"
    print(f"\n[Autosave] Saving rolling checkpoint to {rolling_ckpt_path}...")
    try:
        _atomic_torch_save(nets, rolling_ckpt_path)
        _prune_old_files(f"{stem}_u*{ext}", getattr(cfg, 'NUM_AUTOSAVES', 2))
    except Exception as e:
        print(f"[Autosave] WARNING: rolling checkpoint failed: {e}")

    # 2. Newest full checkpoint with the replay buffer (overwritten each time). Buffer first, then autosave.pth:
    #    autosave.pth being newer than the rolling file is what makes load_checkpoint pick it (with the buffer).
    #    Needs room for the new copy next to the old one until the swap, plus the safety margin.
    old_size = _size_gb(base_path) + _size_gb(_buffer_dir(base_path))
    free = _free_gb(base_path)
    if free - max(old_size, 1.0) < MIN_FREE_DISK_GB:
        print(f"[Autosave] WARNING: only {free:.1f} GB free, replay buffer NOT saved "
              f"(needs ~{max(old_size, 1.0):.1f} GB + {MIN_FREE_DISK_GB:.0f} GB margin). Networks are saved.")
    else:
        try:
            t = time.time()
            n = _save_buffer(memory, base_path, rare)
            _atomic_torch_save({**nets, 'buffer_seqs': n}, base_path)
            print(f"[Autosave] Replay buffer saved: {n} sequences in {time.time() - t:.0f} s.")
        except Exception as e:
            print(f"[Autosave] WARNING: full checkpoint failed: {e}")

    # 3. Rolling weights-only files
    weights_base = getattr(cfg, 'WEIGHTS_PATH', 'jimbo_dqn_weights.pth')
    w_stem, w_ext = os.path.splitext(weights_base)
    rolling_weights_path = f"{w_stem}_u{updates_done}_{timestamp}{w_ext}"
    print(f"[Autosave] Saving rolling weights to {rolling_weights_path}...")
    try:
        to_play = average.net if average is not None else policy_net
        cpu_weights = {k: v.cpu() for k, v in to_play.state_dict().items()}
        _atomic_torch_save(cpu_weights, rolling_weights_path)
        _atomic_torch_save(cpu_weights, weights_base)
        _prune_old_files(f"{w_stem}_u*{w_ext}", getattr(cfg, 'NUM_WEIGHTAUTOSAVE', 2))
    except Exception as e:
        print(f"[Autosave] WARNING: weights export failed: {e}")

    # 4. Which run this is (Resume, the dashboard). Last, so it never names a run whose files aren't written yet
    _write_run_note(base_path, {"run_id": run_id, "updates_done": updates_done,
                                "total_steps_ingested": total_steps_ingested,
                                "saved": time.strftime("%Y-%m-%dT%H:%M:%S")})

    print("[Autosave] Rolling autosave & weights export complete.\n")


def _run_note_path(base_path):
    return f"{os.path.splitext(base_path)[0]}_run.json"


def _write_run_note(base_path, note):
    path = _run_note_path(base_path)
    try:
        with open(path + ".tmp", "w") as f:
            json.dump(note, f, indent=2)
        os.replace(path + ".tmp", path)
    except OSError as e:
        print(f"[Autosave] WARNING: could not write {path}: {e}")


def _autosave_files(base_path, weights_path):
    """Every file and folder an autosave consists of (see the module docstring), interrupted .tmp ones included."""
    stem, ext = os.path.splitext(base_path)
    w_stem, w_ext = os.path.splitext(weights_path)
    paths = [base_path, _buffer_dir(base_path), _run_note_path(base_path), weights_path]
    paths += glob.glob(f"{stem}_u*{ext}") + glob.glob(f"{w_stem}_u*{w_ext}")
    paths += glob.glob(f"{stem}*.tmp") + glob.glob(f"{w_stem}*.tmp") + [_buffer_dir(base_path) + ".tmp"]
    return [p for p in dict.fromkeys(paths) if os.path.exists(p)]


def autosave_info(base_path):
    """
    What Resume would continue: {"run_id", "updates_done", "total_steps_ingested", "saved"} from the autosave's
    run note, or None when there is no autosave. Autosaves from before the run note (Dec 20 2026) have
    run_id None: their weights and buffer resume fine, which run they were is unknown.
    """
    stem, ext = os.path.splitext(base_path)
    if not (os.path.exists(base_path) or glob.glob(f"{stem}_u*{ext}")):
        return None
    try:
        with open(_run_note_path(base_path)) as f:
            note = json.load(f)
    except (OSError, ValueError):
        newest = max([base_path] * os.path.exists(base_path) + glob.glob(f"{stem}_u*{ext}"), key=os.path.getmtime)
        note = {"run_id": None, "updates_done": None, "total_steps_ingested": None,
                "saved": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(newest)))}
    note["run_id"] = note.get("run_id") or None
    return note


def autosave_knows(base_path):
    """The settings one can tell from the network in the newest readable autosave: {setting: value}, {} if there is none."""
    stem, ext = os.path.splitext(base_path)
    rolling = sorted(glob.glob(f"{stem}_u*{ext}"), key=os.path.getmtime, reverse=True)
    for path in rolling + [base_path]:  # (the rolling ones are small)
        try:
            net = torch.load(path, map_location="cpu", weights_only=False)["policy_net"]
            return {"CONNECT_ACTION": len(net["action_head.2.bias"]) > CONNECT, "SUPPLY": "supply" in net}
        except Exception:  # noqa: BLE001 - damaged files raise all sorts of things, load_checkpoint tells about them
            continue
    return {}


def archive_autosaves(base_path, weights_path, archive_root="old_runs"):
    """
    A fresh run: moves the previous run's autosave (networks, buffer, rolling copies, exported weights) into
    archive_root/<its run id>/ (or autosave_<time saved> when the run is unknown). Moved, never deleted: the
    weights stay playable from there. Returns the folder, or None when there was nothing to move.
    """
    files = _autosave_files(base_path, weights_path)
    if not files:
        return None
    info = autosave_info(base_path) or {}
    name = info.get("run_id") or "autosave_" + (info.get("saved") or time.strftime("%Y-%m-%dT%H:%M:%S")).replace(
        "-", "").replace(":", "").replace("T", "_")
    dest = os.path.join(archive_root, name)
    if os.path.exists(dest):  # the same run archived before (resumed, then started fresh again)
        dest = f"{dest}_{time.strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(dest, exist_ok=True)
    for path in files:
        shutil.move(path, os.path.join(dest, os.path.basename(path)))
    return dest


def load_checkpoint(base_path, policy_net, target_net, optimizer, memory, average=None, rare=None):
    """
    Loads the newest valid checkpoint. Returns (total_steps_ingested, updates_done), (0, 0) for a fresh start.
    average: a weight_average.WeightAverage to fill as well, None = averaging is off. rare: a replay.RareMoments to fill.
    autosave.pth wins unless a rolling checkpoint is newer (e.g. the buffer save was skipped or failed).
    The replay buffer is the last complete autosave_buffer/ either way: it doesn't have to match the networks'
    exact version (replay is off-policy anyway), and an older buffer beats an empty one.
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
            if average is not None:
                average.load_state_dict(checkpoint.get('average'), policy_net, checkpoint.get('updates_done', 0))
            # Only sequences in the current format survive; older layouts (and the even older single-transition
            # buffers) would crash or silently confuse the learner, see replay.SEQ_FORMAT_VERSION
            # The buffer: inside the file (autosave.pth before Dec 14 2026) or the last complete one in parts
            # (priorities: saved since prioritized replay, Dec 2026; without them every sequence starts at the top)
            old_buf, prios = checkpoint.get('memory'), None
            if old_buf is None:
                old_buf, prios = _load_buffer(base_path) or ([], None)
            old_buf = list(old_buf)
            prios = prios or [None] * len(old_buf)
            memory.clear()
            # Oldest first, so a buffer bigger than the replay keeps its newest sequences (as the deque did)
            for seq, prio in zip(old_buf, prios):
                if isinstance(seq, dict) and seq.get("v") == SEQ_FORMAT_VERSION:
                    memory.push(seq, None if prio is None or prio != prio else prio)  # NaN: not trained on yet
            if len(memory) < min(len(old_buf), memory.capacity):
                print(f"Dropped {min(len(old_buf), memory.capacity) - len(memory)} replay entries in an old format.")
            if rare is not None:
                _load_rare(base_path, rare)
            print(f"Successfully loaded checkpoint: {path}")
            return checkpoint.get('total_steps_ingested', 0), checkpoint.get('updates_done', 0)
        except Exception as e:
            print(f"Warning: Failed to load {path} (Error: {e}). Trying previous backup...")

    print("All checkpoint candidates failed or were corrupted. Starting with fresh weights.")
    return 0, 0
