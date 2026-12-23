"""
Everything a run writes for humans: the dashboard's live files and the per-run metrics folder.

    dashboard_state.json         the learner's live status (STATE_FILE), rewritten every UPDATE_INTERVAL_SEC
    actor_<id>_state.json        each actor's live status, for the dashboard's actor tabs
    metrics/runs/<run_id>/       one folder per training run:
        run_info.json            which machine and settings produced it
        episodes_actor_<i>.csv   one row per finished training episode
        eval_actor_<i>.csv       one row per greedy evaluation episode
        learner.csv              the learner's pace every LEARNER_LOG_SEC (+ the pod's CPU/memory, see PodStats)

dashboard/metrics_view.py reads all of it. Nothing here ever raises into training: a missing metrics row is
annoying, a crashed run is worse.
"""
import csv
import glob
import json
import os
import platform
import time
from dataclasses import asdict

import torch


def shareable_settings(cfg):
    """The run's settings without RCON_* (the password!), for files that get shown, copied or passed around."""
    return {k: v for k, v in asdict(cfg).items() if not k.upper().startswith("RCON_")}


# ---------------------------------------------------------------- live files for the dashboard
def write_dashboard_state(path, state_dict):
    """The learner's live status. Written often, read by the dashboard: a collision just skips one update."""
    try:
        with open(path, 'w') as f:
            json.dump(state_dict, f)
    except Exception:
        pass


def write_actor_state(actor_id, state_dict):
    """actor_<id>_state.json in the working folder, read by the dashboard."""
    try:
        with open(f"actor_{actor_id}_state.json", 'w') as f:
            json.dump(state_dict, f)
    except Exception:
        pass


# ---------------------------------------------------------------- the run's metrics folder
def run_metrics_dir():
    """
    metrics/runs/<run_id>/ of the current training run (metrics/ itself if no run id is set).
    One folder per training run, so a run can be copied to another machine as a whole (export = copy the
    folder, import = put it into that machine's metrics/runs/) and nothing of another run is ever touched.
    """
    run_id = os.environ.get("FACTORIO_RUN_ID", "")
    return os.path.join("metrics", "runs", run_id) if run_id else "metrics"


def write_run_info(run_id, device, cfg, resumed=False):
    """
    metrics/runs/<run_id>/run_info.json: which machine and settings produced the run, so an exported run stays
    readable on its own (the dashboard labels runs with it, e.g. "Windows · CUDA"). No host name and no RCON
    settings, because these folders are meant to be passed around.
    resumed: the run goes on after a crash or a stop (train_dqn --resume). The file keeps its start and settings
    and gets the time of the resume added to "resumed".
    """
    path = os.path.join(run_metrics_dir(), "run_info.json")
    if resumed and os.path.exists(path):
        try:
            with open(path) as f:
                info = json.load(f)
            info.setdefault("resumed", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
            with open(path, "w") as f:
                json.dump(info, f, indent=2, default=str)
            return
        except (OSError, ValueError) as e:
            print(f"Could not update run_info.json ({e}), writing a new one.")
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
        "config": shareable_settings(cfg),
    }
    try:
        folder = run_metrics_dir()
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "run_info.json"), "w") as f:
            json.dump(info, f, indent=2, default=str)
    except Exception as e:
        print(f"Could not write run_info.json: {e}")


def read_run_info(run_id):
    """metrics/runs/<run_id>/run_info.json as a dict, or None if the run has no folder (anymore)."""
    try:
        with open(os.path.join("metrics", "runs", run_id, "run_info.json")) as f:
            return json.load(f)
    except (OSError, ValueError, TypeError):
        return None


def run_progress(run_id):
    """
    How far a run got, from its metrics folder (what the actors reported, so episodes after the last autosave
    count too): {"episodes": training episodes in total, "per_actor": {actor id: episodes},
    "steps": {actor id: its last total_actor_steps}, "max_actor": highest actor id seen (-1: none)}.
    Episodes are counted like RUN_TOTAL_EPISODES counts them: a restart by its episode_share (restarts.py).
    """
    out = {"episodes": 0.0, "per_actor": {}, "steps": {}, "max_actor": -1}
    folder = os.path.join("metrics", "runs", run_id or "")
    for kind in ("episodes_actor", "eval_actor"):
        for path in glob.glob(os.path.join(folder, f"{kind}_*.csv")):
            try:
                aid = int(os.path.basename(path)[len(kind) + 1:-4])
            except ValueError:
                continue
            out["max_actor"] = max(out["max_actor"], aid)
            if kind != "episodes_actor":
                continue
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            played = sum(_share(r) for r in rows)
            out["per_actor"][aid] = played
            out["episodes"] += played
            if rows:
                try:
                    out["steps"][aid] = int(float(rows[-1].get("total_actor_steps") or 0))
                except ValueError:
                    pass
    return out


def _share(row):
    """What a training episode's CSV row counted of the run's episodes: 1, or less for a restart."""
    try:
        return float(row.get("episode_share") or 1.0)
    except (TypeError, ValueError):
        return 1.0


def run_finished(progress, settings, num_actors):
    """
    Has a run played all its training episodes? settings: the run's (run_info.json "config"). Cluster:
    RUN_TOTAL_EPISODES in total (0 = until Stop, never finished). One machine: every one of the run's NUM_ACTORS
    actors its NUM_EPISODES (num_actors: the fallback when the run's settings don't say).
    """
    if settings.get("CLUSTER_MODE"):
        budget = int(settings.get("RUN_TOTAL_EPISODES") or 0)
        return bool(budget) and progress["episodes"] >= budget - 1e-6
    per = int(settings.get("NUM_EPISODES") or 0)
    actors = int(settings.get("NUM_ACTORS") or num_actors)
    return per > 0 and all(progress["per_actor"].get(i, 0) >= per - 1e-6 for i in range(actors))


def append_episode_metrics(actor_id, row, kind="episodes"):
    """
    One CSV row per finished episode, in the run's own folder (run_metrics_dir). One file per actor, so two
    processes never write to the same file.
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
    # All of it inside the try: a locked file (open in Excel on Windows...) costs one row, not the episode
    try:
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
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
    except Exception as e:
        print(f"{error_text}: {e}")


# ---------------------------------------------------------------- the pod's CPU and memory (cgroups)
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
