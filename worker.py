"""
A worker: runs actors and their Factorio servers for a learner that runs somewhere else (CLUSTER_MODE, see
cluster.py). In a CPU notebook start it with kubeflow/worker.sh. It waits until the learner runs, joins the run,
and when the run is over it waits for the next one, so a worker notebook can simply stay on standby.

    python worker.py                # standby: join every run of the learner at LEARNER_ADDRESS
    python worker.py --once         # play one run, then exit
    python worker.py --actors 4     # this many actors instead of sizing from the notebook's CPUs and memory

Settings (FGNN_<FIELD> or user_config.json): LEARNER_ADDRESS (required), WORKER_ACTORS, CPU_PER_ACTOR,
MEM_PER_ACTOR_GIB, SERVER_BACKEND / FACTORIO_BINARY (this machine). Everything about the run itself (episode
length, epsilon, model, ...) comes from the learner.
Stop: Ctrl+C, or `touch .stop_worker` (kubeflow/worker.sh stop). Actors finish cleanly and stop their servers.
"""
import argparse
import os
import socket
import threading
import time
from multiprocessing import AuthenticationError

import torch
import torch.multiprocessing as mp

import cluster
import train_dqn as T
from RunConfig import Config

STOP_WORKER_FILE = ".stop_worker"
UNREACHABLE_SEC = 30   # learner silent this long -> stop this run's actors
STOP_GRACE_SEC = 90    # actors get this long to end their episode and stop their server before being killed


def memory_gib():
    """Memory this notebook may use: its cgroup limit in a pod, else the machine's RAM."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as f:
                value = f.read().strip()
            if value != "max" and int(value) < 1 << 60:
                return int(value) / 2**30
        except (OSError, ValueError):
            continue
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


def actor_count(cfg):
    """WORKER_ACTORS, or as many as the CPUs and memory allow (one CPU and 2 GiB stay for the worker itself)."""
    if int(cfg.WORKER_ACTORS) > 0:
        return int(cfg.WORKER_ACTORS)
    cpus, mem = T.container_cpu_limit(), memory_gib()
    by_cpu = int((cpus - 1) // float(cfg.CPU_PER_ACTOR))
    by_mem = int((mem - 2) // float(cfg.MEM_PER_ACTOR_GIB))
    n = max(1, min(by_cpu, by_mem))
    print(f"[Worker] {cpus} CPUs and {mem:.0f} GiB -> {n} actors "
          f"({cfg.CPU_PER_ACTOR} CPUs / {cfg.MEM_PER_ACTOR_GIB} GiB each; set WORKER_ACTORS to choose yourself).")
    return n


def stop_requested():
    return os.path.exists(STOP_WORKER_FILE)


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def wait_for_learner(cfg, key):
    """Connects to the learner, retrying while it isn't running. None if the worker is asked to stop."""
    last_note = 0.0
    while not stop_requested():
        # A connection that opens but never gets the learner's first bytes hangs instead of failing: say why
        hint = threading.Timer(30, lambda: print(
            f"[Worker] Connected to {cfg.LEARNER_ADDRESS}, but the learner does not answer. On Kubeflow, use the "
            "Service address (jimbo-hub:5555), not the pod IP: Istio holds back traffic on ports it doesn't know "
            "are plain TCP. Waiting...", flush=True))
        hint.daemon = True
        hint.start()
        try:
            hub = cluster.connect(cfg.LEARNER_ADDRESS, key, cfg.LEARNER_PORT)
            hint.cancel()
            return hub
        except AuthenticationError:
            hint.cancel()
            raise SystemExit(f"[Worker] The learner rejected the key in {cfg.CLUSTER_KEY_FILE}: copy the learner's "
                             "key into this notebook again (kubeflow/README.md).")
        except (OSError, EOFError) as e:  # EOFError: something at that address closed the connection
            hint.cancel()
            if time.time() - last_note > 300:
                print(f"[Worker] Waiting for a learner at {cfg.LEARNER_ADDRESS} ({type(e).__name__}). "
                      "Start a training run with CLUSTER_MODE on in the learner's dashboard.", flush=True)
                last_note = time.time()
            time.sleep(5)
    return None


def play_run(cfg, key, n_actors, host, started_with):
    """
    Joins the learner's current run with n_actors actor processes. False if there was no run to join.
    started_with: fingerprint of the code this worker has in memory (a git pull since then only changed the files).
    """
    hub = wait_for_learner(cfg, key)
    if hub is None:
        return False
    worker_id = f"{host}-{os.getpid()}-{int(time.time()) % 100000}"
    try:
        reply = hub.hello({"worker": worker_id, "host": host, "actors": n_actors,
                           "fingerprint": cluster.code_fingerprint(), "started_with": started_with})
    except (OSError, EOFError) as e:
        print(f"[Worker] Lost the learner while joining ({e}); trying again.")
        time.sleep(10)
        return False
    if "refused" in reply:
        print(f"[Worker] Not joining: {reply['refused']}", flush=True)
        if "differs" in reply["refused"]:
            raise SystemExit(1)
        time.sleep(30)
        return False

    run_id = reply["run_id"]
    run_cfg = cluster.run_config(reply["settings"], Config())  # the learner's run settings + this machine's own
    os.environ["FACTORIO_RUN_ID"] = run_id  # inherited by the actor processes
    _remove(T.STOP_TRAIN_FILE)
    link = cluster.RemoteLink(cfg.LEARNER_ADDRESS, key, worker_id, cfg.LEARNER_PORT)
    procs = []
    for slot in range(n_actors):
        p = mp.Process(target=T.actor_loop, args=(None, link, torch.device("cpu"), run_cfg),
                       kwargs={"slot": slot}, name=f"actor-slot-{slot}")
        p.start()
        procs.append(p)
    print(f"[Worker] Joined run {run_id} with {n_actors} actors as {worker_id}.", flush=True)

    last_ok, stop_since = time.time(), None

    def stop_actors(reason):
        nonlocal stop_since
        if stop_since is None:
            print(f"[Worker] {reason} Stopping the actors...", flush=True)
            with open(T.STOP_TRAIN_FILE, "w") as f:
                f.write("stop")
            stop_since = time.time()

    while any(p.is_alive() for p in procs):
        time.sleep(cluster.HEARTBEAT_SEC)
        try:
            beat = hub.heartbeat(worker_id)
            last_ok = time.time()
            if beat.get("run_id", run_id) != run_id:
                stop_actors("The learner started a new run.")
            elif beat.get("stop"):
                stop_actors("The learner ended the run.")
        except Exception:  # noqa: BLE001 - any connection problem: reconnect, give up after UNREACHABLE_SEC
            if time.time() - last_ok > UNREACHABLE_SEC:
                stop_actors(f"The learner has not answered for {UNREACHABLE_SEC} s.")
            try:
                hub = cluster.connect(cfg.LEARNER_ADDRESS, key, cfg.LEARNER_PORT)
            except Exception:  # noqa: BLE001
                pass
        if stop_requested():
            stop_actors("Stop requested (.stop_worker).")
        if stop_since is not None and time.time() - stop_since > STOP_GRACE_SEC:
            for p in procs:
                if p.is_alive():
                    print(f"[Worker] Killing {p.name}, it did not stop in {STOP_GRACE_SEC} s.")
                    p.terminate()
            break

    for p in procs:
        p.join(timeout=15)
    _remove(T.STOP_TRAIN_FILE)
    try:
        hub.bye(worker_id)
    except Exception:  # noqa: BLE001 - the learner may be gone already
        pass
    print(f"[Worker] Run {run_id} done.", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--once", action="store_true", help="play one run, then exit")
    ap.add_argument("--actors", type=int, default=0, help="number of actors (default: from CPUs and memory)")
    args = ap.parse_args()

    mp.set_start_method("spawn", force=True)
    cfg = Config()
    if args.actors:
        cfg.WORKER_ACTORS = args.actors
    if not cfg.LEARNER_ADDRESS:
        raise SystemExit("[Worker] Set the learner's address: FGNN_LEARNER_ADDRESS=<host>[:port] "
                         "(kubeflow/worker.sh start <address> does that).")
    key = cluster.load_key(cfg)
    T.limit_threads_to_container()
    n_actors = actor_count(cfg)
    host = socket.gethostname()
    started_with = cluster.code_fingerprint()
    _remove(STOP_WORKER_FILE)
    print(f"[Worker] {host}: {n_actors} actors for the learner at {cfg.LEARNER_ADDRESS} "
          f"(Factorio servers: {cfg.SERVER_BACKEND}).", flush=True)
    try:
        while not stop_requested():
            if play_run(cfg, key, n_actors, host, started_with) and args.once:
                break
    except KeyboardInterrupt:
        print("[Worker] Ctrl+C: stopping.")
    finally:
        _remove(STOP_WORKER_FILE)


if __name__ == "__main__":
    main()
