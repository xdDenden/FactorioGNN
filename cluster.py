"""
Training across several machines/pods: ONE learner (GPU) and any number of WORKERS (CPU) that join and leave.

    learner pod (GPU node)                       worker pods (CPU nodes), as many as you start
    ----------------------                       -----------------------------------------------
    train_dqn.py with CLUSTER_MODE = True        worker.py: N actor processes + their Factorio servers
      Hub  <---- TCP (LEARNER_PORT, 5555) ----     RemoteLink per actor process
        - replay chunks in        <-------         - sends replay chunks, episode rows, live status
        - weights out             ------->         - pulls new weights every SYNC_INTERVAL steps
        - episode budget, stop    ------->         - asks before every training episode
      metrics/runs/<run>/ , actor_*_state.json     (nothing of the run is stored on the worker)

Transport: Python's multiprocessing manager (stdlib). Every connection must prove it knows the shared key
(HMAC handshake) before anything is unpickled, because pickle can run code: without the key nobody on the
cluster network can talk to the learner. The key lives in CLUSTER_KEY_FILE (~/.fgnn_cluster_key) on each
notebook's volume, never in git.

What changes for a run when actors can come and go (compared with one machine):
  - Length: RUN_TOTAL_EPISODES training episodes in total, whoever plays them (0 = until Stop).
  - Exploration floors: actor k gets the fraction (k * 0.618...) mod 1 instead of k / (N - 1) in the Ape-X
    formula, so ANY number of actors spreads evenly over EPSILON_BASE ... EPSILON_BASE ** (1 + EPSILON_ALPHA).
  - Late joiners start their epsilon decay at the run's current average actor steps, not at 1.0.
  - Greedy evaluation: one actor at a time is the evaluator; if its worker disappears, the next actor to join
    takes over.
  - Code check: a worker whose training code differs from the learner's is refused (git pull on both).
    Comments and docstrings don't count, only the code itself (see code_fingerprint).
"""
import ast
import glob
import hashlib
import io
import os
import queue
import secrets
import socket
import threading
import time
from multiprocessing.managers import BaseManager

import torch

GOLDEN = 0.6180339887498949  # (sqrt(5) - 1) / 2, see train_dqn.actor_epsilon
HEARTBEAT_SEC = 5.0
WORKER_TIMEOUT_SEC = 60.0   # a worker without heartbeat for this long counts as gone (its actors too)
CHUNK_QUEUE_MAX = 500       # replay chunks waiting for the learner (~1-3 MB each); actors block beyond this

# Settings that belong to the machine the worker runs on, not to the run: the worker keeps its own
LOCAL_FIELDS = {
    "RCON_HOST", "RCON_PORT", "GAME_PORT", "RCON_PASSWORD", "SERVER_BACKEND", "FACTORIO_BINARY",
    "FACTORIO_BIND_ADDRESS", "SAVES_POOL", "AUTOSAVE_PATH", "WEIGHTS_PATH", "STATE_FILE",
    "LEARNER_ADDRESS", "LEARNER_PORT", "CLUSTER_KEY_FILE", "WORKER_ACTORS", "CPU_PER_ACTOR", "MEM_PER_ACTOR_GIB",
    "NUM_ACTORS", "VERBOSE",
}
# Top-level files that aren't part of training: may differ between learner and worker
# (dashboard/ and tools/ aren't hashed at all, only the repo's top level is)
NOT_TRAINING_CODE = {"launcher.py", "worker.py"}
WORKER_API = ["hello", "join_actor", "heartbeat", "put_chunk", "get_weights", "start_episode", "episode_aborted",
              "report_episode", "report_state", "actor_done", "bye"]


# ---------------------------------------------------------------- key, code, weights
def key_file(cfg):
    return os.path.expanduser(cfg.CLUSTER_KEY_FILE)


def load_or_create_key(cfg):
    """Learner: the shared key, created on first use (readable only by you)."""
    path = key_file(cfg)
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(secrets.token_hex(32) + "\n")
        os.chmod(path, 0o600)
        print(f"[Cluster] Created the cluster key {path}. Copy it to every worker notebook "
              f"(see kubeflow/README.md: 'cat {cfg.CLUSTER_KEY_FILE}' here, paste it into the same file there).")
    return _read_key(path)


def load_key(cfg):
    """Worker: the key the learner created. Missing = this notebook was never set up for the cluster."""
    path = key_file(cfg)
    if not os.path.exists(path):
        raise SystemExit(f"[Worker] No cluster key at {path}. On the learner notebook run "
                         f"'cat {cfg.CLUSTER_KEY_FILE}' and put that line into {path} here "
                         f"(echo <key> > {cfg.CLUSTER_KEY_FILE} && chmod 600 {cfg.CLUSTER_KEY_FILE}).")
    return _read_key(path)


def _read_key(path):
    with open(path) as f:
        key = f.read().strip()
    if len(key) < 32:
        raise SystemExit(f"[Cluster] The key in {path} is too short; delete it on the learner to create a new one.")
    return key.encode()


def _code_only(source):
    """The code of a Python file without comments, docstrings and formatting (its syntax tree)."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (isinstance(body, list) and body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


def code_fingerprint(repo_dir=None):
    """
    Hash of the training code (the top-level .py files except NOT_TRAINING_CODE), to refuse mismatched workers.
    Only the code counts: a fixed comment or docstring on one side doesn't lock the workers out.
    """
    repo_dir = repo_dir or os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for path in sorted(glob.glob(os.path.join(repo_dir, "*.py"))):
        if os.path.basename(path) in NOT_TRAINING_CODE:
            continue
        h.update(os.path.basename(path).encode())
        with open(path, "rb") as f:
            source = f.read()
        try:
            h.update(_code_only(source).encode())
        except SyntaxError:  # can't parse it: then the exact bytes have to match
            h.update(source)
    # The mod runs inside every actor's Factorio server, so it's training code too: an old control.lua on a
    # worker (e.g. without the pathfinding walk) would quietly play a different game. Exact bytes for these
    for path in sorted(glob.glob(os.path.join(repo_dir, "rcon_bridge", "*.lua")) +
                       glob.glob(os.path.join(repo_dir, "rcon_bridge", "*.py"))):
        h.update(os.path.relpath(path, repo_dir).encode())
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def weights_to_bytes(model):
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, buf)
    return buf.getvalue()


def weights_from_bytes(blob):
    return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)


def run_config(learner_settings, local_cfg):
    """The worker's Config for a run: the learner's settings, except what belongs to this machine."""
    for name, value in learner_settings.items():
        if name not in LOCAL_FIELDS and hasattr(local_cfg, name):
            setattr(local_cfg, name, value)
    return local_cfg


def parse_address(address, default_port):
    host, _, port = str(address).strip().rpartition(":")
    return (host, int(port)) if host else (str(address).strip(), int(default_port))


def pod_addresses():
    host = socket.gethostname()
    ips = set()
    try:
        ips.update(info[4][0] for info in socket.getaddrinfo(host, None, socket.AF_INET))
    except OSError:
        pass
    return host, sorted(ip for ip in ips if not ip.startswith("127."))


# ---------------------------------------------------------------- learner side
class Hub:
    """
    The learner's side of the cluster. Its methods in WORKER_API are called by workers over the network
    (each connection is served by its own thread, hence the lock); the others by the learner itself.
    `chunks` is the learner's experience queue (raw bytes, unpacked by learner_loop like the local mp.Queue).
    """

    def __init__(self, cfg, run_id, write_episode, write_state):
        self.cfg = cfg
        self.run_id = run_id
        self.fingerprint = code_fingerprint()
        self.write_episode = write_episode    # (actor_id, row, kind) -> None, writes metrics/runs/<run>/...
        self.write_state = write_state        # (actor_id, state dict) -> None, writes actor_<id>_state.json
        self.budget = int(getattr(cfg, "RUN_TOTAL_EPISODES", 0) or 0)
        self.chunks = queue.Queue(maxsize=CHUNK_QUEUE_MAX)
        self.lock = threading.Lock()
        self.weights = (0, None)
        self.ready = threading.Event()  # set once the learner has published its first weights
        self.stop = False
        self.started = 0          # training episodes handed out (minus aborted ones)
        self.episodes_done = 0
        self.next_actor = 0
        self.workers = {}         # worker_id -> {"host", "actors", "joined", "last_seen", "slots": {actor_id}}
        self.actors = {}          # actor_id -> {"worker", "steps", "running"}
        self.evaluator = None
        self.settings = {k: v for k, v in vars(cfg).items()
                         if not k.startswith("_") and not k.startswith("RCON") and k not in LOCAL_FIELDS}

    # ---- learner
    def set_weights(self, blob):
        with self.lock:
            self.weights = (self.weights[0] + 1, blob)
        self.ready.set()

    def request_stop(self):
        self.stop = True

    def _alive(self, worker_id, now=None):
        w = self.workers.get(worker_id)
        return w is not None and not w.get("left") and (now or time.time()) - w["last_seen"] < WORKER_TIMEOUT_SEC

    def running_actors(self):
        now = time.time()
        with self.lock:
            return sum(1 for a in self.actors.values() if a["running"] and self._alive(a["worker"], now))

    def budget_reached(self):
        return self.budget > 0 and self.started >= self.budget

    def all_done(self):
        """The run's episodes are all played (budget reached and no actor still playing one)."""
        return self.budget_reached() and self.running_actors() == 0

    def status(self):
        """For the dashboard (dashboard_state.json -> 'cluster')."""
        now = time.time()
        with self.lock:
            workers = [{
                "worker": wid, "host": w["host"], "actors": w["actors"],
                "running": sum(1 for a in self.actors.values() if a["worker"] == wid and a["running"]),
                "alive": self._alive(wid, now), "last_seen_s": round(now - w["last_seen"], 1),
                "joined": time.strftime("%H:%M", time.localtime(w["joined"])),
            } for wid, w in self.workers.items()]
            running = [aid for aid, a in self.actors.items() if a["running"] and self._alive(a["worker"], now)]
        return {"budget": self.budget, "started": self.started, "episodes_done": self.episodes_done,
                "actors_running": len(running), "actor_ids": sorted(running), "workers": workers,
                "evaluator": self.evaluator, "stopping": self.stop}

    # ---- workers (WORKER_API)
    def hello(self, info):
        """First call of a worker. Returns the run's id and settings, or why it is refused."""
        if info.get("fingerprint") != self.fingerprint:
            return {"refused": "The training code on this worker differs from the learner's "
                               f"(worker {info.get('fingerprint')}, learner {self.fingerprint}). "
                               "Run 'git pull' in both notebooks (same branch) and start again."}
        if self.stop or self.budget_reached():
            return {"refused": "This run is finishing; waiting for the next one."}
        if not self.ready.wait(timeout=600):  # the learner is still loading its autosave
            return {"refused": "The learner is still starting up."}
        with self.lock:
            self.workers[info["worker"]] = {"host": info.get("host", "?"), "actors": int(info.get("actors", 0)),
                                            "joined": time.time(), "last_seen": time.time()}
        print(f"[Hub] Worker {info['worker']} joined with {info.get('actors')} actors.")
        return {"run_id": self.run_id, "settings": self.settings}

    def join_actor(self, worker_id, slot):
        """An actor process of a worker starts: its global id, start of its epsilon decay, evaluator role."""
        now = time.time()
        with self.lock:
            actor_id = self.next_actor
            self.next_actor += 1
            # Late joiners continue at the run's current exploration level instead of starting at epsilon 1.0
            steps = [a["steps"] for a in self.actors.values() if a["steps"] > 0]
            initial = int(sum(steps) / len(steps)) if steps else 0
            ev = self.actors.get(self.evaluator)
            if self.evaluator is None or ev is None or not ev["running"] or not self._alive(ev["worker"], now):
                self.evaluator = actor_id
            self.actors[actor_id] = {"worker": worker_id, "steps": initial, "running": True}
            return actor_id, initial, self.evaluator == actor_id

    def heartbeat(self, worker_id):
        """Every HEARTBEAT_SEC from each worker. A worker this learner doesn't know belongs to an earlier run."""
        with self.lock:
            known = worker_id in self.workers
            if known:
                self.workers[worker_id]["last_seen"] = time.time()
        return {"stop": self.stop or not known, "run_id": self.run_id}

    def put_chunk(self, blob):
        """Blocks while the learner is CHUNK_QUEUE_MAX chunks behind (back-pressure, like the local queue)."""
        while True:
            try:
                self.chunks.put(blob, timeout=5)
                return True
            except queue.Full:
                if self.stop:
                    return False

    def get_weights(self, have_version):
        version, blob = self.weights
        return (version, blob) if version > have_version else (version, None)

    def start_episode(self, actor_id):
        """May this actor start another TRAINING episode? Counts it against RUN_TOTAL_EPISODES."""
        with self.lock:
            if self.stop or self.budget_reached():
                return False
            self.started += 1
            return True

    def episode_aborted(self, actor_id):
        """A training episode that could not be played (map/server failure): give it back to the budget."""
        with self.lock:
            self.started = max(0, self.started - 1)

    def report_episode(self, actor_id, row, kind):
        with self.lock:
            if kind == "episodes":
                self.episodes_done += 1
                if actor_id in self.actors:
                    self.actors[actor_id]["steps"] = int(row.get("total_actor_steps", 0) or 0)
            self.write_episode(actor_id, row, kind)

    def report_state(self, actor_id, state):
        self.write_state(actor_id, state)

    def actor_done(self, actor_id):
        with self.lock:
            if actor_id in self.actors:
                self.actors[actor_id]["running"] = False

    def bye(self, worker_id):
        with self.lock:
            if worker_id in self.workers:
                self.workers[worker_id]["left"] = True
            for a in self.actors.values():
                if a["worker"] == worker_id:
                    a["running"] = False
        print(f"[Hub] Worker {worker_id} left.")


class _HubServer(BaseManager):
    pass


def start_server(hub, port, key):
    """Serves `hub` on 0.0.0.0:port in background threads of the learner process."""
    _HubServer.register("hub", callable=lambda: hub, exposed=WORKER_API)
    server = _HubServer(address=("0.0.0.0", int(port)), authkey=key).get_server()
    threading.Thread(target=server.serve_forever, name="cluster-hub", daemon=True).start()
    host, ips = pod_addresses()
    print(f"[Cluster] Learner listening on port {port}. Workers connect to one of: "
          + ", ".join(f"{ip}:{port}" for ip in ips or ["<this pod's IP>"])
          + f" (or <service name>:{port} with a Service, see kubeflow/README.md).")
    return server


# ---------------------------------------------------------------- worker side
class _HubClient(BaseManager):
    pass


_HubClient.register("hub")


def connect(address, key, default_port=5555):
    client = _HubClient(address=parse_address(address, default_port), authkey=key)
    client.connect()
    return client.hub()


class RemoteLink:
    """
    An actor's connection to the learner over the network (same interface as train_dqn.LocalLink).
    Created in the worker's main process and passed to the actor process; it connects on first use, so every
    actor process has its own connection.
    """

    def __init__(self, address, key, worker_id, default_port=5555):
        self.address, self.key, self.worker_id, self.default_port = address, key, worker_id, default_port
        self._hub = None
        self.version = 0
        self.evaluator = False

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_hub"] = None  # connections don't cross process boundaries
        return state

    @property
    def hub(self):
        if self._hub is None:
            self._hub = connect(self.address, self.key, self.default_port)
        return self._hub

    def join(self, slot):
        actor_id, initial_steps, self.evaluator = self.hub.join_actor(self.worker_id, slot)
        return actor_id, initial_steps

    def is_evaluator(self, actor_id):
        return self.evaluator

    def send(self, blob):
        self.hub.put_chunk(blob)

    def sync(self, model):
        """Loads the learner's newest weights into `model` (only downloads when there are new ones)."""
        version, blob = self.hub.get_weights(self.version)
        if blob is not None:
            model.load_state_dict(weights_from_bytes(blob))
            self.version = version

    def start_episode(self, actor_id):
        return self.hub.start_episode(actor_id)

    def episode_aborted(self, actor_id):
        self.hub.episode_aborted(actor_id)

    def report_episode(self, actor_id, row, kind):
        self.hub.report_episode(actor_id, row, kind)

    def report_state(self, actor_id, state):
        self.hub.report_state(actor_id, state)

    def done(self, actor_id):
        try:
            self.hub.actor_done(actor_id)
        except Exception:  # noqa: BLE001 - the learner may already be gone; nothing left to tell it
            pass
