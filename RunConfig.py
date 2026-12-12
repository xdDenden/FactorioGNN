import os
import json
from dataclasses import dataclass, asdict, fields

CONFIG_FILE = "user_config.json"

@dataclass
class Config:
    # RCON Settings
    # Port is now a base setting since each agent does base port +1
    RCON_HOST: str = "localhost"
    RCON_PORT: int = 27015
    RCON_PASSWORD: str = "eenie7Uphohpaim"

    # RL / Training Settings
    MAX_TIMESTEPS: int = 2000
    Random_Seed: int = 67
    GAMMA: float = 0.99  # Discount factor for future rewards
    LR: float = 1e-4  # Learning rate for the optimizer
    BATCH_SIZE: int = 128  # Trained steps per update (= BATCH_SIZE // SEQ_LEN sequences per batch)
    BUFFER_SIZE: int = 50000  # Replay capacity in trained steps (= BUFFER_SIZE // SEQ_LEN sequences)
    EPSILON_START: float = 1.0  # Initial value of epsilon for epsilon-greedy policy
    EPSILON_END: float = 0.05  # Minimum epsilon (only used when PER_ACTOR_EPSILON is False)
    EPSILON_DECAY: int = 50000  # Steps (per actor) to decay from EPSILON_START down to the actor's floor

    # Per-actor exploration (Ape-X): actor i's floor is EPSILON_BASE ** (1 + EPSILON_ALPHA * i / (N - 1)),
    # e.g. 6 actors -> 0.40, 0.11, 0.03, 0.009, 0.002, 0.0007. Some actors always explore, others exploit.
    PER_ACTOR_EPSILON: bool = True
    EPSILON_BASE: float = 0.4
    EPSILON_ALPHA: float = 7.0

    # Sequence replay (R2D2-style): the LSTM is trained through time instead of one step from a stored state
    SEQ_LEN: int = 20  # trained steps per stored sequence
    BURN_IN: int = 10  # steps replayed before them only to warm up the LSTM state (no gradient)
    N_STEP: int = 5  # n-step returns: reward of the next N_STEP steps before bootstrapping

    # Greedy evaluation (clean learning curve without exploration noise)
    EVAL_EVERY_EPISODES: int = 10  # actor 0 plays one epsilon=0 episode every N training episodes (0 = off)
    EVAL_HOLDOUT_MAPS: int = 3  # maps from SAVES_POOL reserved for evaluation only (when evaluation is on)
    TARGET_UPDATE: int = 200  # Frequency of target network updates (in gradient steps)
    MAX_REPLAY_RATIO: float = 8.0  # Max trained steps per new actor step; the learner waits beyond it (0 = no cap)
    EMPTY_CACHE_EVERY: int = 100  # Release PyTorch's cached-but-unused GPU memory every N updates (0 = never)
    NUM_EPISODES: int = 100  # Total number of episodes to train the model
    NUM_AUTOSAVES: int = 2 # Rolling cache of autosaves
    NUM_WEIGHTAUTOSAVE: int = 2 #Rolling cache of the weights autosaves

    # Distributed / Multiprocessing Settings
    NUM_ACTORS: int = 6
    CHUNK_SIZE: int = 32
    SYNC_INTERVAL: int = 128

    # Cluster: one learner (GPU pod) + worker notebooks (CPU pods) that join and leave, see cluster.py, worker.py
    # and kubeflow/README.md. Off = everything on one machine, as on the Mac and Windows
    CLUSTER_MODE: bool = False  # learner: serve workers on LEARNER_PORT instead of starting NUM_ACTORS actors
    RUN_TOTAL_EPISODES: int = 0  # cluster: training episodes of the whole run, whoever plays them (0 = until Stop)
    LEARNER_PORT: int = 5555
    LEARNER_ADDRESS: str = ""  # worker: host[:port]
    CLUSTER_KEY_FILE: str = "~/.fgnn_cluster_key"  # shared secret: created by the learner, copied to each worker
    WORKER_ACTORS: int = 0  # worker: actors in this notebook (0 = as many as its CPUs and memory allow)
    CPU_PER_ACTOR: float = 1.3  # worker sizing: CPUs per actor including its Factorio server
    MEM_PER_ACTOR_GIB: float = 1.5  # worker sizing: memory per actor including its Factorio server

    # Environment timing / experiment bookkeeping
    TICKS_PER_STEP: int = 50  # 0 = game runs freely (measure first); >0 = exactly N game ticks per agent step
    EXPERIMENT_NAME: str = "dual_hypergraph"  # written into metrics/episodes_actor_*.csv to tell runs apart

    @property
    def MIN_BUFFER_SIZE(self) -> int:
        return self.BATCH_SIZE * 5

    # Model Settings
    HIDDEN_DIM: int = 256
    LSTM_HIDDEN_DIM: int = 256

    # Factorio servers. "docker": one factoriotools/factorio container per actor (needs Docker Desktop / dockerd).
    # "process": the Factorio headless binary as a child process of each actor (Kubernetes pods, Linux without
    # Docker). FACTORIO_BINARY is only used by "process" (download: kubeflow/setup.sh).
    SERVER_BACKEND: str = "docker"
    FACTORIO_BINARY: str = "~/factorio/bin/x64/factorio"
    FACTORIO_BIND_ADDRESS: str = "127.0.0.1"  # "process": RCON/game port only reachable from inside the pod

    # Docker & File Paths
    CONTAINER_NAME: str = "factorio"  # Name of the Factorio Docker container
    SAVE_FOLDER: str = os.path.join(".", "factorio_data", "saves")  # Path to the saves folder on host
    SAVES_POOL: str = "./SAVES_POOL"  # Path to the saves we use to test the AI
    AUTOSAVE_PATH: str = "autosave.pth"
    WEIGHTS_PATH: str = "jimbo_dqn_weights.pth"
    STATE_FILE: str = "dashboard_state.json"

    # Dashboard / UI Settings
    UPDATE_INTERVAL_SEC: float = 5.0  # Update the dashboard JSON every 5 seconds
    LEARNER_LOG_SEC: float = 30.0  # One row in metrics/runs/<run>/learner.csv (UTD ratio, time per update)

    # Debugging
    VERBOSE: bool = False  # Set to False to silence per-step prints
    SAVE_GRAPHS: bool = False  # If True, saves GraphML every step (very slow)

    def __post_init__(self):
        """Automatically load saved user parameters on initialization."""
        self.load()
        self.apply_env_overrides()

    ENV_PREFIX = "FGNN_"

    def apply_env_overrides(self):
        """
        FGNN_<FIELD>=value overrides a field after user_config.json, e.g. FGNN_SERVER_BACKEND=process or
        FGNN_NUM_ACTORS=28. Meant for pods and jobs: their settings live in the start script or job file, not in a
        hand-edited user_config.json. Child processes inherit the environment, so actors see the same values.
        """
        for f in fields(self):
            raw = os.environ.get(self.ENV_PREFIX + f.name)
            if raw is None:
                continue
            kind = f.type if isinstance(f.type, type) else {"bool": bool, "int": int, "float": float,
                                                               "str": str}.get(str(f.type))
            try:
                if kind is bool:
                    value = raw.strip().lower() in ("1", "true", "yes", "on")
                elif kind in (int, float, str):
                    value = kind(raw)
                else:
                    value = json.loads(raw)
            except ValueError as e:
                print(f"[RunConfig] Ignoring {self.ENV_PREFIX}{f.name}={raw!r}: {e}")
                continue
            setattr(self, f.name, value)

    def load(self, filepath: str = CONFIG_FILE):
        if os.path.exists(filepath):
            try:
                with open(filepath, "r") as f:
                    data = json.load(f)

                # Build a map of {field_name: field_type} from the dataclass definition
                field_types = {f.name: f.type for f in fields(self)}

                for key, value in data.items():
                    if key in field_types:
                        target_type = field_types[key]
                        if target_type is bool or target_type == "bool":
                            setattr(self, key, bool(value))
                        elif target_type in (int, float, str):
                            setattr(self, key, target_type(value))
                        else:
                            setattr(self, key, value)
            except Exception as e:
                print(f"[RunConfig] Warning: Could not load {filepath}: {e}")

    def save(self, filepath: str = CONFIG_FILE):
        """Save current configuration to JSON for next startup."""
        try:
            with open(filepath, "w") as f:
                json.dump(asdict(self), f, indent=4)
        except Exception as e:
            print(f"[RunConfig] Error saving config to {filepath}: {e}")