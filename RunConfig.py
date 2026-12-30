"""
Every setting of a run, in one dataclass. Where a value comes from, last one wins:

    1. the defaults below
    2. user_config.json      (written by the dashboard's "Startup Parameters" tab)
    3. FGNN_<FIELD>=value    environment variables (pods, jobs, one-off tests: FGNN_NUM_ACTORS=2 python train_dqn.py)

Config() reads 2 and 3 every time it's created, so a new Config always reflects the files as they are now.
In cluster mode the workers take the learner's values for everything except cluster.LOCAL_FIELDS.
"""
import os
import json
from dataclasses import dataclass, asdict, fields

CONFIG_FILE = "user_config.json"


@dataclass
class Config:
    # RCON: how Python talks to each actor's Factorio server. Actor i uses RCON_PORT + i and GAME_PORT + i.
    # The password is in the public repo, so the servers must never be reachable from outside your machine
    # (see "Security" in the README: Docker publishes these ports on all interfaces right now)
    RCON_HOST: str = "localhost"
    RCON_PORT: int = 27015
    GAME_PORT: int = 34197
    RCON_PASSWORD: str = "eenie7Uphohpaim"

    # RL / training
    MAX_TIMESTEPS: int = 2000  # agent steps per episode
    Random_Seed: int = 67  # NOT used yet: nothing is seeded, so two runs with the same settings still differ
    GAMMA: float = 0.998  # discount factor for future rewards: he looks ~1 / (1 - GAMMA) steps ahead (0.995: 200, 0.998: 500)
    # The network learns a squeezed version of the values (dqn_update.squeeze), so a longer view doesn't blow up the errors it
    # has to correct. Step 5 of docs/next_steps_v2.md, together with GAMMA 0.998. False = as until Dec 24 2026. Weights of one
    # kind can't go on training as the other (Resume keeps the run's own setting), playing works with both
    VALUE_RESCALE: bool = True
    LR: float = 1e-4  # Adam learning rate
    BATCH_SIZE: int = 128  # trained steps per update (= BATCH_SIZE // SEQ_LEN sequences per batch)
    # Replay capacity in trained steps (= BUFFER_SIZE // SEQ_LEN sequences). Since the compact replay format
    # (replay.py, Dec 2026) a sequence takes ~150 KiB in the learner's memory on a small factory (was ~600 KiB;
    # run 20261214_234326_linux needed 20 GiB for 300k steps). 1M steps on the cluster is ~45 min of play atæ
    # 80 actors, where 300k held ~13 min
    BUFFER_SIZE: int = 50000
    EPSILON_START: float = 1.0  # epsilon at the start of the decay
    EPSILON_END: float = 0.05  # final epsilon (only used when PER_ACTOR_EPSILON is False)
    # Steps (per actor) to decay from EPSILON_START down to the actor's floor. Short on purpose: at 20000 (run
    # 20261214_234326_linux) 51% of all episodes were played before the actors reached their floor, so half the run
    # was in a schedule nobody chose and the low-epsilon actors only started playing after ~1 h. At 4000 (2 episodes
    # at MAX_TIMESTEPS 2000) ~90% of a 1500-episode run is played at each actor's floor
    EPSILON_DECAY: int = 4000

    # Per-actor exploration (Ape-X): actor i's floor is EPSILON_BASE ** (1 + EPSILON_ALPHA * i / (N - 1)),
    # e.g. 6 actors -> 0.40, 0.11, 0.03, 0.009, 0.002, 0.0007. Some actors always explore, others exploit.
    PER_ACTOR_EPSILON: bool = True
    EPSILON_BASE: float = 0.4
    EPSILON_ALPHA: float = 7.0
    # How likely a RANDOM step picks DECONSTRUCT next to any other legal action (1 = like all others). Drawn evenly,
    # a fully random actor picked up 74% of what it had just built (2-actor smoke run, Dec 2026), so the lucky
    # drill -> furnace setups that exploration stumbles into got torn down again. Greedy steps aren't affected
    EXPLORE_DECONSTRUCT_WEIGHT: float = 0.2
    # MOVETO by name (environment._walk_places): besides a cell in view he can pick "the nearest X", an ore field or one of
    # his machines, and Factorio's pathfinder brings him there. One decision instead of ~10 in a row that all have to go
    # the same way and pay nothing: no network of any run learned those well, and the ones of run 20261223_004638_linux
    # walked back and forth between the ore fields for whole games (docs/next_steps_v2.md). False = only cells, exactly as
    # until Dec 23 2026: for an ablation, and to play weights from before (tools/play.py --cells-only)
    WALK_TO_PLACES: bool = True
    # From one fed assembler to a small factory (Dec 24 2026, docs/next_steps_v2.md, After step 5). Three switches, so each
    # one can be left out for an ablation. All three off = rewards, goals and rungs as in run 20261224_130807_linux
    # INSERTER_RUNG: his first working inserter pays once per game, like the first drill, furnace and assembler always did,
    # and "an inserter feeds the assembler" is a rung he can practise from (restarts.py)
    INSERTER_RUNG: bool = True
    # FACTORY_PAY: plates pay less the more of their kind he has made, what assemblers make pays more (environment.REWARD)
    FACTORY_PAY: bool = True
    # STAGE4: green circuits from two assemblers in a row (stages.py). Off = the run ends its stages with the fed assembler
    STAGE4: bool = True
    # What the right connection pays by itself, once per game: an inserter between a furnace and an assembler with power that
    # needs its plates, whether it has moved any yet or not (environment.REWARD, CONNECTION). Until Dec 27 2026 only what
    # came out of it paid, and that was hardly ever anything, so he never learned to aim. 0 = off, as until then
    CONNECT_PAY: float = 5.0
    # CONNECT, a tenth action (connecting.py, docs/next_steps_v3.md): he picks an inserter, an assembler or a power pole, one of
    # his machines and a side of it, and it gets built where it connects. From stage 3 on, BUILD stays as it is. It worked without
    # CONNECT_PAY (run 20261230_025908_linux). Off = there is no such action, for him and for the network. The weights remember it
    CONNECT_ACTION: bool = False
    # Coal and ore without his hands (docs/next_steps_v3.md, idea 2), from stage 3 on: he can make a wooden chest, and a drill on the
    # coal fills it. Electric drills that drop into a furnace count, and their plates pay on a count of their own. He can walk to
    # the nearest tree and to his chest by name, and CONNECT can also place an electric drill and a chest. Off = as before, not
    # even his electric drills count. The weights remember it
    SUPPLY: bool = False
    # How many of the RANDOM walks go to such a place, the rest to a random cell in view. Drawn evenly over the names it
    # would be up to 6 of 7, and every one takes him ~10 steps away from whatever he was building
    EXPLORE_WALK_TO: float = 0.2

    # Sequence replay (R2D2-style): the LSTM is trained through time instead of one step from a stored state
    SEQ_LEN: int = 20  # trained steps per stored sequence
    BURN_IN: int = 10  # steps replayed before them only to warm up the LSTM state (no gradient)
    N_STEP: int = 5  # n-step returns: reward of the next N_STEP steps before bootstrapping
    # Prioritized replay (R2D2 values): sequences the net predicts badly are trained on more often (replay.py)
    PRIORITY_ALPHA: float = 0.9  # how much the priority counts: 0 = uniform replay, 1 = fully by priority
    PRIORITY_BETA: float = 0.6  # importance-weight correction of the bias that comes with it (0 = none, 1 = full)
    PRIORITY_ETA: float = 0.9  # a sequence's priority: ETA * max + (1 - ETA) * mean of its TD errors
    # Priorities only compete within a kit, every kit gets its buffer share of each batch (rewards and so TD errors
    # aren't comparable between kits: the full kit took 52% of the samples with 19% of the buffer, replay.py)
    PRIORITY_PER_KIT: bool = True
    # The memory for rare moments (replay.RareMoments): this much of every batch, at most, comes from a small store of its own
    # with the steps around everything he hardly ever manages, from an assembler with power on, and around the first right
    # connection (CONNECT_PAY). In the replay such a moment is 5 sequences of 75,000, and gone after ~25 minutes. 0 = off, as
    # until Dec 27 2026
    RARE_SHARE: float = 0.2

    # Greedy evaluation (a clean learning curve without exploration noise), always on the held-out maps.
    # Run 20261214_234326_linux had 4 eval episodes in total: 0 of 4 is still compatible with a true success rate
    # of up to 60%, so they couldn't tell anything apart. Hence (cluster mode) dedicated eval actors for the trend and
    # sweeps where every actor plays one greedy episode for a sharp snapshot (~80 episodes in ~7 min with 80 actors).
    # One machine (and the cluster with EVAL_ACTORS 0): actor 0 plays one epsilon=0 episode every N training
    # episodes (0 = off)
    EVAL_EVERY_EPISODES: int = 10
    EVAL_HOLDOUT_MAPS: int = 3  # maps from SAVES_POOL reserved for evaluation only (when evaluation is on)
    EVAL_ACTORS: int = 3  # cluster: actors that play nothing but greedy episodes and collect no replay
    # Cluster: every N training episodes of the run, every training actor plays one greedy episode before its next
    # training episode (0 = off). The last sweep is at RUN_TOTAL_EPISODES, so every run ends with one
    EVAL_SWEEP_EVERY: int = 250
    # Exploration during greedy evals. A fully greedy agent that picks WAIT in a state WAIT doesn't change, waits
    # forever: 17 of 77 greedy episodes of sweep 6 (run 20261215_212044_linux) waited >1500 steps, 12 produced
    # nothing; training never shows it (epsilon breaks the loop). With an empty kit, spawn offers little but
    # moveto/wait, so it would hit the from-scratch evals hardest. 0.01 = ~20 random steps per episode, 0 = greedy
    EVAL_EPSILON: float = 0.01
    # Share of the greedy evals played by ONE fixed version of the network (column eval_fixed), of those that the averaged
    # network below doesn't play. The others pull the
    # learner's newest weights every SYNC_INTERVAL steps, as all evals did until Dec 21 2026: late in run
    # 20261218_025326_linux ~14 versions played one 4000-step eval, so that curve shows the training as it moves
    # along, not a network you could save and play. In an eval sweep the fixed ones all play the sweep's snapshot,
    # which is also saved: sweep_weights/<run id>/ (cluster.Hub). As many of one as of the other, as in older runs
    EVAL_FIXED_SHARE: float = 0.5
    # The averaged network (weight_average.py): a second copy that follows the trained one, a mean over roughly the last
    # this much of the training. It never touches the training, it plays EVAL_AVERAGED_SHARE of the greedy evals and is
    # what gets saved as WEIGHTS_PATH. 0 = off, then evals and files are as they were until Dec 24 2026
    AVERAGE_WEIGHTS: float = 0.1
    # Share of the greedy evals the averaged network plays, one version all game. The rest is split by EVAL_FIXED_SHARE, so
    # with the defaults a third each: newest weights, one saved network, the average. Same moment, same maps, so every
    # sweep shows by itself what the average is worth. Eval rows: column eval_weights
    EVAL_AVERAGED_SHARE: float = 0.34
    # Starting kit per training episode (rcon_bridge.KITS, curriculum.py): "<run progress>:<kit>=<weight>,...;..."
    # interpolated linearly between anchors. Greedy evals play every kit of the schedule in turn.
    # Default since Dec 18 2026: always the empty kit, the stages below take over (stages.py). The kit curriculum
    # is shelved, not gone: "0:full=40,vanilla=30,materials=15,stone=10,empty=5;0.5:full=1,vanilla=1,materials=1,
    # stone=1,empty=1" was its default (full-kit heavy at the start, uniform from half of the run on), and
    # "0:full=1" the fixed full kit before it.
    KIT_SCHEDULE: str = "0:empty=1"
    # Stages (stages.py: gather -> automate iron + copper -> inserters and belts). Both on by default; switch one
    # off for an ablation. The stage tracking and its columns in the CSVs stay on either way.
    STAGE_FEATURES: bool = True  # the stage, its progress and the next missing item are part of the observation
    STAGE_REWARDS: bool = True   # progress inside a stage pays on a new record, finishing a stage pays a bonus
    # Restarts from saved game states, with a reverse curriculum (restarts.py). Late in run 20261221_163551_linux 4% of
    # the episodes ever stood at the copper with a kit and 1% finished stage 2, so the later parts were hardly ever
    # practised. RESTART_SHARE: the training steps that may start from a save instead of from nothing, at most (early
    # in a run it's far less). 0 = off, every episode from nothing: the setting to compare against, and the default again
    # since run 20261223_004638_linux (0.5): the start of the game has to hold before practising the later parts helps
    RESTART_SHARE: float = 0.0
    RESTART_STEPS: int = 1500  # steps of such an episode. It counts as RESTART_STEPS / MAX_TIMESTEPS of an episode in
    #                            RUN_TOTAL_EPISODES, so a run has the same number of steps with and without restarts
    RESTART_KEEP: int = 3  # saves kept per rung and map, the newest ones
    # RUN_UP: from stage 2 on, the running game is remembered every this many steps (~0.1 s each). When he reaches a new rung,
    # the game from before goes into the pool too, so he can practise the step itself and not only what comes after it: from up
    # to 40 steps before it first, once he makes it from there up to 80, 160, 320 (Backplay, restarts.py). 0 = off, as until
    # Dec 25 2026 and again since Dec 27: run 20261226_002749_linux had it at 40 and wasn't better for it
    RUN_UP: int = 0
    TARGET_UPDATE: int = 200  # gradient steps between target-net updates (also when the actors get new weights)
    MAX_REPLAY_RATIO: float = 8.0  # max trained steps per new actor step; the learner waits beyond it (0 = no cap)
    EMPTY_CACHE_EVERY: int = 100  # release PyTorch's cached-but-unused GPU memory every N updates (0 = never)
    NUM_EPISODES: int = 100  # episodes PER ACTOR (one-machine mode; the cluster uses RUN_TOTAL_EPISODES)
    NUM_AUTOSAVES: int = 2  # rolling checkpoints kept (autosave_u*.pth)
    NUM_WEIGHTAUTOSAVE: int = 2  # rolling weight files kept (jimbo_dqn_weights_u*.pth)
    AUTOSAVE_INTERVAL_SEC: float = 1800.0  # seconds between autosaves (plus one when training stops)

    # Actors on this machine and how they talk to the learner
    NUM_ACTORS: int = 6
    CHUNK_SIZE: int = 32  # trained steps an actor collects before it sends them off
    SYNC_INTERVAL: int = 128  # actor steps between pulling the learner's newest weights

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
    EXPERIMENT_NAME: str = "dual_hypergraph"  # written into every metrics row to tell runs apart

    @property
    def MIN_BUFFER_SIZE(self) -> int:
        """Trained steps in the replay before the first update (not a field: follows BATCH_SIZE)."""
        return self.BATCH_SIZE * 5

    # Model
    HIDDEN_DIM: int = 256
    LSTM_HIDDEN_DIM: int = 256
    # How far he looks around a tile when he picks one to build on, insert into, ...: 9 = 9x9 tiles, 4 in every direction, just
    # enough for assembler, inserter, assembler. 5 = as until Dec 25 2026 (FactorioHGNN, "cell head"). What he sees in all
    # is still the 17x17 around him. The same number of weights either way, and they remember their own view
    CELL_VIEW: int = 9
    # Which relations between the things around him the network gets to see:
    # "squares" = who is near whom, "connections" = who is connected to whom (belts, inserters, power), "both" = as always until
    # "none" = everything stands on its own. ONLY the network's graph changes, rewards, masks, restarts and metrics
    # don't notice. The weights remember theirs too
    RELATIONS: str = "both"

    # Factorio servers. "docker": one factoriotools/factorio container per actor (needs Docker Desktop / dockerd).
    # "process": the Factorio headless binary as a child process of each actor (Kubernetes pods, Linux without
    # Docker). FACTORIO_BINARY is only used by "process" (download: kubeflow/setup.sh).
    SERVER_BACKEND: str = "docker"
    FACTORIO_BINARY: str = "~/factorio/bin/x64/factorio"
    FACTORIO_BIND_ADDRESS: str = "127.0.0.1"  # "process": RCON/game port only reachable from inside the pod

    # Files
    SAVES_POOL: str = "./SAVES_POOL"  # the maps; one is picked per episode
    AUTOSAVE_PATH: str = "autosave.pth"
    WEIGHTS_PATH: str = "jimbo_dqn_weights.pth"
    STATE_FILE: str = "dashboard_state.json"  # the learner's live status for the dashboard

    # Dashboard
    UPDATE_INTERVAL_SEC: float = 5.0  # how often the learner rewrites STATE_FILE (and the dashboard refreshes)
    LEARNER_LOG_SEC: float = 30.0  # one row in metrics/runs/<run>/learner.csv (UTD ratio, time per update)

    # Debugging
    VERBOSE: bool = False  # True prints every action and the game's answer (a lot of output)

    def __post_init__(self):
        """Every new Config picks up user_config.json and the FGNN_* variables as they are right now."""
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
        """Values from user_config.json, converted to each field's type. Unknown keys (old settings) are ignored."""
        if os.path.exists(filepath):
            try:
                with open(filepath, "r") as f:
                    data = json.load(f)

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
        """Writes the current values to user_config.json for the next start."""
        try:
            with open(filepath, "w") as f:
                json.dump(asdict(self), f, indent=4)
        except Exception as e:
            print(f"[RunConfig] Error saving config to {filepath}: {e}")
