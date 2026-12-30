"""
Training entry point: Ape-X style actors + an R2D2 style sequence learner.

    python train_dqn.py            (or the dashboard's Start button, which runs this in the background)

One machine:  NUM_ACTORS actor processes (CPU) play episodes and send replay sequences through an mp.Queue;
              the learner runs in this process (GPU if there is one) and shares its weights through shared memory.
Cluster:      CLUSTER_MODE = True: this process is only the learner; actors run in worker.py notebooks and talk
              to it over the network (cluster.py). worker.py reuses actor_loop from here.

Where things live:
    actor side    select_action, run_episode, actor_loop          (this file)
    learner side  learner_loop                                    (this file)
                  dqn_update.py    one gradient step (n-step double DQN on sequences)
                  replay.py        what a stored sequence looks like, the replay buffer
                  checkpoints.py   autosaves and resuming
                  run_metrics.py   dashboard files, metrics/runs/<run_id>/, pod CPU/memory
"""
import glob
import os
import pickle
import platform
import queue
import random
import re
import sys
import time
import traceback
from collections import Counter, deque

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.optim as optim

import Actor
import cluster
import restarts
from ActionMasking import get_action_masks
from FactorioHGNN import FactorioHGNN
from RunConfig import Config
from checkpoints import load_checkpoint, save_checkpoint, autosave_knows, autosave_info, archive_autosaves
from curriculum import KitScheduler, eval_kit, parse_schedule, schedule_kits
from dqn_update import pack_batch, start_update, UPDATE_STATS
from mappings import BUILD, CONNECT, DECONSTRUCT, MOVETO, ID_TO_ACTION, cell_to_norm, get_available_items
from rcon_bridge.rcon_bridge import KIT_LEVEL
from replay import RareMarker, RareMoments, SequenceBuilder, SequenceReplay, pack_masks, unpack_into
from run_metrics import (PodStats, read_run_info, run_progress, run_finished,
                         append_episode_metrics, append_learner_metrics, container_cpu_limit,
                         run_metrics_dir, shareable_settings, write_actor_state, write_dashboard_state,
                         write_run_info)
from weight_average import WeightAverage

# Some ops aren't implemented on Apple's MPS backend yet. Instead of crashing, PyTorch then quietly runs that op
# on the CPU. Slower for that one op, but nobody has to hunt down every missing kernel :3
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

N_GROUPS = restarts.GROUP_BASE + len(restarts.RUNGS)  # replay groups: the kits, then the rungs restarts begin at
STOP_TRAIN_FILE = ".stop_train"   # the dashboard's Stop button (and worker.py) create this; every loop checks it
MAX_CHUNKS_PER_LOOP = 40          # learner: replay chunks taken off the queue before it trains again


def should_stop():
    """Did the dashboard (or Ctrl+C / worker.py) ask for a graceful stop?"""
    return os.path.exists(STOP_TRAIN_FILE)


# ================================================================ acting
def apply_mask_to_logits(logits, mask):
    """
    Copy of `logits` with every illegal entry (mask 0) set to -1e9 (not -inf, but just as final for argmax).
    mask: numpy array or tensor of 0/1.
    """
    if not isinstance(mask, torch.Tensor):
        mask_t = torch.tensor(mask, device=logits.device, dtype=torch.bool)
    else:
        mask_t = mask.bool()
    masked_logits = logits.clone()
    masked_logits[~mask_t] = -1e9
    return masked_logits


def new_network(cfg):
    """An untrained network with this run's sizes. (Loaded weights bring their own cell view and relations, see FactorioHGNN.)"""
    return FactorioHGNN(hidden_dim=cfg.HIDDEN_DIM, lstm_hidden_dim=cfg.LSTM_HIDDEN_DIM, cell_view=cfg.CELL_VIEW,
                        relations=cfg.RELATIONS, n_actions=CONNECT + bool(getattr(cfg, "CONNECT_ACTION", False)),
                        supply=bool(getattr(cfg, "SUPPLY", False)))


# What a run is called in the metrics (EXPERIMENT_NAME) for each Config.RELATIONS, unless somebody has given it another name
EXPERIMENTS = {"both": "dual_hypergraph", "squares": "only_squares", "connections": "only_connections", "none": "no_relations"}


def name_experiment(cfg):
    if cfg.RELATIONS not in EXPERIMENTS:
        raise SystemExit(f"[Master] RELATIONS has to be one of {', '.join(EXPERIMENTS)}, not {cfg.RELATIONS!r}.")
    if cfg.EXPERIMENT_NAME in EXPERIMENTS.values():
        cfg.EXPERIMENT_NAME = EXPERIMENTS[cfg.RELATIONS]


def check_relations(net, cfg):
    """Weights only make sense with the graph they were trained on. With another one they'd still run, but play nonsense."""
    built = getattr(cfg, "RELATIONS", "both")
    if net.sees != built:
        raise SystemExit(f"These weights were trained with RELATIONS = {net.sees}, but the graph is built with {built}.")


def check_actions(net, cfg):
    """... and with the actions they were trained with."""
    has_it = bool(getattr(cfg, "CONNECT_ACTION", False))
    if net.can_connect != has_it:
        raise SystemExit(f"These weights were trained with CONNECT_ACTION = {net.can_connect}, but this run has {has_it}.")
    supply = bool(getattr(cfg, "SUPPLY", False))
    if net.has_supply != supply:
        raise SystemExit(f"These weights were trained with SUPPLY = {net.has_supply}, but this run has {supply}.")


def select_action(model, node_feats, H, hidden_state, epsilon, device, masks, deconstruct_weight=1.0, walk_to=0.2):
    """
    Epsilon-greedy with action masking, one head after the other: action -> item (legal for that action) ->
    cell (legal for that action AND item, e.g. where that building fits) -> rotation (fits on that cell).
    The LSTM state always advances, also on random steps, so it keeps tracking the episode.
    deconstruct_weight: how likely a random step picks DECONSTRUCT compared to any other legal action
    (Config.EXPLORE_DECONSTRUCT_WEIGHT). walk_to: how many of the random walks go to a place by name, if there is one, and
    not to a cell in view (Config.EXPLORE_WALK_TO). Greedy steps don't care about either.
    Returns (action, item, rotation, cell, next hidden state, whether it was a random step).
    """
    act_mask, item_mask, space_mask, *extra = masks
    item_spatial = extra[0] if extra else {}  # {(action, item): cells legal for that item}
    # {action: {item: [4, 289] rotations that fit there}}, for CONNECT they're the sides of the machine on that cell
    turns = {BUILD: extra[1] if len(extra) > 1 else {}, CONNECT: extra[2] if len(extra) > 2 else {}}

    with torch.no_grad():
        h_n, h_next, grid = model.encode(node_feats, H, hidden_state)
        q_act = model.get_action_q(h_n)

    if random.random() < epsilon:
        # Random, but only among legal choices (a random illegal action teaches nothing but "that failed")
        valid_actions = np.nonzero(act_mask)[0]
        weights = [deconstruct_weight if a == DECONSTRUCT else 1.0 for a in valid_actions]
        act = int(random.choices(valid_actions, weights=weights)[0]) if len(valid_actions) > 0 else 0

        valid_items = np.nonzero(item_mask[act])[0]
        if act == MOVETO and len(valid_items) > 1 and valid_items[0] == 0:  # item 0 = a cell in view
            valid_items = valid_items[1:] if random.random() < walk_to else valid_items[:1]
        item = int(random.choice(valid_items)) if len(valid_items) > 0 else 0

        active_space_mask = item_spatial.get((act, item), space_mask[act])
        valid_locs = np.nonzero(active_space_mask)[0]
        heatmap_idx = int(random.choice(valid_locs)) if len(valid_locs) > 0 else 0

        rot = random.randint(0, 3)
        if item in turns.get(act, {}):
            valid_rots = np.nonzero(turns[act][item][:, heatmap_idx])[0]
            rot = int(random.choice(valid_rots)) if len(valid_rots) > 0 else rot
        return act, item, rot, heatmap_idx, h_next, True

    # Greedy: each head is conditioned on what the earlier heads picked
    act = apply_mask_to_logits(q_act.view(-1), act_mask).argmax().item()
    act_t = torch.tensor([act], dtype=torch.long, device=device)

    q_item = model.get_item_q(h_n, act_t)
    item = apply_mask_to_logits(q_item.view(-1), item_mask[act]).argmax().item()
    item_t = torch.tensor([item], dtype=torch.long, device=device)

    with torch.no_grad():
        q_map, cell_feats = model.get_map_q(h_n, act_t, item_t, grid)
    active_space_mask = item_spatial.get((act, item), space_mask[act])
    heatmap_idx = apply_mask_to_logits(q_map.view(-1), active_space_mask).argmax().item()

    # Rotation last, knowing the cell: only rotations that fit there, scored with that cell's features
    with torch.no_grad():
        q_rot = model.get_rot_q(h_n, act_t, item_t, cell_feats, torch.tensor([heatmap_idx], device=device))
    if item in turns.get(act, {}):
        q_rot = apply_mask_to_logits(q_rot.view(-1), turns[act][item][:, heatmap_idx])
    rot = q_rot.view(-1).argmax().item()

    return act, item, rot, heatmap_idx, h_next, False


def dump_actor_state(link, actor_id, current_map, epsilon, step, episode_reward, total_actor_steps, steps_per_sec,
                     reward_breakdown=None, episode=1, episodes_completed=0, start=""):
    """Live status of one actor for the dashboard's actor tabs (written by the learner's side of `link`)."""
    state_dict = {
        "actor_id": actor_id,
        "current_map": current_map,
        "epsilon": epsilon,
        "step": step,
        "episode": episode,  # 1-based number of the episode currently being played
        "episodes_completed": episodes_completed,
        "start": start,  # the rung a restart began at ("" = from nothing, or an eval)
        "episode_reward": episode_reward,
        "total_actor_steps": total_actor_steps,
        "steps_per_sec": round(steps_per_sec, 2),
        "reward_breakdown": reward_breakdown or {}
    }
    try:
        link.report_state(actor_id, state_dict)
    except Exception as e:  # the dashboard missing one update is no reason to stop playing
        print(f"[Actor {actor_id}] Could not report status: {e}")


def plays_fixed(turn, share):
    """
    Spreads `share` of the turns evenly: 0.5 = every other one, 0 = never, 1 = always. turn = actor id + eval number, so in
    an eval sweep that share of the actors gets it (eval_weights).
    """
    share = min(1.0, max(0.0, float(share)))
    return int((turn + 1) * share) > int(turn * share)


def eval_weights(turn, cfg):
    """
    Which weights play an actor's eval number `turn` (see plays_fixed), column eval_weights:
      "average"  the averaged network, one version all game (weight_average.py, Config.EVAL_AVERAGED_SHARE of the evals)
      "fixed"    one version of the trained network all game (EVAL_FIXED_SHARE of the others)
      "newest"   the learner's newest weights, pulled every SYNC_INTERVAL steps
    With the defaults they take turns, so a third of each eval sweep plays each of them. Averaging off: exactly the split
    from before.
    """
    average = 0.0
    if float(getattr(cfg, "AVERAGE_WEIGHTS", 0) or 0) > 0:
        average = min(1.0, max(0.0, float(getattr(cfg, "EVAL_AVERAGED_SHARE", 0) or 0)))
    if plays_fixed(turn, average):
        return "average"
    others = turn - int(turn * average)  # evals before this one that the average didn't play
    return "fixed" if plays_fixed(others, getattr(cfg, "EVAL_FIXED_SHARE", 0.5)) else "newest"


class LocalLink:
    """
    An actor's connection to the learner on the same machine (Mac, Windows, one pod): the experience mp.Queue,
    the policy in shared memory, and the metrics files written directly. cluster.RemoteLink has the same methods
    but goes over the network (CLUSTER_MODE: learner and actors in different pods).
    """

    def __init__(self, exp_queue, shared_policy, pool=None, shared_average=None):
        """
        pool: the run's restarts.RestartPool (every actor gets a copy, they share its folder), None = no restarts.
        shared_average: the averaged network in shared memory (weight_average.py), None = averaging is off.
        """
        self.exp_queue, self.shared_policy, self.pool = exp_queue, shared_policy, pool
        self.shared_average = shared_average

    def eval_role_of(self, actor_id):
        return "interleaved" if actor_id == 0 else ""  # actor 0 plays the greedy evaluation episodes

    def eval_status(self, actor_id):
        return {"sweep": 0, "stop": False}  # no eval sweeps on one machine (cluster.Hub.eval_status)

    def send(self, blob):
        self.exp_queue.put(blob)

    def sync(self, model):
        model.load_state_dict(self.shared_policy.state_dict())

    def sync_average(self, model):
        model.load_state_dict((self.shared_average or self.shared_policy).state_dict())

    def start_episode(self, actor_id):
        """Where the next training episode starts, see cluster.Hub.start_episode (each actor counts its NUM_EPISODES)."""
        start = self.pool.draw() if self.pool else None
        return {"start": start, "cost": self.pool.cost if start else 1.0}

    def episode_aborted(self, actor_id, cost=1.0):
        pass

    def put_start(self, level, map_name, blob, actor_id, run_up=0):
        if self.pool:
            self.pool.add(level, map_name, blob, actor_id, run_up)

    def get_start(self, save_id):
        return self.pool.load(save_id) if self.pool else None

    def start_failed(self, save_id):
        if self.pool:
            self.pool.failed(save_id)

    def report_episode(self, actor_id, row, kind):
        append_episode_metrics(actor_id, row, kind)
        if self.pool and kind == "episodes":
            self.pool.note_row(row, writer=actor_id)

    def report_state(self, actor_id, state):
        write_actor_state(actor_id, state)

    def done(self, actor_id):
        pass


class MapScheduler:
    """Hands out maps in shuffled rounds: every map once before any map comes up again."""
    def __init__(self, pool_path, maps=None):
        self.pool_path = pool_path
        self.maps = list(maps) if maps is not None else None  # fixed subset (train or eval maps)
        self.queue = []

    def get_next_map(self):
        if not self.queue:
            print("Map queue empty. Refilling and shuffling...")
            # Only .zip, so things like .DS_Store never end up as a "map"
            self.queue = list(self.maps) if self.maps is not None else \
                [f for f in os.listdir(self.pool_path) if f.endswith('.zip')]
            random.shuffle(self.queue)
        return self.queue.pop()


def _natural_key(name):
    """AiPlayground2 < AiPlayground10 (plain sorting would put 10 first)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', name)]


def eval_enabled(cfg):
    """
    Is any greedy evaluation going to be played? One machine: only EVAL_EVERY_EPISODES (actor 0 interleaves them).
    Cluster: eval-only actors or sweeps, or with EVAL_ACTORS 0 the one interleaving actor.
    """
    every = int(getattr(cfg, 'EVAL_EVERY_EPISODES', 0) or 0)
    if not getattr(cfg, 'CLUSTER_MODE', False):
        return every > 0
    n_eval = int(getattr(cfg, 'EVAL_ACTORS', 0) or 0)
    return n_eval > 0 or int(getattr(cfg, 'EVAL_SWEEP_EVERY', 0) or 0) > 0 or every > 0


def split_maps(cfg):
    """
    (train_maps, eval_maps). When evaluation is on, the last EVAL_HOLDOUT_MAPS maps (natural sort order)
    are held out and never trained on, so the eval curve measures generalisation, not memorisation.
    """
    maps = sorted((f for f in os.listdir(cfg.SAVES_POOL) if f.endswith('.zip')), key=_natural_key)
    k = int(getattr(cfg, 'EVAL_HOLDOUT_MAPS', 0))
    if not eval_enabled(cfg) or k <= 0 or k >= len(maps):
        return maps, []
    return maps[:-k], maps[-k:]


def actor_epsilon(cfg, actor_id, actor_steps):
    """
    Linear decay from EPSILON_START to this actor's floor over EPSILON_DECAY steps.
    Floor: Ape-X per-actor epsilon (PER_ACTOR_EPSILON) or the shared EPSILON_END.
    """
    if getattr(cfg, 'PER_ACTOR_EPSILON', False):
        if getattr(cfg, 'CLUSTER_MODE', False):
            # Actors come and go, so N is unknown: the golden-ratio sequence spreads ANY number of actors evenly
            # over [0, 1) (actor 0 -> 0, the most exploring floor, like in the local formula). Pretty neat ^^
            frac = (actor_id * cluster.GOLDEN) % 1.0
        else:
            n = max(1, int(cfg.NUM_ACTORS))
            frac = actor_id / (n - 1) if n > 1 else 0.0
        floor = cfg.EPSILON_BASE ** (1.0 + cfg.EPSILON_ALPHA * frac)
    else:
        floor = cfg.EPSILON_END
    start = max(cfg.EPSILON_START, floor)
    return max(floor, start - (start - floor) * (actor_steps / max(1, cfg.EPSILON_DECAY)))


def game_state(actor, builder):
    """
    The running game as it is right now, as bytes another episode can start from (restarts.py): the server's own save, what
    the environment has to remember with it, and the last observations for the LSTM.
    """
    return pickle.dumps({"v": restarts.STATE_VERSION, "env": actor.env.export_state(),
                         "warm_up": builder.tail(restarts.WARM_UP), "save": actor.save_game()},
                        protocol=pickle.HIGHEST_PROTOCOL)


class RunUp:
    """
    Remembers the running game every Config.RUN_UP steps, and when he reaches a new rung, hands in the game as it was
    before, from close to far (restarts.RUN_UPS). One lucky hit becomes many tries at exactly that part this way ^^
    """

    def __init__(self, cfg, start=None):
        """start: the saved state this episode began with (run_episode), None = from nothing."""
        self.every = int(getattr(cfg, "RUN_UP", 0) or 0) if restarts.enabled(cfg) else 0
        # An episode that began shortly before a rung gives no new start for that same rung: it would be the same factory
        # again, and soon most of the saves on this map
        self.from_level = max(restarts.RUN_UP_FROM,
                              start["level"] + 1 if start and start["rung"].startswith(restarts.BEFORE) else 0)
        self.top = restarts.top(cfg)  # after the last rung there's nothing left to run up to
        self.states = []  # (step, level, game_state()), the oldest one first
        self.not_before = 0.0  # the last one took so long that the next one has to wait until then (restarts.RUN_UP_TIME)

    def remember(self, actor_id, actor, builder):
        """After every step that didn't bring a new rung."""
        env, now = actor.env, time.time()
        if (not self.every or not self.from_level <= env.level < self.top or env.steps % self.every
                or now < self.not_before):
            return
        try:
            # (one more than the farthest one needs: the newest can be too close to the new rung)
            self.states = (self.states + [(env.steps, env.level, game_state(actor, builder))])[-restarts.RUN_UPS[-1] - 1:]
            self.not_before = now + (time.time() - now) / restarts.RUN_UP_TIME
        except Exception as e:  # noqa: BLE001
            self.every, self.states = 0, []  # not again in this episode: every try could cost Actor.SAVE_TIMEOUT_SEC
            print(f"[Actor {actor_id}] WARNING: could not remember the game ({e}), no run-up saves in this episode.")

    def hand_in(self, actor_id, env, link, target_save):
        """He has just reached a new rung."""
        early = [s for s in self.states if env.steps - s[0] >= restarts.RUN_UP_MIN][::-1]
        self.states = []  # from here on it's the way to the next rung
        given = []
        try:
            for i, n in enumerate(restarts.RUN_UPS, 1):
                if len(early) >= n:
                    step, level, blob = early[n - 1]
                    link.put_start(level, target_save, blob, actor_id, i)
                    given.append(env.steps - step)
            if given:
                print(f"[Actor {actor_id}] ... and the game from {', '.join(map(str, given))} steps before it.")
        except Exception as e:  # noqa: BLE001
            print(f"[Actor {actor_id}] WARNING: could not hand in the game from before "
                  f"{restarts.RUNGS[env.level]} ({e}), playing on.")


def save_start(actor_id, actor, link, builder, target_save):
    """
    Saves the game as it is right now, as a place for later training episodes to start from.
    If it goes wrong, this episode plays on and there's one start less.
    """
    env = actor.env
    rung = restarts.RUNGS[env.level]
    try:
        blob = game_state(actor, builder)
        link.put_start(env.level, target_save, blob, actor_id)
        print(f"[Actor {actor_id}] Reached {rung} at step {env.steps}, saved as a start ({len(blob) // 1024} KB).")
    except Exception as e:  # noqa: BLE001
        print(f"[Actor {actor_id}] WARNING: could not save the game at {rung} ({e}), playing on.")


def warm_up(model, tail, device):
    """
    The LSTM state a restart begins with: the current network runs over the observations from before the save,
    starting from the LSTM state stored with them (the replay's burn in, only for acting). Starting from zero
    instead would look like a fresh episode in the middle of a factory, a state he never gets into on his own.
    """
    hidden = (tail["h"].to(device), tail["c"].to(device))
    with torch.no_grad():
        for nodes, H in tail["states"]:
            x, h = torch.zeros(nodes[0], nodes[1]), torch.zeros(H[0], H[1])
            unpack_into(x, nodes)
            unpack_into(h, H)
            _, hidden, _ = model.encode(x.to(device), h.to(device), hidden)
    return hidden


def rare_kinds(env):
    """What he has just managed in this step that belongs into the memory for rare moments (replay.RareMoments)."""
    new_rung = env.level >= restarts.RARE_FROM and env.level_steps.get(env.level) == env.steps
    return [restarts.RUNGS[env.level]] * new_rung + ["connection"] * (env.first_connection_step == env.steps)


def run_episode(actor_id, actor, local_policy, link, device, cfg, target_save,
                epsilon_fn, collect=True, on_step=None, kit="empty", weights="newest", sweep_snapshot=False,
                start=None):
    """
    Plays one episode on `target_save`, starting with the kit rcon_bridge.KITS[kit] (default: nothing).
    collect=True : training episode, steps are cut into replay sequences and sent to the learner.
    collect=False: evaluation episode, nothing is sent (pass epsilon_fn=lambda t: EVAL_EPSILON).
    weights (see eval_weights): "newest" pulls the learner's newest weights every SYNC_INTERVAL steps, always so in
    training. "fixed" and "average": one version plays the whole episode, the trained network or the averaged one as it
    is now or, with sweep_snapshot, as it was when the eval sweep began.
    start: a saved game state (game_state's dict, and "level" and "rung" from RestartPool.draw) to go on from, for
    RESTART_STEPS steps, instead of an empty inventory. Training episodes save the game at every new rung they reach, and
    the game from shortly before it (restarts.py).
    Returns (steps, episode_reward, last_epsilon, task_metrics) or None if the episode could not start.
    """
    if start is None:
        actor.load_map(os.path.join(cfg.SAVES_POOL, target_save))
    else:
        actor.load_game(start["save"])
    if should_stop():
        return None

    env = actor.env
    obs = env.reset(kit) if start is None else env.restore(start["env"])
    if obs is None:
        return None

    hidden_state = (torch.zeros(1, cfg.LSTM_HIDDEN_DIM, device=device),
                    torch.zeros(1, cfg.LSTM_HIDDEN_DIM, device=device))
    group = KIT_LEVEL.get(kit) if start is None else restarts.GROUP_BASE + start["level"]
    builder = SequenceBuilder(cfg.BURN_IN, cfg.SEQ_LEN, cfg.N_STEP, kit=group) if collect else None
    max_steps = cfg.MAX_TIMESTEPS if start is None else min(int(cfg.RESTART_STEPS), cfg.MAX_TIMESTEPS)
    saves_starts = collect and restarts.enabled(cfg)
    saved_level = env.level
    run_up = RunUp(cfg, start) if saves_starts else None
    rare = RareMarker() if collect and float(getattr(cfg, "RARE_SHARE", 0) or 0) > 0 else None
    pending, pending_steps = [], 0

    def send(seqs, force=False, new=()):
        nonlocal pending, pending_steps
        pending.extend(seqs)
        pending_steps += sum(sq["train_len"] for sq in seqs)
        if rare is not None:  # the steps around something rare go along a second time
            pending.extend(rare.mark(seqs, new))
        if pending and (force or pending_steps >= cfg.CHUNK_SIZE):
            # Sent as plain bytes, not as torch tensors: torch would move every tensor of the chunk into its own
            # shared memory segment, and the learner keeps one memory mapping per segment alive for as long as
            # the sequence sits in the replay (~100 per sequence). On Linux that runs into the per-process map
            # limit (vm.max_map_count, 65530) after a few thousand sequences: "unable to mmap ... Cannot
            # allocate memory" (Kubeflow, 38 actors, Dec 2026). Bytes are copied through the queue's pipe instead.
            link.send(pickle.dumps(pending, protocol=pickle.HIGHEST_PROTOCOL))
            pending, pending_steps = [], 0

    if weights != "newest" and sweep_snapshot:
        link.sync_sweep(local_policy, average=weights == "average")
    elif weights == "average":
        link.sync_average(local_policy)
    else:
        link.sync(local_policy)
    check_relations(local_policy, env.cfg)
    check_actions(local_policy, env.cfg)
    if start is not None and start.get("warm_up"):
        hidden_state = warm_up(local_policy, start["warm_up"], device)
    steps_since_sync = 0
    episode_reward = 0.0
    valid_items = []
    epsilon = epsilon_fn(0)
    t = 0
    # What the net itself chose vs the random steps (episodes_actor_*.csv): the action mix of an epsilon-0.2
    # actor is mostly epsilon, this is the part that's the policy
    random_steps, greedy_actions = 0, Counter()

    for t in range(max_steps):
        if should_stop():
            print(f"[Actor {actor_id}] Stop signal detected. Aborting episode cleanly...")
            break

        if t > 0:
            obs = env._last_obs

        if steps_since_sync >= cfg.SYNC_INTERVAL and weights == "newest":
            link.sync(local_policy)
            steps_since_sync = 0

        node_feats, H = obs
        node_feats, H = node_feats.to(device), H.to(device)

        # What is researched only changes now and then, so it's asked every 50 steps. A dead RCON connection
        # shows up here first: reconnect once, give up on the episode if that fails too
        # (and right after stage 3 opened the power tier, which counts assemblers as researched: stages.py)
        if t == 0 or t % 50 == 0 or env.research_changed:
            env.research_changed = False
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

        act, item, rot, map_idx, next_hidden, explored = select_action(
            local_policy, node_feats, H, hidden_state, epsilon, device, masks,
            deconstruct_weight=float(getattr(cfg, "EXPLORE_DECONSTRUCT_WEIGHT", 1.0)),
            walk_to=float(getattr(cfg, "EXPLORE_WALK_TO", 0.2))
        )
        if explored:
            random_steps += 1
        else:
            greedy_actions[act] += 1
        x_norm, y_norm = cell_to_norm(map_idx)
        env.random_step = explored  # telemetry only: which walks were his own choice (environment._note_walk)

        # A transient RCON error costs this step (no action stored, see SequenceBuilder.add_state), not the episode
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
                if saves_starts and env.level > saved_level:
                    saved_level = env.level
                    if saved_level < restarts.top(cfg):
                        save_start(actor_id, actor, link, builder, target_save)
                    run_up.hand_in(actor_id, env, link, target_save)
                elif saves_starts:
                    run_up.remember(actor_id, actor, builder)
                send(builder.pop_ready(), new=rare_kinds(env))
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

    metrics = env.task_metrics()
    metrics["random_steps"] = random_steps
    metrics.update({f"greedy_actions_{name}": greedy_actions[a] for a, name in ID_TO_ACTION.items() if a < local_policy.n_actions})
    return t + 1, episode_reward, epsilon, metrics


def actor_loop(actor_id, link, device, cfg, initial_steps=0, slot=None, episodes_done=0):
    """
    One actor process: plays episodes and hands replay data, episode rows and its live status to `link`.
    One machine: link = LocalLink, actor_id given, NUM_EPISODES episodes per actor.
    Cluster worker (worker.py): link = cluster.RemoteLink and actor_id=None: the learner hands out the id (and the
    start of the epsilon decay), `slot` numbers the actors inside the worker (ports, folders), and the actors play
    until the run's RUN_TOTAL_EPISODES are handed out.
    episodes_done: a resumed run on one machine (train_dqn --resume), what this actor had already played of its
    NUM_EPISODES (initial_steps is then where its epsilon decay was).
    """
    remote = actor_id is None
    train_maps, eval_maps = split_maps(cfg)  # before joining: an actor without held-out maps can't take an eval role
    if remote:
        actor_id, initial_steps = link.join(slot, can_eval=bool(eval_maps))
        role = link.eval_role_of(actor_id)
        print(f"[Worker] Slot {slot} is actor {actor_id}"
              + {"eval_only": " (plays only greedy evaluations)",
                 "interleaved": " (plays the greedy evaluations)"}.get(role, "")
              + (f", continues at {initial_steps:,} steps of epsilon decay" if initial_steps else ""))
    print(f"[Actor {actor_id}] Booting up on {device}...")
    # One CPU thread per actor. PyTorch defaults to one thread per core in EVERY process, so N actors meant
    # N x cores threads fighting over the same cores (plus N Factorio servers and the learner). An actor runs the
    # network on one small graph per step, which gains nothing from more threads.
    torch.set_num_threads(1)

    map_scheduler = MapScheduler(cfg.SAVES_POOL, maps=train_maps)
    actor = Actor.ActorWorker(slot if remote else actor_id, cfg)  # ports and folders are per machine
    local_policy = new_network(cfg).to(device)
    local_policy.eval()

    # Greedy evaluation, always on the held-out maps. Roles (cluster.Hub.join_actor): "eval_only" plays nothing
    # else, "interleaved" (actor 0 on one machine) one every EVAL_EVERY_EPISODES; and in the cluster every training
    # actor plays one per eval sweep (cluster.Hub.eval_status)
    role = link.eval_role_of(actor_id)
    eval_every = int(getattr(cfg, 'EVAL_EVERY_EPISODES', 0)) if role == "interleaved" else 0
    eval_scheduler = MapScheduler(cfg.SAVES_POOL, maps=eval_maps) if eval_maps else None
    eval_only = role == "eval_only" and eval_scheduler is not None
    if role == "eval_only" and not eval_only:
        print(f"[Actor {actor_id}] Should only evaluate, but there are no held-out maps: training instead.")
    if eval_only:
        print(f"[Actor {actor_id}] Only greedy evals, on the held-out maps: {', '.join(eval_maps)}")
    elif eval_every and eval_scheduler is not None:
        print(f"[Actor {actor_id}] Greedy eval every {eval_every} episodes on held-out maps: {', '.join(eval_maps)}")
    train_episodes_since_eval = 0
    # Starting kit per episode (curriculum.py): training episodes follow KIT_SCHEDULE over the run's progress,
    # greedy evals play every kit of the schedule in turn (the default schedule is just the empty one)
    kit_scheduler = KitScheduler(getattr(cfg, "KIT_SCHEDULE", "0:empty=1"), actor_id)
    eval_kits = schedule_kits(getattr(cfg, "KIT_SCHEDULE", "0:empty=1"))
    eval_epsilon = float(getattr(cfg, "EVAL_EPSILON", 0.0) or 0.0)
    try:  # sweeps that were due before this actor joined don't count
        last_sweep = link.eval_status(actor_id)["sweep"]
    except Exception as e:  # noqa: BLE001 - a learner hiccup here shouldn't kill the actor before link.done
        print(f"[Actor {actor_id}] eval_status failed ({e}), counting sweeps from 0.")
        last_sweep = 0
    evals_played = 0

    actor_steps = initial_steps
    # What it has played of its NUM_EPISODES. A restart is shorter than an episode from nothing and counts for less
    # (restarts.RestartPool.cost), so the run keeps its number of steps
    episodes_completed = episodes_done
    episodes_played = int(round(episodes_done))  # every training episode as one: only a number for the log and the CSV
    max_episodes = getattr(cfg, 'NUM_EPISODES', 2)  # per actor (the dashboard's progress bar assumes the same)

    try:
        while (remote or episodes_completed < max_episodes - 1e-6) and not should_stop():
            counted = False  # this training episode was counted against the run's budget (cluster)
            cost = 1.0       # ... as this much of an episode
            start = None     # the saved game state it starts from (restarts.py), None: from nothing
            began = [False]  # it has played at least one step
            eval_kind = ""
            try:
                status = link.eval_status(actor_id)
                if eval_only:
                    if status["stop"]:
                        print(f"[Actor {actor_id}] The run is over. Done.")
                        break
                    eval_kind = "continuous"
                elif eval_scheduler is not None and status["sweep"] > last_sweep:
                    eval_kind = "sweep"
                    last_sweep = status["sweep"]  # before playing it, so a crashing map doesn't repeat it forever
                elif eval_scheduler is not None and eval_every and train_episodes_since_eval >= eval_every:
                    eval_kind = "interleaved"
                is_eval = bool(eval_kind)
                if not is_eval:
                    plan = link.start_episode(actor_id)
                    if not plan:
                        print(f"[Actor {actor_id}] All episodes of the run are handed out. Done.")
                        break
                    counted, cost, start = True, plan["cost"], plan["start"]
                if start is not None:
                    blob = link.get_start(start["id"])
                    state = pickle.loads(blob) if blob else {}  # none: a newer save has just taken its place
                    if state.get("v") != restarts.STATE_VERSION:
                        if blob:  # written by older code (git pull before resuming a run)
                            link.start_failed(start["id"])
                        link.episode_aborted(actor_id, cost)
                        continue
                    start.update(state)
                    target_save = start["map"]
                else:
                    target_save = (eval_scheduler if is_eval else map_scheduler).get_next_map()
                if start is not None:
                    kit = start["env"]["kit"]
                elif is_eval:
                    # each sweep: actor i plays kit (i + sweep) % kits, so every sweep has every kit ~equally often
                    kit = eval_kit(actor_id, last_sweep if eval_kind == "sweep" else evals_played, eval_kits)
                else:
                    # cluster: share of the run's episodes handed out (Hub); one machine: this actor's own share
                    progress = (status.get("progress", 0.0) if remote
                                else episodes_completed / max(1, max_episodes))
                    kit = kit_scheduler.training_kit(progress)
                if should_stop():
                    break

                steps_at_start = actor_steps
                log = {"time": time.time(), "steps": actor_steps}

                def on_step(t, epsilon, episode_reward, info, done):
                    began[0] = True
                    # Live status for the dashboard every 50 steps (steps/s measured over those 50)
                    if t % 50 == 0 or done:
                        now = time.time()
                        cur = steps_at_start + t + 1
                        elapsed = now - log["time"]
                        steps_per_sec = (cur - log["steps"]) / elapsed if elapsed > 0 else 0.0
                        dump_actor_state(link, actor_id, target_save, epsilon, t, episode_reward, cur, steps_per_sec,
                                         reward_breakdown=info.get("reward_breakdown", {}),
                                         episode=episodes_played + 1,
                                         episodes_completed=round(episodes_completed, 2),
                                         start=start["rung"] if start else "")
                        log["time"], log["steps"] = now, cur

                weights = "newest"
                if is_eval:
                    # (// kits: the starting kit goes by the same number, so with 3 kits each network would get its own)
                    weights = eval_weights((actor_id + (last_sweep if eval_kind == "sweep" else evals_played))
                                           // max(1, len(eval_kits)), cfg)
                    result = run_episode(actor_id, actor, local_policy, link, device, cfg,
                                         target_save, epsilon_fn=lambda t: eval_epsilon, collect=False,
                                         on_step=on_step, kit=kit, weights=weights,
                                         sweep_snapshot=eval_kind == "sweep")
                else:
                    result = run_episode(actor_id, actor, local_policy, link, device, cfg,
                                         target_save,
                                         epsilon_fn=lambda t: actor_epsilon(cfg, actor_id, steps_at_start + t),
                                         collect=True, on_step=on_step, kit=kit, start=start)
                if result is None:
                    if counted:
                        link.episode_aborted(actor_id, cost)
                    if start is not None and not should_stop():
                        link.start_failed(start["id"])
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
                    "episode": episodes_played + (0 if is_eval else 1),
                    "map": target_save,
                    "steps": steps,
                    "total_actor_steps": actor_steps,
                    "epsilon": round(epsilon, 4),
                    "episode_reward": round(episode_reward, 4),
                    # eval rows only: which kind of eval, which sweep, and which weights played it (eval_weights): one
                    # version all episode, "fixed" or "average" (in a sweep those are the saved files), or the "newest"
                    # ones, then weights_version is the last of them. eval_fixed: 1 for "fixed", as before Dec 24 2026
                    **({"eval_kind": eval_kind, "eval_sweep": last_sweep if eval_kind == "sweep" else "",
                        "eval_index": evals_played + 1, "weights_version": getattr(link, "version", ""),
                        "eval_fixed": int(weights == "fixed"), "eval_weights": weights}
                       if is_eval else
                       # training rows only: what it counted of the run's episodes, and the saved state it started
                       # from ("" = from nothing; its rung is start_rung)
                       {"episode_share": round(cost, 4), "start_save": start["id"] if start else ""}),
                    **metrics,
                }, "eval" if is_eval else "episodes")
                tag = (f"EVAL {eval_kind} (greedy, held-out map, kit {kit}, "
                       f"{weights} weights)" if is_eval
                       else f"Episode {episodes_played + 1} (restart from {start['rung']}, got to "
                            f"{metrics['best_rung']})" if start
                       else f"Episode {episodes_played + 1} (kit {kit}, got to {metrics['best_rung']})")
                print(f"[Actor {actor_id}] {tag} done: reward={episode_reward:.2f}, "
                      f"working={metrics['working_machines_final']}, edges={metrics['functional_edges_final']}, "
                      f"production={metrics['production_weighted']}, failed={metrics['failed_action_rate']:.2%}, "
                      f"ticks/step={metrics['ticks_per_step_mean']} (min {metrics['ticks_per_step_min']}, "
                      f"max {metrics['ticks_per_step_max']})\n    top failures: {metrics['top_failure_reasons']}")

                if is_eval:
                    evals_played += 1
                    if eval_kind == "interleaved":
                        train_episodes_since_eval = 0
                else:
                    episodes_played += 1
                    episodes_completed += cost
                    train_episodes_since_eval += cost
                dump_actor_state(link, actor_id, target_save, epsilon, 0, 0.0, actor_steps, 0.0,
                                 reward_breakdown={},
                                 episode=episodes_played + 1,
                                 episodes_completed=round(episodes_completed, 2))

            except Exception as e:
                if counted:
                    link.episode_aborted(actor_id, cost)  # give the episode back to the run's budget
                if should_stop():
                    break
                if start is not None and not began[0]:
                    link.start_failed(start["id"])  # the server didn't come up with it: maybe it's the save
                if eval_kind == "interleaved":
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


# learning
def learner_loop(shared_policy, exp_queue, device, cfg, actor_processes, hub=None, resume=False, pool=None,
                 shared_average=None):
    """
    Trains on what the actors send. One machine: exp_queue is the actors' mp.Queue and the run ends when all
    actor processes have ended. Cluster (hub = cluster.Hub): exp_queue is hub.chunks, new weights are also
    published to the workers, and the run ends when RUN_TOTAL_EPISODES are played (or on Stop).
    pool: the run's saved game states (restarts.RestartPool), only to show them on the dashboard.
    shared_average: where the averaged network goes for the greedy evals (weight_average.py), None = averaging is off.

    Each pass of the loop: take in what arrived -> one gradient step (if the replay is big enough and the replay
    ratio allows it) -> every TARGET_UPDATE steps hand new weights to the actors -> telemetry and autosave on
    their own timers.
    """
    print(f"[Learner] Starting up on {device}...")

    policy_net = new_network(cfg).to(device)
    policy_net.load_state_dict(shared_policy.state_dict())

    target_net = new_network(cfg).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=cfg.LR)
    average = WeightAverage(policy_net, cfg.AVERAGE_WEIGHTS) if shared_average is not None else None
    # Capacity and batch are configured in trained steps; sequences hold SEQ_LEN trained steps each
    memory = SequenceReplay(cfg.BUFFER_SIZE // cfg.SEQ_LEN, alpha=float(getattr(cfg, 'PRIORITY_ALPHA', 0.0)),
                            beta=float(getattr(cfg, 'PRIORITY_BETA', 0.0)), eta=float(getattr(cfg, 'PRIORITY_ETA', 0.9)),
                            stratify=bool(getattr(cfg, 'PRIORITY_PER_KIT', True)))
    seqs_per_batch = max(1, cfg.BATCH_SIZE // cfg.SEQ_LEN)
    min_seqs = max(seqs_per_batch * 5, cfg.MIN_BUFFER_SIZE // cfg.SEQ_LEN)
    print(f"[Learner] Sequence replay: {memory.capacity} sequences x {cfg.SEQ_LEN} steps "
          f"(burn-in {cfg.BURN_IN}, {cfg.N_STEP}-step returns), {seqs_per_batch} sequences per update, "
          + (f"prioritized (alpha {memory.alpha}, beta {memory.beta}, eta {memory.eta}"
             + (", per kit)." if memory.stratify else ").") if memory.alpha else "uniform."))
    rare = RareMoments(getattr(cfg, "RARE_SHARE", 0))
    print("[Learner] Memory for rare moments: " + (f"up to {rare.share:.0%} of every batch." if rare.share else "off."))

    # Only a resumed run loads the autosave (main archives it for a fresh one, see checkpoints.py)
    total_steps_ingested, updates_done = (load_checkpoint(cfg.AUTOSAVE_PATH, policy_net, target_net, optimizer,
                                                          memory, average, rare) if resume else (0, 0))
    if resume and updates_done == 0:
        print("[Learner] WARNING: resuming, but no checkpoint could be loaded: this run goes on with fresh weights.")
    if updates_done == 0:
        policy_net.load_state_dict(shared_policy.state_dict())
        target_net.load_state_dict(policy_net.state_dict())
        if average is not None:  # nothing of a checkpoint that broke halfway through loading stays in it
            average.load_state_dict(None, policy_net, 0)
    check_relations(policy_net, cfg)  # before the actors get to see it

    def hand_out_weights():
        """The trained network and its average to the actors (shared memory / the cluster's workers)."""
        for shared, net in ((shared_policy, policy_net), (shared_average, average and average.net)):
            if shared is not None:
                shared.load_state_dict({k: v.cpu() for k, v in net.state_dict().items()})
        if hub is not None:
            hub.set_weights(cluster.weights_to_bytes(shared_policy),
                            cluster.weights_to_bytes(shared_average) if average is not None else None)
    hand_out_weights()  # cluster: workers are let in from here on

    target_net.eval()

    last_json_update = time.time()
    last_autosave_time = time.time()
    last_updates_count = updates_done
    start_time_total = time.time()
    last_steps_ingested = total_steps_ingested
    rows_since_log = 0
    current_loss = 0.0
    # learner.csv (append_learner_metrics): its own interval, longer than the dashboard's, so the rates are steady
    learner_log_sec = float(getattr(cfg, 'LEARNER_LOG_SEC', 30.0))
    log = {"t": time.time(), "steps": total_steps_ingested, "rows": 0, "updates": 0, "update_s": 0.0, "waited": 0.0,
           "get_s": 0.0, "unpack_s": 0.0, "seqs": 0, "sampled": 0, "sampled_reward": 0.0, "weight_sum": 0.0,
           "loss_sum": 0.0, "stats": dict.fromkeys(UPDATE_STATS, 0.0), "grad_max": 0.0, "clipped": 0, "age_sum": 0,
           "age_s_sum": 0.0, "kit_sampled": np.zeros(N_GROUPS, dtype=np.int64), "rare": 0, "rare_priority": 0.0}
    pod = PodStats()

    # Replay ratio cap: trained steps per NEW step from the actors. Without it the learner trains as fast as the
    # GPU allows; with 15 actors on an RTX 3080 that was 40 trained steps per new step, i.e. the whole replay
    # (only ~6k steps early on) every few seconds -> overfitting to a handful of episodes. Classic DQN uses ~8.
    # Counted from the start of this process (a resumed buffer gives no credit: the learner waits for new data).
    ratio_cap = float(getattr(cfg, 'MAX_REPLAY_RATIO', 0) or 0)
    steps_at_start = total_steps_ingested
    rows_trained_session = 0
    waited_since_log = 0.0

    hyperparameters = shareable_settings(cfg)  # shown in the dashboard, so no RCON password in there

    # Updates the GPU is still working on. While it does, the CPU draws and packs the next batch, so the GPU always has work
    # (dqn_update). The price: a batch is drawn before the update before it has handed back its new priorities
    under_way = deque()  # (dqn_update.Update, the drawn slots, their sequences)

    def finish_update():
        """Waits for the oldest of them: its new priorities go into the replay, its numbers into learner.csv."""
        nonlocal current_loss
        update, idx, seqs = under_way.popleft()
        current_loss, _, priorities, stats = update.result()
        memory.update_priorities(idx, priorities, seqs)  # (the rare ones come behind them and don't have any)
        log["rare"] += len(priorities) - len(idx)
        log["rare_priority"] += float(priorities[len(idx):].sum())
        log["updates"] += 1
        log["loss_sum"] += current_loss
        for k, v in stats.items():
            log["stats"][k] += v
        log["grad_max"] = max(log["grad_max"], stats["grad_norm"])
        log["clipped"] += stats["grad_norm"] > 1.0

    try:
        while not should_stop():
            # 1. Take in what the actors sent (a bounded number of chunks, so training never starves)
            chunks_unrolled = 0
            while not exp_queue.empty() and chunks_unrolled < MAX_CHUNKS_PER_LOOP:
                t_get = time.perf_counter()
                try:
                    blob = exp_queue.get_nowait()
                except queue.Empty:
                    break
                t_unpack = time.perf_counter()
                chunk = pickle.loads(blob)  # see run_episode.send: bytes, not shared tensors
                # Deliberately NOT inside a try: a malformed sequence must crash loudly, not silently vanish
                for seq in chunk:
                    if "rare" in seq:  # a second copy, for the memory for rare moments. No new steps
                        rare.push(seq)
                        continue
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

            # 2. One gradient step, unless the replay is still too small or we're ahead of the actors (ratio cap)
            ahead_of_data = ratio_cap > 0 and rows_trained_session >= ratio_cap * (total_steps_ingested - steps_at_start)
            if len(memory) >= min_seqs and not ahead_of_data:
                t_update = time.perf_counter()
                from_rare = rare.sample(seqs_per_batch)
                idx, seqs, is_weights = memory.sample(seqs_per_batch - len(from_rare))
                seqs, is_weights = seqs + from_rare, np.concatenate([is_weights, np.ones(len(from_rare), np.float32)])
                packed = pack_batch(seqs, cfg, is_weights if memory.alpha else None)
                rows_trained = packed["R"]
                under_way.append((start_update(policy_net, target_net, optimizer, packed, cfg, device), idx, seqs))
                if average is not None:
                    average.update(policy_net)
                # learner.csv: how old the sampled sequences were (in sequences pushed since, 0 = the newest one)
                log["age_sum"] += sum((memory.next - 1 - i) % memory.capacity for i in idx)
                log["age_s_sum"] += float((time.time() - memory.push_time[idx]).sum())  # real seconds
                # learner.csv: do the sequences that get trained on pay more than the buffer's average one?
                log["sampled"] += len(idx)
                log["sampled_reward"] += float(memory.reward_sums[idx].sum())
                kits = memory.kits[idx]
                log["kit_sampled"] += np.bincount(kits[kits >= 0], minlength=N_GROUPS)[:N_GROUPS]
                log["weight_sum"] += float(is_weights[:len(idx)].sum())
                if len(under_way) > 1:
                    finish_update()
                # The CPU's part, and what it had to wait for the GPU: together that's the time one update takes
                log["update_s"] += time.perf_counter() - t_update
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

                # 3. New target net, and the same weights for the actors (shared memory / the cluster's workers)
                if updates_done % cfg.TARGET_UPDATE == 0:
                    target_net.load_state_dict(policy_net.state_dict())
                    hand_out_weights()
                    print(f"[Learner] Target updated & weights synced to CPU at {updates_done} updates. Loss: {current_loss:.4f}")
            else:
                while under_way:
                    finish_update()
                time.sleep(0.05)
                if ahead_of_data:
                    waited_since_log += 0.05
                    log["waited"] += 0.05

            # 4. Telemetry and autosave on a timer (not tied to updates: with the replay cap updates can be slow)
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
                except NotImplementedError:  # mp.Queue.qsize() isn't implemented on macOS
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
                    "restarts": pool.status() if pool is not None else None,
                }
                write_dashboard_state(cfg.STATE_FILE, state_dict)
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
                    "buffer_capacity_seqs": memory.capacity,
                    # Prioritized replay: reward of a trained-on sequence vs one from the buffer (same = uniform),
                    # and the mean importance weight (1 = uniform; small = the batches lean hard on few sequences)
                    "sampled_seq_reward": round(log["sampled_reward"] / log["sampled"], 4) if log["sampled"] else "",
                    "buffer_seq_reward": round(float(memory.reward_sums[:len(memory)].mean()), 4) if len(memory) else "",
                    "is_weight_mean": round(log["weight_sum"] / log["sampled"], 3) if log["sampled"] else "",
                    # The memory for rare moments (replay.RareMoments): sequences in it, their share of the trained-on ones,
                    # and how badly he still predicts them (like priority_mean_ below, which is what it compares with)
                    "rare_seqs": len(rare),
                    "rare_share": round(log["rare"] / (log["rare"] + log["sampled"]), 3) if log["sampled"] else "",
                    "rare_priority_mean": round(log["rare_priority"] / log["rare"], 5) if log["rare"] else "",
                    # How far the network is from its running average, relative to its size (weight_average.py)
                    "average_distance": round(average.distance(policy_net), 5) if average is not None else "",
                    # What the updates did (means over the interval; "loss" above is only the last update's).
                    # See dqn_update.UPDATE_STATS for what each one tells you
                    "loss_mean": round(log["loss_sum"] / log["updates"], 5) if log["updates"] else "",
                    **{k: (round(v / log["updates"], 5) if log["updates"] else "") for k, v in log["stats"].items()},
                    "grad_norm_max": round(log["grad_max"], 4) if log["updates"] else "",
                    "grad_clipped_share": round(log["clipped"] / log["updates"], 3) if log["updates"] else "",
                    # Priorities over the whole buffer (raw, before ** alpha): how unequal the replay is
                    **_priority_percentiles(memory),
                    # Mean age of a trained-on sequence, in sequences pushed since and in real minutes since it
                    # arrived, next to how many minutes back the buffer reaches. Both are clock time (replay.push_time):
                    # until Dec 17 2026 they were sequences / the last 30 s's ingestion rate, so every autosave stall
                    # or eval sweep made them explode (a 1876 min "buffer span" 2 h into a run)
                    "sample_age_seqs": round(log["age_sum"] / log["sampled"], 1) if log["sampled"] else "",
                    # Kit curriculum: each kit's share of the trained-on sequences vs of the buffer (prioritized
                    # replay can favour one kit's TD errors; a big gap for long = one level crowds out the others)
                    **_kit_shares(memory, log["kit_sampled"]),
                    "sample_age_min": (round(log["age_s_sum"] / log["sampled"] / 60, 2) if log["sampled"] else ""),
                    "buffer_span_min": (round((current_time - float(memory.push_time[:len(memory)].min())) / 60, 1)
                                        if len(memory) else ""),
                    **pod.sample(),  # CPU in use / limit / throttling and memory of the whole pod
                })
                log.update(t=current_time, steps=total_steps_ingested, rows=0, updates=0, update_s=0.0, waited=0.0,
                           get_s=0.0, unpack_s=0.0, seqs=0, sampled=0, sampled_reward=0.0, weight_sum=0.0,
                           loss_sum=0.0, stats=dict.fromkeys(UPDATE_STATS, 0.0), grad_max=0.0, clipped=0, age_sum=0,
                           age_s_sum=0.0, kit_sampled=np.zeros(N_GROUPS, dtype=np.int64), rare=0, rare_priority=0.0)

            if updates_done > 0 and time.time() - last_autosave_time >= cfg.AUTOSAVE_INTERVAL_SEC:
                save_checkpoint(
                    cfg.AUTOSAVE_PATH, policy_net, target_net, optimizer,
                    memory, total_steps_ingested, updates_done, cfg, average, rare
                )
                last_autosave_time = time.time()

    finally:
        if updates_done > 0:
            print("\n[Learner] Shutting down — saving final rolling checkpoint and weights...")
            save_checkpoint(
                cfg.AUTOSAVE_PATH, policy_net, target_net, optimizer,
                memory, total_steps_ingested, updates_done, cfg, average, rare
            )


def _kit_shares(memory, sampled):
    """
    learner.csv: sampled_share_<kit> and buffer_share_<kit> (fixed columns, "" while unknown), and the mean priority
    of each kit's trained-on sequences (priority_mean_<kit>): how far apart the kits' TD errors are. With
    PRIORITY_PER_KIT that gap no longer decides the shares, without it the biggest one takes the batch.
    The same for restarts (restarts.py): all of them together, and the mean priority per rung they started from.
    """
    in_buffer = memory.kits[:len(memory)]
    known = in_buffer[in_buffer >= 0]
    buffered = np.bincount(known, minlength=N_GROUPS)[:N_GROUPS] if known.size else None
    prio = memory.kit_priority_means()
    first = restarts.GROUP_BASE
    out = {"sampled_share_restarts": round(sampled[first:].sum() / sampled.sum(), 3) if sampled.sum() else "",
           "buffer_share_restarts": round(buffered[first:].sum() / known.size, 3) if buffered is not None else ""}
    for level, rung in list(enumerate(restarts.RUNGS))[1:-1]:
        out[f"priority_mean_from_{rung}"] = round(prio[first + level], 5) if first + level in prio else ""
    for kit, level in KIT_LEVEL.items():
        out[f"sampled_share_{kit}"] = round(sampled[level] / sampled.sum(), 3) if sampled.sum() else ""
        out[f"buffer_share_{kit}"] = round(buffered[level] / known.size, 3) if buffered is not None else ""
        out[f"priority_mean_{kit}"] = round(prio[level], 5) if level in prio else ""
    return out


def _priority_percentiles(memory):
    """learner.csv: median, 99th percentile and max of the replay's priorities ("" when it's empty)."""
    if not len(memory):
        return {"priority_p50": "", "priority_p99": "", "priority_max": ""}
    p50, p99, pmax = np.percentile(memory.priorities[:len(memory)], [50, 99, 100])
    return {"priority_p50": round(float(p50), 5), "priority_p99": round(float(p99), 5),
            "priority_max": round(float(pmax), 5)}


# ================================================================ start-up
def limit_threads_to_container(learner_only=False):
    """
    Only when a CPU quota is smaller than the machine (pods): every actor and Factorio server would otherwise size
    its thread pools to all cores of the node (BLAS in numpy/scikit-learn, torch), and 30 actors x 128 threads
    under a 40 CPU quota just get throttled. Children inherit these variables (set before the actors start).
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


def run_cluster_learner(cfg, shared_policy_net, gpu_device, resume=None, shared_average=None):
    """
    CLUSTER_MODE: this process only learns. Actors run in worker notebooks (worker.py) that connect over the
    network, see cluster.py. Ends when RUN_TOTAL_EPISODES are played, or on Stop (dashboard / .stop_train).
    resume: resume_plan()'s plan when the run is resumed: the hub continues its episode count and actor ids.
    """
    for path in glob.glob("actor_*_state.json"):  # the dashboard's actor tabs of an earlier run
        try:
            os.remove(path)
        except OSError:
            pass
    hub = cluster.Hub(cfg, os.environ["FACTORIO_RUN_ID"], append_episode_metrics, write_actor_state)
    if resume:
        steps = list(resume["progress"]["steps"].values())
        # (episodes: restarts count for less than one, see run_progress. The saves are still in restart_saves/)
        hub.resume(resume["progress"]["episodes"], resume["progress"]["max_actor"] + 1,
                   int(sum(steps) / len(steps)) if steps else 0)
    cluster.start_server(hub, cfg.LEARNER_PORT, cluster.load_or_create_key(cfg))
    print("[Cluster] Run length: " + (f"{hub.budget} training episodes in total." if hub.budget
                                      else "until Stop (RUN_TOTAL_EPISODES = 0)."))
    try:
        learner_loop(shared_policy_net, hub.chunks, gpu_device, cfg, [], hub=hub, resume=bool(resume), pool=hub.pool,
                     shared_average=shared_average)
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


# Settings a run from before they existed doesn't have in its run_info.json, with the value that is how things were then.
# Without this, resuming it would finish it with today's defaults, i.e. as another experiment
SETTINGS_BEFORE = {"WALK_TO_PLACES": False, "RESTART_SHARE": 0.0, "AVERAGE_WEIGHTS": 0.0, "VALUE_RESCALE": False,
                   "INSERTER_RUNG": False, "FACTORY_PAY": False, "STAGE4": False, "CELL_VIEW": 5, "RUN_UP": 0,
                   "CONNECT_PAY": 0.0, "RARE_SHARE": 0.0, "RELATIONS": "both", "CONNECT_ACTION": False,
                   "SUPPLY": False}


def resume_plan(cfg):
    """
    What Resume continues (train_dqn --resume, the dashboard's Resume button), or None if there is nothing to
    resume (it says why). The autosave names its run (checkpoints.autosave_info); the run's metrics folder has
    its settings (run_info.json) and how far it got (run_metrics.run_progress). The settings go back into cfg,
    except what belongs to this machine (cluster.LOCAL_FIELDS, RCON_*). An autosave from before the run notes
    (Dec 20 2026) resumes its weights and buffer as a new run with the current settings.
    Returns {"run_id": id or None, "progress": run_progress(...), "changed": {setting: (now, run's)}}.
    """
    info = autosave_info(cfg.AUTOSAVE_PATH)
    if info is None:
        print(f"[Resume] Nothing to resume: no autosave ({cfg.AUTOSAVE_PATH}) here. Use Start Train for a new run.")
        return None
    run_id = info["run_id"]
    progress = run_progress(run_id) if run_id else run_progress(None)
    changed = {}
    run_info = read_run_info(run_id) if run_id else None
    if run_id and run_info is None:
        print(f"[Resume] The metrics folder of run {run_id} is missing: its settings and episode count are unknown, "
              "so it goes on with the current settings and counts its episodes from 0.")
    settings = (run_info or {}).get("config") or {}
    if settings:
        settings = {**SETTINGS_BEFORE, **settings}
    for key, value in settings.items():
        # NUM_ACTORS belongs to the machine in a cluster, but to the run on one machine (NUM_EPISODES each)
        local = key in cluster.LOCAL_FIELDS and not (key == "NUM_ACTORS" and not settings.get("CLUSTER_MODE"))
        if local or key.upper().startswith("RCON") or not hasattr(cfg, key):
            continue
        if getattr(cfg, key) != value:
            changed[key] = (getattr(cfg, key), value)
            setattr(cfg, key, value)
    # These the autosave knows by itself, and with the wrong ones its network wouldn't fit
    for key, value in (autosave_knows(cfg.AUTOSAVE_PATH) if run_info is None else {}).items():
        if getattr(cfg, key) != value:
            changed[key] = (getattr(cfg, key), value)
            setattr(cfg, key, value)
    if run_info is not None and run_finished(progress, vars(cfg), cfg.NUM_ACTORS):
        print(f"[Resume] Run {run_id} has played all its episodes already ({progress['episodes']:.0f}): nothing to "
              "finish. Use Start Train for a new run.")
        return None
    return {"run_id": run_id, "progress": progress, "changed": changed}


def main(resume=False):
    """
    resume=False (Start Train): a NEW run with the settings of the moment. The autosave of the run before is moved
    to old_runs/<its run id>/ first, never loaded (checkpoints.archive_autosaves).
    resume=True (Resume, --resume): finishes the run the autosave belongs to, see resume_plan.
    """
    # spawn, not fork: every actor gets a clean interpreter (fork + CUDA/MPS + threads = pain)
    mp.set_start_method('spawn', force=True)
    cfg = Config()  # user_config.json + FGNN_* as they are right now
    parse_schedule(getattr(cfg, "KIT_SCHEDULE", "0:empty=1"))  # a typo fails here once, not in every actor

    if os.path.exists(STOP_TRAIN_FILE):  # left over from the last Stop
        try:
            os.remove(STOP_TRAIN_FILE)
        except OSError:
            pass

    plan = None
    if resume:
        plan = resume_plan(cfg)
        if plan is None:
            sys.exit(1)
        for key, (now, then) in plan["changed"].items():
            print(f"[Resume] {key} = {then!r} (the run's setting; the dashboard has {now!r})")
    else:
        moved = archive_autosaves(cfg.AUTOSAVE_PATH, getattr(cfg, "WEIGHTS_PATH", "jimbo_dqn_weights.pth"))
        if moved:
            print(f"[Master] New run: the previous autosave was moved to {moved}/ (Resume would have continued it).")
    name_experiment(cfg)

    # Same id in every actor's CSV rows and the name of the run's metrics folder (inherited by spawn).
    # The OS tag keeps runs started at the same second on two machines apart once they are copied together.
    os_tag = {"Darwin": "mac"}.get(platform.system(), platform.system().lower())
    run_id = (plan and plan["run_id"]) or f"{time.strftime('%Y%m%d_%H%M%S')}_{os_tag}"
    os.environ["FACTORIO_RUN_ID"] = run_id
    if plan:
        p = plan["progress"]
        print(f"[Resume] Run {run_id}: {p['episodes']:.0f} training episodes played so far"
              + (f" of {cfg.RUN_TOTAL_EPISODES}" if getattr(cfg, "CLUSTER_MODE", False) and cfg.RUN_TOTAL_EPISODES
                 else "") + ".")
    limit_threads_to_container(learner_only=bool(getattr(cfg, "CLUSTER_MODE", False)))

    cpu_device = torch.device("cpu")
    if torch.cuda.is_available():
        gpu_device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        gpu_device = torch.device("mps")
    else:
        gpu_device = torch.device("cpu")

    print(f"Master process starting. Learner on: {gpu_device}, Actors on: {cpu_device}")
    write_run_info(run_id, gpu_device, cfg, resumed=bool(plan))
    print(f"Metrics of this run: {run_metrics_dir()}")
    if gpu_device.type == "cpu":
        # On Windows/Linux, `pip install torch` gives a CPU-only build unless the CUDA index is used, so an NVIDIA
        # card sits idle and the learner runs several times slower (no error, just slow).
        build = f"CUDA {torch.version.cuda}" if torch.version.cuda else "CPU-only build"
        print("\n" + "!" * 100 + f"\n!! The learner is running on the CPU (torch {torch.__version__}, {build}).\n"
              "!! With an NVIDIA GPU install a CUDA build, e.g.:\n"
              "!!   pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128\n"
              "!! and check:  python -c \"import torch; print(torch.cuda.is_available())\"\n" + "!" * 100 + "\n")

    print(f"[Master] Looking ahead: GAMMA {cfg.GAMMA} (~{1 / max(1 - cfg.GAMMA, 1e-9):.0f} steps), value rescaling "
          f"{'on' if getattr(cfg, 'VALUE_RESCALE', False) else 'off'}.")
    print(f"[Master] Picking a tile: he looks at {cfg.CELL_VIEW}x{cfg.CELL_VIEW} tiles around each one (CELL_VIEW).")
    print(f"[Master] Relations in his graph: {cfg.RELATIONS} (RELATIONS). The run's name in the metrics: {cfg.EXPERIMENT_NAME}.")
    print(f"[Master] Connecting as an action of its own: {'on' if cfg.CONNECT_ACTION else 'off'} (CONNECT_ACTION). "
          f"Coal chests and electric drills: {'on' if cfg.SUPPLY else 'off'} (SUPPLY).")
    shared_policy_net = new_network(cfg).to(cpu_device)
    shared_policy_net.share_memory()
    shared_average = None  # the averaged network for the greedy evals (weight_average.py)
    if float(getattr(cfg, "AVERAGE_WEIGHTS", 0) or 0) > 0:
        shared_average = new_network(cfg).to(cpu_device)
        shared_average.load_state_dict(shared_policy_net.state_dict())
        shared_average.share_memory()
        print(f"[Master] Averaged network: on, over about the last {cfg.AVERAGE_WEIGHTS:.0%} of the training. It plays "
              f"{cfg.EVAL_AVERAGED_SHARE:.0%} of the greedy evals and is what gets saved as {cfg.WEIGHTS_PATH}.")
    else:
        print("[Master] Averaged network: off.")

    if getattr(cfg, "CLUSTER_MODE", False):
        run_cluster_learner(cfg, shared_policy_net, gpu_device, resume=plan, shared_average=shared_average)
        return

    experience_queue = mp.Queue(maxsize=5000)
    link = LocalLink(experience_queue, shared_policy_net, restarts.pool_for(cfg, run_id), shared_average)

    # Actors first, then the learner in this process (it waits for data anyway)
    actor_processes = []
    for i in range(cfg.NUM_ACTORS):
        # resumed: each actor goes on with what it had left of its NUM_EPISODES, at its epsilon
        done = plan["progress"]["per_actor"].get(i, 0) if plan else 0
        steps = plan["progress"]["steps"].get(i, 0) if plan else 0
        p = mp.Process(target=actor_loop, args=(i, link, cpu_device, cfg, steps, None, done))
        p.start()
        actor_processes.append(p)

    try:
        learner_loop(shared_policy_net, experience_queue, gpu_device, cfg, actor_processes, resume=bool(plan),
                     pool=link.pool, shared_average=shared_average)
        print("[Master] Learner finished.")
    except KeyboardInterrupt:
        print("\n[Master] Ctrl+C detected. Signaling Actors to pack up and delete their containers...")
        with open(STOP_TRAIN_FILE, "w") as f:
            f.write("stop")
    finally:
        print("[Master] Waiting for Actor processes to clean up containers...")
        for p in actor_processes:
            p.join(timeout=15)

        # An actor that is totally frozen 15 s after the stop gets killed (its server dies with it, see Actor.py)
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
    main(resume="--resume" in sys.argv[1:])
