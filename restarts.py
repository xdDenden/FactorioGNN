"""
Restarts from saved game states, with a reverse curriculum

Every episode starts from nothing, so the later a part comes, the less he gets to practise it. Late in run
20261221_163551_linux 50% of the episodes had iron running by itself, 4.4% ever stood at the copper with a drill, a
furnace and coal, and 1.1% finished stage 2. Nobody learns stage 3 from one try in ninety. So now:

  - When a TRAINING episode reaches a new rung of the ladder below, the server saves the game right there
    (/save_state in control.lua, Actor.save_game). The save goes into a pool all actors of the run share.
  - Some training episodes start from such a save instead of from nothing. They are RESTART_STEPS long.
  - Which rung they start from follows how well it goes from there (RestartPool.plan): a rung he mostly fails from is
    practised a lot, one he usually gets further from only now and then. That's the reverse curriculum: the practice
    moves to wherever the chain breaks. The normal start takes part in that too, and it always keeps at least
    1 - RESTART_SHARE of the steps, because in the end he has to do the whole chain in one go.

These are states he reached himself, which is the difference to the kits (rcon_bridge.KITS): a handed out inventory
never looked like anything he knew from his own play.

What a saved state is: the game's own save file, what the environment has to remember with it (what was already paid,
FactorioEnv.export_state) and the last few observations to warm up the LSTM on (train_dqn.warm_up). From there on the
rest of the episode pays exactly what it would have paid without the break. Greedy evals never use saves, and nothing
is ever saved on the held-out maps.

Go-Explore (Ecoffet 2019/2021: remember promising states, go back, explore from there), Backplay (Resnick 2018) and
Salimans & Chen 2018 (start close to the end, move backwards), Florensa 2017 (starts that are neither hopeless nor
solved, moving away from the goal as the agent gets better).

The pool only needs a folder, so all of this runs without a game: tools/test_restarts.py.
"""
import os
import random
import threading
import time
from collections import Counter, deque

from stages import METAL_SHARE, METALS

# The ladder: where in the game a restart can begin. "The first metal" is iron nearly always (the goal goes for it
# first), but copper first would count just the same
RUNGS = (
    "nothing",        # 0  the normal start
    "stage1",         # 1  stage 1 done: resources for 4 drills + 4 furnaces, 40 coal
    "first_metal",    # 2  one metal runs by itself (10 automated plates)
    "second_ore",     # 3  ... and he stands at the other ore with a drill, a furnace and coal
    "second_linked",  # 4  ... and a drill there feeds a furnace that smelts
    "stage2",         # 5  stage 2 done, the energy interface is in his inventory
    "powered",        # 6  an assembler has power
    "assembler_ran",  # 7  an assembler has made something (hand-fed counts)
    "assembler_fed",  # 8  an inserter feeds the assembler, first item made that way (Config.INSERTER_RUNG)
    "stage3",         # 9  stage 3 done
    "cables_made",    # 10 an assembler makes copper cable (stage 4, Config.STAGE4)
    "cables_fed",     # 11 ... and an inserter hands it to the next assembler, which makes circuits
    "stage4",         # 12 stage 4 done. Nothing starts here, it's what the rungs below can still reach
)
# Why "assembler_fed": in run 20261224_130807_linux he finished stage 3 three times in 588 tries from "assembler_ran", and
# every time that was the end of it, because nothing was saved in between. Now a lucky hit is a place to practise from

POOL_DIR = "restart_saves"  # restart_saves/<run id>/<rung>/<time>_<actor>@<map>.pkl, up to ~0.5 MB each
STATE_VERSION = 2           # of the dict in such a file (train_dqn.save_start). 2: stage 4 and its rungs (Dec 24 2026)
WARM_UP = 20                # observations before the save that the LSTM is warmed up on

WINDOW = 60       # how well it goes from a rung: over its last this many episodes
MIN_NEED = 0.1    # even a mastered rung keeps this much weight, so it isn't forgotten
# A rung gets its full weight once it was reached on this many different maps. The first lucky save of a deep rung
# would otherwise get a third of all restarts, all of them on that one map
FULL_MAPS = 10
MAX_FAILS = 3     # a save that has never worked and couldn't be loaded this often is thrown away

# Restart sequences get PER groups of their own, one per rung (replay.SequenceReplay, PRIORITY_PER_KIT): stage 3 pays
# more per step than the start, so in one pool its TD errors would take over the batches, like the full kit's once did.
# The kits use 0..4, so the rungs start at 10
GROUP_BASE = 10


def top(cfg):
    """The last rung this run can reach: "stage4", or "stage3" without stage 4 (Config.STAGE4)."""
    return RUNGS.index("stage4" if getattr(cfg, "STAGE4", False) else "stage3")


def level_now(tracker, inserter_rung=True):
    """
    The rung (index into RUNGS) a game stands on RIGHT NOW, from its StageTracker. Not the best one so far: a save has
    to show the state it's named after, and having been at the copper with a kit an hour ago isn't that.
    inserter_rung: Config.INSERTER_RUNG, False = "assembler_fed" is left out, as until Dec 24 2026.
    """
    if tracker.stage <= 0:
        return 0
    if tracker.stage >= tracker.n:
        return RUNGS.index(f"stage{tracker.n}")
    now = tracker.now
    if tracker.stage == 1:
        first, second = sorted((now[1 + i] / METAL_SHARE for i in range(len(METALS))), reverse=True)
        if first < 1 - 1e-6:
            return 1
        return 4 if second >= 0.6 - 1e-6 else 3 if second >= 0.2 - 1e-6 else 2
    if tracker.stage == 2:
        return 8 if inserter_rung and now[3] > 0 else 7 if now[2] > 0 else 6 if now[1] > 0 else 5
    return 11 if now[2] > 0 else 10 if now[0] > 0 else 9


def enabled(cfg):
    """
    Does this run save game states and start from them? Not with RESTART_SHARE 0 (every episode starts from nothing,
    as until Dec 23 2026), and not with TICKS_PER_STEP 0: then the game runs on while it's being saved, and the save
    wouldn't match what the agent saw.
    """
    return (float(getattr(cfg, "RESTART_SHARE", 0) or 0) > 0 and int(getattr(cfg, "RESTART_STEPS", 0) or 0) > 0
            and int(getattr(cfg, "TICKS_PER_STEP", 0) or 0) > 0)


def pool_for(cfg, run_id):
    """The run's pool, or None if restarts are off."""
    if not enabled(cfg):
        print("[Restarts] Off: every training episode starts from nothing.")
        return None
    pool = RestartPool(os.path.join(POOL_DIR, run_id or "unnamed_run"), cfg.RESTART_SHARE, cfg.RESTART_STEPS,
                       cfg.MAX_TIMESTEPS, keep=getattr(cfg, "RESTART_KEEP", 3), top=top(cfg))
    print(f"[Restarts] On: up to {pool.share:.0%} of the training steps start from saved game states, {pool.steps} "
          f"steps each (= {pool.cost:.2f} episodes). Saves: {pool.folder}/")
    return pool


class RestartPool:
    """
    The saved states of one run and the decision where the next training episode starts. Everything is in files, so
    the pool survives a resume, and on one machine every actor process can have its own RestartPool on the same folder
    (in a cluster there is one, the hub's, and the workers go through cluster.Hub)

        <rung>/<time>_<actor>@<map>.pkl   a saved state (opaque bytes here), the newest `keep` per rung and map
        outcomes_<writer>.csv             time, start rung, best rung, steps: one line per finished episode
    """

    def __init__(self, folder, share, steps, max_steps, keep=3, top=len(RUNGS) - 1):
        """top: the last rung (see top()), nothing starts from there or above."""
        self.folder = folder
        self.top = int(top)
        self.share = min(1.0, max(0.0, float(share)))   # of the training steps, at most
        self.max_steps = int(max_steps)                 # an episode from nothing (MAX_TIMESTEPS)
        self.steps = max(1, min(int(steps), self.max_steps))
        self.keep = max(1, int(keep))
        self.cost = self.steps / self.max_steps         # what a restart takes off the run's episodes (1 = a whole one)
        self.recent = {level: deque(maxlen=WINDOW) for level in range(len(RUNGS))}  # got further? (True / False)
        self.tries = Counter()   # start rung -> episodes so far
        self._read = {}          # outcomes file -> bytes already taken in
        self._fails = Counter()  # save id -> how often it couldn't be loaded
        self._worked = set()     # save ids an episode has been played from
        self._lock = threading.Lock()

    def __getstate__(self):      # spawned actor processes get a copy, and locks don't travel
        return {k: v for k, v in self.__dict__.items() if k != "_lock"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- the saves
    def saves(self):
        """{rung: {map: [save ids, newest first]}} of what is on the disk right now."""
        out = {}
        for rung in RUNGS[1:self.top]:
            try:
                names = os.listdir(os.path.join(self.folder, rung))
            except OSError:
                continue
            for name in sorted(names, reverse=True):  # they begin with the time
                if name.endswith(".pkl") and "@" in name:
                    out.setdefault(rung, {}).setdefault(name.split("@", 1)[1][:-4], []).append(f"{rung}/{name}")
        return out

    def _path(self, save_id):
        """Only files of this pool: the id comes back over the network."""
        rung, _, name = str(save_id).partition("/")
        if rung not in RUNGS or not name.endswith(".pkl") or name != os.path.basename(name) or "\\" in name:
            raise ValueError(f"not a save id: {save_id!r}")
        return os.path.join(self.folder, rung, name)

    def add(self, level, map_name, blob, actor_id):
        """Takes in a saved state and drops this rung's oldest one on the same map if there are more than `keep`."""
        rung = RUNGS[int(level)]
        if not 0 < int(level) < self.top:
            raise ValueError(f"nothing restarts from {rung}")
        os.makedirs(os.path.join(self.folder, rung), exist_ok=True)
        map_name = os.path.basename(str(map_name))
        name = f"{time.time_ns()}_{int(actor_id)}@{map_name}.pkl"
        tmp = os.path.join(self.folder, name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(blob)
        os.replace(tmp, os.path.join(self.folder, rung, name))
        for old in self.saves().get(rung, {}).get(map_name, [])[self.keep:]:
            self._remove(old)
        return f"{rung}/{name}"

    def _remove(self, save_id):
        try:
            os.remove(self._path(save_id))
        except OSError:
            pass  # someone else was faster

    def load(self, save_id):
        """The saved state's bytes, or None if a newer one has replaced it in the meantime."""
        try:
            with open(self._path(save_id), "rb") as f:
                return f.read()
        except OSError:
            return None

    def failed(self, save_id):
        """
        An episode couldn't start from this save. That can be the server's fault too, so it takes MAX_FAILS of them,
        and one that has worked before is never blamed (a broken worker would empty the pool otherwise).
        """
        with self._lock:
            self._fails[save_id] += 1
            bad = self._fails[save_id] == MAX_FAILS and save_id not in self._worked
        if bad:
            print(f"[Restarts] {save_id} couldn't be loaded {MAX_FAILS} times, throwing it away.")
            self._remove(save_id)

    #how well it goes from where
    def note(self, start_level, best_level, steps, writer="hub"):
        """A training episode is over: where it started and how far it got. (One that broke off early says nothing.)"""
        start_level, best_level = int(start_level), int(best_level)
        planned = self.steps if start_level else self.max_steps
        if best_level <= start_level and steps < planned / 2:
            return
        os.makedirs(self.folder, exist_ok=True)
        with self._lock:
            with open(os.path.join(self.folder, f"outcomes_{writer}.csv"), "a") as f:
                f.write(f"{time.time():.2f},{start_level},{best_level},{int(steps)}\n")

    def note_row(self, row, writer="hub"):
        """
        note() from an episode's row in the metrics. Only what this pool hands out counts: an episode from nothing or
        from one of its saves, not one that began further up because of its starting kit.
        """
        if row.get("start_level") in (None, "") or row.get("best_level") in (None, ""):
            return
        save_id = row.get("start_save") or ""
        if save_id:
            with self._lock:
                self._worked.add(save_id)
        if save_id or not int(row["start_level"]):
            self.note(row["start_level"], row["best_level"], int(row.get("steps") or 0), writer)

    def _catch_up(self):
        """Reads what the outcome files have gained since the last time (all writers', in order of time)."""
        with self._lock:
            lines = []
            try:
                files = [n for n in os.listdir(self.folder) if n.startswith("outcomes_") and n.endswith(".csv")]
            except OSError:
                return
            for name in files:
                try:
                    with open(os.path.join(self.folder, name), "rb") as f:
                        f.seek(self._read.get(name, 0))
                        chunk = f.read()
                except OSError:
                    continue
                end = chunk.rfind(b"\n") + 1  # a line that's still being written waits for the next time
                self._read[name] = self._read.get(name, 0) + end
                for line in chunk[:end].decode("utf-8", "replace").splitlines():
                    try:
                        t, start, best, _ = line.split(",")
                        lines.append((float(t), int(start), int(best)))
                    except ValueError:
                        continue
            for _, start, best in sorted(lines):
                if start in self.recent:
                    self.recent[start].append(best > start)
                    self.tries[start] += 1

    def success(self, level):
        """Share of the last WINDOW episodes from this rung that got further. Starts at 50% while nothing is known."""
        recent = self.recent[level]
        return (sum(recent) + 1) / (len(recent) + 2)

    # where the next episode starts
    def plan(self):
        """
        (share of the training steps for restarts, {rung index: weight}, saves()).
        Weight of a rung = how often he doesn't get further from it (at least MIN_NEED), times how many maps it was
        reached on (FULL_MAPS). The normal start competes for RESTART_SHARE of the steps by the same rule, on top of
        the 1 - RESTART_SHARE it has anyway: early in a run, while he still has to learn stage 1, nearly everything
        starts from nothing.
        """
        self._catch_up()
        saves = self.saves()
        weights = {level: max(MIN_NEED, 1 - self.success(level)) * min(1.0, len(saves[RUNGS[level]]) / FULL_MAPS)
                   for level in range(1, self.top) if saves.get(RUNGS[level])}
        total = sum(weights.values())
        need = max(MIN_NEED, 1 - self.success(0))
        return self.share * total / (total + need), weights, saves

    def draw(self, rng=random):
        """
        Where the next training episode starts: {"id", "level", "rung", "map"} of a save, or None = from nothing.
        Every map with a save at that rung is equally likely, however many it has.
        """
        share, weights, saves = self.plan()
        if not weights:
            return None
        # `share` is about steps, and restarts are shorter, so it takes more of them
        restarts, normal = share / self.steps, (1 - share) / self.max_steps
        if rng.random() >= restarts / (restarts + normal):
            return None
        levels = list(weights)
        level = rng.choices(levels, weights=[weights[k] for k in levels])[0]
        maps = saves[RUNGS[level]]
        map_name = rng.choice(sorted(maps))
        return {"id": rng.choice(maps[map_name]), "level": level, "rung": RUNGS[level], "map": map_name}

    def status(self):
        """For the dashboard: one dict per rung with saves, and the planned share of the steps."""
        share, weights, saves = self.plan()
        total = sum(weights.values())
        rungs = [{"rung": "nothing", "saves": None, "maps": None, "tries": self.tries[0],
                  "further": round(self.success(0), 3) if self.recent[0] else None, "share": round(1 - share, 3)}]
        rungs += [{"rung": RUNGS[k], "saves": sum(len(v) for v in saves[RUNGS[k]].values()),
                   "maps": len(saves[RUNGS[k]]), "tries": self.tries[k],
                   "further": round(self.success(k), 3) if self.recent[k] else None,
                   "share": round(share * w / total, 3)} for k, w in weights.items()]
        return rungs
