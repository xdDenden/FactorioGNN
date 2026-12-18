"""
The starting-kit curriculum: which kit (rcon_bridge.KITS) an episode starts with.

Why: run 20261215_212044_linux learned drill to furnace automation, but only with 50 drills, 50 furnaces and 500
coal handed out at every reset. From nothing, the chain is ~45 actions (mine stone, mine and smelt iron, craft a
drill, place it so it drops into a furnace, mine coal) before the first automated plate, which flat RL basically
never finds by chance (Crafter: Rainbow places a furnace in 0.0% of episodes after 1M steps). The kits are a
reverse curriculum in inventory space (Florensa 2017, Backplay, Salimans & Chen 2018): start close to the goal and
move the start back one link at a time. Every level stays in the mix the whole run (never 0%), so the part he can
already do isn't forgotten while the deeper levels are learned.

KIT_SCHEDULE (RunConfig): "<run progress>:<kit>=<weight>,...;<run progress>:..." with progress in [0, 1] (share of
the run's training episodes handed out). Weights are normalised per anchor and interpolated linearly between
anchors; before the first / after the last anchor they stay put. "0:full=1" is the old always-full-kit behaviour.
The default front-loads the full kit and ends uniform: the full kit skill took ~770 full-kit episodes to appear,
and advancing a reverse curriculum too fast hurts while too slow doesn't (Backplay).
It only depends on the run's progress, never on how the agent does, so every RQ1 variant sees the same kit mix.

Evaluations play every level of the schedule in turn (eval_kit), so each level has its own greedy curve.

Shelved since Dec 18 2026: the default schedule is "0:empty=1" (every episode starts with nothing, trained and
evaluated) and the way to a factory is cut into stages instead (stages.py). The kits still work as before: put
the old schedule back and the evals follow it.
"""
import random
from typing import Dict, List, Tuple

from rcon_bridge.rcon_bridge import KITS

EVAL_KITS = list(KITS)  # empty, stone, materials, vanilla, full


def parse_schedule(text: str) -> List[Tuple[float, Dict[str, float]]]:
    """KIT_SCHEDULE text -> [(progress, {kit: probability})], sorted by progress. Raises on unknown kits."""
    anchors = []
    for part in (p.strip() for p in str(text).split(";")):
        if not part:
            continue
        at, _, mix = part.partition(":")
        weights = {}
        for item in (i.strip() for i in mix.split(",")):
            if not item:
                continue
            name, _, w = item.partition("=")
            name = name.strip()
            if name not in KITS:
                raise ValueError(f"KIT_SCHEDULE: unknown kit {name!r} (kits: {', '.join(KITS)})")
            weights[name] = float(w) if w.strip() else 1.0
        total = sum(weights.values())
        if total <= 0:
            raise ValueError(f"KIT_SCHEDULE: anchor {part!r} has no positive weight")
        anchors.append((float(at), {k: v / total for k, v in weights.items()}))
    if not anchors:
        raise ValueError("KIT_SCHEDULE is empty")
    return sorted(anchors, key=lambda a: a[0])


def mix_at(anchors, progress: float) -> Dict[str, float]:
    """{kit: probability} at this point of the run (linear between anchors)."""
    if progress <= anchors[0][0]:
        return dict(anchors[0][1])
    for (p0, m0), (p1, m1) in zip(anchors, anchors[1:]):
        if progress <= p1:
            f = (progress - p0) / (p1 - p0) if p1 > p0 else 1.0
            return {k: (1 - f) * m0.get(k, 0.0) + f * m1.get(k, 0.0) for k in set(m0) | set(m1)}
    return dict(anchors[-1][1])


class KitScheduler:
    """Draws the kit of each training episode for one actor (its own random stream, seeded by the actor id)."""

    def __init__(self, schedule_text: str, actor_id: int):
        self.anchors = parse_schedule(schedule_text)
        self.rng = random.Random(1_000_003 * (int(actor_id) + 1))

    def training_kit(self, progress: float) -> str:
        mix = mix_at(self.anchors, max(0.0, min(1.0, float(progress))))
        names = [k for k in EVAL_KITS if mix.get(k, 0.0) > 0]
        return self.rng.choices(names, weights=[mix[k] for k in names])[0]


def schedule_kits(schedule_text: str) -> List[str]:
    """The kits a schedule ever hands out (weight > 0 at some anchor), in EVAL_KITS order."""
    used = {k for _, mix in parse_schedule(schedule_text) for k, w in mix.items() if w > 0}
    return [k for k in EVAL_KITS if k in used]


def eval_kit(actor_id: int, index: int, kits: List[str] = None) -> str:
    """
    The kit of an actor's index-th greedy episode: every level in turn, shifted per actor so all are played.
    kits: the levels to rotate over (schedule_kits: only what training plays), default all of them.
    """
    kits = kits or EVAL_KITS
    return kits[(int(actor_id) + int(index)) % len(kits)]
