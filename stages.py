"""
Stages: from an empty inventory to a small factory, as four goals in a row (Dec 18 2026, the fourth since Dec 24).

    1 gather     enough resources for a few drills and furnaces, plus coal (STAGE1, with slack for mistakes)
    2 automate   burner drill -> furnace chains that make iron AND copper plates by themselves
    3 assemble   an assembling machine with power that makes items by itself (fed by an inserter, not by hand)
    4 circuits   two assembling machines in a row: one makes copper cable, an inserter hands it to the next one, and
                 that makes green circuits (Config.STAGE4). The first thing here that deserves the name factory: a
                 product out of both metals, and nobody carries anything between the two machines. The plates may still
                 come by hand: iron and copper are 71 tiles apart, belts that long are a job for later

Power itself is left out for now: when stage 3 starts he is handed ONE electric-energy-interface (the base game's
endless generator, control.lua /power_tier) and assemblers count as researched, so the job is to place it and to
connect things with poles, not to build boilers. Until then everything that only makes sense with power or beyond
the drill -> furnace chain is locked (ActionMasking.LOCKED_UNTIL_STAGE3): poles, electric drills, inserters, belts, assemblers.
In the kit run those were what the plates went into before the first drill. What makes power (boilers, steam
engines, pumps, pipes) stays locked in every stage (ActionMasking.LOCKED_FOR_NOW).

Why: with the starting kits (rcon_bridge.KITS, run 20261216_210505_linux) the kit that brings 20 plates crafted
its drill in 88% of the greedy evals, the empty one never, even with the plates in hand: a state he had smelted
his way into didn't look like the kit's start. The kits taught the END of the chain first and hoped the earlier
parts would find their way there. This goes the other way round and tells him where he is:

  - the stage (one-hot) and the NEXT MISSING ITEM on the way to the stage's goal are part of the observation
    (FactorioHGNN.write_task_block). The item comes from a planner over the recipe tree (next_missing), which is
    known exactly, so nothing has to be learned about WHAT to get next, only how. (h-DQN with a scripted
    meta-controller, Kulkarni 2016; a planner over known skills as in Plan4MC, Yuan 2023.)
  - progress inside a stage pays on every new record (REWARD stage_progress) and finishing a stage pays once
    (REWARD stage_bonus): the reward for reaching the next stage's starting state that skill chaining gives the
    earlier skill (Konidaris & Barto 2009, Bagaria & Konidaris 2020).

Handwritten domain knowledge, on purpose. Config.STAGE_FEATURES / STAGE_REWARDS switch the two halves off for an
ablation (the tracking and its telemetry stay on either way).

The tracker only looks at a plain dict (see StageTracker.update), so all of this runs without a game:
tools/test_stages.py.
I truly beleive we had to make this change as i dont think the agent would ever get to the stage of using one powered
assembler ever. I didnt want to do this as it feels like cheating but well here we are.
"""
from collections import Counter

from ActionMasking import RECIPES, RECIPE_YIELD, NOT_HAND_CRAFTABLE, LOCKED_UNTIL_STAGE3  # noqa: F401
from mappings import CHEST

STAGES = ("gather", "automate", "assemble", "circuits")
N_STAGES = len(STAGES)  # stage index 0..3 while working on it, one more once everything is done (StageTracker.n)

# Stage 1: resources for this many drills and furnaces (in whatever form: ore doesn't count, plates, gears,
# furnaces and drills do, in his inventory or already built) and this much fuel in the inventory.
# Stage 2 needs 2 drills + 2 furnaces for one iron and one copper chain; twice that, because he won't place them
# all well, and a furnace is busy smelting the plates for the next drill meanwhile.
# Fuel: 40, was 20 until run 20261218_025326_linux. There his drills stood without fuel ~90% of the time once
# stage 1 was done (3600 no_fuel drill-steps vs 360 working per episode) and he mined 64-91 coal per episode.
# 2 chains = 4 burner machines: 20 coal fills them (5 per INSERT_INTO) and 20 more keep them going ~200 steps,
# about what the first 10 plates of each metal take
STAGE1 = {"drills": 4, "furnaces": 4, "fuel": 40}

# Stage 2: this many drills in hand or built, and this many plates of EACH metal made by an automated chain
STAGE2 = {"drills": 2, "auto_plates": 10}

# Stage 3: this many items made by an assembler that has power and isn't fed by hand (any recipe). Items
# and not minutes: one gear takes 2 s in an assembling machine 1, so 10 are 20 s of it really running, and
# "automated" is already decided per product (environment._new_production).
# An assembler stops with "output full" after 3 gears if nothing takes them out (checked live, 2.0.72), so 10 also
# means emptying it: by hand (TAKE, he needs the gears anyway) or with an inserter on the output side
STAGE3 = {"assembler_products": 10}

# Stage 4: this many green circuits from an assembler that gets its copper cable from another assembler, through an
# inserter that has worked (environment._fed_with_cables). 10 circuits = 30 cables = 15 copper plates + 10 iron plates
STAGE4 = {"circuits": 10}
CABLE, CIRCUIT = "copper-cable", "electronic-circuit"

SMELTED = {"iron-plate": "iron-ore", "copper-plate": "copper-ore", "stone-brick": "stone"}  # plate <- ore
RAW = {"iron-ore", "copper-ore", "stone", "coal", "wood"}                                   # MINE gives these
METALS = (("iron-ore", "iron-plate"), ("copper-ore", "copper-plate"))  # stage 2 wants a chain for each
METAL_SHARE = 0.45  # of stage 2's progress, for each metal's chain (the other 0.1: having the drills)
KIT_FUEL = 2  # coal a new chain needs at least: one for the drill, one for the furnace
CHEST_COAL = 10  # coal in his chests that's worth the way there (Config.SUPPLY)
FUEL_VALUE = {"coal": 1.0, "wood": 0.5}  # in coal (4 MJ vs 2 MJ)
ASSEMBLERS = {"assembling-machine-1", "assembling-machine-2"}
INSERTERS = {"burner-inserter", "inserter", "long-handed-inserter", "fast-inserter"}
POWER_SOURCE = "electric-energy-interface"  # handed out once when stage 3 starts, never crafted
# What is locked until stage 3 lives with the masks: ActionMasking.LOCKED_UNTIL_STAGE3
POWER_STAGE = 2  # the stage index stage 3 has (StageTracker.stage >= POWER_STAGE: the power tier is open)
ORE_CREDIT = 0.3  # an iron ore in the inventory counts as this much of a plate towards stage 1's PROGRESS (never
#                   towards finishing it): mining the ore is a third of the way to the plate, and without it the
#                   2nd to 36th ore pay nothing until their plates are taken out of the furnace ~40 steps later


def base_cost(item, _depth=0):
    """{base material: amount} one `item` costs when crafted by hand from nothing but plates, stone, wood, ..."""
    recipe = RECIPES.get(item)
    if recipe is None or item in SMELTED or item in RAW or item in NOT_HAND_CRAFTABLE or _depth > 6:
        return Counter({item: 1.0})
    out = Counter()
    for ing, qty in recipe.items():
        for base, n in base_cost(ing, _depth + 1).items():
            out[base] += n * qty / RECIPE_YIELD.get(item, 1)
    return out


DRILL_COST = base_cost("burner-mining-drill")  # 9 iron plates + 5 stone
FURNACE_COST = base_cost("stone-furnace")      # 5 stone
GEAR_COST = base_cost("iron-gear-wheel")       # 2 iron plates
IRON_NEED = STAGE1["drills"] * DRILL_COST["iron-plate"]
STONE_NEED = STAGE1["drills"] * DRILL_COST["stone"] + STAGE1["furnaces"] * FURNACE_COST["stone"]


def next_missing(item, inv, count=1, _depth=0):
    """
    What is short for hand crafting `count` x `item` out of this inventory: the first base material (plate, stone,
    ...) the recipe tree runs out of, intermediates he already holds counted in. None: everything is there, /craft
    makes it (with its gears and furnace, see ActionMasking.can_hand_craft). `inv` is consumed (pass a copy)
    """
    recipe = RECIPES.get(item)
    if recipe is None or item in SMELTED or item in RAW or item in NOT_HAND_CRAFTABLE or _depth > 6:
        return item
    for ing, qty in recipe.items():
        need = qty * count
        have = inv.get(ing, 0)
        use = min(have, need)
        inv[ing] = have - use
        short = need - use
        if short > 0:
            crafts = -(-short // RECIPE_YIELD.get(ing, 1))
            missing = next_missing(ing, inv, crafts, _depth + 1)
            if missing:
                return missing
            inv[ing] = inv.get(ing, 0) + crafts * RECIPE_YIELD.get(ing, 1) - short
    return None


class StageTracker:
    """
    One per episode. update(state, step) once per agent step (and once at reset as the baseline) with
        inv               {item: count} in his inventory
        placed            {building: count} of his buildings on the map
        furnace_busy      a furnace of his holds ore or plates right now
        furnace_fuelled   a furnace of his holds fuel right now
        at_ore            ores he could place a drill on from where he stands (the build mask's own distance)
        on_ore            ores with a drill of his standing on them (running or not)
        mining            ores a drill of his has really mined this episode
        built             ores with a drill of his dropping into a furnace (fuelled or not)
        running           ... where the drill and the furnace have fuel right now
        auto              {recipe: plates} made by automated machines this episode (iron-plate, copper-plate)
        linked            ores ("iron-ore", ...) with a drill of his whose output reaches a machine that worked
        assembler_powered an assembler of his has power right now
        assembler_worked  an assembler of his has worked this episode (hand-fed counts)
        assembler_auto    items made by assemblers while automated (fed by an inserter that worked) this episode
    and for stage 4 (only looked at if n_stages is 4):
        plates_in         plates his furnaces hold right now, as ore or finished ("iron-plate", ...)
        powered           how many of his assemblers have power right now
        recipes           {recipe: how many powered assemblers are set to it}
        lacks             plates a cable or circuit assembler of his has run out of
        assembler_made    {recipe: items} his assemblers made this episode (hand-fed counts)
        cables_fed        an inserter hands cable from one assembler to another one that makes circuits
        chained           circuits made that way this episode
    and with Config.SUPPLY:
        chest_coal        pieces of coal in his chests
        coal_drill        a drill of his stands on coal, coal_mine: ... and drops it into a chest

    n_stages: how many stages this run has, 3 = without stage 4 (Config.STAGE4 False).
    inserter_rung: Config.INSERTER_RUNG. The next item is the inserter in his hands as long as nothing feeds the assembler.
    supply: Config.SUPPLY. If coal is short, the next item can be what a coal mine still needs, or the chest it's in.
    """

    def __init__(self, n_stages=N_STAGES, inserter_rung=True, supply=False):
        self.n = int(n_stages)
        self.inserter_rung = bool(inserter_rung)
        self.supply = bool(supply)
        self.stage = 0
        # Records per stage, one per PART of its goal (stage 1: iron, stone, fuel). A new record of a part pays,
        # and the parts don't offset each other: with one record over the sum, the coal he burns to smelt took
        # away from what the plates paid, i.e. using fuel cost him
        self.best = [[0.0] * len(self._parts(k, None)) for k in range(N_STAGES)]
        self.done_step = [None] * N_STAGES  # the step each stage was finished at
        self.goal = None                    # the next missing item (a name), None once everything is done
        self.now = self._parts(0, None)     # the current stage's parts as they are right now, not the records
        self.progress = 0.0                 # of the current stage, 0..1 (reached(stage): what has been paid)

    # -------------------------------------------------------------- what he has
    @staticmethod
    def _owned(s, name):
        return s["inv"].get(name, 0) + s["placed"].get(name, 0)

    @classmethod
    def _iron(cls, s):
        """Iron he has for drills, in plates: plates, gears and drills, held or built."""
        return (s["inv"].get("iron-plate", 0) + GEAR_COST["iron-plate"] * s["inv"].get("iron-gear-wheel", 0)
                + DRILL_COST["iron-plate"] * cls._owned(s, "burner-mining-drill"))

    @classmethod
    def _stone(cls, s):
        """Stone he has for furnaces and drills: stone, furnaces and drills, held or built."""
        return (s["inv"].get("stone", 0) + FURNACE_COST["stone"] * cls._owned(s, "stone-furnace")
                + DRILL_COST["stone"] * cls._owned(s, "burner-mining-drill"))

    @staticmethod
    def _fuel(s):
        return sum(v * s["inv"].get(k, 0) for k, v in FUEL_VALUE.items())

    # progress and "done" per stage
    def _parts(self, k, s):
        """The parts of stage k's goal he has reached right now, weighted so a finished stage sums to 1
        s=None: zeros (only how many parts there are)."""
        if s is None:
            return [0.0] * (3 if k < 2 else 4)
        if k == 3:
            # stage 4: an assembler makes cable, one has made a circuit, an inserter hands the cable over, and the circuits
            made = s["assembler_made"]
            return [0.15 * (made.get(CABLE, 0) > 0), 0.15 * (made.get(CIRCUIT, 0) > 0), 0.2 * bool(s["cables_fed"]),
                    0.5 * min(1.0, s["chained"] / STAGE4["circuits"])]
        if k == 0:
            iron = self._iron(s)
            iron += ORE_CREDIT * min(s["inv"].get("iron-ore", 0), max(0.0, IRON_NEED - iron))
            return [0.6 * min(1.0, iron / IRON_NEED), 0.2 * min(1.0, self._stone(s) / STONE_NEED),
                    0.2 * min(1.0, self._fuel(s) / STAGE1["fuel"])]
        if k == 1:
            return [0.1 * min(1.0, self._owned(s, "burner-mining-drill") / STAGE2["drills"])] + [
                METAL_SHARE * self._metal(ore, plate, s) for ore, plate in METALS]
        # stage 3: the power source stands, an assembler has power, it has made something, it makes things alone
        return [0.1 * (s["placed"].get(POWER_SOURCE, 0) > 0), 0.2 * bool(s["assembler_powered"]),
                0.2 * bool(s["assembler_worked"]),
                0.5 * min(1.0, s["assembler_auto"] / STAGE3["assembler_products"])]

    def _has_kit(self, s):
        """Everything for a new chain in his inventory: a drill, a furnace and fuel for both."""
        return (s["inv"].get("burner-mining-drill", 0) > 0 and s["inv"].get("stone-furnace", 0) > 0
                and self._fuel(s) >= KIT_FUEL)

    def _metal(self, ore, plate, s):
        """
        How far the chain for one metal is, 0..1, in rungs: he stands at the ore with everything for a chain (0.2),
        a drill of his mines it (0.2), the drill feeds a furnace that smelts (0.2), the plates (0.4). A later rung
        includes the earlier ones (placing the drill takes it out of the kit).
        Until run 20261220_221000_linux the first thing that paid was the working link. Iron and copper are 71 tiles
        apart (median of our 50 maps, his view is 17 wide), and of the episodes with automated iron 21% got to
        copper where it was closer than 40 tiles, 1.5% where it was further than 80.
        """
        plates = min(1.0, s["auto"].get(plate, 0) / STAGE2["auto_plates"])
        linked = plates > 0 or ore in s["linked"]
        mining = linked or ore in s["mining"]
        ready = mining or (ore in s["at_ore"] and self._has_kit(s))
        return 0.2 * ready + 0.2 * mining + 0.2 * linked + 0.4 * plates

    def _record(self, k, s):
        """Raises stage k's records to what he has now; returns how much they went up in total."""
        gain = 0.0
        for i, p in enumerate(self._parts(k, s)):
            if p > self.best[k][i] + 1e-9:
                gain += p - self.best[k][i]
                self.best[k][i] = p
        return gain

    def reached(self, k):
        """How much of stage k's goal he has reached so far (the sum of its records, 0..1)."""
        return min(1.0, sum(self.best[k]))

    def _done(self, k, s):
        if k == 0:
            return (self._iron(s) >= IRON_NEED and self._stone(s) >= STONE_NEED
                    and self._fuel(s) >= STAGE1["fuel"])
        if k == 1:
            n = STAGE2["auto_plates"]
            return s["auto"].get("iron-plate", 0) >= n and s["auto"].get("copper-plate", 0) >= n
        if k == 2:
            return s["assembler_auto"] >= STAGE3["assembler_products"]
        return s["chained"] >= STAGE4["circuits"]

    # the next missing item
    def _smelt(self, plate, s):
        """What to get next for a plate: a furnace, fuel, the ore, and then the plate itself (smelt + take)"""
        if self._owned(s, "stone-furnace") == 0:
            return next_missing("stone-furnace", dict(s["inv"])) or "stone-furnace"
        if self._fuel(s) == 0 and not s["furnace_fuelled"]:
            return self._coal(s)
        # Any furnace with something in it used to count. After stage 2 that said "iron plate" while only copper was
        # smelting: ~98% of the steps in games without running iron (run 20261223_190131_linux)
        smelting = plate in s["plates_in"] if self.n > 3 else s["furnace_busy"]
        if s["inv"].get(SMELTED[plate], 0) > 0 or smelting:
            return plate
        return SMELTED[plate]

    def _craft(self, item, s):
        """What to get next for a hand craft: the item itself if /craft can make it, else what it runs out of"""
        missing = next_missing(item, dict(s["inv"]))
        if missing is None:
            return item
        return self._smelt(missing, s) if missing in SMELTED else missing

    def _metal_goal(self, ore, plate, s):
        """
        What to get next for a chain that makes this plate. The plate itself = go to its ore and place the chain.
        "coal" only when THIS chain needs it: until Dec 21 2026 any drill of his without fuel turned the goal to
        coal, an abandoned one on the iron patch too, and it went before copper. In run 20261220_221000_linux ~2 of
        his drills stood dry on average after the first automated plate, so he was hardly ever told to go for copper.
        """
        if ore in s["built"]:
            return plate if ore in s["running"] else "coal"
        if ore not in s["on_ore"] and s["inv"].get("burner-mining-drill", 0) == 0:
            return self._craft("burner-mining-drill", s)
        if s["inv"].get("stone-furnace", 0) == 0:
            return self._craft("stone-furnace", s)
        if self._fuel(s) < KIT_FUEL:
            return "coal"
        return "stone-furnace" if ore in s["on_ore"] else plate  # the drill stands: now its furnace

    def _plate(self, plate, s):
        """What to get next for a plate he needs in his hands: the plate if he has it, coal for a dry chain, or _smelt."""
        ore = SMELTED[plate]
        if s["inv"].get(plate, 0) > 0:
            return plate
        return self._coal(s) if ore in s["built"] and ore not in s["running"] else self._smelt(plate, s)

    def _coal(self, s):
        """
        A machine has no fuel. "coal" is both, getting some and putting it in. With Config.SUPPLY, from stage 3 on, it can be the
        chest if there is some in one, or the next thing for a drill on the coal with a chest behind it, but only if he has
        everything for that on him already (he's never sent off to collect wood while his furnaces are cold), and only if he has
        no coal on him or stands at the coal anyway. In 13 recorded games he had 10 or more pieces on him in 4 of 5 of these
        moments: they have to go in first.
        """
        if not self.supply or self.stage < POWER_STAGE or s["inv"].get("coal", 0) >= KIT_FUEL and "coal" not in s["at_ore"]:
            return "coal"
        if s["chest_coal"] >= CHEST_COAL:
            return CHEST
        if s["coal_mine"]:
            return "coal"  # it's dry (or has just been set up)
        drill, have = "burner-mining-drill", dict(s["inv"])
        todo = [item for item in ((CHEST,) if s["coal_drill"] else (CHEST, drill)) if not have.get(item, 0)]
        if any(next_missing(item, have) is not None for item in todo):  # (what the first one needs is gone for the second)
            return "coal"
        if todo:
            return todo[0]
        return CHEST if s["coal_drill"] else drill if "coal" in s["at_ore"] else "coal"

    def _circuit_goal(self, s):
        """Stage 4: two assemblers with power, one set to cable and one to circuits, an inserter, then the plates."""
        if s["powered"] < 2:
            if sum(s["placed"].get(a, 0) for a in ASSEMBLERS) >= 2:
                return self._get("small-electric-pole", s)
            return self._get("assembling-machine-1", s)
        for recipe in (CABLE, CIRCUIT):
            if not s["recipes"].get(recipe, 0):
                return recipe
        if "copper-plate" in s["lacks"]:
            return self._plate("copper-plate", s)
        if not s["cables_fed"]:  # nothing hands the cable over yet
            return self._inserter_in_hand(s) or self._craft("inserter", s)
        return self._plate("iron-plate", s) if "iron-plate" in s["lacks"] else CIRCUIT

    @staticmethod
    def _inserter_in_hand(s):
        return next((i for i in sorted(INSERTERS) if s["inv"].get(i, 0) > 0), None)

    def _get(self, item, s):
        """A building he needs: place it if he has one, else craft it."""
        return item if s["inv"].get(item, 0) > 0 else self._craft(item, s)

    def _goal(self, k, s):
        if k >= self.n:
            return None
        if k == 0:
            if self._iron(s) < IRON_NEED:
                return self._smelt("iron-plate", s)
            if self._stone(s) < STONE_NEED:
                return "stone"
            return "coal"
        if k == 1:
            missing = [m for m in METALS if s["auto"].get(m[1], 0) < STAGE2["auto_plates"]]
            # A chain that runs gets to its plates by itself: on to the other metal meanwhile. Of the ones that
            # don't run, first the one he has started, else iron
            todo = sorted((m for m in missing if m[0] not in s["running"]), key=lambda m: m[0] not in s["on_ore"])
            return self._metal_goal(*todo[0], s) if todo else missing[0][1]
        # stage 3: place the power source, get and place an assembler, wire it up, feed it with an inserter
        if s["placed"].get(POWER_SOURCE, 0) == 0 and s["inv"].get(POWER_SOURCE, 0) > 0:
            return POWER_SOURCE
        if k == 3:
            return self._circuit_goal(s)
        if "iron-ore" in s["built"] and "iron-ore" not in s["running"]:  # the assembler's plates come from there
            return self._coal(s)
        if not any(s["placed"].get(a, 0) for a in ASSEMBLERS):
            if any(s["inv"].get(a, 0) for a in ASSEMBLERS):
                return "assembling-machine-1"
            return self._craft("assembling-machine-1", s)
        if not s["assembler_powered"]:
            return "small-electric-pole" if s["inv"].get("small-electric-pole", 0) else \
                self._craft("small-electric-pole", s)
        if not any(self._owned(s, i) for i in INSERTERS):
            return self._craft("inserter", s)
        if self.inserter_rung and not s["assembler_auto"] and self._inserter_in_hand(s):
            return self._inserter_in_hand(s)  # before Dec 24 2026 owning one was enough, and then it was gears right away
        return "iron-gear-wheel"  # the simplest thing an assembler makes: plates in, straight from a furnace

    # once per step
    def update(self, s, step):
        """
        Returns (progress gained, stages finished): [(stage, gain)] for every stage whose record went up, and the
        list of stages finished with this step. A LATER stage's goal being met finishes the earlier ones too (he
        automated without stockpiling first: fine, that was the point of the stockpile)
        """
        gains, finished = [], []
        if self.stage < self.n:
            gain = self._record(self.stage, s)
            if gain:
                gains.append((self.stage, gain))
            reached = next((k for k in range(self.n - 1, self.stage - 1, -1) if self._done(k, s)), None)
            if reached is not None:
                for k in range(self.stage, reached + 1):
                    if k > self.stage and self.n > 3:  # skipped: he gets what its parts are worth. The shortest way to
                        gain = self._record(k, s)      # stage 4 finishes stage 3 in the same step, that would cost him 8
                        if gain:
                            gains.append((k, gain))
                    finished.append(k)
                    self.done_step[k] = step
                self.stage = reached + 1
                if self.stage < self.n:  # what he brings into the new stage is progress there too
                    gain = self._record(self.stage, s)
                    if gain:
                        gains.append((self.stage, gain))
        self.progress = self.reached(self.stage) if self.stage < self.n else 1.0
        self.now = self._parts(self.stage, s) if self.stage < self.n else []
        self.goal = self._goal(self.stage, s)
        return gains, finished

    # a saved game state takes the tracker along (restarts.py)
    def export(self):
        """What a saved game state needs to go on from here: the stage and the records, i.e. what has been paid."""
        return {"stage": self.stage, "best": [list(b) for b in self.best],
                "done": [d is not None for d in self.done_step]}

    def restore(self, saved):
        """
        Goes on where export() was called, in a new episode. Stages finished back then count as finished at step 0.
        Goal, progress and `now` come with the first update().
        """
        self.stage = int(saved["stage"])
        self.best = [list(b) for b in saved["best"]]
        self.done_step = [0 if d else None for d in saved["done"]]
