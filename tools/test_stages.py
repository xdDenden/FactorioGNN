"""
The stages without a game (stages.py): walks one made up episode from an empty inventory through the first three stages
and checks the stage, the next missing item, what pays and what doesn't. That walk is the run without stage 4
(Config.STAGE4 and INSERTER_RUNG off, everything as until Dec 24 2026). A second tracker with both on goes along and says
where it sees things differently. Then stage 4 (green circuits) by itself.

  python tools/test_stages.py
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ActionMasking import get_action_masks, LOCKED_UNTIL_STAGE3  # noqa: E402
from mappings import ITEM_MAP, CRAFT, BUILD  # noqa: E402
from stages import StageTracker, next_missing, base_cost, IRON_NEED, STONE_NEED  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILED.append(name)


def state(inv=None, placed=None, busy=False, fuelled=False, auto=None, linked=(), powered=False, worked=False,
          made=0, at_ore=(), on_ore=(), mining=(), built=(), running=(), smelts=(), recipes=(), lacks=(), by_hand=None,
          handed_on=False, circuits=0, n_powered=None):
    return {"inv": Counter(inv or {}), "placed": Counter(placed or {}), "furnace_busy": busy,
            "furnace_fuelled": fuelled, "auto": Counter(auto or {}), "linked": set(linked),
            "at_ore": set(at_ore), "on_ore": set(on_ore), "mining": set(mining), "built": set(built),
            "running": set(running),
            "assembler_powered": powered, "assembler_worked": worked, "assembler_auto": made,
            # stage 4
            "plates_in": set(smelts), "powered": int(powered) if n_powered is None else n_powered,
            "recipes": Counter(recipes), "lacks": set(lacks), "assembler_made": Counter(by_hand or {}),
            "cables_fed": handed_on, "chained": circuits}


def before():
    """The tracker as it was until Dec 24 2026: three stages, no word about inserters he already has."""
    return StageTracker(3, inserter_rung=False)


DIFFERENT = []  # (goal without stage 4, goal with it) wherever the two trackers disagree


def step(t, s, n=[0]):
    n[0] += 1
    gains, finished = t.update(s, n[0])
    if t.n == 3:
        if not hasattr(t, "twin"):
            t.twin = StageTracker()
        t.twin.update(s, n[0])
        if (t.twin.goal, t.twin.stage) != (t.goal, t.stage):
            DIFFERENT.append((t.goal, t.twin.goal))
    return round(sum(g for _, g in gains), 9), finished


check("costs from the recipe tree", base_cost("burner-mining-drill") == {"iron-plate": 9, "stone": 5}
      and IRON_NEED == 36 and STONE_NEED == 40, f"{dict(base_cost('burner-mining-drill'))} {IRON_NEED} {STONE_NEED}")
check("next_missing: drill from nothing -> iron plates first",
      next_missing("burner-mining-drill", {}) == "iron-plate")
check("next_missing: gears held count", next_missing("burner-mining-drill", {"iron-gear-wheel": 3, "iron-plate": 3})
      == "stone")
check("next_missing: 9 plates + 5 stone -> craftable", next_missing("burner-mining-drill", {"iron-plate": 9, "stone": 5})
      is None)
check("next_missing: belts come in twos", next_missing("transport-belt", {"iron-plate": 3}) is None)

t = before()
check("baseline: empty kit", step(t, state()) == (0.0, []) and t.stage == 0 and t.goal == "stone", t.goal)
g, f = step(t, state({"stone": 3}))
check("stone pays stage 1 progress", abs(g - 0.2 * 3 / 40) < 1e-6 and t.goal == "stone", f"{g}")
step(t, state({"stone": 5}))
check("5 stone -> craft the furnace", t.goal == "stone-furnace", t.goal)
g, _ = step(t, state({"stone-furnace": 1}))
check("crafting the furnace neither pays nor costs progress", g == 0.0 and t.goal == "coal", f"{g} {t.goal}")
g, _ = step(t, state({"coal": 2}, {"stone-furnace": 1}))
check("furnace built, coal in hand -> iron ore", t.goal == "iron-ore" and g > 0, f"{g} {t.goal}")
g, _ = step(t, state({"coal": 2, "iron-ore": 10}, {"stone-furnace": 1}))
check("ore pays its partial credit, goal turns to the plate", abs(g - 0.6 * 0.3 * 10 / 36) < 1e-6
      and t.goal == "iron-plate", f"{g} {t.goal}")
g, _ = step(t, state({"coal": 1}, {"stone-furnace": 1}, busy=True, fuelled=True, smelts=["iron-plate"]))
check("ore in the furnace: no gain, no loss, still the plate", g == 0.0 and t.goal == "iron-plate", f"{g} {t.goal}")
g, _ = step(t, state({"coal": 1, "iron-plate": 10}, {"stone-furnace": 1}, fuelled=True))
check("10 plates beat the ore's record, the burnt coal takes nothing away", abs(g - 0.6 * (10 - 3) / 36) < 1e-6
      and t.goal == "iron-ore", f"{g} {t.goal}")
g, _ = step(t, state({"coal": 1, "iron-gear-wheel": 5}, {"stone-furnace": 1}))
check("gears are worth their plates (no gain, no loss)", g == 0.0, f"{g}")
g, _ = step(t, state({"coal": 1}, {"stone-furnace": 1}))
check("spending them on something else doesn't cost", g == 0.0)
g, _ = step(t, state({"coal": 1, "iron-plate": 10}, {"stone-furnace": 1}))
check("... and getting them again doesn't pay again", g == 0.0)
g, f = step(t, state({"coal": 40, "iron-plate": 36, "stone": 34}, {"stone-furnace": 1}))
check("iron and coal full, stone one short: not done", f == [] and t.stage == 0 and t.goal == "stone",
      f"{t.goal} progress {t.progress:.3f}")
g, f = step(t, state({"coal": 40, "iron-plate": 36, "stone": 35}, {"stone-furnace": 1}))
check("stage 1 done", f == [0] and t.stage == 1 and abs(t.reached(0) - 1.0) < 1e-9, f"{f} best {t.best}")
check("stage 2 starts with the drill, which he can craft", t.goal == "burner-mining-drill", t.goal)
near = lambda x, y: abs(x - y) < 1e-6
FE, CU = "iron-ore", "copper-ore"
g, f = step(t, state({"coal": 40, "burner-mining-drill": 2, "iron-plate": 18, "stone": 25}, {"stone-furnace": 1}))
check("2 drills: 10% of stage 2, next a furnace to go with them", near(t.reached(1), 0.1) and t.goal == "stone-furnace",
      f"{t.best[1]} {t.goal}")
kit = {"coal": 40, "burner-mining-drill": 2, "stone-furnace": 2}
g, _ = step(t, state(kit))
check("the whole kit in hand -> iron, nothing paid for just holding it", t.goal == "iron-plate" and g == 0, f"{t.goal} {g}")
step(t, state({**kit, "coal": 1}))
check("... with 1 coal it isn't a kit yet -> coal", t.goal == "coal", t.goal)
g, _ = step(t, state(kit, at_ore={FE}))
check("standing at the iron with the kit: first rung", near(g, 0.45 * 0.2), f"{g}")
one = {"burner-mining-drill": 1, "stone-furnace": 1}  # what's left in his hands once the iron chain stands
s2 = dict(placed=one)
g, _ = step(t, state({**one, "coal": 38}, **s2, at_ore={FE}, on_ore={FE}))
check("the drill stands, not running: no pay yet, its furnace is next", g == 0 and t.goal == "stone-furnace", f"{g} {t.goal}")
g, _ = step(t, state({**one, "coal": 38}, **s2, on_ore={FE}, built={FE}))
check("furnace under it, no fuel -> coal", t.goal == "coal" and g == 0, f"{g} {t.goal}")
g, _ = step(t, state({**one, "coal": 28}, **s2, on_ore={FE}, built={FE}, running={FE}, mining={FE}))
check("it mines: second rung, and while iron runs the goal is copper already", near(g, 0.45 * 0.2)
      and t.goal == "copper-plate", f"{g} {t.goal}")
g, _ = step(t, state({**one, "coal": 28}, **s2, on_ore={FE}, built={FE}, running={FE}, mining={FE}, linked={FE}))
check("linked: third rung", near(g, 0.45 * 0.2), f"{g}")
iron = dict(on_ore={FE}, mining={FE}, linked={FE}, built={FE}, auto={"iron-plate": 10})
g, _ = step(t, state({**one, "coal": 28}, **s2, **iron, running={FE}))
check("10 automated iron plates: the last 40%", near(g, 0.45 * 0.4) and t.goal == "copper-plate" and t.stage == 1,
      f"{g} {t.goal}")
step(t, state({**one, "coal": 28}, **s2, **iron))
check("the iron chain runs dry after its plates: still copper (it said coal in run 20261220_221000)",
      t.goal == "copper-plate", t.goal)
step(t, state({"coal": 28, "iron-plate": 9, "stone": 5}, **s2, **iron))
check("no second drill in his hands -> craft one", t.goal == "burner-mining-drill", t.goal)
step(t, state({"burner-mining-drill": 1, "coal": 28}, **s2, **iron))
check("... no furnace and no stone for one -> stone", t.goal == "stone", t.goal)
g, _ = step(t, state({**one, "coal": 28}, **s2, **iron, at_ore={CU}))
check("at the copper with the kit: pays before anything is built there", near(g, 0.45 * 0.2), f"{g}")
g, _ = step(t, state({"coal": 28}, dict(s2["placed"], **{"burner-mining-drill": 2, "stone-furnace": 2}),
                     on_ore={FE, CU}, mining={FE, CU}, linked={FE}, built={FE, CU}, auto={"iron-plate": 10}))
check("copper drill has mined, its chain is dry -> coal, for THIS chain", near(g, 0.45 * 0.2) and t.goal == "coal",
      f"{g} {t.goal}")
# started with copper: finish that first
tc = before()
step(tc, state({"burner-mining-drill": 50, "stone-furnace": 50, "coal": 500}))
step(tc, state({"burner-mining-drill": 1, "stone-furnace": 1, "coal": 9}, on_ore={CU}))
check("copper started first: its furnace comes before iron", tc.goal == "stone-furnace" and tc.stage == 1, tc.goal)
s2 = dict(inv={"coal": 10}, placed={"stone-furnace": 2, "burner-mining-drill": 2})
done2 = {"iron-plate": 12, "copper-plate": 10}
g, f = step(t, state(**s2, auto=done2))
check("stage 2 done; he has no interface yet, so first what an assembler is made of", f == [1] and t.stage == 2
      and t.goal == "iron-ore", f"{f} {t.goal}")
p3 = dict(s2["placed"])
step(t, state(inv={"coal": 10, "electric-energy-interface": 1}, placed=p3, auto=done2))
check("the interface is in his hands -> place it", t.goal == "electric-energy-interface", t.goal)
p3["electric-energy-interface"] = 1
g, _ = step(t, state(inv={"coal": 10}, placed=p3, auto=done2))
check("interface placed: 10% of stage 3, next the assembler (iron ore for it)", abs(g - 0.1) < 1e-9
      and t.goal == "iron-ore", f"{g} {t.goal}")
step(t, state(inv={"coal": 10, "iron-plate": 22}, placed=p3, auto=done2))
check("22 plates: the circuits need copper", t.goal == "copper-ore", t.goal)
step(t, state(inv={"coal": 10, "iron-plate": 22, "copper-plate": 5}, placed=p3, auto=done2))
check("22 iron + 5 copper plates: craft the assembler", t.goal == "assembling-machine-1", t.goal)
step(t, state(inv={"coal": 10, "assembling-machine-1": 1}, placed=p3, auto=done2))
check("assembler in hand -> place it", t.goal == "assembling-machine-1", t.goal)
p3["assembling-machine-1"] = 1
step(t, state(inv={"coal": 10}, placed=p3, auto=done2))
check("placed without power: a pole needs wood", t.goal == "wood", t.goal)
step(t, state(inv={"coal": 10, "small-electric-pole": 2}, placed=p3, auto=done2))
check("poles in hand -> place them", t.goal == "small-electric-pole", t.goal)
g, _ = step(t, state(inv={"coal": 10}, placed=p3, auto=done2, powered=True))
check("powered: 20% more, next an inserter (plates for it)", abs(g - 0.2) < 1e-9 and t.goal == "iron-ore", f"{g} {t.goal}")
g, _ = step(t, state(inv={"coal": 10, "inserter": 1}, placed=p3, auto=done2, powered=True, worked=True))
check("hand-fed it once: 20% more, the goal is gears from the assembler", abs(g - 0.2) < 1e-9
      and t.goal == "iron-gear-wheel", f"{g} {t.goal}")
g, f = step(t, state(inv={"coal": 10}, placed=p3, auto=done2, powered=True, worked=True, made=4))
check("4 automated items: 0.5 * 4/10, not done", abs(g - 0.2) < 1e-9 and f == [], f"{g} {f}")
g, f = step(t, state(inv={"coal": 10}, placed=p3, auto=done2, powered=True, worked=True, made=10))
check("10 automated items: stage 3 done, nothing left", f == [2] and t.stage == 3 and t.goal is None
      and t.progress == 1.0 and abs(t.reached(2) - 1.0) < 1e-9, f"{f} {t.best[2]}")
check("no more gains after that", step(t, state(inv={"coal": 10}, placed=p3, auto=done2, made=50)) == (0.0, []))
check("done steps in order", t.done_step[0] < t.done_step[1] < t.done_step[2], str(t.done_step))
check("with stage 4 on, the same game only differs once an inserter is in his hands, and after stage 3",
      DIFFERENT == [("iron-gear-wheel", "inserter")] + [(None, "iron-ore")] * 2 and t.twin.stage == 3, str(DIFFERENT))

# stage 4: green circuits from two assemblers in a row. He comes out of stage 3 with one assembler that makes gears
CABLE, CIRCUIT, A = "copper-cable", "electronic-circuit", "assembling-machine-1"
t = StageTracker()
base = dict(auto={"iron-plate": 40, "copper-plate": 40}, worked=True, made=10, built={FE, CU}, running={FE, CU})
plant = {"stone-furnace": 2, "burner-mining-drill": 2, "electric-energy-interface": 1}
one_a, two_a = {**plant, A: 1}, {**plant, A: 2}
hands = {"coal": 10, "iron-plate": 30, "copper-plate": 30, "wood": 5}
g, f = step(t, state(hands, one_a, **base, n_powered=1, recipes=["iron-gear-wheel"]))
check("stage 3 done -> stage 4 wants a second assembler", f == [0, 1, 2] and t.stage == 3 and t.goal == A
      and t.progress == 0, f"{f} {t.goal} {t.progress}")
step(t, state({"coal": 10}, one_a, **base, n_powered=1, recipes=["iron-gear-wheel"]))
check("... from nothing it starts with the plates for it", t.goal == "iron-ore", t.goal)
step(t, state(hands, two_a, **base, n_powered=1, recipes=["iron-gear-wheel"]))
check("it stands without power -> a pole", t.goal == "small-electric-pole", t.goal)
step(t, state(hands, two_a, **base, n_powered=2, recipes=["iron-gear-wheel", "No Recipe"]))
check("two with power, nobody makes cable -> that recipe", t.goal == CABLE, t.goal)
step(t, state(hands, two_a, **base, n_powered=2, recipes=["iron-gear-wheel", CABLE], lacks=["copper-plate"]))
check("one makes cable -> the other one's recipe before anything else", t.goal == CIRCUIT, t.goal)
both = dict(n_powered=2, recipes=[CABLE, CIRCUIT])
step(t, state(hands, two_a, **base, **both, lacks=["copper-plate", "iron-plate"]))
check("the cable assembler is empty -> copper plates, he has some", t.goal == "copper-plate", t.goal)
step(t, state({"coal": 5}, two_a, **base, **both, lacks=["copper-plate"]))
check("... none in his hands and none in a furnace -> copper ore", t.goal == "copper-ore", t.goal)
step(t, state({"coal": 5}, two_a, **{**base, "running": {FE}}, **both, lacks=["copper-plate"]))
check("... his copper chain ran dry -> coal", t.goal == "coal", t.goal)
step(t, state({"coal": 5}, two_a, **base, **both, lacks=["copper-plate"], smelts=["copper-plate"]))
check("... some lie in a furnace -> get those", t.goal == "copper-plate", t.goal)
g, _ = step(t, state(hands, two_a, **base, **both, by_hand={CABLE: 2}))
check("it made cable: 15%, next the inserter", near(g, 0.15) and t.goal == "inserter", f"{g} {t.goal}")
step(t, state({**hands, "burner-inserter": 1}, two_a, **base, **both, by_hand={CABLE: 2}))
check("one in his hands -> that one", t.goal == "burner-inserter", t.goal)
g, _ = step(t, state(hands, two_a, **base, **both, by_hand={CABLE: 4, CIRCUIT: 1}))
check("a circuit out of hand-fed cable: 15% more, but it doesn't count as one of the ten", near(g, 0.15)
      and near(t.progress, 0.3), f"{g} {t.progress}")
g, _ = step(t, state(hands, two_a, **base, **both, by_hand={CABLE: 4, CIRCUIT: 1}, handed_on=True, lacks=["iron-plate"]))
check("the inserter hands cable on: 20%, next iron plates", near(g, 0.2) and t.goal == "iron-plate", f"{g} {t.goal}")
g, f = step(t, state(hands, two_a, **base, **both, by_hand={CABLE: 9, CIRCUIT: 5}, handed_on=True, circuits=4))
check("4 of 10: 0.5 * 4/10, keep going", near(g, 0.2) and f == [] and t.goal == CIRCUIT, f"{g} {t.goal}")
g, f = step(t, state(hands, one_a, **base, n_powered=1, recipes=[CABLE], by_hand={CABLE: 9, CIRCUIT: 5}, circuits=4))
check("he took it apart: nothing lost, nothing paid", g == 0 and f == [] and near(t.progress, 0.7), f"{g} {t.progress}")
g, f = step(t, state(hands, two_a, **base, **both, by_hand={CABLE: 20, CIRCUIT: 11}, handed_on=True, circuits=10))
check("10 circuits: all done, nothing left", near(g, 0.3) and f == [3] and t.stage == 4 and t.goal is None
      and t.progress == 1.0 and near(t.reached(3), 1.0), f"{g} {f}")
check("... and nothing more to get from it", step(t, state(hands, two_a, **base, **both, circuits=90)) == (0.0, []))
t = StageTracker()
step(t, state())
g, f = step(t, state(auto={"iron-plate": 10, "copper-plate": 10}, circuits=10, made=10))
check("all four at once (a lucky shortcut) count as all four", f == [0, 1, 2, 3], str(f))

# a kit / a lucky shortcut
t = before()
g, f = step(t, state({"burner-mining-drill": 50, "stone-furnace": 50, "coal": 500}))
check("the full kit covers stage 1 at the baseline", f == [0] and t.stage == 1)
t = before()
step(t, state())
g, f = step(t, state(auto={"iron-plate": 10, "copper-plate": 10}))
check("automating without the stockpile finishes stage 1 too", f == [0, 1] and t.stage == 2, str(f))

# the totals a stage can pay: progress records sum to 1 per stage
t = before()
tot = 0.0
for i in range(0, 41):
    g, _ = step(t, state({"stone": i, "coal": min(i, 40), "iron-plate": min(i, 36), "iron-ore": 40}))
    tot += g
check("stage 1 progress sums to 1 (+ what he brings into stage 2)", abs(tot - 1.0) < 1e-6 and t.stage == 1, f"{tot}")

# the pick-up lock: a building placed too recently can't be picked up, the others can
ents = [{"machine_name": "stone-furnace", "x": 1.0, "y": 1.0}, {"machine_name": "burner-mining-drill", "x": -3.0, "y": 2.0}]
from mappings import DECONSTRUCT  # noqa: E402
m = get_action_masks(entities=ents, player_info={"pos": {"x": 0, "y": 0}}, inventory={}, available_items=[],
                     bounds=(-8, 8, -8, 8), patches=[], locked_pickups={(1.0, 1.0)})
cells = set(map(int, m[2][DECONSTRUCT].nonzero()[0]))
check("pick-up lock: only the drill can be picked up", m[0][DECONSTRUCT] == 1 and cells == {(2 + 8) * 17 + (-3 + 8)}, str(cells))
m = get_action_masks(entities=ents[:1], player_info={"pos": {"x": 0, "y": 0}}, inventory={}, available_items=[],
                     bounds=(-8, 8, -8, 8), patches=[], locked_pickups={(1.0, 1.0)})
check("... and with only the new furnace there's no DECONSTRUCT at all", m[0][DECONSTRUCT] == 0)

# the lock: nothing of LOCKED_UNTIL_STAGE3 can be crafted or built before stage 3, all of it after
inv = {"iron-plate": 60, "copper-plate": 20, "wood": 5, "iron-gear-wheel": 10, "transport-belt": 3,
       "small-electric-pole": 2, "burner-mining-drill": 1, "stone": 10}
unlocked = ["iron-gear-wheel", "copper-cable", "electronic-circuit", "burner-inserter", "inserter", "small-electric-pole",
            "burner-mining-drill", "stone-furnace", "transport-belt", "assembling-machine-1", "electric-mining-drill",
            "boiler", "steam-engine", "offshore-pump", "pipe", "lab"]
kw = dict(entities=[], player_info={"pos": {"x": 0, "y": 0}}, inventory=inv, available_items=unlocked,
          bounds=(-8, 8, -8, 8), patches=[])
names = lambda m, a: {n for n, i in ITEM_MAP.items() if m[1][a, i] > 0}
before, after = get_action_masks(**kw, power_tier=False), get_action_masks(**kw, power_tier=True)
check("before stage 3: only drill-path crafts, no belts or poles to build",
      names(before, CRAFT) == {"iron-gear-wheel", "copper-cable", "electronic-circuit", "burner-mining-drill", "stone-furnace"}
      and not (names(before, BUILD) & LOCKED_UNTIL_STAGE3), f"craft {sorted(names(before, CRAFT))} build {sorted(names(before, BUILD))}")
check("stage 3: poles, inserters, belts, assemblers and electric drills open up",
      {"small-electric-pole", "inserter", "burner-inserter", "transport-belt", "assembling-machine-1",
       "electric-mining-drill"} <= names(after, CRAFT) and {"transport-belt", "small-electric-pole"} <= names(after, BUILD),
      f"craft {sorted(names(after, CRAFT))} build {sorted(names(after, BUILD))}")

check("making power stays locked in every stage (boiler, steam engine, pump, pipes, lab)",
      not ({"boiler", "steam-engine", "offshore-pump", "pipe", "lab"} & (names(after, CRAFT) | names(before, CRAFT))))

# bricks are locked: stone can't go into a furnace, iron ore still can
from ActionMasking import machine_accepts  # noqa: E402
f = {"machine_name": "stone-furnace", "x": 0.0, "y": 0.0, "input_count": 0, "fuel_count": 0}
check("no stone into a furnace, iron and copper ore still", not machine_accepts(f, "stone")
      and machine_accepts(f, "iron-ore") and machine_accepts(f, "copper-ore") and machine_accepts(f, "coal"))

print("\n%d failed" % len(FAILED) if FAILED else "\nall passed")
sys.exit(1 if FAILED else 0)
