"""
FactorioEnv: one actor's game as an RL environment. reset() -> observation, step(action) -> (observation, reward,
done, info), plus the masks' inputs (mask_kwargs) and the unshaped task metrics of an episode (task_metrics).

An observation is (node features [N, 233], incidence matrix [N, grid hyperedges + functional hyperedges])
The reward is defined right below, in one place, with the reasoning behind every part of it.
"""
import copy
import math
import re
import time
from collections import Counter

import numpy as np
import torch

import connecting
import Edging
import rcon_bridge.rcon_bridge as bridge
import restarts
from connecting import ELECTRIC
from FactorioHGNN import (preprocess_features_for_gnn, create_functional_hypergraph, create_grid_hypergraph,
                          pick_relations, write_task_block, N_STAGE_SLOTS)
from GNNtoFactorio import translateGNNtoFactorio
from OrePatchDetector import OrePatchDetector
from features import transform_entities, map_items, compute_bounds, unnormalize_coord
from parsers import parse_entity, Entity
from stages import (StageTracker, N_STAGES, ASSEMBLERS, INSERTERS, METAL_SHARE, POWER_SOURCE, POWER_STAGE, METALS,
                    SMELTED, STAGE2, CABLE, CIRCUIT, CHEST_COAL)
from ActionMasking import (RECIPES, RECIPE_MACHINES, FUEL_ITEMS, SMELTABLE, FURNACES, LOCKED_ORES, is_powered,
                           is_player_near_ore_patch_center)
from mappings import (CHEST, GRID, ID_TO_ITEM, ID_TO_ACTION, ITEM_MAP, MACHINE_NAME_MAP, MOVETO, MINE, CRAFT, BUILD,
                      INSERT_INTO, TAKE, WAIT, CHANGE_RECIPE, DECONSTRUCT, CONNECT)


# ============================================================================================================
# REWARD DEFINITION
# ============================================================================================================
# Kept in one place so it is identical across all RQ1 variants (Config.RELATIONS: both, squares, connections, none).
#
# Guiding principle: the agent is paid for what the FACTORY does, not for what it looks like. Every structural
# signal that could be satisfied without anything happening in the game has been exploited so far:
#   - raw edge counts           -> unpowered assemblers + power poles until the map ran out of space (Dec 2026)
#   - recipe-valued production  -> switching recipes re-valued old output
#   - potential-based shaping   -> charged every step, so building LESS raised the score
# So every reward below is tied to something the game itself reports as having happened (a machine working,
# a product finished, an item crafted/obtained), and nothing structural is paid on its own.
#
# Rough size per 2000-step episode (so no single part can drown the others):
#   failed_action      -0.5 .. -1.3 in practice
#   idle_wait          -0.01 per WAIT in an idle factory: 0 if he never does that, -20 if he does nothing else
#   surplus_mine       -0.01 per MINE of something he already has a stack of: 0 if he uses what he mines
#   deconstruct        -0.02 per building picked up (a pick-up + rebuild loop costs what WAITing does)
#   crafting          <= ~2.0 (capped)
#   working edges      ~2.1 for the first working link, ~7.2 for 10, ~13.8 for 100 (log scale, one-time record)
#   working machines   0.02 per AUTOMATED machine per step -> up to 40 per machine that runs the whole episode;
#                      a hand-fed one pays a quarter of that (hand_fed_factor)
#   firsts             1 .. 5 each, once per machine type / recipe
#   chain bonuses      2 for the first burner drill he crafts, 3 for the first automated product (once each)
#   production         0.05 .. 0.5 per finished product (a quarter of that from hand-fed machines)
#   milestones         <= ~6.5 in total, once per item
#   stages             4 / 8 / 8 / 8 for progress inside a stage (records) + 4 / 8 / 8 / 12 once for finishing it: 60 in all
#   factory pay        plates fade: the 300th of its kind pays half, the 1500th a sixth. So a game full of plates pays ~170
#                      instead of ~700, and a second metal, gears and circuits are worth going for (FACTORY PAY)
#
# Reweighted Dec 2026 after run 20261202_202110_linux (38 actors, 1.17M steps): the less random the agent acted,
# the fewer machines ran (0.50 -> 0.28 on average) and the fewer it built, while the largest spread between
# episodes came from milestones, which can be reached by hand. Since then: edges x3 (was 1.0; spread 0.49, almost
# invisible), working machines x2 (was 0.01), milestones halved. Episode returns before/after are not comparable.
#
# Reweighted again after run 20261212_183414_linux (48 actors, 6.1M steps, 3079 episodes): the return went from
# 8 to 46, but ~85% of it came from ONE furnace he fed by hand (mine ore -> insert -> ~300 plates per episode).
# Building fell from 20% to 3.5% of all actions and working edges stayed at ~0.1. A hand-fed furnace paid exactly
# as much per step as a drill feeding it, and it's way easier to find. Since then machines whose ingredients come
# from the hand pay a quarter (hand_fed_factor), automated ones the full amount. Returns not comparable again ^^
#
# After run 20261214_042552_linux (40 actors, 2.95M steps, 1500 episodes): hand-feeding stopped dominating
# (automated = hand-fed machines by the end, first automated products), but WAIT took over (18% -> 43% of
# actions, building 17% -> 4%) because it was the one action that could never cost anything. Since then a WAIT
# in an idle factory costs a little (idle_wait), and unwalkable walk targets get moved next to where he can
# stand (control.lua, WALKING) instead of failing 17-27% of the time.
#
# After run 20261214_234326_linux (80 actors, 1404 episodes, prioritized replay): automated products in 134
# episodes (was 15-23), but most of the "automated" working reward went to drills that fed nothing, since every
# drill counted as automated. Since then a drill is automated only while its output ends up in a machine that
# has worked (hand_fed_factor below). Also no more recipes on assemblers without power (ActionMasking.is_powered),
# which was the free filler action. Returns not comparable again.
#
# After run 20261215_212044_linux (77 actors, 1926 episodes): THE first run that learned automation (burner drills
# dropping into furnaces, ~1250 automated plates per greedy held-out episode), with a 50-drill starter kit. Since
# then the kit is drawn per episode from KITS (full ... empty, see KIT_SCHEDULE) so he learns to get there from
# nothing, and two things that depended on the kit got fixed: milestones pay for the first GAIN of an item (they
# skipped everything in the kit, so "first coal mined" paid with an empty kit and nothing with the full one), and
# a coal drill dropping into a furnace no longer makes that furnace "automated" (fuel isn't feeding, as below
# always said; with 500 coal in the kit nobody built one). Returns not comparable again.
#
# After run 20261216_024615_linux (97 actors, 4000 episodes, first kit curriculum): the full kit was learned again
# (93% of late greedy evals automate), every other kit not at all (empty 0/180, stone 0/182 greedy evals). They
# stalled right at the drill: 20-26% of empty/stone episodes had the 9 plates for one, 0-3% crafted it. A drill
# that got built but didn't feed anything paid LESS than just hand-smelting (materials kit: 3.5 vs 7.7), MINE
# took WAIT's place as the free filler (42-62% of greedy actions on those kits, ~800 copper ore nobody used), and
# crafting paid for poles, boilers and steam engines that no kit can power (25k poles built). Since then: chain
# bonuses for the first crafted drill and the first automated product, mining what he already has a stack of
# costs like an idle wait, no craft reward for power items, and he can pick his buildings back up (DECONSTRUCT,
# a misplaced drill used to be stuck forever). Returns not comparable again.
# After run 20261216_210505_linux (same length, per-kit PER, 55k updates instead of 127k): materials crafts its
# drill in 88% of greedy evals and vanilla links its drill in up to 53%, but empty/stone still never get one. In
# 194 of their training episodes he had the 9 plates (median 32), 124 also had 3 gears, 6 crafted the drill: the
# plates went into ~20 paid inserter/belt crafts first. Since then crafting only pays for furnace, gear and drill
# until he has a drill (PRE_DRILL_CRAFTS). Returns comparable except for those few early crafts.
# Dec 18 2026: the kits are shelved (KIT_SCHEDULE "0:empty=1", every episode starts with nothing) for stages
# (stages.py): gather -> automate iron + copper -> an automated assembler, with the stage and the next missing
# item in the observation, pay for progress inside a stage and a bonus for finishing one. Stage 3 hands him one
# electric-energy-interface instead of making him build power, and poles, inserters, belts, electric drills and
# assemblers are locked until then (stages.LOCKED_UNTIL_STAGE3). Returns not comparable.
# After run 20261218_025326_linux (first stages run, 12M steps): stage 1 in 59% of episodes, stage 2 in 1%.
# His drills stood without fuel ~90% of the time, one INSERT_INTO moved ONE item (22% of all actions were
# feeding), and furnaces were built and picked up ~150x per episode: as cheap as waiting, and the only way to get
# coal back out of a furnace. Since then: inserts move 5 fuel / 10 of anything else (GNNtoFactorio.py), nothing
# can be picked up for PICKUP_LOCK_STEPS after it was placed, stage 1 wants 40 coal instead of 20, and the next
# missing item says "coal" while a drill of his (or a furnace it feeds) is out of fuel.
# After run 20261218_163151_linux (fresh, not resumed): stage 1 in 31-35% instead of 52-58%. With 10 per insert,
# stone went into the furnaces 10 at a time: 23 bricks and 131 stone mined per 1000 steps, and a third of the
# episodes never smelted an iron plate. Since then bricks are locked (ActionMasking.LOCKED_ORES): no stone into
# furnaces, no drills on stone, and a drill that still ends up on stone is never automation.
# After run 20261220_221000_linux (bricks locked, else the same): the best one so far. Stage 1 in 63% and automated
# iron in 50-60% of the late episodes, still rising, but copper in 4% of those, flat for 6M steps although it was
# found 48 times (iron went from 3% to 85% of the stage-1 episodes after about as many). Going for copper didn't
# pay, wasn't shown (the goal said coal while any drill stood dry) and has a long unpaid walk in front of it. Since
# then: stage 2 pays in rungs per metal, the goal moves on to copper once iron runs, and a metal that has its
# plates pays half until the other one has them too (REWARD STAGES). New columns goal_steps_ / goal_hits_ say
# whether he follows the goal. Returns not comparable.
# After run 20261221_163551_linux (copper fix, twice as long: 30M steps): copper still in 4% of the iron episodes, and
# everything flat from 12-15M steps on. 4.4% of the late episodes ever stood at the copper with a kit, so there was
# hardly anything to learn it from. Since then some training episodes start from saved game states (restarts.py).
# The rewards are the same, and episodes from nothing still compare to that run's.
# After run 20261223_004638_linux (restarts, up to 45% of the steps): copper a bit more often until 15M steps, but the start
# got lost, stage 1 from nothing fell from ~50% to 28%. The networks couldn't find the way to the ore any more: ~10 unpaid
# walks in the same direction, each one decided anew (see WALKING TO A PLACE BY NAME). Paying for every tile closer didn't
# teach it in tests (27% arrive instead of 31%), so the reward stays as it is and MOVETO can go there by name instead.
# Restarts are off again by default. Returns comparable.
# ============================================================================================================
REWARD = {
    # --------------------------------------------------------------------------------------------------------
    # FAILED ACTION  (every step the game answers "ERROR")
    # Intent: an attempt that does nothing should cost a little, so the agent prefers actions that do something.
    # Why so small: the masks already remove everything that is structurally impossible (game-exact build
    # cells, insert compatibility). What is left are failures the agent cannot see coming (e.g. an item got
    # used up). At -0.1 avoiding failure dominated the return and
    # the agent learned to only walk around; at -0.02 it is a tie-breaker, not a goal.
    # --------------------------------------------------------------------------------------------------------
    "failed_action": -0.02,

    # --------------------------------------------------------------------------------------------------------
    # IDLE WAIT  (a WAIT while nothing is going on: no paid machine working, not walking, no hand craft queued)
    # Intent: WAIT is how you let a running factory run, not how you spend an episode. Waiting next to a
    # working furnace stays free, waiting for a walk or a hand craft to finish too; waiting in an empty factory
    # costs half a failed action.
    # Why: WAIT was the only action that can never cost anything. Once the easy bonuses (crafting, firsts) are
    # collected nothing else reliably beats it, so it became the safe choice. Run 20261214_042552_linux: WAIT
    # went 18% -> 43% of all actions, building 17% -> 4%, and 6 of 8 greedy evals built nothing (the worst
    # waited 1955 of 2000 steps).
    # Watch for: idleness moving to another free action instead (change_recipe, a moveto to where he
    # already stands). If those shares climb while WAIT drops, this only moved the problem.
    # --------------------------------------------------------------------------------------------------------
    "idle_wait": -0.01,

    # --------------------------------------------------------------------------------------------------------
    # SURPLUS MINE  (a MINE whose ore / stone / coal / wood he already had at least mine_enough of)
    # Intent: mining is how every chain starts, so it stays free while he needs the stuff. Once he has a stack of
    # it, more of the same only pays if he USES some (smelts it, fuels with it, crafts with it), which brings him
    # back under mine_enough and makes mining free again.
    # Why: once WAIT cost something in an idle factory, MINE was the action that could never cost anything and
    # never failed. Run 20261216_024615_linux: 42-62% of the greedy actions on every kit but full, about half of
    # those evals were mine loops (~1500 mines, mostly copper ore that never went anywhere). Exactly what the
    # idle_wait note above warned about.
    # Same size as idle_wait, so a mine loop is no better than a wait loop, and a useful mine never pays it.
    # --------------------------------------------------------------------------------------------------------
    "surplus_mine": -0.01,
    "mine_enough": 50,  # one stack of ore / stone / coal

    # --------------------------------------------------------------------------------------------------------
    # DECONSTRUCT  (every successful pick-up of one of his buildings)
    # Intent: fixing a mistake (a drill facing nowhere, a furnace in the wrong spot) costs two steps and almost
    # nothing else, so it pays off the moment the moved machine works. Twice idle_wait because BUILD is free: a
    # pick-up / rebuild loop then costs -0.01 per step, exactly what waiting in an idle factory costs, so it can't
    # become the next free filler.
    # Can't be farmed the other way either: edge records and firsts are once per episode, a picked-up building
    # and its contents aren't "gained" (no milestone, see _compute_reward), the machine forgets that it ever
    # worked (_worked), and one rebuilt starts its products_finished from 0 (see _new_production).
    # --------------------------------------------------------------------------------------------------------
    "deconstruct": -0.02,

    # --------------------------------------------------------------------------------------------------------
    # HAND CRAFTING  (successful /craft of an item in USEFUL_EARLY_CRAFTS)
    # Intent: bootstrap. Before anything can be automated the agent has to learn that crafting turns its
    # inventory into buildings and intermediates. This is the very first step of every factory.
    # Why decaying + capped: craft i pays craft_k / (1 + craft_alpha * i) and stops after craft_cap crafts
    # (~2.0 in total). It is used up within the first few dozen steps of an episode, so it can never become the
    # goal itself; once learned it is a constant that no longer steers the policy (greedy evals show 2.03).
    # --------------------------------------------------------------------------------------------------------
    "craft_k": 0.2,
    "craft_alpha": 0.2,
    "craft_cap": 30,

    # --------------------------------------------------------------------------------------------------------
    # WORKING EDGES  (new record of connections between machines that have actually run)
    # Intent: the step between "a machine works" and "the factory works" is connecting machines: a drill
    # feeding a furnace, an inserter feeding an assembler, a steam engine powering it. Production alone is
    # paid too late for exploration to find it, so the connection is paid as soon as it is real.
    #
    # An edge from Edging.py only counts when ALL of these hold (see FactorioEnv._working_edge_count):
    #   1. It touches an EDGE_ANCHOR machine (drill, furnace, assembler, lab, boiler, steam engine, ...).
    #      Pole-to-pole wires, belt chains and pump-to-pipe links on their own never count.
    #   2. Every endpoint that reports a status to us (machines, inserters) has been "working" at least once in
    #      this episode. Poles, belts, pipes and chests report no status and are covered by rule 1.
    #      An idle inserter reports "waiting for source items", an unpowered assembler "no power", so neither
    #      counts until it really does something.
    #   3. Power supply counts once per powered machine, not once per pole that reaches it. More poles around
    #      the same assembler add nothing.
    # Paid as edge_k * (ln(1 + new record) - ln(1 + old record)), only when the record of this episode rises:
    #   - log scale: the first links are worth the most, a hundred more links are worth less than the first few
    #     (spam does not scale)
    #   - record: nothing is ever taken back, and tearing down + rebuilding the same thing pays nothing
    # History: until Dec 2026 any pole-to-assembler link counted, even without a power source. The agent learned
    # to fill the map with unpowered assemblers and poles (~240 edges = ln(241) = 5.5 per episode) while real
    # production fell to almost zero.
    # --------------------------------------------------------------------------------------------------------
    "edge_k": 3.0,

    # --------------------------------------------------------------------------------------------------------
    # WORKING MACHINES  (every step, for every PAID_WORKING machine whose status is "working" right now)
    # Intent: a factory is something that keeps running. This is the dense, steady signal that a built and
    # supplied machine is worth more the longer it runs, and that keeping it supplied (fuel, ore, power) pays.
    # Why it can't be farmed: "working" is the game's own status. A machine stops by itself when its input,
    # fuel or power runs out or its output is full (a drill with nothing in front of it blocks after one item),
    # so the only way to keep collecting is to keep the machine supplied and its output moving.
    # Infrastructure (offshore pump, boiler, steam engine) is excluded, see PAID_WORKING: a lone offshore pump
    # always reports "working". It pays through the machines it ends up powering instead.
    # --------------------------------------------------------------------------------------------------------
    "working_step": 0.02,

    # --------------------------------------------------------------------------------------------------------
    # HAND-FED vs AUTOMATED  (applies to WORKING MACHINES and PRODUCTION)
    # Intent: running a furnace by carrying ore to it is what the agent should grow OUT of. It's still worth
    # something (it's how every factory starts and it teaches what a furnace does), but a quarter of a machine
    # that gets its ingredients from the factory itself.
    # A machine counts as AUTOMATED when (see FactorioEnv._automated_keys / _productive_drills):
    #   - it's a drill whose output ends up in a machine that has worked this episode: dropped straight into it,
    #     or carried there by belts / inserters that have worked. Hand-fuelling it is fine, burner stuff needs
    #     fuel. (Edging has no drill -> drill edges, so a coal drill fuelling another drill isn't seen.) Or
    #   - something feeds it: a functional edge from a drill or an inserter that has worked this episode.
    # Fuel doesn't count as feeding: a furnace with coal from the hand and ore from a drill is automated, one
    # with ore from the hand isn't, whatever its fuel. That includes fuel from a drill: a coal drill dropping into
    # a hand-fed furnace keeps it hand-fed (the coal drill itself counts, its output reached a working machine).
    # Until Dec 2026 EVERY drill counted as automated. In run 20261214_234326_linux 57-61% of the full-rate
    # working reward went to drills that fed no furnace, and the return correlated more with drill-only time
    # (0.67) than with automated products (0.40). A drill on its own is a quarter now, like a hand-fed furnace.
    # Watch for: drills dropping onto a belt to nowhere don't count (the belt has to reach a machine that worked),
    # but two coal drills feeding each other still do, if that ever shows up (drill_linked_steps vs. products).
    # --------------------------------------------------------------------------------------------------------
    "hand_fed_factor": 0.25,

    # --------------------------------------------------------------------------------------------------------
    # FIRSTS  (once per episode: first time a machine type works / a recipe is finished by a machine)
    # Intent: discovery bonuses for each new rung of the tech ladder (burner drill -> furnace -> power ->
    # assembler -> circuits). They are big compared to the dense rewards on purpose: reaching a new stage is
    # rare during exploration and should stand out clearly in the n-step returns.
    # Why it can't be farmed: once per type per episode, and things that already work when the episode starts
    # are part of the baseline (see reset). The offshore pump is excluded for the same reason as above.
    # --------------------------------------------------------------------------------------------------------
    "first_working": {
        "burner-mining-drill": 2.0, "stone-furnace": 2.0, "electric-mining-drill": 3.0,
        "assembling-machine-1": 5.0, "boiler": 1.0, "steam-engine": 3.0, "lab": 5.0,
        # Inserters since Dec 24 2026 (Config.INSERTER_RUNG): they were simply never in this list. In 28 recorded games of
        # run 20261223_190131_linux he placed 210 of them and not one ever moved anything, so to him an inserter was a
        # thing that does nothing. One that moves ANYTHING is much easier to stumble on than the one spot between a
        # furnace and a powered assembler (tools/factory_world.py, untrained: ~1 in 20 games against 0 in 1000), and it
        # shows him what they are for. (5 instead of 2 changed nothing there: one worked in 5% of the games either way)
        "burner-inserter": 2.0, "inserter": 3.0,
    },
    "first_working_default": 1.0,
    "first_product": {"iron-gear-wheel": 2.0, "copper-cable": 2.0, "electronic-circuit": 5.0},
    "first_product_default": 1.0,

    # --------------------------------------------------------------------------------------------------------
    # CHAIN BONUSES  (once per episode each)
    # Intent: bridge the dip at the drill. From scratch the chain is stone -> furnace -> plates -> DRILL -> drill
    # dropping into a furnace, and in run 20261216_024615_linux the middle of it paid less than stopping early:
    # a drill that got built but fed nothing returned 3.5 on average, hand-smelting 7.7 (materials kit). The first
    # automated plates come ~500+ steps in, far beyond what GAMMA 0.995 (~200 steps) sees from the craft.
    #   first_drill_craft  his first successful CRAFT of a burner drill while he has none (what's in the kit
    #                      doesn't count, picking one up isn't crafting, and with the full kit's 50 drills a
    #                      redundant craft at step 1 doesn't pay either)
    #   first_auto_product the first product of an automated machine (hand_fed_factor below), i.e. the drill
    #                      really feeds something. It's the game's own products_finished, nothing structural
    # Same size as the firsts, so they stand out in the n-step returns without beating a running factory
    # (~40 per automated machine per episode).
    # --------------------------------------------------------------------------------------------------------
    "first_drill_craft": 2.0,
    "first_auto_product": 3.0,

    # --------------------------------------------------------------------------------------------------------
    # CONNECTION  (once per episode, the size is Config.CONNECT_PAY, since Dec 27 2026)
    # Intent: the right spot for an inserter pays by itself, like the drill that reaches a furnace does in stage 2, and that
    # one he learned quickly. Before, only what came out of it paid, and that was hardly ever anything: of 95 inserters that
    # stood right in the made up world (tools/factory_world.py) 76 never got anything done. He had stuffed the assembler by
    # hand (then an inserter adds nothing, checked on a real server), the power was gone or the furnace empty. The other 19
    # took 98 steps. So to him the right tile was worth as much as any other: 1 of 317 inserters went there.
    # What counts (_is_connected): an inserter that takes from a furnace and puts into an assembler that has power and a
    # recipe with that furnace's plates in it. Whether it moves anything yet doesn't matter, that pays as always.
    # Why it can't be farmed: once per episode, picking it up and building it again pays nothing, and a saved state knows
    # that it was paid (CARRIED_ONCE). It's no rule and no nudge either: he can still put it anywhere, and he has to find the
    # spot himself. (With Config.CONNECT_ACTION he can also just pick the machine and the side.)
    # --------------------------------------------------------------------------------------------------------

    # --------------------------------------------------------------------------------------------------------
    # PRODUCTION  (every product a machine finished since the last step)
    # Intent: the actual objective. Automated output, valued by how far up the chain it is (a circuit needs
    # cables and plates, a plate only ore), so a longer chain is worth more than many short ones.
    # Why it can't be farmed: counted per machine from the game's products_finished counter (FactorioEnv.
    # _new_production). Switching a recipe can't re-value old output, a rebuilt machine starts from 0, and a
    # failed scan can't pay the same products twice. Refunded ingredients on recipe change are not products.
    # --------------------------------------------------------------------------------------------------------
    "production": {
        "electronic-circuit": 0.5,
        "iron-gear-wheel": 0.15,
        "copper-cable": 0.15,
    },
    "production_default": 0.05,  # plates, bricks, everything else

    # --------------------------------------------------------------------------------------------------------
    # FACTORY PAY  (Config.FACTORY_PAY, since Dec 24 2026)
    # Intent: a factory is there for what comes out at the end, not for a mountain of plates. With flat pay one more
    # drill + furnace was always the better deal than anything new: at the end of run 20261223_190131_linux a
    # typical game made 3262 plates of one metal and 46 of the other, all of stage 3 was 3% of the reward, and the
    # better his plant got the fewer assemblers he built (81% -> 38% of the games).
    #   fade_plates   the n-th automated plate of a kind this episode pays fade / (fade + n) of the usual: all of it at
    #                 first, half at 300, a sixth at 1500. The same goes for the drills and furnaces that make it (most
    #                 of a plate's pay is their working time). Per kind, so the other metal always starts fresh, and
    #                 for hand-fed ones too, or taking the drill away would pay at some point
    #   products      what an assembler makes, instead of "production" above. A gear is worth more than the two plates in
    #                 it now, and a circuit is the best thing he can make
    # Why it can't be farmed: nothing new is paid, products are still counted from the game's products_finished, and hand-
    # fed ones still pay a quarter. That one is exact for assemblers now: what he put in himself is counted (_from_hand),
    # so carrying plates to an assembler that an inserter has fed once doesn't make automated gears any more, for the
    # pay and for stage 3. In numbers for a chain that runs: a drill + furnace earns 0.048 per step at first
    # and 0.008 after 1500 plates, a gear assembler on that one furnace ~0.034, and with circuits every 2.5 plates bring
    # ~1.3 on top of the plates' own pay.
    # production_weighted in the metrics keeps the old values, so runs can still be compared
    # --------------------------------------------------------------------------------------------------------
    "fade_plates": 300,
    "products": {"iron-gear-wheel": 0.3, "copper-cable": 0.15, "electronic-circuit": 1.0},

    # --------------------------------------------------------------------------------------------------------
    # SUPPLY  (Config.SUPPLY, since Dec 30 2026, the story behind it is in docs/next_steps_v3.md)
    # Intent: his factory stands still because he carries everything to it. Two ways out: a burner drill on the coal with a
    # chest behind it, and electric drills in front of the furnaces.
    #   plates from electric drills fade like all the others (fade_plates), but on a count of their own, like a third and a
    #                     fourth metal. In full for good would be the time before the factory pay again, when one more drill
    #                     was always the better deal than anything new, and the better his plant got the fewer assemblers he built
    #   first_electric    the first plate out of an electric drill's furnace,
    #   first_coal_mine   a drill has got coal into a chest,
    #   first_chest_coal  he has taken some out: once per game each
    #   chest_coal        every piece he takes out. A step is worth ~0.05 to him and digging a piece takes one, so it's less than
    #                     what he saves. It fades (fade_chest_coal): he can use ~400 a game, not thousands
    # Why it can't be farmed: nothing goes into a chest by hand (ActionMasking), so whatever comes out was dug by a drill. And a
    # drill that drops into a chest gets no pay for running (_chest_drills): it never stops, so twenty of them would have been
    # worth more than anything else he can do, without a single piece of coal used.
    # --------------------------------------------------------------------------------------------------------
    "first_electric": 4.0,
    "first_coal_mine": 4.0,
    "first_chest_coal": 4.0,
    "chest_coal": 0.02,
    "fade_chest_coal": 300,

    # --------------------------------------------------------------------------------------------------------
    # MILESTONES  (once per episode: first time the agent GAINS an item, i.e. its count in the inventory goes up)
    # Intent: a curriculum through the material chain (ore -> plate -> gear/cable -> circuit). Whether the agent
    # mined, crafted or took the item from a machine doesn't matter; it learned how to get it.
    # Why small and one-time: everything here can be reached by hand, so it must not compete with automation.
    # Why "gained" and not "has": the kit differs per episode (KITS). "Has" paid nothing for items the kit
    # brought, so the same first coal mined was worth 0.25 with one kit and 0 with another, and the network can't
    # see which. Gaining is the same with every kit (the kit's own items were there before the first step).
    # --------------------------------------------------------------------------------------------------------
    "milestones": {
        "iron-ore": 0.25, "copper-ore": 0.25, "coal": 0.25, "stone": 0.25,
        "iron-plate": 0.5, "copper-plate": 0.5,
        "iron-gear-wheel": 1.0, "copper-cable": 1.0,
        "electronic-circuit": 2.5,
    },
    "milestone_default": 0.1,

    # --------------------------------------------------------------------------------------------------------
    # STAGES  (stages.py: 1 gather, 2 automate iron + copper, 3 an assembler with power that runs by itself, 4 green
    # circuits from two assemblers in a row)
    # Intent: the long way from an empty inventory to a factory, cut into four goals he is told about (the stage
    # and the next missing item are in the observation). stage_progress pays the share of a stage's goal he has
    # reached, on every new record: stage_progress[k] in total per stage, e.g. stage 1 is 60% iron for 4 drills
    # (0.067 per plate, 0.02 per ore), 20% stone (0.02 each) and 20% coal (0.04 each). stage_bonus pays once when
    # a stage is finished, i.e. for standing in the next stage's starting state (skill chaining).
    # Sizes: a stage is worth about as much as the two chain bonuses together (5), the later ones more, and all
    # of them (56-60) stay small next to what a running factory pays over an episode (~170 with FACTORY PAY, else ~700).
    # Stage 3's progress pays 8 instead of 4 with FACTORY PAY (stage3_progress): 1.6 for power, 1.6 for the first run, 4
    # for ten items by itself.
    # Why it can't be farmed: every part of a stage (iron, stone, fuel, ...) has its own record that is never
    # taken back (burning the coal or spending the plates on a drill doesn't lower it, and getting them again
    # doesn't pay again), buildings count the same held or built (so pick-up / rebuild changes nothing), and
    # every part is capped at the stage's goal. What a kit brings is the
    # baseline (see reset). Config.STAGE_REWARDS = False switches all of it off.
    # Stage 2 is worth 8 instead of 4 since Dec 21 2026: 0.8 for two drills, 3.6 per metal in four rungs (0.72 for
    # standing at the ore with drill, furnace and fuel, 0.72 for a drill that mines it, 0.72 for the link, 1.44 for
    # the plates, see stages._metal). Before, nothing paid between leaving the iron and a working copper chain.
    #
    # ahead_factor: once ONE metal has stage 2's plates, its automated machines and plates pay half until the other
    # metal has them too, then everything pays in full again.
    # Why: run 20261220_221000_linux learned iron (0% -> 60% of the episodes) and stayed there. Copper was found in
    # 48 episodes and never caught on (4% of the iron episodes, flat for 6M steps), because going for it didn't pay:
    # those episodes earned 6 LESS than the ones that stayed (95% interval -15 .. +3), the iron income he gave up
    # was more than the bonus he got.
    # Why it can't backfire at plate 9: only making plates pays, and that takes him past 10 by itself. Hand-fed
    # smelting isn't touched, he needs it for the second drill.
    # --------------------------------------------------------------------------------------------------------
    "stage_progress": (4.0, 8.0, 4.0, 8.0),
    "stage_bonus": (4.0, 8.0, 8.0, 12.0),
    "stage3_progress": 8.0,  # stage_progress[2] with Config.FACTORY_PAY
    "ahead_factor": 0.5,
}
assert N_STAGES == N_STAGE_SLOTS and len(REWARD["stage_progress"]) == len(REWARD["stage_bonus"]) == N_STAGES

# Crafts that pay the (capped) crafting reward. Nothing that only works with power since Dec 2026: not the power
# items (pole, boiler, steam engine, offshore pump) and not the machines that run on it (electric drill, inserter,
# assembler). No kit can make power yet, and in run 20261216_024615_linux he built 25k poles, 2.5k boilers and 1k
# steam engines that never did anything; crafting them used up the 30 paid crafts and the plates for a drill.
# Put them back once a kit or the curriculum gets to power (power stays the goal, see the power tier).
USEFUL_EARLY_CRAFTS = {
    "stone-furnace", "burner-mining-drill", "burner-inserter", "transport-belt",
    "iron-gear-wheel", "copper-cable", "electronic-circuit",
}
# Until he has a burner drill (holds one, one stands on the map, or he crafted one this episode) only these pay.
# Run 20261216_210505_linux: in 194 stone/empty episodes he smelted 9+ plates (median 32) and 124 had 3+ gears,
# but only 6 crafted a drill. The plates went into ~20 other paid crafts (inserters, belts) first. The drill
# eats a furnace + 3 gears + 3 plates, so those three are the only crafts that point at it
PRE_DRILL_CRAFTS = {"stone-furnace", "iron-gear-wheel", "burner-mining-drill"}
# ... and these pay once stage 3 has started (stages.py): he has a power source then, so what runs on it is useful
# again (they were taken out of USEFUL_EARLY_CRAFTS when no kit could power them)
STAGE3_CRAFTS = {"small-electric-pole", "assembling-machine-1", "inserter", "electric-mining-drill"}
# What MINE gives (REWARD surplus_mine): ore, stone, coal, wood. Hand crafts never make these
MINED_ITEMS = {"wood", "coal", "stone", "iron-ore", "copper-ore"}

# Entities that actually produce/process something (incl. power generation). Used for the working-machines
# metric and as the base of the sets below.
PRODUCTION_ENTITIES = {
    "burner-mining-drill", "electric-mining-drill", "pumpjack",
    "stone-furnace", "steel-furnace",
    "assembling-machine-1", "assembling-machine-2",
    "chemical-plant", "oil-refinery", "lab",
    "boiler", "steam-engine", "offshore-pump",
}

STATUS_WORKING = 1  # defines.entity_status.working (checked live: Factorio 2.0.72)

# Backstop for a walk the game never reports as finished (it always should: arrived / no_path / stuck).
# A walk across the whole 17x17 view takes ~2 steps at TICKS_PER_STEP 50, one to a place by name 3-17 (measured: 24 walks
# over 22-111 tiles, 6-7 tiles per step), so the limit grows with the distance: one more step per WALK_TILES_PER_STEP
MOVE_TIMEOUT_STEPS = 20
WALK_TILES_PER_STEP = 3

# WALKING TO A PLACE BY NAME (Config.WALK_TO_PLACES, since Dec 23 2026): MOVETO with an item goes to the nearest one of it
# (FactorioEnv._walk_places). Getting somewhere used to be ~10 walks to a cell in view, all in the same direction, each one
# decided anew and none of them paid. In a test on 47 maps the saved networks of run 20261221_163551_linux reached an ore
# they were told to go to in 21-32% of the tries, those of run 20261223_004638_linux in 5-18%: they walked back and forth
# between the ore fields instead. With the walk done for it, that same last network finished stage 1 on 8 of 12 maps
# instead of 1. Which place and when is still his decision, the way there isn't any more. It's an option in the sense of
# Sutton, Precup & Singh 1999, handwritten like the planner, and the same for every representation variant (RQ1)
WALK_ORES = ("stone", "coal", "iron-ore", "copper-ore")
WALK_NEAR = 7.0  # tiles to a field's centre: closer and he's there (as for BUILD's drills and stage 2, ActionMasking)

# Walk targets that just came back no_path are masked for a while (ActionMasking, blocked_walks). He can't see
# which tiles are walkable (water isn't in the graph), so he can't learn to avoid a lake, and a failed walk
# changes nothing: same state, same greedy pick, same no_path. Run 20261214_155855_linux: moveto failed 30-52%
# of the time once epsilon was low, and a greedy eval sent 488 walks that ALL failed >_<
# The failed tile and its neighbours (Chebyshev radius WALK_BLOCK_RADIUS, in world tiles so it survives him
# walking elsewhere) stay masked for WALK_BLOCK_STEPS steps; after that the area may have changed (trees mined,
# buildings gone), so he may try again. Each repeat failure blocks the next 3x3, so a lake fills up quickly.
WALK_BLOCK_STEPS = 200    # 10000 ticks at TICKS_PER_STEP 50 (~2.8 min of game time)
WALK_BLOCK_RADIUS = 1

# An assembler whose recipe was just set can't get another one for a while (ActionMasking, locked_recipes).
# Recipes can only be set on assemblers with power at all (ActionMasking.is_powered): before that, recipe
# changes were the free filler action (8.7% of the mostly-greedy actors' steps in run 20261214_234326_linux,
# 14-18% in runs B/C) on assemblers that never had power. The lock is for later, once power exists: every set
# empties the machine (set_recipe takes its contents out), so flipping recipes back and forth on a working
# assembler would undo what was fed into it. It starts with every successful set, the first one too, so a wrong
# first pick sticks for RECIPE_LOCK_STEPS; an assembler that never had a recipe is always free.
RECIPE_LOCK_STEPS = 200   # same ~2.8 min of game time, at most 10 changes per assembler per episode

# A building he placed can't be picked up again for a while (ActionMasking, locked_pickups). Run
# 20261218_025326_linux: ~155 furnace builds and ~128 pick-ups per episode. A build + pick-up pair costs exactly
# what waiting costs (see REWARD deconstruct), so it was a "safe" way to pass the time, and the only way to get
# coal and ore back out of a furnace (TAKE only empties the output). Moving a misplaced drill still works,
# just not right away.
PICKUP_LOCK_STEPS = 100   # 5000 ticks at TICKS_PER_STEP 50 (~83 s of game time)

# Machines that are paid for working: they mine, smelt, craft or research something. Infrastructure
# (offshore pump, boiler, steam engine) is left out so it can't be spammed for a steady income.
PAID_WORKING = PRODUCTION_ENTITIES - {"offshore-pump", "boiler", "steam-engine"}

# An edge has to touch one of these to count as a working edge. The offshore pump is not one: it reports
# "working" as soon as it stands in water, so pump-to-pipe links would be free. Its link to a boiler still
# counts, through the boiler, once the boiler has run.
EDGE_ANCHORS = PRODUCTION_ENTITIES - {"offshore-pump"}

# Automated vs hand-fed (REWARD["hand_fed_factor"]): drills mine their own input, and these feed machines
DRILLS = {"burner-mining-drill", "electric-mining-drill", "pumpjack"}
FEEDERS = DRILLS | {"burner-inserter", "inserter", "long-handed-inserter", "fast-inserter", "stack-inserter",
                    "bulk-inserter"}
WALK_MACHINES = DRILLS | FURNACES | set(ASSEMBLERS) | {POWER_SOURCE, CHEST}  # his own that MOVETO can go to by name
NO_RECIPE = {"", "No Recipe", "None"}

# ---- Telemetry only (task_metrics), none of this is paid. What the reward can't tell apart: WHY drills and
# furnaces stand still, what gets built, what goes into machines.
# Status ids checked live (Factorio 2.0.72): a drill whose output tile is taken reports 34, one off the ore 21,
# a furnace without ore 18; full_output (27) is a furnace whose plates nobody takes.
STATUS_BUCKETS = {STATUS_WORKING: "working", 53: "no_fuel", 34: "blocked", 27: "blocked",
                  18: "no_input", 21: "no_input", 26: "no_input"}
BUCKETS = ("working", "no_fuel", "blocked", "no_input", "other")
# The from-scratch chain, per episode: how much of each item he GAINED (mined, crafted, taken), at which step he
# first gained it, what he crafted, and which automated products came out (iron is the goal, bricks and copper
# are side roads). Fixed column sets so the CSV header stays the same every episode.
GAIN_TRACKED = ("wood", "coal", "stone", "iron-ore", "copper-ore", "iron-plate", "copper-plate", "stone-brick",
                "iron-gear-wheel", "stone-furnace", "burner-mining-drill", "boiler", "electronic-circuit")
FIRST_GAIN_TRACKED = ("stone", "coal", "iron-ore", "iron-plate", "stone-furnace", "burner-mining-drill")
CRAFT_TRACKED = ("stone-furnace", "iron-gear-wheel", "burner-mining-drill", "boiler", "electronic-circuit")
AUTO_PRODUCT_TRACKED = ("iron-plate", "copper-plate", "stone-brick", "iron-gear-wheel", CABLE, CIRCUIT)
CHAIN_EVERY = 10  # steps between two looks at the longest working chain (_chain_depth)
ASSEMBLER_TRACKED = ("iron-gear-wheel", CABLE, CIRCUIT)  # what his assemblers made, hand-fed or not
# The next missing items (stages.py) that get their own goal_steps_ / goal_hits_ columns, the rest as "other"
GOAL_TRACKED = ("stone", "stone-furnace", "coal", "iron-ore", "iron-plate", "copper-ore", "copper-plate",
                "burner-mining-drill")
# Walks to a place by name that get their own walks_to_ column, the rest (assembler, energy interface, ...) as "other"
WALK_TRACKED = WALK_ORES + ("stone-furnace", "burner-mining-drill")
# Buildings whose successful BUILDs are counted one by one (the starter kit + the power chain), the rest as "other"
TRACKED_BUILDS = ("burner-mining-drill", "stone-furnace", "burner-inserter", "transport-belt", "splitter",
                  "small-electric-pole", "assembling-machine-1", "offshore-pump", "boiler", "steam-engine")
# What CONNECT can place (connecting.py), counted the same way next to it
TRACKED_CONNECTS = ("burner-inserter", "inserter", "assembling-machine-1", "small-electric-pole")
SUPPLY_BUILDS = (CHEST, ELECTRIC)  # with Config.SUPPLY these get their own columns too (and stay in "other" as well)


class PatchNode:
    """An ore patch's centre as a graph node: machine type "none" (0), mining target = the ore."""
    def __init__(self, ore_name, x, y):
        self.type = "resource-patch"  # not in MACHINE_NAME_MAP -> 0
        self.x = x
        self.y = y
        self.ore_name = ore_name  # features.to_feature_row turns this into the mining_target feature


class FactorioEnv:
    # What a saved game state brings along (export_state / restore, restarts.py). The rule: whatever decides what
    # still pays, what he sees and what is masked goes on as if there had been no break. Everything else that
    # _reset_episode_state sets starts fresh: counters and telemetry (a restart's row in the metrics only counts what
    # happened in it) and caches. tools/test_restarts.py fails if a new attribute is in none of the lists
    CARRIED = ("milestones", "auto_products_by_recipe", "auto_products_by_machine", "_last_recipe", "first_working",
               "first_products", "max_edges", "successful_crafts", "move_state", "_worked", "drill_crafted",
               "drill_seen", "assembler_made", "chained_circuits", "hand_in", "by_hand_last", "cable_makers",
               "cable_takers", "electric_plates", "chest_coal_out")
    CARRIED_STEPS = ("failed_walks", "failed_places", "recipe_changes", "placed_at")  # {key: step}, moved to the new
    #                                                                                   episode's step 0
    # step or None: "already happened" becomes 0
    CARRIED_ONCE = ("first_auto_product_step", "power_tier_step", "first_inserter_step", "first_connection_step",
                    "first_coal_mine_step", "first_chest_coal_step", "first_electric_step")

    def __init__(self, config, rcon_port=None, actor_id=0):
        """config: the run's Config. rcon_port: this actor's server (default: config.RCON_PORT)."""
        self.cfg = config
        self.actor_id = actor_id
        # 0 = game runs freely; >0 = exactly this many game ticks per agent step (the game is paused in between)
        self.ticks_per_step = int(getattr(config, "TICKS_PER_STEP", 0))

        # The actor's own port (RCON_PORT + actor id), or the configured one when used on its own
        active_port = rcon_port if rcon_port is not None else self.cfg.RCON_PORT

        self.receiver = bridge.Rcon_reciever(
            self.cfg.RCON_HOST,
            self.cfg.RCON_PASSWORD,
            active_port
        )
        self.current_bounds = None
        self.current_patches = []
        self.patch_nodes = []
        self.tree_tiles = set()  # exact tiles with a tree on them (mine mask); updated when one is chopped
        self.ore_tiles = {}      # tile -> what lies there, only with Config.SUPPLY (connecting.py)
        self._reset_episode_state()

    # ------------------------------------------------------------------ episode bookkeeping
    def _reset_episode_state(self):
        self.milestones = set()       # items gained at least once this episode (MILESTONES)
        self._inv_prev = Counter()    # inventory after the last step (summed over stacks)
        self.gained = Counter()       # items gained this episode (see GAIN_TRACKED)
        self.first_gain_step = {}     # item -> step of its first gain
        self.crafts = Counter()       # successful CRAFTs per item
        self.auto_products_by_recipe = Counter()  # automated products per recipe
        self.auto_products_by_machine = Counter()  # ... and per kind of machine that made them (stage 3: assemblers)
        self.metal_done_step = {}          # plate -> the step it reached stage 2's automated plates at
        self.goal_steps = Counter()        # steps he was told to go for this item (GOAL_TRACKED, the rest "other")
        self.goal_hits = Counter()         # ... and really worked on it (_works_on)
        self._step_gains = {}              # what this step added to his inventory
        self.fuel_drill_linked_steps = 0          # working drill-steps of linked drills mining fuel (coal, wood)
        self.production_total = 0.0   # weighted value of everything machines finished this episode
        self._finished = {}           # (machine, x, y) -> last seen products_finished
        self._last_recipe = {}        # (machine, x, y) -> last real recipe seen (an idle furnace reports none)
        self.first_working = set()
        self.first_products = set()
        self.max_edges = 0
        self.successful_crafts = 0
        self.patch_nodes = []
        self.tree_tiles, self.ore_tiles, self._trees = set(), {}, None
        self.reward_breakdown = self._init_reward_breakdown()
        # A move runs over several steps; while it's active, new moves are masked (see ActionMasking).
        # Its end comes from the game (/char_info "walk", see WALKING in control.lua); the timer is only a backstop
        self.move_state = {'active': False, 'target': (0.0, 0.0), 'timer': 0}
        self.failed_walks = {}        # (tile x, tile y) -> self.steps when a walk there came back no_path
        self.recipe_changes = {}      # (assembler x, y as scan_entities reports it) -> self.steps of its last recipe set
        self.placed_at = {}           # (name, x, y) of his buildings in the scan -> the step it first showed up

        self._placeable_key = None    # cache key / result of the game's own placement check
        self._placeable = None
        self._connect = {}            # what CONNECT could do when he decided (connecting.spots), {} = nothing
        self.placeable_fallbacks = 0  # times the exact build check failed and the rough mask was used

        # Graph cache (functional hypergraph is only rebuilt when the set of buildings changes)
        self._current_edge_count = 0   # structural functional edges (old metric, kept for comparison)
        self._functional_edges = []    # edges of the last graph rebuild (Edging.py)
        self._last_signature = None

        # Which machines have run in this episode (for the working-edge reward)
        self._worked = set()           # (name, x, y) seen with status "working" at least once
        self._reports_status = set()   # (name, x, y) of entities in the last scan that report a status at all
        if hasattr(self, "_last_H_func"):
            del self._last_H_func
        self.graph_rebuilds = 0

        # Unshaped task metrics for evaluation / RQ1 comparisons
        self.steps = 0
        self.failed_actions = 0
        self.working_sum = 0
        self.producing_sum = 0
        self.automated_sum = 0         # working machine-steps of automated machines (see hand_fed_factor)
        self.hand_fed_sum = 0          # ... and of hand-fed ones
        self.raw_products = 0
        self.automated_products = 0
        self.actions_by_type = Counter()
        self.failures_by_type = Counter()
        self.failure_reasons = Counter()
        # Telemetry (see STATUS_BUCKETS / TRACKED_BUILDS)
        self.status_steps = Counter()      # ("drill" | "furnace", bucket) -> machine-steps
        self.drill_linked_steps = 0        # working drill-steps where the drill drops into something (edge)
        self.drill_unlinked_steps = 0      # ... and where it drops onto the ground / a full chest of nothing
        self.builds = Counter()            # successful BUILDs per building, the ones CONNECT did included
        self.connects = Counter()          # ... and only those
        self.connect_steps = 0             # steps he could have connected something in
        self.inserts = Counter()           # successful INSERT_INTOs: "fuel" / "ore" / "other"
        self.assembler_powered_steps = 0   # steps with at least one powered assembler
        self.generator_working_steps = 0   # steps with at least one working steam engine
        self.first_auto_product_step = None
        self.drill_crafted = False         # first_drill_craft paid this episode
        self.drill_seen = False            # had a burner drill this episode (see PRE_DRILL_CRAFTS), stays True
        self.stages = StageTracker(4 if getattr(self.cfg, "STAGE4", False) else 3,  # how far he is (stages.py)
                                   getattr(self.cfg, "INSERTER_RUNG", False), self._supply())
        self.assembler_made = Counter()    # items his assemblers made this episode, hand-fed or not
        self.chained_circuits = 0          # circuits from an assembler that gets its cable from another one (stage 4)
        self.hand_in = {}                  # assembler -> {item: put in by hand and not used up yet} (_from_hand)
        self.by_hand_last = set()          # assemblers whose latest products came out of that (REWARD FACTORY PAY)
        self.cable_makers = set()          # assemblers that have finished copper cable
        self.cable_takers = set()          # ... and those that have got cable from another one (_note_cables)
        self._keep = {}                    # plate -> what's left of its pay this step (REWARD FACTORY PAY)
        self._keep_electric = {}           # ... for the ones from electric drills (REWARD SUPPLY)
        self._electric = set()             # his electric drills that have run and the furnaces they feed, this step
        self.electric_plates = Counter()   # automated plates out of those, per kind
        self.first_electric_step = None    # the step of the first one
        self.chest_coal_out = 0            # pieces of coal he took out of chests
        self.first_coal_mine_step = None   # the step a drill first got coal into a chest
        self.first_chest_coal_step = None  # ... and the step he first took some out
        self._took_from_chest = False      # was this step's TAKE one from a chest?
        self.supply_builds = Counter()     # SUPPLY_BUILDS he has built, with CONNECT or without
        self.chain_depth = 0               # most machines in a row that worked together, telemetry (_chain_depth)
        self.first_inserter_step = None    # the step an inserter of his first moved something
        self.first_connection_step = None  # ... and the step one first stood right (REWARD CONNECTION), also if that pays nothing
        self.power_tier_step = None        # the step stage 3 started at: he got the energy interface (once)
        self.research_changed = False      # the actor loop asks /scan_research again (train_dqn.run_episode)
        self.pre_drill_crafts = 0          # crafts that didn't pay because he had no drill yet
        self.surplus_mines = 0             # MINEs that paid surplus_mine
        self.failed_places = {}            # name -> the step a walk there came back no_path (_walk_places)
        self.walks_to = Counter()          # MOVETOs that set off: "cell" = to a cell in view, else the name of the place
        self.walks_to_failed = 0           # walks by name that ended in no_path / stuck / the timeout
        self.walks_to_steps = 0            # steps he was on his way to a place by name
        self.ore_walks = [0, 0]            # his own walks to an ore by name while told to get one, how many to that one
        self.random_step = False           # was the action of this step a random one? (set by train_dqn.run_episode)
        self.deconstructs = Counter()      # picked-up buildings (TRACKED_BUILDS, the rest as "other")

        # How far up the ladder of restarts.py he got (RUNGS): where the episode started, the best rung so far, and the
        # step each new one was reached at. The _base ones: automated products and milestones a saved state brought
        # along, which its row in the metrics leaves out
        self.start_level = 0
        self.level = 0
        self.level_steps = {}
        self._recipe_base = Counter()
        self._machine_base = Counter()
        self._milestone_base = 0
        self._supply_base = 0, 0  # electric plates and chest coal

        # Game time per agent step
        self._last_tick = None
        self.tick_deltas = []

    def _init_reward_breakdown(self):
        """Per reward part: sum and count this episode (the dashboard's reward breakdown)."""
        return {
            "failed_action": {"sum": 0.0, "count": 0},
            "idle_wait": {"sum": 0.0, "count": 0},
            "surplus_mine": {"sum": 0.0, "count": 0},
            "deconstruct": {"sum": 0.0, "count": 0},
            "chain_bonus": {"sum": 0.0, "count": 0},
            "connection": {"sum": 0.0, "count": 0},
            "crafting_reward": {"sum": 0.0, "count": 0},
            "edge_record": {"sum": 0.0, "count": 0},
            "working_reward": {"sum": 0.0, "count": 0},
            "first_reward": {"sum": 0.0, "count": 0},
            "production_reward": {"sum": 0.0, "count": 0},
            "milestone_reward": {"sum": 0.0, "count": 0},
            "stage_progress": {"sum": 0.0, "count": 0},
            "stage_bonus": {"sum": 0.0, "count": 0},
            **({"supply": {"sum": 0.0, "count": 0}} if self._supply() else {}),
        }

    def _supply(self):
        """Config.SUPPLY: coal out of chests, electric drills in front of furnaces, and he can walk to a tree by name."""
        return bool(getattr(self.cfg, "SUPPLY", False))

    def _add(self, key, value, count=1):
        self.reward_breakdown[key]["sum"] += value
        self.reward_breakdown[key]["count"] += count
        return value

    # ------------------------------------------------------------------ reset
    def reset(self, kit="empty"):
        """
        Fresh character on the loaded map with starting kit KITS[kit] (default: an empty inventory, see stages.py),
        patches detected once, first observation.
        Everything that already exists at the start (machines working, items in the inventory) becomes the
        baseline, so only NEW progress is paid. Returns the observation, or None if the server didn't answer.
        """
        self.kit = kit
        self._reset_episode_state()

        try:
            self.receiver.connect()
            print("RCON Connected.")
            self.receiver.reset(kit)
            time.sleep(5.0)  # give the world a moment after /reset
            self.receiver.set_tick_mode(self.ticks_per_step)

            self._scan_resources()
            time.sleep(2.0)

            obs = self.get_observation()
            self._last_obs = obs
            self._record_tick()

            # Baselines: only NEW progress is paid
            self._note_placed(baseline=True)
            self._new_production()
            self.first_working = self._working_types()
            self.first_products = {e.get('recipe_name') for e in self._last_raw_entities
                                   if self._int(e.get('products_finished')) > 0}
            self.max_edges = self._working_edge_count()
            # the kit: only gains after this are milestones (None = no real reply yet, the next one is the baseline)
            self._inv_prev = self._inventory_counts() if "tick" in self._last_raw_player else None
            # ... and what the kit already covers of the stages (nothing with the empty kit)
            if "tick" in self._last_raw_player:
                self.stages.update(self._stage_state(self._automated_keys()), 0)
                self._open_power_tier()  # a kit that already covers stage 2 (none does today)
            self.start_level = self.level = self._level_now()
            self._write_task(obs)

            return obs
        except Exception as e:
            print(f"Connection failed: {e}")
            return None

    def _scan_resources(self):
        """Ore patches and trees. Resources don't move, so they're scanned once per episode."""
        raw_ores = self.receiver.scan_ore()
        if raw_ores:
            # Trees: exact tiles for the mine mask (a forest's convex hull is mostly empty ground)
            self.tree_tiles = {
                (math.floor(float(o['x'])), math.floor(float(o['y'])))
                for o in raw_ores
                if o.get('type') == 'tree' or 'tree' in str(o.get('name', ''))
            }
            if self._supply():
                self.ore_tiles = {(math.floor(float(o['x'])), math.floor(float(o['y']))): o['name'] for o in raw_ores
                                  if o.get('type') != 'tree'}
            detector = OrePatchDetector(raw_ores)
            patches = detector.process_patches()

            for p in patches:
                center = p['center']
                self.patch_nodes.append(
                    PatchNode(p['ore_type'], center[0], center[1])
                )

            print(f"[actor {self.actor_id}] Processed {len(raw_ores)} ore entities into {len(self.patch_nodes)} patch centers.")
            self.current_patches = patches

    # saved game states (restarts.py)
    def export_state(self):
        """
        What has to go along with a save of the game (Actor.save_game) so that another episode can go on from it:
        everything the game itself doesn't know, i.e. what has been paid and what is locked. See CARRIED.
        """
        return {
            "kit": self.kit,
            "level": self.level,
            "stages": self.stages.export(),
            "carried": {k: copy.deepcopy(getattr(self, k)) for k in self.CARRIED},
            "steps": {k: {key: s - self.steps for key, s in getattr(self, k).items()} for k in self.CARRIED_STEPS},
            "once": [k for k in self.CARRIED_ONCE if getattr(self, k) is not None],
            "metal_done": sorted(self.metal_done_step),
        }

    def restore(self, saved):
        """
        Like reset(), but the server has loaded a saved game state (Actor.load_game) and `saved` is the export_state()
        that belongs to it. No /reset (his character, buildings and research are in the save) and no new baselines:
        what paid before the save doesn't pay again, what didn't still does. Checked on a real server: the same actions
        pay the same step by step as without the break, and he sees the same (only the energy interface shows up in the
        inventory one step earlier if the save is from the step that finished stage 2).
        Returns the observation, or None if that save can't be played.
        """
        self.kit = saved["kit"]
        self._reset_episode_state()
        for k, v in saved["carried"].items():
            setattr(self, k, copy.deepcopy(v))
        for k, v in saved["steps"].items():
            setattr(self, k, dict(v))
        for k in saved["once"]:
            setattr(self, k, 0)
        if self.move_state.get('active') and self.move_state.get('place'):  # saved on the way: it counts in this row too
            self.walks_to[self.move_state['place']] += 1
        self.metal_done_step = {plate: 0 for plate in saved["metal_done"]}
        self._recipe_base = Counter(self.auto_products_by_recipe)
        self._machine_base = Counter(self.auto_products_by_machine)
        self._milestone_base = len(self.milestones)
        self._supply_base = sum(self.electric_plates.values()), self.chest_coal_out
        self.stages.restore(saved["stages"])

        try:
            self.receiver.connect()
            self.receiver.set_tick_mode(self.ticks_per_step)
            self._scan_resources()
            obs = self.get_observation()
            self._last_obs = obs
            if "tick" not in self._last_raw_player:
                raise RuntimeError("no character in the saved game")
            self._record_tick()
            self._note_placed(baseline=True)
            self._new_production()  # only notes the products_finished counters, nothing is paid
            if self.first_connection_step is None and self._is_connected():
                self.first_connection_step = 0  # a save from before Dec 27 2026 doesn't say so, but it stood there already
            self._inv_prev = self._inventory_counts()
            self.stages.update(self._stage_state(self._automated_keys()), 0)
            self.start_level = self.level = saved["level"]
            self._write_task(obs)
            return obs
        except Exception as e:
            print(f"[actor {self.actor_id}] Couldn't go on from the saved game state: {e}")
            return None

    def close(self):
        self.receiver.disconnect()

    def mask_kwargs(self, available_items):
        """Everything ActionMasking.get_action_masks needs for the current state (training and eval alike)."""
        player = self._last_raw_player
        # char_info lists one entry per STACK: sum them ({name: count} kept only the last stack)
        inventory = Counter()
        for i in player.get('inventory', []):
            inventory[i.get('name')] += i.get('count', 0)
        placeable = self._get_placeable(inventory)
        connect = self._connect_spots(inventory, placeable)
        self._connect = connect or {}
        return dict(
            entities=self._last_raw_entities,
            player_info=player,
            inventory=dict(inventory),
            available_items=available_items,
            bounds=self.current_bounds,
            patches=self.current_patches,
            move_state=self.move_state,
            blocked_walks=self._blocked_walks(),
            locked_recipes=self._locked_recipes(),
            locked_pickups=self._locked_pickups(),
            tree_tiles=self.tree_tiles,
            placeable=placeable,
            # stage 3 opens what runs on power, and inserters and belts with it (stages.LOCKED_UNTIL_STAGE3)
            power_tier=self.stages.stage >= POWER_STAGE,
            walk_places=self._walk_places(),
            connect=connect,
            chest_tiles=connecting.coal_drops(self._last_raw_entities, self.ore_tiles) if self._supply() else None,
        )

    def _connect_spots(self, inventory, placeable):
        """What CONNECT can do right now (connecting.spots), nothing before stage 3. None: this run doesn't have it."""
        if not getattr(self.cfg, "CONNECT_ACTION", False):
            return None
        if self.stages.stage < POWER_STAGE or placeable is None or not self.current_bounds:
            return {}
        return connecting.spots(self._last_raw_entities, inventory, self.current_bounds, placeable, self.tree_tiles,
                                self.ore_tiles if self._supply() else None)

    def _walk_places(self):
        """
        The places a MOVETO can go to by name right now: {item id: (x, y)}, "the nearest X". Three kinds:
          an ore      its nearest field's centre, unless he's there already (WALK_NEAR)
          a machine   of the ones that need him most (_need) the nearest. Not if one of those is in view: feeding and
                      emptying work on everything in view, so he doesn't have to go anywhere for that
          "wood"      the nearest tree, if none is in view (Config.SUPPLY, from stage 3 on: chests and poles are made of it)
        Nothing he hasn't got in his observation anyway: every field and every building is a node, with its coordinates.
        Names he just found no way to are left out for a while (WALK_BLOCK_STEPS), like the cells in _blocked_walks.
        """
        pos = self._last_raw_player.get('pos') if getattr(self.cfg, "WALK_TO_PLACES", False) else None
        if not pos or not self.current_bounds:
            return {}
        px, py = float(pos.get('x', 0)), float(pos.get('y', 0))
        far = lambda p: math.hypot(p[0] - px, p[1] - py)
        self.failed_places = {n: s for n, s in self.failed_places.items() if self.steps - s < WALK_BLOCK_STEPS}

        found = {}
        for ore in WALK_ORES:
            fields = [(float(p['center'][0]), float(p['center'][1])) for p in self.current_patches or []
                      if p['ore_type'] == ore]
            if fields and far(min(fields, key=far)) > WALK_NEAR:
                found[ore] = min(fields, key=far)
        machines = {}
        for e in self._last_raw_entities:
            if e.get('machine_name') in WALK_MACHINES:
                machines.setdefault(e['machine_name'], []).append(e)
        min_x, _, min_y, _ = self.current_bounds
        for name, all_of_it in machines.items():
            most = max(self._need(e) for e in all_of_it)
            spots = [(float(e['x']), float(e['y'])) for e in all_of_it if self._need(e) == most]
            if not any(min_x <= x < min_x + GRID and min_y <= y < min_y + GRID for x, y in spots):
                found[name] = min(spots, key=far)
        if self._supply() and self.stages.stage >= POWER_STAGE and self.tree_tiles:
            if self._trees is None or len(self._trees) != len(self.tree_tiles):
                self._trees = np.array(sorted(self.tree_tiles))
            away = self._trees - (min_x, min_y)
            if not ((away >= 0) & (away < GRID)).all(axis=1).any():
                x, y = self._trees[np.hypot(self._trees[:, 0] + 0.5 - px, self._trees[:, 1] + 0.5 - py).argmin()]
                found["wood"] = (x + 0.5, y + 0.5)
        return {ITEM_MAP[n]: xy for n, xy in found.items() if ITEM_MAP.get(n, 0) and n not in self.failed_places}

    def _need(self, e):
        """
        How much this machine of his waits for him. 2: a furnace with finished plates. 1: a furnace with ore in it, a burner
        drill that is dry or blocked, a chest with a bit of coal in it. 0: nothing to do there. The plates come first because
        he leaves ~20-80 furnaces per game behind, many with a bit of ore and no coal: those would hide the one he needs or send
        him to a wrong one (a third of the time in late recorded games)
        """
        name = e.get('machine_name')
        if name in FURNACES:
            return 2 if self._int(e.get('output_count')) > 0 else int(self._int(e.get('input_count')) > 0)
        if name == "burner-mining-drill":
            return int(self._int(e.get('fuel_count')) == 0
                       or STATUS_BUCKETS.get(self._int(e.get('status'))) == "blocked")
        if name == CHEST:
            return int(e.get('output_item') == "coal" and self._int(e.get('output_count')) >= CHEST_COAL)
        return 0

    def _blocked_walks(self):
        """World tiles a MOVETO may not target right now (see WALK_BLOCK_STEPS)."""
        # Forget the old ones first, so the dict stays small over a 2000-step episode
        self.failed_walks = {t: s for t, s in self.failed_walks.items() if self.steps - s < WALK_BLOCK_STEPS}
        r = WALK_BLOCK_RADIUS
        return {(x + dx, y + dy) for (x, y) in self.failed_walks
                for dx in range(-r, r + 1) for dy in range(-r, r + 1)}

    def _note_placed(self, baseline=False):
        """
        Remembers when each building first showed up in the scan (PICKUP_LOCK_STEPS), and forgets the ones that
        are gone, so a rebuild on the same tile is a new building. baseline: what stands at reset is never locked.
        """
        keys = {self._entity_key(e.get('machine_name'), e.get('x'), e.get('y')) for e in self._last_raw_entities}
        self.placed_at = {k: s for k, s in self.placed_at.items() if k in keys}
        for k in keys - set(self.placed_at):
            self.placed_at[k] = -PICKUP_LOCK_STEPS if baseline else self.steps

    def _locked_pickups(self):
        """(x, y) of buildings placed too recently to be picked up again (see PICKUP_LOCK_STEPS)."""
        return {(k[1], k[2]) for k, s in self.placed_at.items() if self.steps - s < PICKUP_LOCK_STEPS}

    def _locked_recipes(self):
        """Assembler positions whose recipe may not change right now (see RECIPE_LOCK_STEPS)."""
        self.recipe_changes = {p: s for p, s in self.recipe_changes.items() if self.steps - s < RECIPE_LOCK_STEPS}
        return set(self.recipe_changes)

    def _recipe_target(self, tile_x, tile_y):
        """
        The assembler a /c_recipe on this tile hits (control.lua takes the one covering the whole tile), as its
        (x, y) from scan_entities, so it matches what ActionMasking sees. None if there is none in the scan.
        """
        cx, cy = tile_x + 0.5, tile_y + 0.5
        for e in self._last_raw_entities:
            if e.get('machine_name', e.get('name', '')) not in RECIPE_MACHINES:
                continue
            # Assemblers are 3x3 around their centre: the tile centre lies inside if it's within 1.5 both ways
            if abs(e['x'] - cx) <= 1.5 and abs(e['y'] - cy) <= 1.5:
                return (e['x'], e['y'])
        return None

    def _assembler_key(self, target):
        """(name, x, y) of the assembler at _recipe_target's (x, y), None for None."""
        return next((self._entity_key(e.get('machine_name'), e.get('x'), e.get('y')) for e in self._last_raw_entities
                     if e.get('machine_name') in RECIPE_MACHINES and (e.get('x'), e.get('y')) == target), None)

    def _emptied(self, key):
        """An assembler was picked up: nothing in it any more, by hand or not."""
        self.hand_in.pop(key, None)
        self.by_hand_last.discard(key)
        self.cable_takers.discard(key)

    def _what_is_left(self):
        """
        Once per step, before the products are counted: of what he has put into an assembler there can't be more left than what is
        in it (waiting, in the craft that runs, and in the ones that just finished). That only matters after a new recipe: the
        game gives him back what that has no use for, and the rest stays inside, iron plates from gears to circuits for example.
        Until Dec 30 2026 all of it was forgotten then, and what he had carried there himself counted as the factory's.
        """
        for e in self._last_raw_entities if self.hand_in else ():
            key = self._entity_key(e.get('machine_name'), e.get('x'), e.get('y'))
            stock = self.hand_in.get(key)
            if not stock:
                continue
            need, inside = RECIPES.get(e.get('recipe_name'), {}), e.get('input_items') or {}
            crafts = (max(0, self._int(e.get('products_finished')) - self._finished.get(key, 0))
                      + (str(e.get('is_crafting')).lower() == "true"))
            for item in stock:
                stock[item] = min(stock[item], self._int(inside.get(item)) + need.get(item, 0) * crafts)

    def _get_placeable(self, inventory):
        """
        Asks the game where each building in the inventory fits in the current view (whole footprint, trees,
        water, cliffs, the character itself). Only asked again when something relevant changed.
        None -> the masks fall back to the centre-tile check.
        """
        ids = tuple(sorted(ITEM_MAP[n] for n, c in inventory.items()
                           if c > 0 and n in MACHINE_NAME_MAP and ITEM_MAP.get(n, 0) > 0))
        pos = self._last_raw_player.get('pos', {})
        key = (self.current_bounds, ids, self._last_signature, len(self.tree_tiles), pos.get('x'), pos.get('y'))
        if key != self._placeable_key:
            try:
                self._placeable = self.receiver.placeable(self.current_bounds[0], self.current_bounds[2], ids)
                self._placeable_key = key
            except Exception as e:
                self.placeable_fallbacks += 1
                print(f"[actor {self.actor_id}] /placeable failed ({e}); using the centre-tile build mask")
                return None
        return self._placeable

    # ------------------------------------------------------------------ observation
    @staticmethod
    def _structure_signature(raw_entities):
        """What the functional hypergraph depends on: which buildings exist, where, facing where."""
        return tuple(sorted(
            (e.get('machine_name', ''), round(float(e.get('x', 0)), 2), round(float(e.get('y', 0)), 2),
             str(e.get('rotation')))
            for e in raw_entities
        ))

    def get_observation(self, scan_entities=True, char_info=True):
        """(node features, incidence matrix) of the current state. scan_/char_info=False reuse the last scan."""
        if scan_entities or not hasattr(self, '_last_raw_entities'):
            raw_entities = self.receiver.scan_entities()
            self._last_raw_entities = raw_entities
            self._note_working(raw_entities)
        else:
            raw_entities = self._last_raw_entities

        if char_info or not hasattr(self, '_last_raw_player'):
            raw_player = self.receiver.char_info()
            self._last_raw_player = raw_player
        else:
            raw_player = self._last_raw_player

        # Node features carry status/energy/recipe, so they're rebuilt every step
        machine_entities = [parse_entity(e['machine_name'], e) for e in raw_entities]
        all_entities = machine_entities + self.patch_nodes

        self.current_bounds = compute_bounds(all_entities, char_info=raw_player)
        player_info = map_items(raw_player, self.current_bounds)

        features = transform_entities(all_entities, bounds=self.current_bounds)
        node_features = preprocess_features_for_gnn(features, player_info=player_info)
        total_nodes = node_features.shape[0]

        # Grid hypergraph: 10x10-tile squares, player included
        p_pos = raw_player.get('pos', {'x': 0, 'y': 0})
        player_ent = Entity('player', math.floor(p_pos.get('x', 0)), math.floor(p_pos.get('y', 0)))

        grid_entities = all_entities + [player_ent]
        H_grid = create_grid_hypergraph(grid_entities, grid_size=10)

        # Functional hypergraph: only rebuilt when the buildings changed (the edge search is the expensive part)
        signature = self._structure_signature(raw_entities)
        if (signature != self._last_signature or not hasattr(self, '_last_H_func')
                or self._last_H_func.shape[0] != total_nodes):
            functional_edges = Edging.translateEntitesToEdges(self.receiver, raw_entities=raw_entities, supply=self._supply())
            self._functional_edges = functional_edges or []
            self._current_edge_count = self._count_functional_edges(self._functional_edges)

            # No zero row concatenation (dont ask lol)
            # total_nodes includes the player and patch nodes, so the rows already line up with H_grid
            H_func = create_functional_hypergraph(raw_entities, functional_edges, total_nodes=total_nodes)
            self._last_H_func = H_func
            self._last_signature = signature
            self.graph_rebuilds += 1
        else:
            H_func = self._last_H_func

        if H_grid.shape[0] != H_func.shape[0]:
            # Shouldn't happen anymore (see above), but if it does it's loud instead of a crash
            print(f"Shape Mismatch! Grid: {H_grid.shape}, Func: {H_func.shape}")
            if H_grid.shape[0] > H_func.shape[0]:
                padding = torch.zeros((H_grid.shape[0] - H_func.shape[0], H_func.shape[1]))
                H_func = torch.cat([H_func, padding], dim=0)

        # RQ1 (Config.RELATIONS): this only decides what the network sees. Both are always built, because the rewards, the
        # restarts and the metrics go by self._functional_edges
        H = pick_relations(H_grid, H_func, getattr(self.cfg, "RELATIONS", "both"))

        return node_features, H

    @staticmethod
    def _count_functional_edges(edges):
        """
        Edges that touch at least one production entity (drill, furnace, assembler, ...).
        Pole-to-pole wires and pure belt/pipe/splitter/inserter chains don't count until they
        connect to something that produces.
        """
        count = 0
        for e in edges:
            if e.get('relation_type') == 'power_wire':
                continue
            if e.get('from_name', '') in PRODUCTION_ENTITIES or e.get('to_name', '') in PRODUCTION_ENTITIES:
                count += 1
        return count

    @staticmethod
    def _entity_key(name, x, y):
        return (name or '', x, y)

    def _inventory_counts(self):
        """{item: count} of the player's inventory (char_info lists one entry per STACK, so they're summed)."""
        counts = Counter()
        for i in self._last_raw_player.get("inventory", []):
            counts[i.get("name", "unknown")] += i.get("count", 0)
        return counts

    def _note_working(self, raw_entities):
        """Remembers every entity seen working in this episode (called after each entity scan)."""
        self._reports_status = set()
        for e in raw_entities or []:
            if 'status' not in e:      # poles, belts, pipes, chests: the scan reports no status for them
                continue
            key = self._entity_key(e.get('machine_name'), e.get('x'), e.get('y'))
            self._reports_status.add(key)
            if self._int(e.get('status')) == STATUS_WORKING:
                self._worked.add(key)

    def _working_edge_count(self):
        """
        Functional edges that have done something (the WORKING EDGES reward, see REWARD["edge_k"]):
          1. the edge touches an EDGE_ANCHOR machine (pole wires, belt chains, pump-to-pipe never count),
          2. every endpoint that reports a status has been "working" at least once this episode,
          3. power supply counts once per powered machine, however many poles reach it.
        Recomputed every step from the cached edges, because machines start working without the layout changing.
        """
        counted = set()
        for e in self._functional_edges:
            relation = e.get('relation_type')
            if relation == 'power_wire':
                continue
            a = self._entity_key(e.get('from_name'), e.get('from_x'), e.get('from_y'))
            b = self._entity_key(e.get('to_name'), e.get('to_x'), e.get('to_y'))
            if a[0] not in EDGE_ANCHORS and b[0] not in EDGE_ANCHORS:
                continue
            if any(k in self._reports_status and k not in self._worked for k in (a, b)):
                continue
            counted.add(('power', b) if relation == 'power_supply' else (a, b))
        return len(counted)

    def _automated_keys(self):
        """
        (name, x, y) of machines that get their ingredients from the factory: something feeds them through a
        functional edge, and that something is a drill or an inserter that has worked this episode. Plus the
        drills whose output ends up somewhere useful (_productive_drills). See REWARD["hand_fed_factor"].
        """
        fuel_drills = self._fuel_drills()
        side_drills = self._side_road_drills()
        edges = []
        incoming = {}  # key -> keys with an edge into it
        for e in self._functional_edges:
            if e.get('relation_type'):  # power edges: power isn't an ingredient
                continue
            src = self._entity_key(e.get('from_name'), e.get('from_x'), e.get('from_y'))
            dst = self._entity_key(e.get('to_name'), e.get('to_x'), e.get('to_y'))
            edges.append((src, dst))
            incoming.setdefault(dst, []).append(src)
        fuel_only = {}
        fuel_chests = {self._entity_key(CHEST, e.get('x'), e.get('y')) for e in self._last_raw_entities
                       if e.get('machine_name') == CHEST and (not e.get('output_item') or e.get('output_item') in FUEL_ITEMS)}
        fed = set()
        for src, dst in edges:
            if src[0] not in FEEDERS or src not in self._worked or src in fuel_drills or src in side_drills:
                # fuel isn't feeding, and a drill on stone feeds nothing that counts (LOCKED_ORES)
                continue
            if src[0] not in DRILLS:
                if src not in fuel_only:
                    fuel_only[src] = self._carries_only_fuel(src, incoming, fuel_drills, fuel_chests)
                if fuel_only[src]:  # an inserter at the end of a coal drill's belt: still just fuel
                    continue
            fed.add(dst)
        return fed | self._productive_drills()

    @staticmethod
    def _carries_only_fuel(feeder, incoming, fuel_drills, fuel_chests=()):
        """
        Does everything that reaches this inserter (back through belts, chests, other inserters) start at a fuel
        drill? Origins are machines (drills, furnaces, ...) and anything with nothing feeding it (a chest, a belt
        filled by hand): one origin that isn't a fuel drill, or no origin at all, and it counts as feeding.
        fuel_chests: the ones with fuel in them (or nothing). Their drill can be gone, it's still only fuel.
        """
        seen, stack, any_fuel = {feeder}, [feeder], False
        while stack:
            node = stack.pop()
            sources = incoming.get(node, [])
            if node != feeder and (node[0] in PRODUCTION_ENTITIES or not sources):
                if node not in fuel_drills and node not in fuel_chests:
                    return False
                any_fuel = True
                continue
            for s in sources:
                if s not in seen:
                    seen.add(s)
                    stack.append(s)
        return any_fuel

    def _item_edges(self):
        """{machine: [what feeds it]} of the functional edges that carry items (power isn't one)."""
        incoming = {}
        for e in self._functional_edges:
            if not e.get('relation_type'):
                incoming.setdefault(self._entity_key(e.get('to_name'), e.get('to_x'), e.get('to_y')), []).append(
                    self._entity_key(e.get('from_name'), e.get('from_x'), e.get('from_y')))
        return incoming

    def _is_connected(self):
        """
        Does an inserter stand between a furnace and an assembler with power that needs its plates (REWARD CONNECTION)?
        A furnace that has never smelted anything doesn't say yet what it's for, so it doesn't count.
        """
        needs = {self._entity_key(e.get('machine_name'), e.get('x'), e.get('y')): RECIPES.get(e.get('recipe_name'), {})
                 for e in self._last_raw_entities if e.get('machine_name') in ASSEMBLERS and is_powered(e)}
        if not any(needs.values()):
            return False
        plates = {self._entity_key(e.get('machine_name'), e.get('x'), e.get('y')): self._machine_plate(e)
                  for e in self._last_raw_entities if e.get('machine_name') in FURNACES}
        incoming = self._item_edges()
        return any(plates.get(source) in need for assembler, need in needs.items()
                   for feeder in incoming.get(assembler, ()) if feeder[0] in INSERTERS
                   for source in incoming.get(feeder, ()))

    def _sources(self, machine, incoming):
        """
        The machines whose items reach this one by themselves: drills dropping into it, and whatever is at the other end of
        inserters that have worked, through belts and chests in between. Hands don't count.
        """
        found, seen, stack = set(), {machine}, list(incoming.get(machine, ()))
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            if k[0] in PRODUCTION_ENTITIES:
                if k in self._worked:
                    found.add(k)
            elif k[0] not in FEEDERS or k in self._worked:  # a belt or a chest, or an inserter that has moved something
                stack.extend(incoming.get(k, ()))
        return found

    def _fed_with_cables(self):
        """
        Stage 4's link: (name, x, y) of his assemblers that make green circuits and are connected to another one that has
        made copper cable, through an inserter that has worked. Whether cable has come over is up to _note_cables.
        """
        if not self.cable_makers:
            return set()
        recipes = {self._entity_key(e.get('machine_name'), e.get('x'), e.get('y')): e.get('recipe_name')
                   for e in self._last_raw_entities if e.get('machine_name') in ASSEMBLERS}
        makers = {k for k, r in recipes.items() if r == CABLE and k in self.cable_makers}
        if not makers or CIRCUIT not in recipes.values():
            return set()
        incoming = self._item_edges()
        return {k for k, r in recipes.items() if r == CIRCUIT and makers & self._sources(k, incoming)}

    def _note_cables(self):
        """
        Which circuit assemblers have got cable from the one next door: connected (_fed_with_cables), and there is cable in
        it that he hasn't put in himself. Once is enough, until he changes its recipe or picks it up.
        """
        linked = self._fed_with_cables()
        for e in self._last_raw_entities if linked - self.cable_takers else ():
            key = self._entity_key(e.get('machine_name'), e.get('x'), e.get('y'))
            if key in linked and (self._int((e.get('input_items') or {}).get(CABLE))
                                  > self.hand_in.get(key, {}).get(CABLE, 0)):
                self.cable_takers.add(key)
        return linked & self.cable_takers

    def _from_hand(self, key, recipe, crafts):
        """
        {ingredient: how many of these crafts used some of it that he had put in himself}. What he put in counts as used up
        first, so in the end an assembler gets credit for exactly what the factory has brought it.
        """
        stock, out = self.hand_in.get(key, {}), {}
        for item, n in RECIPES.get(recipe, {}).items():
            mine = min(stock.get(item, 0), n * crafts)
            if mine:
                stock[item] -= mine
            out[item] = math.ceil(mine / n)
        return out

    def _chain_depth(self):
        """
        How much of a factory it is, in one number (telemetry): the most machines in a row that hand things on by
        themselves and have worked. Drill -> furnace is 2, with an assembler behind it 3, circuits from there 4. (In a circle
        it can come out too short, there's no right answer to that anyway.)
        """
        incoming, depth = self._item_edges(), {}

        def of(k, path):
            if k not in depth:
                before = [of(s, path | {k}) for s in self._sources(k, incoming) if s not in path and s != k]
                depth[k] = 1 + max(before, default=0)
            return depth[k]
        return max((of(k, frozenset()) for k in list(incoming) if k[0] in PRODUCTION_ENTITIES and k in self._worked),
                   default=0)

    def _fuel_drills(self):
        """(name, x, y) of drills in the last scan that mine fuel (coal; the scan reports the resource's name)."""
        return {self._entity_key(e.get('machine_name'), e.get('x'), e.get('y')) for e in self._last_raw_entities
                if e.get('machine_name') in DRILLS and e.get('mining_target') in FUEL_ITEMS}

    def _side_road_drills(self):
        """(name, x, y) of drills on an ore that's locked for now (ActionMasking.LOCKED_ORES: stone). The build mask
        keeps drills off stone patches, but one at a patch's edge can still end up mining it: never automation."""
        return {self._entity_key(e.get('machine_name'), e.get('x'), e.get('y')) for e in self._last_raw_entities
                if e.get('machine_name') in DRILLS and e.get('mining_target') in LOCKED_ORES}

    def _productive_drills(self):
        """
        (name, x, y) of drills whose output ends up in a machine that has worked this episode (REWARD
        hand_fed_factor): following the item edges out of the drill through everything that reports no status
        (belts, splitters, undergrounds, chests) and through inserters that have worked, until a machine. A drill
        reached that way counts if it is productive itself (a coal drill fuelling an iron drill -> furnace), so
        that part is repeated until nothing changes.
        """
        out = {}
        for e in self._functional_edges:
            if e.get('relation_type'):  # power isn't an item
                continue
            src = self._entity_key(e.get('from_name'), e.get('from_x'), e.get('from_y'))
            out.setdefault(src, []).append(self._entity_key(e.get('to_name'), e.get('to_x'), e.get('to_y')))

        inserters = FEEDERS - DRILLS
        reaches = {}  # drill -> the machines its output ends up in
        side_drills = self._side_road_drills()
        for src in out:
            if src[0] not in DRILLS or src in side_drills:
                continue
            seen, stack, machines = {src}, list(out[src]), set()
            while stack:
                k = stack.pop()
                if k in seen:
                    continue
                seen.add(k)
                if k[0] in inserters:
                    if k in self._worked:
                        stack.extend(out.get(k, ()))
                elif k in self._reports_status:   # a machine: the chain ends here
                    machines.add(k)
                else:                             # belts, chests, ...: carries on
                    stack.extend(out.get(k, ()))
            reaches[src] = machines

        productive = set()
        changed = True
        while changed:
            changed = False
            for drill, machines in reaches.items():
                if drill in productive:
                    continue
                if any((m[0] not in DRILLS and m in self._worked) or m in productive for m in machines):
                    productive.add(drill)
                    changed = True
        return productive

    def _linked_drills(self):
        """(name, x, y) of drills that drop into something: a functional ingredient edge out of them."""
        return {self._entity_key(e.get('from_name'), e.get('from_x'), e.get('from_y'))
                for e in self._functional_edges
                if not e.get('relation_type') and e.get('from_name') in DRILLS}

    def _note_telemetry(self):
        """One step of the telemetry counters (task_metrics), from the scan after this step's action."""
        linked = self._linked_drills()
        powered = generating = False
        for e in self._last_raw_entities:
            name = e.get('machine_name', '')
            status = self._int(e.get('status'))
            kind = "drill" if name in DRILLS else "furnace" if name in FURNACES else None
            if kind:
                self.status_steps[(kind, STATUS_BUCKETS.get(status, "other"))] += 1
                if kind == "drill" and status == STATUS_WORKING:
                    if self._entity_key(name, e.get('x'), e.get('y')) in linked:
                        self.drill_linked_steps += 1
                        self.fuel_drill_linked_steps += e.get('mining_target') in FUEL_ITEMS
                    else:
                        self.drill_unlinked_steps += 1
            elif name in RECIPE_MACHINES and is_powered(e):
                powered = True
            elif name == "steam-engine" and status == STATUS_WORKING:
                generating = True
        self.assembler_powered_steps += powered
        self.generator_working_steps += generating
        if self.first_inserter_step is None and any(k[0] in INSERTERS for k in self._worked):
            self.first_inserter_step = self.steps
        if self.steps % CHAIN_EVERY == 0:
            self.chain_depth = max(self.chain_depth, self._chain_depth())

    @staticmethod
    def _is_automated(e, automated):
        return FactorioEnv._entity_key(e.get('machine_name', ''), e.get('x'), e.get('y')) in automated

    def _record_tick(self):
        tick = self._last_raw_player.get('tick')
        if tick is None:
            return None
        delta = None
        if self._last_tick is not None:
            delta = int(tick) - int(self._last_tick)
            self.tick_deltas.append(delta)
        self._last_tick = tick
        return delta

    # ------------------------------------------------------------------ step
    def step(self, action_idx, item_idx, rotation_idx, x_norm, y_norm):
        if not self.current_bounds:
            return None, 0.0, True, {}
        min_x, max_x, min_y, max_y = self.current_bounds
        final_x = unnormalize_coord(x_norm, min_x, max_x)
        final_y = unnormalize_coord(y_norm, min_y, max_y)

        should_send_rcon = True
        log_msg = ""
        # A WAIT for a walk or a hand craft to finish is fine (REWARD idle_wait). Read BEFORE this step, from
        # what the agent saw when it decided; a craft that finishes during the wait still counts as waited for
        idle_wait = (action_idx == WAIT and not self.move_state['active']
                     and not self._int(self._last_raw_player.get('crafting')))

        # 1. Action Logic
        if action_idx == MOVETO:
            place = ID_TO_ITEM.get(item_idx) if item_idx else None  # by name (_walk_places), None: the cell he picked
            target = self._walk_places().get(item_idx) if place else (final_x, final_y)
            if self.move_state['active']:
                # IGNORE NEW MOVE COMMANDS while moving (masked anyway)
                should_send_rcon = False
                log_msg = "Move ignored (Already moving)"
            elif target is None:  # masked anyway
                should_send_rcon = False
                log_msg = f"[FAILED: ERROR: no {place} to walk to]"
            else:
                final_x, final_y = target
                pos = self._last_raw_player.get('pos', {})
                tiles = math.hypot(final_x - pos.get('x', final_x), final_y - pos.get('y', final_y))
                self.move_state = {'active': True, 'target': target, 'timer': 0, 'place': place,
                                   'limit': MOVE_TIMEOUT_STEPS + (int(tiles / WALK_TILES_PER_STEP) if place else 0)}
                self._note_walk(place)

        if action_idx == WAIT:  # no command, only game time passes
            should_send_rcon = False
            log_msg = "Wait"

        self.connect_steps += bool(self._connect)
        if action_idx == CONNECT:  # he picked a machine and a side of it, which tile is that?
            spot = self._connect.get(item_idx, {}).get((final_y - min_y) * GRID + final_x - min_x, {}).get(rotation_idx)
            if spot is None:  # masked anyway
                should_send_rcon = False
                log_msg = f"[FAILED: ERROR: nowhere to connect {ID_TO_ITEM.get(item_idx)}]"
            else:
                final_x, final_y, rotation_idx = spot

        self._took_from_chest = action_idx == TAKE and any(
            e.get('machine_name') == CHEST and (math.floor(e['x']), math.floor(e['y'])) == (final_x, final_y)
            for e in self._last_raw_entities)
        if should_send_rcon:
            log_msg = translateGNNtoFactorio(
                final_x, final_y, action_idx, item_idx, rotation_idx, self.receiver, verbose=self.cfg.VERBOSE
            )
        action_failed = "FAILED" in log_msg
        self._took_from_chest = self._took_from_chest and not action_failed
        act_name = ID_TO_ACTION.get(action_idx, str(action_idx))
        if action_idx == CONNECT:  # from here on it's a building like any other, for the rewards too
            action_idx = BUILD
            if not action_failed:
                self.connects[ID_TO_ITEM.get(item_idx, "")] += 1
        if action_idx == CHANGE_RECIPE and not action_failed:
            # Looked up in the scan from BEFORE this step (the one the mask used), so the key matches it
            target = self._recipe_target(final_x, final_y)
            if target is not None:
                self.recipe_changes[target] = self.steps
                self.cable_takers.discard(self._assembler_key(target))  # (what's left of his own in it: _what_is_left)
        if action_idx == BUILD and not action_failed:
            name = ID_TO_ITEM.get(item_idx, "")
            self.builds[name if name in TRACKED_BUILDS else "other"] += 1
            self.supply_builds[name] += name in SUPPLY_BUILDS
        if action_idx == INSERT_INTO and not action_failed:
            name = ID_TO_ITEM.get(item_idx, "")
            self.inserts["fuel" if name in FUEL_ITEMS else "ore" if name in SMELTABLE else "other"] += 1
            # "... [OK: inserted 10x iron-plate into assembling-machine-1]"
            key = self._assembler_key(self._recipe_target(final_x, final_y))
            m = re.search(r"inserted (\d+)x (\S+) into ", log_msg)
            if m and key is not None:
                self.hand_in.setdefault(key, Counter())[m.group(2)] += int(m.group(1))
        if action_idx == CRAFT and not action_failed:
            name = ID_TO_ITEM.get(item_idx, "")
            self.crafts[name if name in CRAFT_TRACKED else "other"] += 1
        if action_idx == DECONSTRUCT and not action_failed:
            # "... [OK: picked up stone-furnace at -29 -14]" (GNNtoFactorio keeps the reply for this one), with the
            # position /scan_entities reports. It's gone, so it never worked: put back on the same tile (maybe
            # turned), an inserter that once worked would otherwise count as feeding without moving anything
            m = re.search(r"picked up (\S+) at (-?[0-9.]+) (-?[0-9.]+)", log_msg)
            name = m.group(1) if m else ""
            if m:
                key = self._entity_key(name, float(m.group(2)), float(m.group(3)))
                self._worked.discard(key)
                self._emptied(key)
                self.cable_makers.discard(key)
            self.deconstructs[name if name in TRACKED_BUILDS else "other"] += 1
        if action_idx == MINE and (not action_failed or "Nothing to mine" in log_msg):
            # A chopped tree is gone, and so is one that turned out not to be there
            self.tree_tiles.discard((int(final_x), int(final_y)))
        self.actions_by_type[act_name] += 1
        if action_failed:
            self.failures_by_type[act_name] += 1
            # "[FAILED: ERROR: char has 3x coal!]" -> "ERROR: char has #x coal!" (numbers stripped so reasons group)
            reason = log_msg.split("[FAILED:", 1)[-1].rstrip("]").strip()
            self.failure_reasons[f"{act_name}: {re.sub(r'-?[0-9.]+', '#', reason)}"] += 1

        # 2. Advance game time by a fixed amount (only when TICKS_PER_STEP > 0)
        if self.ticks_per_step > 0:
            if not self.receiver.advance_ticks(self.ticks_per_step):
                print(f"[actor {self.actor_id}] WARNING: /advance {self.ticks_per_step} did not finish in time")

        # 3. Observe EVERY step. Machine status, inventory and position change even when the action
        #    was a move/craft or failed. Previously failed actions kept the old observation, so masks and
        #    inventory went stale (e.g. the agent kept "building" into an already occupied tile).
        #    The expensive part (functional edges) is only recomputed when the buildings changed.
        next_obs = self.get_observation(scan_entities=True, char_info=True)
        self._last_obs = next_obs
        self._note_placed()
        tick_delta = self._record_tick()

        # 4. Update Movement State: the game says how the walk is going (control.lua, WALKING)
        #    arrived          -> done, the next move is allowed again
        #    no_path / stuck  -> done, and it counts as a failed moveto, charged in THIS step (the n-step return
        #                        carries it back to the moveto that caused it). Before Dec 2026 a blocked walk
        #                        just ran into the wall for 50 steps without anyone noticing (fail_rate 0.0)
        move_failed = False
        if self.move_state['active']:
            self.move_state['timer'] += 1
            walk = self._last_raw_player.get('walk', 'idle')
            place = self.move_state.get('place')
            self.walks_to_steps += place is not None
            if walk in ('no_path', 'stuck'):
                move_failed = True
                self.move_state['active'] = False
                if walk == 'no_path':  # stuck isn't the target's fault (got blocked on the way), so it isn't blocked
                    if place:
                        self.failed_places[place] = self.steps
                    else:
                        tx, ty = self.move_state['target']
                        self.failed_walks[(int(round(tx)), int(round(ty)))] = self.steps
                self.failures_by_type['moveto'] += 1
                self.failure_reasons[f"moveto: {walk}"] += 1
                self.walks_to_failed += place is not None
            elif walk in ('arrived', 'idle'):
                self.move_state['active'] = False
            elif self.move_state['timer'] >= self.move_state.get('limit', MOVE_TIMEOUT_STEPS):
                self.move_state['active'] = False
                self.walks_to_failed += place is not None

        goal = self.stages.goal  # what he was told when he decided
        self._step_gains = {}
        reward = self._compute_reward(action_failed or move_failed, action_idx, item_idx, idle_wait)
        if goal:
            tracked = goal if goal in GOAL_TRACKED else "other"
            self.goal_steps[tracked] += 1
            self.goal_hits[tracked] += (not action_failed
                                        and self._works_on(goal, action_idx, ID_TO_ITEM.get(item_idx, ""),
                                                           self._step_gains))
        self._write_task(next_obs)  # after the reward: it's the stage this step ended in that he decides from next
        self._note_level()

        info = {
            "reward_breakdown": self.reward_breakdown,
            "action_failed": action_failed,
            "ticks_elapsed": tick_delta,
        }
        # No early termination: episodes are truncated at MAX_TIMESTEPS, and done=False keeps the learner
        # bootstrapping from the last state (the factory didn't "end", we just stopped watching).
        return next_obs, reward, False, info

    def _note_walk(self, place):
        """
        Telemetry of a walk that sets off: where to, and for an ore whether it's the one he was told to get. That part
        without the random steps: they hit it one time in four and would drown what he has learned. "copper-plate" is how
        the planner says "go to the copper and build there" (stages._metal_goal).
        """
        self.walks_to[place or "cell"] += 1
        told = "copper-ore" if self.stages.goal == "copper-plate" else self.stages.goal
        if place in WALK_ORES and told in WALK_ORES and not self.random_step:
            self.ore_walks[0] += 1
            self.ore_walks[1] += place == told

    def _level_now(self):
        return restarts.level_now(self.stages, getattr(self.cfg, "INSERTER_RUNG", False))

    def _note_level(self):
        """A new best rung (restarts.py). Several at once count as reached in this step."""
        level = self._level_now()
        for k in range(self.level + 1, level + 1):
            self.level_steps[k] = self.steps
        self.level = max(self.level, level)

    # ------------------------------------------------------------------ reward pieces
    def _working_machines(self):
        return sum(
            1 for e in self._last_raw_entities
            if e.get('machine_name', '') in PRODUCTION_ENTITIES and self._int(e.get('status')) == STATUS_WORKING
        )

    @staticmethod
    def _int(value):
        try:
            return int(value)
        except (TypeError, ValueError):  # Lua sends "None" for some entities
            return 0

    def _working_types(self):
        return {e.get('machine_name', '') for e in self._last_raw_entities
                if self._int(e.get('status')) == STATUS_WORKING}

    def _new_production(self, automated=None):
        """
        (weighted value, count, recipes, automated count) of products finished since the last call.
        Counted per machine, so changing a recipe can't re-value old output. A lower count means the machine
        was rebuilt. Machines missing from a scan keep their count, so a failed scan can't pay twice.
        automated: _automated_keys(); products of the other (hand-fed) machines are worth hand_fed_factor.
        None (the baseline at reset) values everything in full.
        """
        value, count, recipes, auto_count = 0.0, 0, set(), 0
        ahead = self._ahead_metal()
        products = REWARD["products"] if self._factory_pay() else {}
        with_cables = self._fed_with_cables() if automated is not None else set()
        # value stays the same with every pay scheme, it's a metric too. _pay_cut: how much less (or more, below 0) he
        # really gets for it, because of ahead_factor and the factory pay
        self._pay_cut = 0.0
        for e in self._last_raw_entities:
            finished = self._int(e.get('products_finished'))
            key = (e.get('machine_name', ''), e.get('x'), e.get('y'))
            last = self._finished.get(key, 0)
            new = finished - last if finished >= last else finished
            self._finished[key] = finished
            if finished < last:  # rebuilt on the same tile: whatever it smelted before doesn't count
                self._last_recipe.pop(key, None)
            recipe = e.get('recipe_name') or ''
            if recipe in NO_RECIPE:
                # A furnace only has a recipe WHILE it smelts, and one fed by a burner drill is idle between ores,
                # so its plates often show up at a scan that says "No Recipe" (Dec 2026: before, those plates
                # missed the first_product bonus until a scan caught one mid-smelt)
                recipe = self._last_recipe.get(key, recipe)
            else:
                self._last_recipe[key] = recipe
            if new > 0:
                worth = REWARD["production"].get(recipe, REWARD["production_default"])
                pay = products.get(recipe, worth) * self._keep_for(key).get(recipe, 1.0)
                by_hand = 0 if automated is None or self._is_automated(e, automated) else new
                if automated is not None and e.get('machine_name') in ASSEMBLERS:
                    mine = self._from_hand(key, recipe, new)
                    self.assembler_made[recipe] += new
                    if recipe == CABLE:
                        self.cable_makers.add(key)
                    elif recipe == CIRCUIT and key in with_cables:
                        self.chained_circuits += new - mine.get(CABLE, 0)
                    if self._factory_pay():
                        # An inserter that fed it once used to make everything after it automated, also what he carried
                        # there: the full pay, and stage 3 done, for a furnace that smelted 2 plates in the whole game
                        by_hand = max(by_hand, min(mine.values(), default=0))
                        (self.by_hand_last.add if by_hand == new else self.by_hand_last.discard)(key)
                auto = new - by_hand
                if auto and automated is not None:
                    self.auto_products_by_recipe[recipe if recipe in AUTO_PRODUCT_TRACKED else "other"] += auto
                    self.auto_products_by_machine[e.get('machine_name', '')] += auto
                    if key in self._electric:
                        self.electric_plates[recipe] += auto
                        self.first_electric_step = self.steps if self.first_electric_step is None else self.first_electric_step
                auto_count += auto
                hand = REWARD["hand_fed_factor"] * by_hand
                value += auto * worth + hand * worth
                self._pay_cut += (auto * (worth - pay * (REWARD["ahead_factor"] if ahead and recipe == ahead else 1.0))
                                  + hand * (worth - pay))
                count += new
                if recipe not in NO_RECIPE:
                    recipes.add(recipe)
        return value, count, recipes, auto_count

    def _factory_pay(self):
        return bool(getattr(self.cfg, "FACTORY_PAY", False))

    def _plates_keep(self, electric=False):
        """
        {plate: what's left of its pay} for this step, {} = all of it (REWARD FACTORY PAY). By the plates made so far, and the
        ones from electric drills have a count of their own (REWARD SUPPLY).
        """
        if not self._factory_pay():
            return {}
        fade, theirs = REWARD["fade_plates"], self.electric_plates
        return {plate: fade / (fade + (theirs[plate] if electric else self.auto_products_by_recipe[plate] - theirs[plate]))
                for _, plate in METALS}

    def _keep_for(self, key):
        return self._keep_electric if key in self._electric else self._keep

    def _electric_chains(self):
        """
        (name, x, y) of the furnaces an electric drill of his drops ore into (one that has run), and of all drills that do so
        there (Config.SUPPLY). So a drill always fades with the count its plates go into. Over a belt it's the ordinary one.
        """
        on_ore = {self._entity_key(e.get('machine_name'), e.get('x'), e.get('y')) for e in self._last_raw_entities
                  if e.get('machine_name') in DRILLS and self._machine_plate(e)}
        into = {}  # furnace -> the drills that drop ore into it
        for e in self._functional_edges:
            drill = self._entity_key(e.get('from_name'), e.get('from_x'), e.get('from_y'))
            if drill in on_ore and e.get('to_name') in FURNACES:
                into.setdefault(self._entity_key(e.get('to_name'), e.get('to_x'), e.get('to_y')), set()).add(drill)
        return {k for furnace, drills in into.items() if any(d[0] == ELECTRIC and d in self._worked for d in drills)
                for k in drills | {furnace}}

    def _chest_drills(self):
        """(name, x, y) of the drills that drop into a chest. Running doesn't pay them, what he takes out does (REWARD SUPPLY)."""
        return {self._entity_key(e.get('from_name'), e.get('from_x'), e.get('from_y')) for e in self._functional_edges
                if e.get('to_name') == CHEST and e.get('from_name') in DRILLS}

    def _drill_seen(self):
        """Had a burner drill this episode: in the inventory (before this step) or standing on the map. Sticky, so
        placing or picking it up doesn't switch the craft reward back off (see PRE_DRILL_CRAFTS)."""
        if not self.drill_seen:
            self.drill_seen = ((self._inv_prev or {}).get("burner-mining-drill", 0) > 0 or
                               any(e.get('machine_name') == "burner-mining-drill" for e in self._last_raw_entities))
        return self.drill_seen

    def _compute_reward(self, action_failed, action_idx, item_idx=0, idle_wait=False):
        reward = 0.0
        self.steps += 1

        # 1. Rejected actions
        if action_failed:
            self.failed_actions += 1
            reward += self._add("failed_action", REWARD["failed_action"])

        # 2. Useful hand crafting (decaying, capped), and the first burner drill he crafts (see CHAIN BONUSES)
        has_drill = self._drill_seen()  # every step, so the drill_seen column says when he got one, not when he crafted
        if action_idx == CRAFT and not action_failed:
            crafted_name = ID_TO_ITEM.get(item_idx, "none")
            useful = crafted_name in USEFUL_EARLY_CRAFTS or (
                crafted_name in STAGE3_CRAFTS and self.stages.stage >= POWER_STAGE)
            paid = useful and (crafted_name in PRE_DRILL_CRAFTS or has_drill)
            if useful and not paid:
                self.pre_drill_crafts += 1
            if paid and self.successful_crafts < REWARD["craft_cap"]:
                r = REWARD["craft_k"] / (1.0 + REWARD["craft_alpha"] * self.successful_crafts)
                reward += self._add("crafting_reward", r)
                self.successful_crafts += 1
            had = (self._inv_prev or {}).get("burner-mining-drill", 0)  # the inventory before this step
            if crafted_name == "burner-mining-drill" and not self.drill_crafted and had == 0:
                reward += self._add("chain_bonus", REWARD["first_drill_craft"])
                self.drill_crafted = True

        if action_idx == CRAFT and not action_failed and ID_TO_ITEM.get(item_idx) == "burner-mining-drill":
            self.drill_seen = True

        # Picking a building up (a pick-up / rebuild loop must not beat waiting, see DECONSTRUCT; since Dec 18 2026 a
    # fresh building can't be picked up at all for PICKUP_LOCK_STEPS, which is what actually stopped the loops)
        if action_idx == DECONSTRUCT and not action_failed:
            reward += self._add("deconstruct", REWARD["deconstruct"])

        # 3. New record of working edges (never taken back), see REWARD["edge_k"]
        edges = self._working_edge_count()
        if edges > self.max_edges:
            r = REWARD["edge_k"] * (math.log1p(edges) - math.log1p(self.max_edges))
            reward += self._add("edge_record", r)
            self.max_edges = edges

        # ... and the first inserter that stands right, whether it moves anything yet or not (REWARD CONNECTION)
        if self.first_connection_step is None and self._is_connected():
            self.first_connection_step = self.steps
            pay = float(getattr(self.cfg, "CONNECT_PAY", 0) or 0)
            if pay:
                reward += self._add("connection", pay)

        # 4. Machines working right now (hand-fed ones at hand_fed_factor), new products, and firsts
        automated = self._automated_keys()
        self._what_is_left()
        paid_auto = paid_hand = 0
        auto_pay = hand_pay = 0.0  # the same, with what ahead_factor and the fading plate pay leave of it
        ahead = self._ahead_metal()
        self._keep = self._plates_keep()
        if self._supply():
            self._electric, self._keep_electric = self._electric_chains(), self._plates_keep(electric=True)
        into_chests = self._chest_drills()
        for e in self._last_raw_entities:
            if e.get('machine_name', '') in PAID_WORKING and self._int(e.get('status')) == STATUS_WORKING:
                plate = self._machine_plate(e) if ahead or self._keep else None
                key = self._entity_key(e.get('machine_name'), e.get('x'), e.get('y'))
                keep = 0.0 if key in into_chests else self._keep_for(key).get(plate, 1.0)
                if self._is_automated(e, automated) and self._entity_key(e.get('machine_name'), e.get('x'),
                                                                         e.get('y')) not in self.by_hand_last:
                    paid_auto += 1
                    auto_pay += (REWARD["ahead_factor"] if ahead and plate == ahead else 1.0) * keep
                else:
                    paid_hand += 1
                    hand_pay += keep
        if paid_auto or paid_hand:
            reward += self._add("working_reward", REWARD["working_step"] *
                                (auto_pay + REWARD["hand_fed_factor"] * hand_pay))
        elif idle_wait:  # waited, and nothing was running (not walking, no craft queued: see step)
            reward += self._add("idle_wait", REWARD["idle_wait"])
        self._note_telemetry()
        self.working_sum += self._working_machines()
        self.producing_sum += paid_auto + paid_hand
        self.automated_sum += paid_auto
        self.hand_fed_sum += paid_hand

        had_electric = self.first_electric_step is not None
        value, count, recipes, auto_count = self._new_production(automated)
        if self.first_electric_step is not None and not had_electric:
            reward += self._add("supply", REWARD["first_electric"])
        if count:
            reward += self._add("production_reward", value - self._pay_cut)
            self.production_total += value
            self.raw_products += count
            self.automated_products += auto_count
            if auto_count and self.first_auto_product_step is None:
                self.first_auto_product_step = self.steps
                reward += self._add("chain_bonus", REWARD["first_auto_product"])
            for _, plate in METALS:
                if self.auto_products_by_recipe[plate] >= STAGE2["auto_plates"]:
                    self.metal_done_step.setdefault(plate, self.steps)

        firsts = PRODUCTION_ENTITIES | INSERTERS if getattr(self.cfg, "INSERTER_RUNG", False) else PRODUCTION_ENTITIES
        for name in (self._working_types() & firsts) - {"offshore-pump"} - self.first_working:
            reward += self._add("first_reward", REWARD["first_working"].get(name, REWARD["first_working_default"]))
            self.first_working.add(name)
        for recipe in recipes - self.first_products:
            reward += self._add("first_reward", REWARD["first_product"].get(recipe, REWARD["first_product_default"]))
            self.first_products.add(recipe)

        # 5. One-time milestones: first GAIN of an item this episode (see MILESTONES). Only on a real char_info
        # reply (it has a tick): a failed one has an empty inventory, and the next good one would "gain" the kit
        inventory = self._inventory_counts() if "tick" in self._last_raw_player else None
        if inventory is not None and self._inv_prev is None:
            self._inv_prev = inventory  # no baseline yet (reset's char_info failed): this read is the baseline
        elif inventory is not None:
            # Mined something he already had a stack of (see SURPLUS MINE). What the MINE gave is read off the
            # inventory: hand crafts never make ore/stone/coal/wood, so whatever of those went up came from it
            if action_idx == MINE and not action_failed and any(
                    inventory.get(n, 0) > self._inv_prev.get(n, 0) >= REWARD["mine_enough"] for n in MINED_ITEMS):
                reward += self._add("surplus_mine", REWARD["surplus_mine"])
                self.surplus_mines += 1
            # A picked-up building and what was inside it were his already: not a gain (no milestone, no gained_*).
            # The whole step is skipped, so a hand craft finishing in the same step isn't counted either (rare)
            picked_up = action_idx == DECONSTRUCT and not action_failed
            self._step_gains = {}
            for name, count in ([] if picked_up else inventory.items()):
                gain = count - self._inv_prev.get(name, 0)
                if gain <= 0:
                    continue
                self._step_gains[name] = gain
                self.gained[name] += gain
                self.first_gain_step.setdefault(name, self.steps)
                if name not in self.milestones:
                    r = REWARD["milestones"].get(name, REWARD["milestone_default"])
                    reward += self._add("milestone_reward", r)
                    self.milestones.add(name)
            self._inv_prev = inventory
            if self._took_from_chest:
                reward += self._chest_pay(self._step_gains.get("coal", 0))

        # 6. Stages (see REWARD STAGES): a new record inside the stage, and finishing it. Only on a real char_info
        # reply, like the milestones: an empty inventory would send the next missing item back to "stone"
        if inventory is not None:
            state = self._stage_state(automated)
            if state.get("coal_arrived") and self.first_coal_mine_step is None:
                self.first_coal_mine_step = self.steps
                reward += self._add("supply", REWARD["first_coal_mine"])
            gains, finished = self.stages.update(state, self.steps)
            if getattr(self.cfg, "STAGE_REWARDS", True):
                for k, gain in gains:
                    size = REWARD["stage3_progress"] if k == 2 and self._factory_pay() else REWARD["stage_progress"][k]
                    reward += self._add("stage_progress", size * gain)
                for k in finished:
                    reward += self._add("stage_bonus", REWARD["stage_bonus"][k])
            self._open_power_tier()

        return reward

    def _chest_pay(self, pieces):
        """For coal he has taken out of a chest (REWARD SUPPLY). It fades, and a big TAKE pays as much as many small ones."""
        if not pieces:
            return 0.0
        fade, before = REWARD["fade_chest_coal"], self.chest_coal_out
        self.chest_coal_out += pieces
        pay = REWARD["chest_coal"] * fade * math.log((fade + self.chest_coal_out) / (fade + before))
        if self.first_chest_coal_step is None:
            self.first_chest_coal_step = self.steps
            pay += REWARD["first_chest_coal"]
        return self._add("supply", pay, pieces)

    def _open_power_tier(self):
        """
        Stage 3 has started: once per episode, the game hands him the energy interface and counts assemblers and
        electric drills as researched (control.lua /power_tier), and the masks stop hiding what runs on power
        (mask_kwargs power_tier). The interface is a gift, not a gain: no milestone, no gained_* for it.
        """
        if self.stages.stage < POWER_STAGE or self.power_tier_step is not None:
            return
        reply = self.receiver.power_tier()
        if "OK" not in reply:
            print(f"[actor {self.actor_id}] WARNING: /power_tier failed ({reply.strip()[:80]}), trying again next step")
            return
        self.power_tier_step = self.steps
        self.research_changed = True
        if self._inv_prev is not None:
            self._inv_prev[POWER_SOURCE] = self._inv_prev.get(POWER_SOURCE, 0) + 1

    def _machine_plate(self, e):
        """Which plate this machine is there for: a drill by the ore it mines, a furnace by what it smelts (last)."""
        if e.get('machine_name') in DRILLS:
            return next((plate for ore, plate in METALS if ore == e.get('mining_target')), None)
        recipe = e.get('recipe_name') or ''
        return self._last_recipe.get(self._entity_key(e.get('machine_name'), e.get('x'), e.get('y')), recipe) \
            if recipe in NO_RECIPE else recipe

    def _ahead_metal(self):
        """The plate that has stage 2's automated plates while the other metal doesn't (REWARD ahead_factor), or None."""
        if self.stages.stage >= POWER_STAGE or not getattr(self.cfg, "STAGE_REWARDS", True):
            return None
        done = [plate for _, plate in METALS if self.auto_products_by_recipe[plate] >= STAGE2["auto_plates"]]
        return done[0] if len(done) == 1 else None

    @staticmethod
    def _works_on(goal, action_idx, item_name, gains):
        """
        Did this step work on the goal item (telemetry only)? Crafting, building or inserting it, putting its ore
        into a furnace, any fuel for "coal", and mining or taking some of it. Walking towards it doesn't count.
        """
        if goal == CHEST and action_idx == TAKE:
            return gains.get("coal", 0) > 0
        if action_idx in (CRAFT, BUILD):
            return item_name == goal
        if action_idx == INSERT_INTO:
            return item_name == goal or SMELTED.get(goal) == item_name or (goal == "coal" and item_name in FUEL_ITEMS)
        return action_idx in (MINE, TAKE) and gains.get(goal, 0) > 0

    def _chain_state(self):
        """on_ore / mining / built / running of stages.StageTracker.update: his drills and the furnaces they feed."""
        by_key = {self._entity_key(e.get('machine_name'), e.get('x'), e.get('y')): e for e in self._last_raw_entities}
        fuelled = lambda e: (self._int(e.get('fuel_count')) > 0  # (an electric one only gets here with Config.SUPPLY)
                             or e.get('machine_name') == ELECTRIC and is_powered(e))
        drills = {k: e for k, e in by_key.items() if k[0] in DRILLS}
        # An electric drill without power needs a pole. As a chain that stands still it would make the goal "coal" for good
        dark = {k for k, e in drills.items() if k[0] == ELECTRIC and not is_powered(e)} if self._supply() else set()
        built, running = set(), set()
        for edge in self._functional_edges:
            if self._entity_key(edge.get('from_name'), edge.get('from_x'), edge.get('from_y')) in dark:
                continue
            if edge.get('relation_type'):  # power isn't an item
                continue
            drill = drills.get(self._entity_key(edge.get('from_name'), edge.get('from_x'), edge.get('from_y')))
            furnace = by_key.get(self._entity_key(edge.get('to_name'), edge.get('to_x'), edge.get('to_y')))
            if drill is None or furnace is None or furnace.get('machine_name') not in FURNACES:
                continue
            built.add(drill.get('mining_target'))
            if fuelled(drill) and fuelled(furnace):
                running.add(drill.get('mining_target'))
        return {"on_ore": {e.get('mining_target') for e in drills.values()},
                "mining": {e.get('mining_target') for k, e in drills.items() if k in self._worked},
                "built": built, "running": running}

    def _coal_state(self):
        """chest_coal / coal_drill / coal_mine of StageTracker.update (Config.SUPPLY), and has a drill got coal into a chest?"""
        coal = {self._entity_key(CHEST, e.get('x'), e.get('y')): self._int(e.get('output_count')) for e in self._last_raw_entities
                if e.get('machine_name') == CHEST and e.get('output_item') == "coal"}
        drills = {self._entity_key(b.name, b.entity.get('x'), b.entity.get('y')) for b in map(connecting.Box, (
            e for e in self._last_raw_entities if e.get('machine_name') in connecting.DIGS))
            if connecting.digs(b.x, b.y, b.size, connecting.DIGS[b.name], self.ore_tiles)[0] == "coal"}
        filled = {self._entity_key(CHEST, e.get('to_x'), e.get('to_y')) for e in self._functional_edges if e.get('to_name') == CHEST
                  and self._entity_key(e.get('from_name'), e.get('from_x'), e.get('from_y')) in drills}
        return {"chest_coal": sum(coal.values()), "coal_drill": bool(drills), "coal_mine": bool(filled),
                "coal_arrived": any(coal.get(k) for k in filled)}

    def _stage_state(self, automated):
        """What stages.StageTracker.update looks at, from the last scan. automated: _automated_keys()."""
        placed = Counter(e.get('machine_name', '') for e in self._last_raw_entities)
        furnaces = [e for e in self._last_raw_entities if e.get('machine_name') in FURNACES]
        assemblers = [e for e in self._last_raw_entities if e.get('machine_name') in ASSEMBLERS]
        pos = self._last_raw_player.get('pos')
        linked = {e.get('mining_target') for e in self._last_raw_entities if e.get('machine_name') in DRILLS
                  and self._entity_key(e.get('machine_name'), e.get('x'), e.get('y')) in automated}
        return {
            "inv": self._inventory_counts(),
            "placed": placed,
            "furnace_busy": any(self._int(e.get('input_count')) + self._int(e.get('output_count')) > 0
                                for e in furnaces),
            "furnace_fuelled": any(self._int(e.get('fuel_count')) > 0 for e in furnaces),
            "auto": self.auto_products_by_recipe,
            "linked": linked,
            "assembler_powered": any(is_powered(e) for e in assemblers),
            **self._chain_state(),
            "at_ore": {p['ore_type'] for p in self.current_patches
                       if pos and is_player_near_ore_patch_center(pos.get('x', 0), pos.get('y', 0), [p])},
            "assembler_worked": any(k[0] in ASSEMBLERS for k in self._worked),
            "assembler_auto": sum(self.auto_products_by_machine[a] for a in ASSEMBLERS),
            **(self._circuit_state(furnaces, assemblers) if self.stages.n > 3 else {}),
            **(self._coal_state() if self._supply() else {}),
        }

    def _circuit_state(self, furnaces, assemblers):
        """The part of it that only stage 4 (and the planner that comes with it) looks at."""
        smelts = {ore: plate for ore, plate in METALS}
        plates_in = {smelts.get(e.get('input_item')) for e in furnaces if self._int(e.get('input_count')) > 0}
        plates_in |= {self._machine_plate(e) for e in furnaces if self._int(e.get('output_count')) > 0}
        on = [e for e in assemblers if is_powered(e)]
        needs = {CABLE: "copper-plate", CIRCUIT: "iron-plate"}  # (the cable for the circuits comes from the other one)
        return {
            "plates_in": plates_in - {None},
            "powered": len(on),
            "recipes": Counter(e.get('recipe_name') for e in on),
            "lacks": {needs[e.get('recipe_name')] for e in on if e.get('recipe_name') in needs
                      and not self._int((e.get('input_items') or {}).get(needs[e.get('recipe_name')]))},
            "assembler_made": self.assembler_made,
            "cables_fed": bool(self._note_cables()),
            "chained": self.chained_circuits,
        }

    def _write_task(self, obs):
        """The stage, its progress and the next missing item go into the observation (every node, in place)."""
        if obs is not None and getattr(self.cfg, "STAGE_FEATURES", True):
            write_task_block(obs[0], self.stages.stage, self.stages.progress, ITEM_MAP.get(self.stages.goal or "", 0))

    # ------------------------------------------------------------------ evaluation
    def _supply_metrics(self, connects):
        return {**{f"builds_{b}": self.supply_builds[b] for b in SUPPLY_BUILDS},
                **({f"connects_{b}": self.connects[b] for b in SUPPLY_BUILDS} if connects else {}),
                "chest_coal": self.chest_coal_out - self._supply_base[1],
                "electric_plates": sum(self.electric_plates.values()) - self._supply_base[0],
                "first_coal_mine_step": self.first_coal_mine_step, "first_chest_coal_step": self.first_chest_coal_step,
                "first_electric_step": self.first_electric_step,
                "walks_to_wood": self.walks_to["wood"], f"walks_to_{CHEST}": self.walks_to[CHEST]}

    def task_metrics(self):
        """
        Unshaped, representation-independent numbers to compare RQ1 variants on.
        Compare these, not the (shaped) episode return.
        """
        ticks = np.asarray(self.tick_deltas, dtype=np.float64)
        # Without CONNECT the columns are the ones from before it existed, so files from then can be continued
        connects = getattr(self.cfg, "CONNECT_ACTION", False)
        actions = [a for a in ID_TO_ACTION.values() if connects or a != "connect"]
        return {
            # Starting kit of this episode (rcon_bridge.KITS), as name and level (full 4 ... empty 0)
            "kit": getattr(self, "kit", "empty"),
            "kit_level": bridge.KIT_LEVEL.get(getattr(self, "kit", "empty")),
            "working_machines_final": self._working_machines(),
            "working_machines_mean": self.working_sum / max(self.steps, 1),
            # Without pumps/boilers/engines: a lone offshore pump always reports "working"
            "producing_machines_mean": self.producing_sum / max(self.steps, 1),
            # The split of the above: fed by drills/inserters (the goal) vs. by hand (see hand_fed_factor)
            "automated_machines_mean": self.automated_sum / max(self.steps, 1),
            "hand_fed_machines_mean": self.hand_fed_sum / max(self.steps, 1),
            "automated_products": self.automated_products,
            # Structural edge count (what used to be rewarded) vs. edges that have actually done something
            "functional_edges_final": self._current_edge_count,
            "working_edges_final": self._working_edge_count(),
            # Efficiency: finished products per production machine standing at the end (a metric, not a
            # reward: as a reward it would pay for building nothing)
            "products_per_machine": round(self.raw_products / max(1, sum(
                1 for e in self._last_raw_entities if e.get('machine_name', '') in PAID_WORKING)), 3),
            "production_weighted": round(self.production_total, 3),
            "products_finished": self.raw_products,
            "milestones": len(self.milestones) - self._milestone_base,
            "failed_action_rate": self.failed_actions / max(self.steps, 1),
            "graph_rebuilds": self.graph_rebuilds,
            # Steps where the game's exact build check failed and the rough centre-tile mask was used instead
            "placeable_fallbacks": self.placeable_fallbacks,
            # Per-action failure rates: tells you which masks let invalid actions through
            # (fixed column set so the CSV header stays the same every episode)
            **{f"fail_rate_{a}": (round(self.failures_by_type[a] / self.actions_by_type[a], 3)
                                  if self.actions_by_type[a] else None)
               for a in actions},
            # How often each action was chosen (the agent's behaviour, not just its failures)
            **{f"actions_{a}": self.actions_by_type[a] for a in actions},
            # Where the (shaped) return came from
            **{f"reward_{k}": round(v["sum"], 4) for k, v in self.reward_breakdown.items()},
            "top_failure_reasons": "; ".join(f"{r} x{c}" for r, c in self.failure_reasons.most_common(5)),
            # Telemetry: why drills/furnaces stood still (machine-steps per status bucket), whether working drills
            # dropped into something, what was built and inserted, how far up the power chain he got
            **{f"{k}_steps_{b}": self.status_steps[(k, b)] for k in ("drill", "furnace") for b in BUCKETS},
            "drill_linked_steps": self.drill_linked_steps,
            "drill_unlinked_steps": self.drill_unlinked_steps,
            **{f"builds_{b}": self.builds[b] for b in TRACKED_BUILDS + ("other",)},
            # How many of them he placed with CONNECT, and the steps he could have connected something in
            **({**{f"connects_{b}": self.connects[b] for b in TRACKED_CONNECTS}, "connect_steps": self.connect_steps}
               if connects else {}),
            # Coal and ore without his hands (Config.SUPPLY): what he built for it, coal out of chests (gained_coal has it too),
            # plates from electric drills (in the auto_products_ as well), and when each of it worked for the first time
            **(self._supply_metrics(connects) if self._supply() else {}),
            **{f"inserts_{k}": self.inserts[k] for k in ("fuel", "ore", "other")},
            "assembler_powered_steps": self.assembler_powered_steps,
            "generator_working_steps": self.generator_working_steps,
            "offshore_pumps_final": sum(1 for e in self._last_raw_entities
                                        if e.get('machine_name') == "offshore-pump"),
            "first_auto_product_step": self.first_auto_product_step if self.first_auto_product_step is not None else "",
            # The from-scratch chain (GAIN_TRACKED etc.): what he got, when first, what he crafted, what came out
            **{f"gained_{k}": self.gained[k] for k in GAIN_TRACKED},
            **{f"first_gain_step_{k}": self.first_gain_step.get(k, "") for k in FIRST_GAIN_TRACKED},
            **{f"crafts_{k}": self.crafts[k] for k in CRAFT_TRACKED + ("other",)},
            **{f"auto_products_{k}": self.auto_products_by_recipe[k] - self._recipe_base[k]
               for k in AUTO_PRODUCT_TRACKED + ("other",)},
            "fuel_drill_linked_steps": self.fuel_drill_linked_steps,
            # MINEs of something he already had a stack of (paid surplus_mine), and what he picked back up
            "surplus_mines": self.surplus_mines,
            **{f"deconstructs_{b}": self.deconstructs[b] for b in TRACKED_BUILDS + ("other",)},
            # Crafts that went unpaid because he had no burner drill yet (PRE_DRILL_CRAFTS), and whether he got one
            "pre_drill_crafts": self.pre_drill_crafts,
            "drill_seen": int(self.drill_seen),
            # Stages (stages.py): how many he finished, the step each one was finished at ("" = never) and how far
            # he got in each (0..1, the record)
            "stages_done": self.stages.stage,
            # Stage 3: the step he got the energy interface at, and what assemblers made while automated
            "power_tier_step": self.power_tier_step,
            "assembler_auto_products": sum(self.auto_products_by_machine[a] - self._machine_base[a] for a in ASSEMBLERS),
            # From a fed assembler to a factory: his inserters standing at the end that have moved something, the step the
            # first one did (0: before the save), the step the first one stood right (_is_connected), what his assemblers made
            # (by hand or not), circuits with cable from the next assembler (stage 4), and the most machines in a row that
            # worked together. Restarts include what was there before the save
            "inserters_worked": sum(k[0] in INSERTERS for k in self._worked),
            "first_inserter_step": self.first_inserter_step,
            "first_connection_step": self.first_connection_step,
            **{f"assembler_made_{k}": self.assembler_made[k] for k in ASSEMBLER_TRACKED},
            "circuits_chained": self.chained_circuits,
            "chain_depth": self.chain_depth,
            **{f"stage{k + 1}_done_step": self.stages.done_step[k] for k in range(N_STAGES)},
            **{f"stage{k + 1}_progress": round(self.stages.reached(k), 4) if k < self.stages.n else None
               for k in range(N_STAGES)},  # None: this run doesn't have that stage (Config.STAGE4)
            # Stage 2 metal by metal: how far its chain got (0..1, stages._metal) and when it had its plates
            **{f"stage2_{plate.split('-')[0]}": round(self.stages.best[1][1 + i] / METAL_SHARE, 4)
               for i, (_, plate) in enumerate(METALS)},
            **{f"{plate.split('-')[0]}_done_step": self.metal_done_step.get(plate) for _, plate in METALS},
            # The ladder of restarts.py: the rung this episode started on (0 = from nothing), the best one, and when
            # each new one was reached. In a restart everything that was done before the save counts as step 0
            "start_rung": restarts.RUNGS[self.start_level],
            "start_level": self.start_level,
            "best_rung": restarts.RUNGS[self.level],
            "best_level": self.level,
            **{f"rung_step_{rung}": self.level_steps.get(k, "") for k, rung in enumerate(restarts.RUNGS) if k},
            # Does he follow the goal? Steps he was told to go for an item, and how many of them worked on it
            **{f"goal_steps_{g}": self.goal_steps[g] for g in GOAL_TRACKED + ("other",)},
            **{f"goal_hits_{g}": self.goal_hits[g] for g in GOAL_TRACKED + ("other",)},
            # Walks (_walk_places): to a cell in view, to each place by name, how many of those failed and the steps he was
            # on the way. ore_walks_told: his own (not random) walks to an ore while he was told to get one,
            # ore_walks_right: to that one (by chance 1 in 4)
            "walks_to_cell": self.walks_to["cell"],
            **{f"walks_to_{p}": self.walks_to[p] for p in WALK_TRACKED},
            "walks_to_other": sum(c for p, c in self.walks_to.items() if p not in WALK_TRACKED + ("cell",)),
            "walks_to_failed": self.walks_to_failed,
            "walks_to_steps": self.walks_to_steps,
            "ore_walks_told": self.ore_walks[0],
            "ore_walks_right": self.ore_walks[1],
            "ticks_per_step_mean": float(ticks.mean()) if ticks.size else None,
            "ticks_per_step_std": float(ticks.std()) if ticks.size else None,
            "ticks_per_step_min": int(ticks.min()) if ticks.size else None,
            "ticks_per_step_max": int(ticks.max()) if ticks.size else None,
        }