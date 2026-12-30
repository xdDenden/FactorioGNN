"""
(This whole file was written by Claude, not by me!)

The Charts tab of the dashboard: metrics/*.csv, aggregated across all actors.

Data:   one CSV row per finished episode, per actor (run_metrics.append_episode_metrics).
        episodes_actor_*.csv = training, eval_actor_*.csv = greedy evaluation, *_old_* = archived earlier files.
        Training episodes that began at a saved game state (start_save, restarts.py) are a source of their own: they
        start further up, so mixed in they would make every curve look better than he is from nothing.
Runs:   each training run writes to its own folder, metrics/runs/<run_id>/, with a run_info.json (machine,
        device, settings). Export a run = copy its folder (or "Export" next to the run picker);
        import = put the folder anywhere below metrics/ on the other machine. The old flat metrics/*.csv
        are still read: there one file can hold several runs, split by run_id or where an actor's step
        counter resets.
Chart:  every metric is a rolling mean over the last N episodes of ALL actors, ordered by finish time.
Learner: metrics/runs/<run_id>/learner.csv (run_metrics.append_learner_metrics, a row every 30 s) gives each
        episode the learner's UTD ratio, time per update and waiting share from when it finished (Health preset).
        A drop in UTD below the cap together with a longer time per update = the GPU got slower, e.g. a shared
        GPU that someone else started using.
"""
import io
import json
import os
import re
import textwrap
import threading
import zipfile
from collections import OrderedDict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

METRICS_DIR = "metrics"
MAX_POINTS = 1500  # per line, keeps the browser responsive on long runs
MAX_RUNS = 4
MAX_PANELS = 12

# Categorical palette in fixed order (colour-blind validated as a sequence), selected per theme. The two greys at the end are
# there for the 9th and 10th action, deconstruct and connect: the action mix stacks one colour per action
PALETTE = {
    "light": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#7a7a7a", "#3b3b3b"],
    "dark": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767", "#a3a3a3", "#e8e8e8"],
}
SURFACE = {"light": "#ffffff", "dark": "#16181c"}  # the page behind the charts, .streamlit/config.toml
GRID = {"light": "rgba(0,0,0,0.08)", "dark": "rgba(255,255,255,0.10)"}

ACTIONS = ["moveto", "mine", "craft", "build", "insert_into", "take", "change_recipe", "wait", "deconstruct", "connect"]

# The rungs a restart can begin at (restarts.RUNGS without "nothing", in that order)
RUNGS = {"stage1": "stage 1 done", "first_metal": "10 automated iron plates", "second_ore": "at the copper with a kit",
         "second_linked": "copper drill feeds a furnace", "stage2": "stage 2 done", "powered": "assembler has power",
         "assembler_ran": "assembler has worked", "assembler_fed": "an inserter feeds the assembler",
         "stage3": "stage 3 done", "cables_made": "an assembler makes cable",
         "cables_fed": "an inserter hands the cable on", "stage4": "stage 4 done"}
START_RUNGS = ["nothing", *RUNGS]
LAST_RUNG = "stage4"  # nothing starts there
# ... and on the way to one, from stage 2 on (restarts.PLACES, from 26 Dec 2026). With RUN_UP 40, that's what it is by itself
BEFORE = {f"before_{r}" + (f"_x{n}" if n > 1 else ""): f"{40 * n} steps before: {name}"
          for r, name in list(RUNGS.items())[list(RUNGS).index("stage2") + 1:] for n in (1, 2, 4, 8)}
STAGES = (1, 2, 3, 4)

# column -> (label, plotly tick format)
LABELS = {
    "episode_reward": ("Episode reward", ".2f"),
    "reward_core": ("Reward without shaping", ".2f"),
    "producing_machines_mean": ("Producing machines (mean)", ".2f"),
    "automated_machines_mean": ("Automated machines (mean)", ".2f"),
    "hand_fed_machines_mean": ("Hand-fed machines (mean)", ".2f"),
    "automated_products": ("Products from automated machines", ".1f"),
    "working_machines_mean": ("Working machines incl. pumps (mean)", ".2f"),
    "working_machines_final": ("Working machines (end)", ".1f"),
    "functional_edges_final": ("Functional edges, all (end)", ".1f"),
    "working_edges_final": ("Working edges (end)", ".1f"),
    "products_per_machine": ("Products per machine", ".2f"),
    "production_weighted": ("Production (weighted)", ".2f"),
    "products_finished": ("Products finished", ".1f"),
    "milestones": ("Milestones", ".1f"),
    "failed_action_rate": ("Failed actions", ".0%"),
    "graph_rebuilds": ("Graph rebuilds", ".0f"),
    "placeable_fallbacks": ("Build-check fallbacks", ".1f"),
    "epsilon": ("Epsilon", ".3f"),
    "steps": ("Steps per episode", ".0f"),
    "ticks_per_step_mean": ("Ticks per step (mean)", ".1f"),
    "ticks_per_step_std": ("Ticks per step (std)", ".2f"),
    "ticks_per_step_min": ("Ticks per step (min)", ".0f"),
    "ticks_per_step_max": ("Ticks per step (max)", ".0f"),
    "utd_ratio": ("UTD ratio (trained per new step)", ".2f"),
    "learner_update_ms": ("Learner time per update (ms)", ".0f"),
    "learner_waiting_share": ("Learner waiting for data", ".0%"),
    "learner_update_share": ("Learner time: training", ".0%"),
    "learner_receive_share": ("Learner time: taking data off the queue", ".0%"),
    "learner_unpack_share": ("Learner time: unpacking data", ".0%"),
    "learner_ingest_ms_per_seq": ("Learner ms to take in one sequence", ".1f"),
    "replay_sampled_reward": ("Reward of a trained-on sequence", ".3f"),
    "replay_buffer_reward": ("Reward of an average buffered sequence", ".3f"),
    "replay_is_weight": ("Importance weight (mean)", ".2f"),
    "pod_cpu_used": ("Pod CPUs in use", ".1f"),
    "pod_cpu_throttled_share": ("Pod CPU throttled (share of periods)", ".0%"),
    "pod_mem_gib": ("Pod memory in use (GiB)", ".1f"),
    # learner telemetry from Dec 2026 (dqn_update.UPDATE_STATS etc.), older runs show nothing
    "learner_loss": ("Loss (mean per update)", ".4f"),
    "learner_loss_act": ("Loss: action head", ".4f"),
    "learner_loss_item": ("Loss: item head", ".4f"),
    "learner_loss_map": ("Loss: cell head", ".4f"),
    "learner_loss_rot": ("Loss: rotation head", ".4f"),
    "learner_grad_norm": ("Gradient norm (before clipping)", ".2f"),
    "learner_grad_clipped_share": ("Updates with clipped gradient", ".0%"),
    "learner_q_taken": ("Q of the taken actions", ".2f"),
    "learner_td_abs_p95": ("TD error |δ| (p95)", ".3f"),
    "learner_priority_p99": ("Replay priority (p99)", ".3f"),
    "learner_sample_age_min": ("Age of a trained-on sequence (min)", ".1f"),
    "learner_buffer_span_min": ("How far back the buffer reaches (min)", ".1f"),
    "learner_average_distance": ("Newest network vs the averaged one", ".1%"),  # weight_average.py, from 24 Dec 2026
    # the memory for rare moments (replay.RareMoments, from 27 Dec 2026)
    "learner_rare_seqs": ("Sequences in the memory for rare moments", ".0f"),
    "learner_rare_share": ("Trained-on share: rare moments", ".1%"),
    "learner_rare_priority_mean": ("Mean replay priority: rare moments", ".3f"),
    # stages (stages.py, from 18 Dec 2026)
    "stages_done": ("Stages finished (0-4)", ".2f"),
    **{f"stage{k}_done": (f"Episodes that finish stage {k} ({n})", ".0%")
       for k, n in ((1, "gather"), (2, "automate"), (3, "assemble"), (4, "circuits"))},
    **{f"stage{k}_progress": (f"Stage {k} progress reached", ".0%") for k in STAGES},
    **{f"stage{k}_done_step": (f"Stage {k} finished at step", ".0f") for k in STAGES},
    "reward_stage_progress": ("Reward: stage progress", ".2f"),
    "reward_stage_bonus": ("Reward: stage finished", ".2f"),
    "pre_drill_crafts": ("Unpaid crafts before the first drill", ".1f"),
    "power_tier_step": ("Stage 3 started (energy interface given) at step", ".0f"),
    "assembler_auto_products": ("Items made by automated assemblers", ".1f"),
    # from 21 Dec 2026
    "stage2_iron": ("Stage 2: iron chain, how far", ".0%"),
    "stage2_copper": ("Stage 2: copper chain, how far", ".0%"),
    "iron_done_step": ("10 automated iron plates at step", ".0f"),
    "copper_done_step": ("10 automated copper plates at step", ".0f"),
    "goal_rate": ("Steps that work on the goal item", ".1%"),
    **{f"goal_rate_{g}": (f"Works on it when the goal is {g}", ".1%")
       for g in ("stone", "stone-furnace", "coal", "iron-ore", "burner-mining-drill")},
    # finding his way (environment._walk_places). The first one is made from older columns, so runs from 17 Dec 2026 have it
    "found_ores": ("Finds stone, coal and iron ore within 1000 steps", ".0%"),
    "walk_right_rate": ("His walks to an ore that go to the one he needs", ".0%"),
    "walks_to_cell": ("Walks to a cell in view", ".1f"),
    "walks_to_failed": ("Walks to a place that failed", ".2f"),
    "walks_to_steps": ("Steps on the way to a place", ".0f"),
    # restarts (restarts.py, from 23 Dec 2026)
    "best_level": ("Best rung reached (0 nothing - 12 stage 4)", ".2f"),
    **{f"reached_{r}": (f"Episodes that reach: {n}", ".1%") for r, n in RUNGS.items()},
    **{f"further_from_{r}": (f"Got further from: {n}", ".0%") for r, n in RUNGS.items() if r != LAST_RUNG},
    **{f"further_from_{b}": (f"From {n}", ".0%") for b, n in BEFORE.items()},
    "sampled_share_restarts": ("Trained-on share: restarts", ".0%"),
    "buffer_share_restarts": ("Buffer share: restarts", ".0%"),
    # from one fed assembler to a factory (from 25 Dec 2026)
    "inserter_moved": ("Episodes where an inserter moves something", ".1%"),
    "inserters_worked": ("Inserters at the end that have moved something", ".2f"),
    "first_inserter_step": ("First inserter that moves something at step", ".0f"),
    "connected": ("Episodes with an inserter in the right spot", ".1%"),  # from 27 Dec 2026
    "first_connection_step": ("First inserter in the right spot at step", ".0f"),
    "connect_steps": ("Steps he could have connected something in", ".0f"),  # CONNECT_ACTION, from 29 Dec 2026
    # coal and ore without his hands (SUPPLY, from 30 Dec 2026)
    "coal_mine": ("Episodes where a drill gets coal into a chest", ".1%"),
    "chest_coal": ("Coal he takes out of chests", ".0f"),
    "electric_fed": ("Episodes where an electric drill feeds a furnace", ".1%"),
    "electric_plates": ("Plates from electric drills", ".0f"),
    "dug_coal": ("Coal he digs by hand", ".0f"),
    "chain_depth": ("Machines in a row that work together", ".2f"),
    "circuits_chained": ("Circuits with cable from the next assembler", ".2f"),
    **{f"assembler_made_{i}": (f"Made by his assemblers: {n}", ".1f")
       for i, n in (("iron-gear-wheel", "gears"), ("copper-cable", "copper cable (x2)"), ("electronic-circuit", "circuits"))},
}
PRESETS = {
    "Overview": ["episode_reward", "reward_core", "automated_machines_mean", "hand_fed_machines_mean",
                 "working_edges_final", "functional_edges_final", "automated_products", "production_weighted",
                 "failed_action_rate"],
    # --- how far he gets
    # The stages (Dec 18 2026): gather -> automate iron + copper -> an automated assembler -> green circuits (Dec 25)
    "Stages": ["stages_done", "stage1_done", "stage2_done", "stage3_done", "stage4_done", "stage2_progress",
               "stage3_progress", "stage4_progress", "stage1_done_step", "stage2_done_step",
               "reward_stage_progress", "reward_stage_bonus"],
    # From the first assembler with power to green circuits, step by step (from 25 Dec 2026, a few are older)
    "Factory": ["reached_powered", "reached_assembler_ran", "inserter_moved", "connected", "reached_assembler_fed", "stage3_done",
                "reached_cables_made", "reached_cables_fed", "stage4_done", "chain_depth", "assembler_auto_products",
                "circuits_chained"],
    # Coal and ore without his hands, only in runs with SUPPLY (from 30 Dec 2026)
    "Supply": ["coal_mine", "chest_coal", "dug_coal", "gained_iron-ore", "electric_fed", "electric_plates",
               "auto_products_iron-plate", "auto_products_copper-plate", "drill_steps_no_fuel", "furnace_steps_no_fuel",
               "furnace_steps_no_input", "assembler_auto_products"],
    # Reverse curriculum (from 23 Dec 2026): how far he gets from nothing, and how often he gets further from each rung
    "Restarts": ["best_level"] + [f"further_from_{r}" for r in RUNGS if r != LAST_RUNG],
    # The two steps that were stuck, from shortly before they worked, from longer before, and from their rung (from 26 Dec 2026)
    "Run-ups": [f"further_from_{start}" for rung, step in (("assembler_ran", "before_assembler_fed"),
                                                           ("cables_made", "before_cables_fed"))
                for start in (step, f"{step}_x2", f"{step}_x4", f"{step}_x8", rung)],
    # Stage 2 metal by metal, and whether he does what the goal says (from 21 Dec 2026)
    "Stage 2": ["stage2_iron", "stage2_copper", "auto_products_iron-plate", "auto_products_copper-plate",
                      "iron_done_step", "copper_done_step", "goal_rate", "goal_rate_stone-furnace", "goal_rate_coal",
                      "goal_rate_iron-ore", "goal_rate_burner-mining-drill", "goal_steps_copper-plate"],
    # Does he find his way? Walks to a place by name are from 23 Dec 2026, the first two work for older runs too
    "Walking": ["found_ores", "stage1_done", "walk_right_rate", "walks_to_stone", "walks_to_coal", "walks_to_iron-ore",
                "walks_to_copper-ore", "walks_to_stone-furnace", "walks_to_burner-mining-drill", "walks_to_cell",
                "walks_to_steps", "walks_to_failed"],
    # The first plates: what he gathers, crafts and builds on the way there
    "Opening": ["automated_products", "auto_products_iron-plate", "gained_stone", "gained_coal",
                "gained_iron-plate", "crafts_stone-furnace", "crafts_burner-mining-drill",
                "builds_burner-mining-drill", "drill_linked_steps", "fuel_drill_linked_steps",
                "first_gain_step_burner-mining-drill", "first_auto_product_step"],
    # --- what he does and gets for it
    "Actions": [f"share_{a}" for a in ACTIONS],
    # moveto can fail since the pathfinding walk (no_path / stuck), before Dec 2026 it never reported anything
    "Failures": ["failed_action_rate"] + [f"fail_rate_{a}" for a in ACTIONS if a != "wait"],
    # (the shaping of runs before 1 Dec, reward_edge_shaping / reward_working_shaping, can still be picked by hand;
    # reward_deconstruct too, its count is in the Actions preset, and reward_connection: how often is in the Factory preset)
    "Rewards": ["episode_reward", "reward_core", "reward_failed_action", "reward_idle_wait", "reward_surplus_mine",
                "reward_crafting_reward", "reward_milestone_reward", "reward_production_reward", "reward_edge_record",
                "reward_working_reward", "reward_first_reward", "reward_chain_bonus"],
    # --- how the learner is doing
    "Learning": ["learner_loss", "learner_loss_act", "learner_loss_item", "learner_loss_map", "learner_loss_rot",
                 "learner_grad_norm", "learner_grad_clipped_share", "learner_q_taken", "learner_td_abs_p95",
                 "learner_priority_p99", "learner_sample_age_min", "learner_buffer_span_min"],
    # One saved network against the averaged one and the newest weights, greedy evals (weight_average.py, 24 Dec 2026)
    "Averaging": ["stage1_done", "stage2_done", "episode_reward", "stage3_progress", "stage2_done_step", "actions_wait",
                  "reward_idle_wait", "learner_average_distance"],
    # Presets hold at most MAX_PANELS metrics (the multiselect raises past that), so health is split in two
    "Health": ["utd_ratio", "learner_update_ms", "learner_update_share", "learner_unpack_share",
               "learner_receive_share", "learner_waiting_share", "pod_cpu_throttled_share", "pod_mem_gib"],
    "Replay": ["replay_sampled_reward", "replay_buffer_reward", "replay_is_weight",
                        "ticks_per_step_mean", "steps", "epsilon", "placeable_fallbacks",
                        "sampled_share_restarts", "buffer_share_restarts", "learner_rare_seqs", "learner_rare_share"],
}
# Parts that guide the agent towards building. Without them, runs with different shaping can be compared:
# what is left is failures, crafting, milestones and production.
SHAPING = ["reward_edge_shaping", "reward_working_shaping",                          # runs up to 1 Dec
           "reward_edge_record", "reward_working_reward", "reward_first_reward",     # current reward
           "reward_idle_wait",                                                       # from mid Dec 2026
           "reward_surplus_mine", "reward_deconstruct", "reward_chain_bonus",        # from 16 Dec 2026
           "reward_stage_progress", "reward_stage_bonus",                            # from 18 Dec 2026
           "reward_connection",                                                      # from 27 Dec 2026
           "reward_supply"]                                                          # from 30 Dec 2026
# Failure rates are pooled (all failures / all attempts): {rate column: attempts column}
POOLED = {"failed_action_rate": "steps", **{f"fail_rate_{a}": f"actions_{a}" for a in ACTIONS},
          "walk_right_rate": "ore_walks_told"}
# What a metric means: point at the title of its panel
HELP = {"reward_core": "Failures, crafting, milestones and production only, so runs with different shaping are comparable.",
        "working_edges_final": "Connections between machines that have actually run (what the edge reward pays for). "
                               "Recorded from 2 Dec; older runs show –.",
        "products_per_machine": "Products finished per production machine standing at the end of the episode.",
        "automated_machines_mean": "Working machines per step whose ingredients come from a drill or inserter (or "
                                   "that are drills). THE number to watch from mid Dec 2026; older runs show –.",
        "hand_fed_machines_mean": "Working machines per step that only run because jimbo carries their input to "
                                  "them. Should shrink while automated machines grow.",
        "replay_sampled_reward": "Prioritized replay: what a sequence the learner trains on paid. Above the "
                                 "buffer's average = the surprising (often good) sequences get replayed more.",
        "reward_idle_wait": "Cost of WAITs while nothing was running (no paid machine working, not walking, no "
                            "hand craft queued). Should go towards 0; from mid Dec 2026, older runs show –.",
        "reward_surplus_mine": "Cost of MINEs of something jimbo already had a stack (50) of. Should go towards 0: "
                               "mining what he then uses is free. From 16 Dec 2026, older runs show –.",
        "reward_chain_bonus": "Once per episode: 2 for the first burner drill he crafts, 3 for the first automated "
                              "product. From 16 Dec 2026, older runs show –.",
        "stages_done": "Stages finished per episode: 1 gather resources for 4 drills + 4 furnaces + 40 coal, "
                       "2 automated iron AND copper plates, 3 an assembler with power that makes 10 items by itself, "
                       "4 ten green circuits from an assembler that gets its cable from another one. From 18 Dec 2026, "
                       "stage 4 from 25 Dec.",
        "stage2_done": "Share of episodes that made 10 iron and 10 copper plates with automated drill -> furnace "
                       "chains, starting from nothing. THE number to watch from 18 Dec 2026.",
        "reward_stage_progress": "Pay for new records inside a stage (up to 4 / 8 / 4, from 25 Dec 4 / 8 / 8 / 8). From "
                                 "18 Dec 2026.",
        "inserter_moved": "Share of the episodes in which one of his inserters moved something, whatever it was. THE first "
                          "sign to look for from 25 Dec 2026: before, not one did in 28 recorded games, and he had placed "
                          "210. Restarts only count if it hadn't happened before the save.",
        "inserters_worked": "Inserters standing at the end of the episode that have moved something. From 25 Dec 2026.",
        "connected": "Share of the episodes in which an inserter stood between a furnace and an assembler that has power and "
                     "needs its plates, whether it moved any or not. That's what CONNECT_PAY pays for, and THE number to watch "
                     "from 27 Dec 2026: does he learn to aim? Restarts only count if there wasn't one before the save.",
        "share_connect": "The action connect (CONNECT_ACTION): an inserter, an assembler or a pole that goes where it connects to "
                         "one of his machines. Only from stage 3 on, and only while that's possible (connect_steps). From 29 Dec "
                         "2026.",
        "coal_mine": "Share of the episodes in which a drill on the coal got something into a chest behind it. With SUPPLY that's the "
                     "way out of digging it by hand: 5 coal in the drill, 33 in the chest. From 30 Dec 2026.",
        "electric_plates": "Plates from furnaces that an electric drill drops into. They need power and no coal for the drill, and "
                           "pay on a count of their own. From 30 Dec 2026, only with SUPPLY.",
        "learner_rare_share": "How much of what the learner trains on comes from the memory for rare moments. RARE_SHARE is the "
                              "most it can be, with only a few moments in there it's less. From 27 Dec 2026.",
        "chain_depth": "The most machines in a row that hand things on by themselves and have worked: drill -> furnace is "
                       "2, with an assembler behind it 3, green circuits from there 4. From 25 Dec 2026.",
        "circuits_chained": "Green circuits from an assembler that gets its copper cable from another assembler through an "
                            "inserter. 10 finish stage 4. From 25 Dec 2026.",
        "stage2_copper": "0.2 for standing at the copper with drill, furnace and coal, 0.4 once a drill mines it, "
                         "0.6 once it feeds a furnace, 1 with 10 automated plates. THE number to watch from "
                         "21 Dec 2026.",
        "best_level": "How far up the ladder of restarts.py an episode got: 0 nothing, 1 stage 1, 2 one metal automated, "
                      "3 at the other ore with a kit, 4 its drill feeds a furnace, 5 stage 2, 6 assembler has power, "
                      "7 it has worked, 8 an inserter feeds it, 9 stage 3, 10 an assembler makes cable, 11 an inserter "
                      "hands it to the next assembler, 12 stage 4. From 23 Dec 2026 (8 and 10-12 from 25 Dec).",
        **{f"further_from_{b}": "Practice games from the game as it was up to that many steps before he got there once (with "
                                "RUN_UP 40). The longer ones begin once he makes it from closer every other time. The rungs' "
                                "own numbers don't count these, so they can be compared with older runs." for b in BEFORE},
        "found_ores": "Share of the episodes from nothing in which he had mined stone, coal AND iron ore by step 1000. THE "
                      "early number to watch from 23 Dec 2026, in Greedy eval and Saved network: at the first sweep (3M "
                      "steps) the runs of 20, 21 and 23 Dec had 4%, 0% and 15%. Training episodes say little since "
                      "random walks can go to an ore too.",
        "walk_right_rate": "Of his own walks to an ore by name (not the random ones) while he was told to get one, how many "
                           "went to that one. 25% would be chance. From 23 Dec 2026.",
        "walks_to_steps": "Steps per episode he was on his way to a place he had picked by name. In greedy evals more than "
                          "~1500 of 5000 means he's running in circles. From 23 Dec 2026.",
        "learner_average_distance": "How far the trained network is from its running average, relative to its size. From "
                                    "24 Dec 2026.",
        "goal_rate": "Of the steps he was told to go for an item, how many crafted, built, inserted, mined or took "
                     "it. Walking there doesn't count, so 100% isn't possible. From 21 Dec 2026.",
        "reward_stage_bonus": "Once per finished stage: 4 / 8 / 8 / 12. From 18 Dec 2026."}
# learner.csv column -> episode column. Each episode gets the learner's values from when it finished.
LEARNER_COLUMNS = {"utd_ratio": "utd_ratio", "update_ms": "learner_update_ms", "waiting_share": "learner_waiting_share",
                   "update_share": "learner_update_share", "receive_share": "learner_receive_share",
                   "unpack_share": "learner_unpack_share", "ingest_ms_per_seq": "learner_ingest_ms_per_seq",
                   "cpu_used": "pod_cpu_used", "cpu_throttled_share": "pod_cpu_throttled_share",
                   "mem_working_set_gib": "pod_mem_gib", "sampled_seq_reward": "replay_sampled_reward",
                   "buffer_seq_reward": "replay_buffer_reward", "is_weight_mean": "replay_is_weight",
                   **{c: f"learner_{c}" for c in ("loss_act", "loss_item", "loss_map", "loss_rot", "grad_norm",
                                                  "grad_clipped_share", "q_taken", "td_abs_p95", "priority_p99",
                                                  "sample_age_min", "buffer_span_min", "average_distance",
                                                  "rare_seqs", "rare_share", "rare_priority_mean")},
                   "loss_mean": "learner_loss",
                   # kit curriculum (Dec 2026): each kit's share of the buffer and of what the learner trained on
                   **{f"{w}_{k}": f"{w}_{k}" for w in ("sampled_share", "buffer_share", "priority_mean")
                      for k in ("empty", "stone", "materials", "vanilla", "full")},
                   # restarts (Dec 23 2026): all rungs together, and the mean priority per rung they began at
                   **{f"{w}_restarts": f"{w}_restarts" for w in ("sampled_share", "buffer_share")},
                   **{f"priority_mean_from_{r}": f"priority_mean_from_{r}" for r in RUNGS if r != LAST_RUNG}}
NOT_METRICS = {"actor_id", "episode", "total_actor_steps", "global_steps", "run_id", "kit_level", "start_level",
               "episode_share"}
# Starting kits (rcon_bridge.KITS), deepest first. Runs before Dec 16 2026 have no kit column: always the full kit
# (then with poles, splitters and assemblers)
KITS = ["empty", "stone", "materials", "vanilla", "full"]
# Which episodes a curve shows (column "source")
SOURCES = {"train": "Training", "restart": "Restarts", "eval": "Greedy eval", "eval_fixed": "Saved network",
           "eval_average": "Averaged network"}
EVAL_SOURCES = {"newest": "eval", "fixed": "eval_fixed", "average": "eval_average"}  # column eval_weights -> source
TRAINING = ("train", "restart")  # both count into the run's steps and episodes
# What a preset switches on because it can't be read without it (walks: training has random walks to every ore in it)
SHOWN_WITH = {"Restarts": ("restart",), "Run-ups": ("restart",), "Walking": ("eval", "eval_fixed", "eval_average"),
              "Averaging": ("eval", "eval_fixed", "eval_average")}
X_AXES = {"Training steps": "global_steps", "Time": "timestamp", "Episodes finished": "episode_no"}
AUTO = "Automatic"
WINDOWS = [AUTO, 1, 5, 12, 25, 50, 100, 200, 400]  # episodes a point of a curve is the mean of


def theme():
    """"dark" or "light", what the browser shows the dashboard in."""
    return "dark" if getattr(st.context.theme, "type", "light") == "dark" else "light"


def short(n):
    """8.53M, 312k, 940"""
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e4 else f"{n:,.0f}"


def label(col):
    if col in LABELS:
        return LABELS[col][0]
    for prefix, text in (("share_", "Action share"), ("fail_rate_", "Failure rate"),
                         ("actions_", "Action count"), ("reward_", "Reward"), ("gained_", "Gained"),
                         ("crafts_", "Crafted"), ("first_gain_step_", "First gained at step"),
                         ("auto_products_", "Automated products"), ("builds_", "Built"),
                         ("connects_", "Connected"), ("inserts_", "Inserted"), ("greedy_actions_", "Greedy choices"),
                         ("sampled_share_", "Trained-on share, kit"), ("buffer_share_", "Buffer share, kit"),
                         ("priority_mean_", "Mean replay priority, kit"), ("deconstructs_", "Picked up"),
                         ("goal_steps_", "Steps with the goal"), ("goal_hits_", "Steps that worked on the goal"),
                         ("goal_rate_", "Works on the goal"), ("walks_to_", "Walks to the nearest")):
        if col.startswith(prefix):
            return f"{text}: {col[len(prefix):].replace('_', ' ')}"
    return col.replace("_", " ").capitalize()


def number_format(col):
    if col in LABELS:
        return LABELS[col][1]
    return ".0%" if col.startswith(("share_", "fail_rate_")) else ".2f"


def is_rate(col):
    return number_format(col).endswith("%")


# ---------------------------------------------------------------- loading
TEXT_COLUMNS = {"timestamp", "run_id", "experiment", "map", "top_failure_reasons", "kit", "eval_kind", "eval_weights",
                "start_rung", "best_rung", "start_save"}


def _read_csvs(paths):
    """
    The rows of many actors' files, one frame per kind of header. Files with the same header are read as if they were one: a
    run with 188 actors takes 0.1 s that way and took 4 s file by file (every 30 s during a run, next to the learner).
    A last line that's only half written is left out until it's complete, malformed lines of archived files are skipped.
    """
    parts, frames = {}, []
    for path in paths:
        try:
            with open(path, "rb") as f:
                header, _, rows = f.read().partition(b"\n")
        except OSError:
            continue
        rows = rows[:rows.rfind(b"\n") + 1]
        # A quote that's never closed would swallow the next file's rows: such a file is read on its own
        parts.setdefault((header, path if rows.count(b'"') % 2 else ""), []).append(rows)
    for (header, _), rows in parts.items():
        try:
            df = pd.read_csv(io.BytesIO(header + b"\n" + b"".join(rows)), on_bad_lines="skip", dtype={"run_id": "string"},
                             low_memory=False)
        except ValueError:  # covers pandas' EmptyDataError / ParserError
            continue
        if not {"timestamp", "actor_id", "steps"}.issubset(df.columns):
            continue
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="ISO8601")
        for c in df.columns[df.dtypes == object].difference(list(TEXT_COLUMNS)):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        frames.append(df.dropna(subset=["timestamp", "actor_id", "steps"]))
    return frames


def _read_learner_csv(path):
    """learner.csv as {timestamp + LEARNER_COLUMNS}, sorted by time, or an empty frame."""
    try:
        df = pd.read_csv(path, on_bad_lines="skip")
    except (OSError, ValueError):
        return pd.DataFrame()
    if "timestamp" not in df:
        return pd.DataFrame()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="ISO8601")
    keep = [c for c in LEARNER_COLUMNS if c in df]
    df = df[["timestamp"] + keep].dropna(subset=["timestamp"])
    for c in keep:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.rename(columns=LEARNER_COLUMNS).sort_values("timestamp").reset_index(drop=True)


def _with_learner(d, folder):
    """Adds the learner's values (learner.csv of this run folder) at the time each episode finished."""
    lr = _read_learner_csv(os.path.join(folder, "learner.csv"))
    if lr.empty:
        return d
    d = d.sort_values("timestamp", kind="stable")
    # Nearest row at or before the episode's end; none if the learner hadn't logged for 5 minutes
    return pd.merge_asof(d, lr, on="timestamp", direction="backward", tolerance=pd.Timedelta(minutes=5))


def _assign_runs(df):
    """Adds `run` (a key shared by all actors of one training run)."""
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df["run"] = pd.Series([None] * len(df), dtype="object")
    has_id = df["run_id"].notna() & (df["run_id"] != "") if "run_id" in df else pd.Series(False, index=df.index)
    df.loc[has_id, "run"] = df.loc[has_id, "run_id"].astype(object) if has_id.any() else None

    # Older rows: an actor's counter going down means it was restarted -> new segment
    segments = []
    train = df[~has_id & (df["source"] == "train")]
    for actor, g in train.groupby("actor_id"):
        seg_no = (g["total_actor_steps"].diff() < 0).cumsum()
        for _, s in g.groupby(seg_no):
            segments.append((s["timestamp"].iloc[0], s["timestamp"].iloc[-1], actor, s.index))
    # Segments of different actors that overlap (or start within 10 min of each other) are one run
    runs = []
    for start, end, actor, idx in sorted(segments, key=lambda s: s[0]):
        r = runs[-1] if runs else None
        joins = r and actor not in r["actors"] and (
            start <= r["end"] or (start - r["start"]).total_seconds() < 600)
        if not joins:
            r = {"start": start, "end": end, "actors": set(), "idx": []}
            runs.append(r)
        r["end"] = max(r["end"], end)
        r["actors"].add(actor)
        r["idx"].extend(idx)
    for r in runs:
        df.loc[r["idx"], "run"] = r["start"].strftime("%Y%m%d_%H%M%S")
    return df[df["run"].notna()]


def _metric_folders(metrics_dir):
    """{folder: [episode/eval CSVs]} for metrics_dir and every folder below it that holds any."""
    out = {}
    for root, dirs, files in os.walk(metrics_dir):
        dirs.sort()
        for name in sorted(files):
            if name.endswith(".csv") and name.split("_actor_")[0] in ("episodes", "eval") and "_actor_" in name:
                out.setdefault(root, []).append(os.path.join(root, name))
    return out


def _folder_origin(folder, metrics_dir):
    """
    Where a folder's runs come from, for the run label: "machine" from its run_info.json (e.g. "Windows · CUDA"),
    else the top folder it was copied into (an export made before runs had their own folder), else "" (this
    machine's flat metrics/*.csv from before run folders existed).
    """
    try:
        with open(os.path.join(folder, "run_info.json")) as f:
            machine = json.load(f).get("machine", "")
        if machine:
            return str(machine)
    except (OSError, ValueError, AttributeError):
        pass
    rel = os.path.relpath(folder, metrics_dir)
    top = rel.split(os.sep)[0]
    return "" if rel == "." or top == "runs" else top


def _zip_folders(folders, metrics_dir):
    """The given run folders (relative to metrics_dir) as zip bytes, paths kept, e.g. runs/<run_id>/... .
    Unzipped into another machine's metrics/ folder, they show up there as the same runs."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in folders:
            folder = os.path.join(metrics_dir, rel)
            for name in sorted(os.listdir(folder)):
                path = os.path.join(folder, name)
                if os.path.isfile(path) and not name.startswith("."):
                    z.write(path, os.path.join(rel, name))
    return buf.getvalue()


def _signature(paths):
    """(path, mtime, size) of every file that exists: changes whenever one of them is written."""
    out = []
    for path in paths:
        try:
            stat = os.stat(path)
        except OSError:
            continue
        out.append((path, stat.st_mtime_ns, stat.st_size))
    return tuple(out)


def _load_folder(folder, metrics_dir, paths):
    """All episodes of one folder with every derived column, runs assigned, learner values added. Or an empty frame."""
    frames = []
    for kind in ("train", "eval"):
        for d in _read_csvs([p for p in paths if os.path.basename(p).startswith("episodes" if kind == "train" else "eval_")]):
            source = kind
            if kind == "train" and "start_save" in d:  # began at a saved game state (from 23 Dec 2026)
                source = ["restart" if isinstance(v, str) and v else "train" for v in d["start_save"]]
            if kind == "eval" and "eval_weights" in d:  # what played it (from 24 Dec 2026), a curve each
                source = [EVAL_SOURCES.get(v, "eval") for v in d["eval_weights"]]
            elif kind == "eval" and "eval_fixed" in d:  # one network all episode (from 21 Dec 2026), its own curve
                source = ["eval_fixed" if v == 1 else "eval" for v in d["eval_fixed"]]
            frames.append(d.assign(source=source))
    frames = [d for d in frames if len(d)]
    if not frames:
        return pd.DataFrame()
    d = _with_learner(_assign_runs(pd.concat(frames, ignore_index=True)), folder)
    if d.empty:
        return pd.DataFrame()
    rel = os.path.relpath(folder, metrics_dir)
    d = d.assign(origin=_folder_origin(folder, metrics_dir), folder="" if rel == "." else rel)
    if rel != ".":
        d["run"] = rel.replace(os.sep, "/") + "/" + d["run"].astype(str)
    return _derived(d.copy())


def _derived(df):
    """The columns that are made from the others, and where in its run each episode is (global_steps, episode_no)."""
    for a in ACTIONS:
        if f"actions_{a}" in df:
            df[f"share_{a}"] = df[f"actions_{a}"] / df["steps"].where(df["steps"] > 0)

    # Practice games from shortly before a rung (Config.RUN_UP) are easy on purpose. They have numbers of their own
    # (further_from_before_...) and are left out of the shares below, or those would go up without him getting better
    place = (df["start_save"].astype(str).str.partition("/")[0] if "start_save" in df else pd.Series("", index=df.index))
    run_up = place.str.startswith("before_")

    # Stages: "finished at step" is empty when he never got there, so the share of episodes that did is its own
    # column (runs without stages stay empty)
    for k in STAGES:
        if f"stage{k}_done_step" in df and f"stage{k}_progress" in df:
            # (a restart from after that stage says nothing about it: it was done before the save, at step 0)
            before = (df["source"] == "restart") & (df[f"stage{k}_done_step"] == 0)
            df[f"stage{k}_done"] = df[f"stage{k}_done_step"].notna().astype(float).where(
                df[f"stage{k}_progress"].notna() & ~before & ~run_up)  # (no progress at all: a run without that stage)

    # The ladder of restarts.py: did he reach this rung (only episodes that started below it), did he get further
    # than where he started (one column per starting rung)
    if "start_rung" in df and "best_rung" in df:
        # By name, not by the numbers in the file: those moved when new rungs came in (Dec 24 2026)
        number = {rung: k for k, rung in enumerate(START_RUNGS)}
        start, best = df["start_rung"].map(number), df["best_rung"].map(number)
        if "assembler_auto_products" in df:  # runs from before the "assembler_fed" rung still tell whether he got there
            fed = (best == number["assembler_ran"]) & (df["assembler_auto_products"] > 0)
            best = best.mask(fed, number["assembler_fed"])
        df["start_level"], df["best_level"] = start, best
        stage4 = df["stage4_progress"].notna() if "stage4_progress" in df else pd.Series(False, index=df.index)
        for k, rung in enumerate(START_RUNGS):
            known = stage4 | (k <= number["stage3"])  # runs without stage 4 stay empty there instead of showing 0%
            if k:
                df[f"reached_{rung}"] = (best >= k).astype(float).where((start < k) & known & ~run_up)
            if rung != LAST_RUNG and k:
                df[f"further_from_{rung}"] = (best > k).astype(float).where(
                    (start == k) & (df["source"] == "restart") & ~run_up)
        if run_up.any():
            for folder in BEFORE:
                df[f"further_from_{folder}"] = (best > start).astype(float).where(place == folder)

    if "first_inserter_step" in df and "chain_depth" in df:  # (runs from before don't have either)
        before = (df["source"] == "restart") & (df["first_inserter_step"] == 0)
        df["inserter_moved"] = df["first_inserter_step"].notna().astype(float).where(df["chain_depth"].notna() & ~before & ~run_up)
    if "first_connection_step" in df and "reward_connection" in df:  # (a number in every row, also when it's 0)
        before = (df["source"] == "restart") & (df["first_connection_step"] == 0)
        df["connected"] = df["first_connection_step"].notna().astype(float).where(
            df["reward_connection"].notna() & ~before & ~run_up)
    if "chest_coal" in df:  # (only runs with SUPPLY)
        for rate, step in (("coal_mine", "first_coal_mine_step"), ("electric_fed", "first_electric_step")):
            before = (df["source"] == "restart") & (df[step] == 0)
            df[rate] = df[step].notna().astype(float).where(df["chest_coal"].notna() & ~before & ~run_up)
        df["dug_coal"] = df["gained_coal"] - df["chest_coal"].fillna(0)

    steps = [c for c in df if c.startswith("goal_steps_")]
    if steps:
        hits = [c.replace("goal_steps_", "goal_hits_") for c in steps]
        told = df[steps].sum(axis=1, min_count=1)
        df["goal_rate"] = df[hits].sum(axis=1, min_count=1) / told.where(told > 0)
        for c, h in zip(steps, hits):
            df[c.replace("goal_steps_", "goal_rate_")] = df[h] / df[c].where(df[c] > 0)

    # Finding his way: the opening in one number, and whether a walk by name goes where he was told to go
    first = [f"first_gain_step_{o}" for o in ("stone", "coal", "iron-ore")]
    if all(c in df for c in first) and "gained_stone" in df:
        df["found_ores"] = (df[first] <= 1000).all(axis=1).astype(float).where(
            df["gained_stone"].notna() & (df["steps"] >= 1000) & (df["source"] != "restart"))
    if "ore_walks_told" in df and "ore_walks_right" in df:
        df["walk_right_rate"] = df["ore_walks_right"] / df["ore_walks_told"].where(df["ore_walks_told"] > 0)

    parts = [c for c in SHAPING if c in df]
    if parts:
        has_parts = df[parts].notna().any(axis=1)
        df["reward_core"] = (df["episode_reward"] - df[parts].fillna(0).sum(axis=1)).where(has_parts)

    out = []
    for _, g in df.groupby("run"):
        g = g.sort_values("timestamp", kind="stable").copy()
        # Evaluation episodes don't train, so they don't advance either counter
        is_train = g["source"].isin(TRAINING)
        g["global_steps"] = g["steps"].where(is_train, 0).cumsum()
        g["episode_no"] = _episode_share(g).where(is_train, 0).cumsum()
        out.append(g)
    return pd.concat(out, ignore_index=True)


# The dashboard asks for the same runs at every click and every 30 s. A folder is read again when one of its files changed, and
# only the newest version of the last few folders stays in memory (a run that's going has a new version every 30 s, and keeping
# them all took gigabytes next to the learner)
KEEP_FOLDERS = 8
_frames, _frames_lock = OrderedDict(), threading.Lock()  # {folder: (signature, frame)}, shared by all open dashboards


def run_files(metrics_dir=METRICS_DIR):
    """{folder: signature}: metrics/runs/<run_id>/ (one per training run, written by train_dqn), anything copied in from
    another machine (any folder below metrics/), and the old flat metrics/*.csv."""
    return {folder: _signature(paths + [os.path.join(folder, "learner.csv"), os.path.join(folder, "run_info.json")])
            for folder, paths in _metric_folders(metrics_dir).items()}


def folder_frame(folder, signature, metrics_dir=METRICS_DIR):
    """_load_folder, or what it gave last time if nothing changed since. Don't change the frame in place."""
    with _frames_lock:
        have = _frames.get(folder)
        if have is None or have[0] != signature:
            have = (signature, _load_folder(folder, metrics_dir, [path for path, *_ in signature]))
        _frames[folder] = have
        _frames.move_to_end(folder)
        while len(_frames) > KEEP_FOLDERS:
            _frames.popitem(last=False)
        return have[1]


def load_metrics(metrics_dir=METRICS_DIR):
    """
    All episodes of all runs with derived columns, or an empty frame. Every folder is read on its own, so two machines' runs
    never merge, even if they ran at the same time. (The dashboard itself only loads the runs that are picked.)
    """
    frames = [folder_frame(folder, files, metrics_dir) for folder, files in run_files(metrics_dir).items()]
    frames = [d for d in frames if len(d)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data(show_spinner=False, max_entries=512)
def _runs_in(folder, signature, metrics_dir):
    """What the run picker shows of a folder: {run: when it began, episodes, steps, where, experiment}."""
    df, out = folder_frame(folder, signature, metrics_dir), {}
    for run, g in df.groupby("run") if len(df) else ():
        train = g[g["source"].isin(TRAINING)]
        out[run] = {"folder": folder, "began": g["timestamp"].min(), "episodes": round(_episode_share(train).sum()),
                    "steps": float(train["steps"].sum()), "origin": str(g["origin"].iloc[0]),
                    "experiment": str(g["experiment"].iloc[0]) if "experiment" in g else ""}
    return out


def _episode_share(g):
    """What an episode counts of the run's episodes: 1, a restart less (restarts.py: it's shorter)."""
    return g["episode_share"].fillna(1.0) if "episode_share" in g else pd.Series(1.0, index=g.index)


def all_runs(files, metrics_dir=METRICS_DIR):
    """{run: _runs_in's facts and its label}, newest first."""
    runs = {run: info for folder, signature in files.items() for run, info in _runs_in(folder, signature, metrics_dir).items()}
    several = len({info["experiment"] for info in runs.values()}) > 1  # the same name everywhere says nothing
    for info in runs.values():
        parts = [f"{info['began']:%d %b %H:%M}", f"{short(info['steps'])} steps", f"{info['episodes']:,} episodes",
                 info["origin"], info["experiment"] if several else ""]
        info["label"] = " · ".join(p for p in parts if p)
    return dict(sorted(runs.items(), key=lambda r: r[1]["began"], reverse=True))


def auto_window(episodes):
    """
    How many episodes to smooth over, from the length of the run. A yes/no value like "finishes stage 3" jumps between 0 and
    100% over 12 episodes, and a cluster run has thousands.
    """
    return next((w for w in (12, 25, 50, 100) if w >= episodes / 40), 200)


def rolling_mean(g, col, window):
    """Rolling mean over episodes. Failure rates are pooled: all failures / all attempts in the window."""
    weight = POOLED.get(col)
    if weight in g and g[weight].notna().any():
        attempts = g[weight].fillna(0)
        fails = (g[col].fillna(0) * attempts).rolling(window, min_periods=1).sum()
        total = attempts.rolling(window, min_periods=1).sum()
        return (fails / total.where(total > 0)).dropna()
    return g[col].dropna().rolling(window, min_periods=1).mean()


def rolling(g, col, x, window):
    """Rolling mean and 25-75% band of one metric over episodes of all actors."""
    g = g[g[x].notna()]
    mean = rolling_mean(g, col, window)
    r = g[col].dropna().rolling(window, min_periods=1)
    out = pd.DataFrame({"x": g[x], "raw": g[col], "mean": mean, "lo": r.quantile(0.25), "hi": r.quantile(0.75)})
    out = out.dropna(subset=["mean"])
    if len(out) > MAX_POINTS:
        step = -(-len(out) // MAX_POINTS)
        keep = out.iloc[::step]
        out = keep if keep.index[-1] == out.index[-1] else pd.concat([keep, out.tail(1)])
    return out


def eval_curve(g, col, x, window):
    """
    Greedy evals as {x, mean, n games}: one point per eval sweep, all its games together (single games jump between 0 and
    100% in a yes/no metric). The few evals between the sweeps are left out then. A run without sweeps gets a rolling mean.
    """
    g = g[g[x].notna()]
    if "eval_sweep" not in g or g["eval_sweep"].isna().all():
        r = rolling(g, col, x, window)
        return r.assign(n=range(1, len(r) + 1)).assign(n=lambda d: d["n"].clip(upper=window))
    g = g[g["eval_sweep"].notna()]
    sweep, weight = g["eval_sweep"], POOLED.get(col)
    if weight in g and g[weight].notna().any():  # as in rolling_mean: all failures / all attempts
        attempts = g[weight].fillna(0)
        total = attempts.groupby(sweep).sum()
        mean = (g[col].fillna(0) * attempts).groupby(sweep).sum() / total.where(total > 0)
    else:
        mean = g[col].groupby(sweep).mean()
    return pd.DataFrame({"x": g[x].groupby(sweep).mean(), "mean": mean,
                         "n": g[col].groupby(sweep).count()}).dropna(subset=["mean"])


def failure_table(g, last_n):
    """Summed failure reasons of the last N episodes. Each CSV row only lists that episode's top 5."""
    counts = {}
    if "top_failure_reasons" in g:
        for text in g["top_failure_reasons"].dropna().astype(str).tail(last_n):
            for reason, n in re.findall(r"(.+?) x(\d+)(?:; |$)", text):
                reason = reason.replace("ERROR: ", "").replace(" at (#, #)", "").strip()
                counts[reason] = counts.get(reason, 0) + int(n)
    return pd.Series(counts, dtype="int64").sort_values(ascending=False)


# ---------------------------------------------------------------- charts
def _rgba(hex_color, alpha):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def _finish(fig, mode, height):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=56, b=8), hovermode="x unified",
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", x=0, y=1, xref="container", yref="container", yanchor="top"))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor=GRID[mode], zeroline=False)
    return fig


def trend_panels(df, runs, names, metrics, x, window, band, points, mode):
    """
    One panel per metric (each with its own scale, shared x zoom). Colour = run, dash-dotted = restarts from saved
    game states, dotted with diamonds = greedy eval on the newest weights, dashed with squares = greedy eval of one
    saved network, solid with circles = of the averaged network. Evals have one point per sweep (eval_curve).
    """
    cols = 1 if len(metrics) == 1 else 2 if len(metrics) <= 6 else 3
    rows = -(-len(metrics) // cols)
    height = 420 if len(metrics) == 1 else 60 + 250 * rows
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[label(m) + (" ⓘ" if m in HELP else "") for m in metrics],
                        vertical_spacing=min(0.12, 70 / height), horizontal_spacing=0.06)
    for title, m in zip(fig.layout.annotations, metrics):
        title.font.size = 14
        if m in HELP:
            title.hovertext = "<br>".join(textwrap.wrap(HELP[m], 70))
    seen = set()
    for k, m in enumerate(metrics):
        pos = dict(row=k // cols + 1, col=k % cols + 1)
        fmt = number_format(m)
        for run in runs:
            color = PALETTE[mode][list(names).index(run) % len(PALETTE[mode])]
            for source in SOURCES:
                g = df[(df["run"] == run) & (df["source"] == source)]
                if m not in g or g[m].notna().sum() == 0:
                    continue
                name = names[run].split(" · ")[0] + " · " + SOURCES[source].lower()
                show = name not in seen
                seen.add(name)
                if source not in TRAINING:
                    s = eval_curve(g, m, x, window)
                    dash, symbol = {"eval_fixed": ("dash", "square"), "eval_average": ("solid", "circle")}.get(
                        source, ("dot", "diamond"))
                    if points:
                        fig.add_trace(go.Scattergl(x=g[x], y=g[m], mode="markers", legendgroup=name,
                                                   marker=dict(size=4, color=_rgba(color, 0.35)), showlegend=False,
                                                   hoverinfo="skip"), **pos)
                    fig.add_trace(go.Scatter(x=s["x"], y=s["mean"], name=name, legendgroup=name, showlegend=show,
                                             mode="lines+markers", line=dict(color=color, width=2, dash=dash),
                                             marker=dict(size=9, symbol=symbol, line=dict(width=2, color=SURFACE[mode])),
                                             customdata=s["n"], hovertemplate=f"%{{y:{fmt}}} (%{{customdata}} games)"),
                                  **pos)
                    continue
                r = rolling(g, m, x, window)
                # The band is per episode, so it doesn't fit around a rate pooled over attempts, and for a yes/no value it's
                # only ever 0 or 100%
                if band and m not in POOLED and source == "train" and not g[m].dropna().isin((0, 1)).all():
                    for edge, fill in (("hi", None), ("lo", "tonexty")):
                        fig.add_trace(go.Scatter(x=r["x"], y=r[edge], mode="lines", line=dict(width=0), fill=fill,
                                                 fillcolor=_rgba(color, 0.15), legendgroup=name, showlegend=False,
                                                 hoverinfo="skip"), **pos)
                if points:
                    fig.add_trace(go.Scattergl(x=r["x"], y=r["raw"], mode="markers", legendgroup=name,
                                               marker=dict(size=4, color=_rgba(color, 0.35)), showlegend=False,
                                               hoverinfo="skip"), **pos)
                fig.add_trace(go.Scatter(x=r["x"], y=r["mean"], name=name, legendgroup=name, showlegend=show,
                                         mode="lines" if len(r) > 1 else "markers",
                                         line=dict(color=color, width=2, dash="solid" if source == "train" else "dashdot"),
                                         hovertemplate=f"%{{y:{fmt}}}"), **pos)
        fig.update_yaxes(tickformat=".0%" if is_rate(m) else None, **pos)
    fig.update_xaxes(matches="x")
    return _finish(fig, mode, height)


def trend_overlay(df, run, metrics, x, window, mode):
    """All metrics in one chart, each scaled to 0-1 so shapes can be compared. Hover shows real values."""
    fig = go.Figure()
    g = df[(df["run"] == run) & (df["source"] == "train")]
    for k, m in enumerate(metrics[:len(PALETTE[mode])]):
        if m not in g or g[m].notna().sum() == 0:
            continue
        r = rolling(g, m, x, window)
        lo, hi = r["mean"].min(), r["mean"].max()
        fig.add_trace(go.Scatter(x=r["x"], y=(r["mean"] - lo) / (hi - lo) if hi > lo else r["mean"] * 0 + 0.5,
                                 name=label(m), customdata=r["mean"], line=dict(color=PALETTE[mode][k], width=2),
                                 hovertemplate=f"%{{customdata:{number_format(m)}}}"))
    fig.update_yaxes(title="scaled: 0 = lowest, 1 = highest")
    return _finish(fig, mode, 520)


def stacked_share(df, run, columns, x, window, mode):
    fig = go.Figure()
    g = df[(df["run"] == run) & (df["source"] == "train")]
    for c in columns:
        action = c.split("_", 1)[1]  # (its own colour, also when some of the others never came up)
        r = rolling(g, c, x, window)
        fig.add_trace(go.Scatter(x=r["x"], y=r["mean"], name=action.replace("_", " "), stackgroup="one",
                                 line=dict(width=2, color=SURFACE[mode]), fillcolor=PALETTE[mode][ACTIONS.index(action)],
                                 hovertemplate="%{y:.0%}"))
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    return _finish(fig, mode, 460)


def bar_chart(series, mode):
    s = series.iloc[::-1]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker=dict(color=PALETTE[mode][0], cornerradius=4),
                           text=s.values, textposition="outside", cliponaxis=False, hovertemplate="%{x:,}<extra></extra>"))
    fig = _finish(fig, mode, 80 + 34 * len(s))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(automargin=True, showgrid=False)
    return fig


# ---------------------------------------------------------------- page section
# What the controls of this tab are set to at first
CHOICES = {"mv_runs": [], "mv_x": next(iter(X_AXES)), "mv_span": "Everything", "mv_window": AUTO, "mv_live": True,
           # Only the training curves: the evals are single points per episode and bury them. (The Restarts preset switches its
           # episodes on: apply_preset)
           "mv_sources": ["train"], "mv_view": "Trends", "mv_preset": None, "mv_metrics": PRESETS["Overview"],
           "mv_band": True, "mv_points": False, "mv_eps": (0.0, 1.0), "mv_maps": [], "mv_kits": [], "mv_split_kits": False}


def render_metrics(metrics_dir=METRICS_DIR):
    """
    The whole tab. Streamlit forgets what a control is set to as soon as it isn't drawn once: in another view, or when a button
    in the sidebar restarts the page before it gets here. So the choices are kept on the side.
    """
    kept = st.session_state.setdefault("mv_kept", dict(CHOICES))
    for key in CHOICES:
        st.session_state[key] = st.session_state.get(key, kept[key])
    try:
        _render(metrics_dir)
    finally:
        kept.update({key: st.session_state[key] for key in CHOICES if key in st.session_state})


def _pick_runs(runs):
    """Keeps the picked runs up to date: follows a newly started run by itself, unless other runs were picked by hand."""
    newest, previous = next(iter(runs)), st.session_state.get("mv_newest")
    if previous is None or (newest != previous and st.session_state["mv_runs"] == [previous]):
        st.session_state["mv_runs"] = [newest]
    st.session_state["mv_newest"] = newest
    st.session_state["mv_runs"] = [r for r in st.session_state["mv_runs"] if r in runs]  # files may be deleted


def _more_filters(df):
    """The filters one rarely needs: ((lowest, highest epsilon), maps, kits, a line per kit?, spread?, single episodes?)."""
    maps = sorted(df["map"].dropna().astype(str).unique()) if "map" in df else []
    st.session_state["mv_maps"] = [m for m in st.session_state["mv_maps"] if m in maps]
    band = st.toggle("Show spread (25–75%)", key="mv_band")
    points = st.toggle("Show single episodes", key="mv_points")
    eps = st.slider("Epsilon of the episode", 0.0, 1.0, step=0.01, key="mv_eps",
                    help="Each actor explores differently. Lower the top end to see only the actors that mostly exploit.")
    picked_maps = st.multiselect("Maps", maps, placeholder="All maps", key="mv_maps")
    kits, split = [], False
    if len(set(df["kit"].dropna()) if "kit" in df else ()) > 1:  # only the runs of the kit curriculum (Dec 16-18 2026)
        kits = st.pills("Starting kits", KITS, selection_mode="multi", key="mv_kits", help="None picked = all.")
        split = st.toggle("A line per kit", key="mv_split_kits", help="Trends: one line per kit of each run.")
    return eps, picked_maps, kits, split, band, points


def _filtered(df, runs, sources, eps, maps, kits, span):
    data = df[df["run"].isin(runs) & df["source"].isin(sources or [])]
    if "epsilon" in data:
        data = data[data["epsilon"].isna() | data["epsilon"].between(*eps)]
    if maps:
        data = data[data["map"].astype(str).isin(maps)]
    if "kit" not in data:
        data = data.assign(kit=pd.NA)
    data = data.assign(kit=data["kit"].fillna("full"))  # runs before the kit curriculum: full kit
    if kits:
        data = data[data["kit"].isin(kits)]
    if span != "Everything":
        n = int(re.search(r"\d+", span).group()) if re.search(r"\d+", span) else 1
        parts = []
        for _, g in data.groupby("run"):
            if "hour" in span:
                parts.append(g[g["timestamp"] >= g["timestamp"].max() - pd.Timedelta(hours=n)])
            else:
                parts.append(g[g["episode_no"] > g["episode_no"].max() - n])
        data = pd.concat(parts) if parts else data
    return data


def _render(metrics_dir):
    # Streamlit rebuilds a Plotly chart whenever its data changes, which resets zoom and hidden legend entries. With "Live"
    # off the runs stay as they were at that moment, so the charts stay put while you inspect them.
    if st.session_state["mv_live"] or "mv_files" not in st.session_state:
        st.session_state["mv_files"], st.session_state["mv_frames"] = run_files(metrics_dir), {}
    files, frames = st.session_state["mv_files"], st.session_state["mv_frames"]
    runs_there = all_runs(files, metrics_dir) if files else {}
    if not runs_there:
        st.info("No finished episodes yet. The charts appear here as soon as an actor finishes its first episode.")
        return
    names = {run: info["label"] for run, info in runs_there.items()}
    mode = theme()
    _pick_runs(runs_there)

    # --- What to look at (scopes everything below) ---
    f1, f2, f3, f4 = st.columns([4, 2, 2, 2])
    picked = f1.multiselect("Runs", list(names), format_func=names.get, max_selections=MAX_RUNS, key="mv_runs",
                            help="Pick several to compare them.")
    x_name = f2.selectbox("X axis", list(X_AXES), key="mv_x")
    span = f3.selectbox("Range", ["Everything", "Last hour", "Last 3 hours", "Last 12 hours",
                                  "Last 50 episodes", "Last 200 episodes"], key="mv_span")
    window = f4.selectbox("Smoothing", WINDOWS, key="mv_window",
                          format_func=lambda w: w if w == AUTO else f"{w} episode{'s' if w > 1 else ''}",
                          help="Rolling mean over this many finished episodes, all actors together. Automatic: the longer the "
                               "run, the more (12 for a small one, 100 for 4000 episodes).")
    runs = [r for r in names if r in picked]
    if window == AUTO:
        window = auto_window(max((runs_there[r]["episodes"] for r in runs), default=0))
    for folder in {runs_there[r]["folder"] for r in runs}:
        if folder not in frames:
            frames[folder] = folder_frame(folder, files[folder], metrics_dir)
    loaded = [frames[folder] for folder in sorted({runs_there[r]["folder"] for r in runs})]
    df = pd.concat(loaded, ignore_index=True) if loaded else pd.DataFrame()

    with st.container(horizontal=True, vertical_alignment="bottom"):
        sources = st.pills("Games", list(SOURCES), selection_mode="multi", format_func=SOURCES.get, key="mv_sources",
                           help="**Training**: from nothing (or a starting kit). **Restarts**: training episodes that began at "
                                "a saved game state, so further up (from 23 Dec 2026).\n\nThe others don't explore and play "
                                "on maps he never trains on. **Greedy eval**: the learner's newest weights as they change, ~14 "
                                "versions per episode (all evals before 21 Dec 2026). **Saved network**: one version plays the "
                                "whole episode, in a sweep the file in sweep_weights/. That's how good a network is that you "
                                "save and play. **Averaged network**: the same with the running average over about the last "
                                "tenth of the training, what jimbo_dqn_weights.pth holds (from 24 Dec 2026). They show one "
                                "point per sweep, hover to see how many games are in it.")
        st.space("stretch")
        with st.popover("More filters", icon=":material/tune:"):
            eps, maps, kits, split_kits, band, points = _more_filters(df)
        folders = sorted({os.path.relpath(runs_there[r]["folder"], metrics_dir) for r in runs} - {"."})
        # (a callable: zipped when clicked, not on every refresh)
        st.download_button("Export", lambda: _zip_folders(folders, metrics_dir), "factorio_runs.zip", "application/zip",
                           key="mv_export", icon=":material/download:", disabled=not folders,
                           help="The picked runs as a .zip. Unzip it into the metrics folder of another machine to see them there.")
        st.toggle("Live", key="mv_live", help="New episodes show up within 30 s, and each redraw resets the zoom. "
                                                    "Switch it off to freeze the charts while you zoom in.")
    if not runs:
        st.info("Pick at least one run.")
        return
    data = _filtered(df, runs, sources, eps, maps, kits, span) if len(df) else df  # (empty: its folder was just deleted)
    if data.empty:
        st.warning("No episodes match these filters.")
        return
    x = X_AXES[x_name]
    newest = data[(data["run"] == runs[0]) & (data["source"] == "train")]

    # --- How to look at it ---
    # (these two presets are offered as soon as a picked run has restarts, also while they aren't shown)
    scope = df[df["run"].isin(runs)]
    numeric = sorted((c for c in data.columns
                      if pd.api.types.is_numeric_dtype(data[c]) and c not in NOT_METRICS | {"episode_no"}
                      and (data[c].notna().any() or (c in PRESETS["Restarts"] + PRESETS["Run-ups"] and scope[c].notna().any()))),
                     key=lambda c: label(c).lower())
    metrics = []
    with st.container(horizontal=True, vertical_alignment="center"):
        view = st.segmented_control("View", ["Trends", "Compare shapes", "Action mix", "Failure reasons", "Table"],
                                    key="mv_view", label_visibility="collapsed") or "Trends"
        if view in ("Trends", "Compare shapes"):
            # Drop saved metrics the current selection doesn't have (older runs have fewer columns), and never keep
            # more than the multiselect allows (a session saved before a preset got trimmed would raise otherwise)
            st.session_state["mv_metrics"] = [m for m in st.session_state["mv_metrics"] if m in numeric][:MAX_PANELS]
            st.space("stretch")
            with st.popover("Choose metrics", icon=":material/checklist:"):
                metrics = st.multiselect(f"Up to {MAX_PANELS}, type to search. Empty = the preset", numeric, format_func=label,
                                         key="mv_metrics", max_selections=MAX_PANELS)
            # (Escape empties the list, and without this all charts would be gone)
            metrics = metrics or [m for m in PRESETS[st.session_state.get("mv_preset") or "Overview"] if m in numeric]

    if view in ("Trends", "Compare shapes"):
        def apply_preset():
            p = st.session_state.get("mv_preset")
            shown = st.session_state.get("mv_sources") or []
            more = [s for s in SHOWN_WITH.get(p, ()) if s not in shown and (scope["source"] == s).any()]
            if more:
                st.session_state["mv_sources"] = [*more, *shown]
            if p:
                st.session_state["mv_metrics"] = [m for m in PRESETS[p]
                                                  if m in st.session_state["mv_options"]][:MAX_PANELS]
        st.session_state["mv_options"] = numeric
        st.pills("Presets", [p for p, ms in PRESETS.items() if any(m in numeric for m in ms)], key="mv_preset",
                 on_change=apply_preset, label_visibility="collapsed")
        if not metrics:
            st.info("The picked runs don't have these numbers. Pick another preset or metric.")
        elif view == "Trends":
            t_data, t_runs, t_names = data, runs, names
            if split_kits:  # one pseudo-run per (run, kit); deepest kit first, at most 8 lines (the palette)
                t_data = data.assign(run=data["run"].astype(str) + "|" + data["kit"].astype(str))
                present = set(t_data["run"])
                t_runs = [f"{r}|{k}" for r in runs for k in KITS if f"{r}|{k}" in present][:len(PALETTE[mode])]
                # " – ", not " · ": trend_panels cuts names at the first " · "
                t_names = {r: (f"{names[r.split('|')[0]].split(' · ')[0]} – kit {r.split('|')[1]}"
                               if len(runs) > 1 else f"kit {r.split('|')[1]}") for r in t_runs}
            st.plotly_chart(trend_panels(t_data, t_runs, t_names, metrics, x, window, band, points, mode),
                            width="stretch", key="mv_trends", config={"displaylogo": False})
            st.caption(f"Every point is the mean of {window} episodes. Drag to zoom all panels together, double-click to reset, "
                       "click a legend entry to hide it, point at a title with ⓘ to see what it means. Failure rates count all "
                       "failures over all attempts in those episodes.")
        else:
            if len(runs) > 1:
                st.caption(f"Showing run {names[runs[0]].split(' · ')[0]} only.")
            if len(metrics) > len(PALETTE[mode]):
                st.caption(f"Showing the first {len(PALETTE[mode])} metrics.")
            st.plotly_chart(trend_overlay(data, runs[0], metrics, x, window, mode),
                            width="stretch", key="mv_overlay", config={"displaylogo": False})
    elif view == "Action mix":
        shares = [f"share_{a}" for a in ACTIONS if f"share_{a}" in newest and newest[f"share_{a}"].gt(0).any()]
        if shares:
            st.plotly_chart(stacked_share(newest, runs[0], shares, x, window, mode),
                            width="stretch", key="mv_mix", config={"displaylogo": False})
        else:
            st.info("This run has no action counts. They are logged from the next training run on.")
    elif view == "Failure reasons":
        reasons = failure_table(newest, window).head(12)
        if len(reasons):
            st.plotly_chart(bar_chart(reasons, mode), width="stretch", key="mv_fail",
                            config={"displaylogo": False})
            st.caption(f"Last {min(window, len(newest))} training episodes. Each episode only logs its five most "
                       "common reasons, so rarer ones are undercounted.")
        else:
            st.info("No failures logged in this selection.")
    else:
        table = data.sort_values("timestamp", ascending=False).drop(columns=["run_id"], errors="ignore")
        front = ["timestamp", "source", "actor_id", "episode", "map", "start_rung", "best_rung", "episode_reward"]
        table = table[[c for c in front if c in table] + [c for c in table if c not in front]]
        st.dataframe(table, width="stretch", hide_index=True, height=420, key="mv_table")
        st.download_button("Download as CSV", lambda: table.to_csv(index=False), "metrics_selection.csv", "text/csv",
                           key="mv_download")
