import json
import time
import torch
import numpy as np
import rcon_bridge.rcon_bridge as bridge
import Edging
import math
import re
from collections import Counter
from parsers import parse_entity, Entity, parse_resource
from features import transform_entities, map_items, compute_bounds, unnormalize_coord
from FactorioHGNN import preprocess_features_for_gnn, create_functional_hypergraph, create_grid_hypergraph
from GNNtoFactorio import translateGNNtoFactorio
from ActionMasking import get_action_masks
from OrePatchDetector import OrePatchDetector
from mappings import ID_TO_ITEM, ID_TO_ACTION


# ============================================================
# REWARD DEFINITION
# Kept in one place so it is identical across all RQ1 ablations (H_grid only / pairwise / dual).
# Per-step rewards stay roughly within [-0.1, 5] (previously -0.5 ... 300).
# ============================================================
REWARD = {
    # An action the game rejected (reported via "ERROR" from control.lua)
    "failed_action": -0.1,

    # Hand crafting of useful early items, decaying, capped
    "craft_k": 0.2,
    "craft_alpha": 0.2,
    "craft_cap": 30,

    # Potential-based shaping (Ng et al. 1999): r += gamma * Phi(s') - Phi(s)
    # Phi_edges   = edge_k    * ln(1 + functional edges)       (diminishing: no edge spam)
    # Phi_working = working_k * machines currently working     (must stay working to keep it)
    # Building then tearing down nets <= 0, so place/mine loops cannot be farmed.
    "edge_k": 1.0,
    "working_k": 0.5,

    # Automated output (products_finished of machines), high-water mark, per item
    "production": {
        "electronic-circuit": 0.5,
        "iron-gear-wheel": 0.15,
        "copper-cable": 0.15,
    },
    "production_default": 0.05,  # plates, bricks, everything else

    # One-time inventory milestones (small: reachable by hand, so they must not dominate)
    "milestones": {
        "iron-ore": 0.5, "copper-ore": 0.5, "coal": 0.5, "stone": 0.5,
        "iron-plate": 1.0, "copper-plate": 1.0,
        "iron-gear-wheel": 2.0, "copper-cable": 2.0,
        "electronic-circuit": 5.0,
    },
    "milestone_default": 0.1,
}

USEFUL_EARLY_CRAFTS = {
    "stone-furnace", "burner-mining-drill", "electric-mining-drill",
    "burner-inserter", "inserter", "transport-belt", "small-electric-pole",
    "assembling-machine-1", "iron-gear-wheel", "copper-cable", "electronic-circuit",
    "boiler", "steam-engine", "offshore-pump"
}

# Entities that actually produce/process something. Used for the "working machines" potential and
# for deciding which functional edges count (an edge must touch one of these).
PRODUCTION_ENTITIES = {
    "burner-mining-drill", "electric-mining-drill", "pumpjack",
    "stone-furnace", "steel-furnace",
    "assembling-machine-1", "assembling-machine-2",
    "chemical-plant", "oil-refinery", "lab",
    "boiler", "steam-engine", "offshore-pump",
}

STATUS_WORKING = 1


class PatchNode:
    """Helper class to represent an ore patch center as a graph node."""
    def __init__(self, ore_name, x, y):
        # type is set to something not in MACHINE_NAME_MAP so it maps to 0 (None)
        self.type = "resource-patch"
        self.x = x
        self.y = y
        # features.py looks for 'ore_name' to set the mining_target feature
        self.ore_name = ore_name


class FactorioEnv:
    def __init__(self, config, rcon_port=None, actor_id=0):
        self.cfg = config
        self.actor_id = actor_id
        self.gamma = float(getattr(config, "GAMMA", 0.99))
        # 0 = game runs freely (old behaviour); >0 = exactly this many game ticks per agent step
        self.ticks_per_step = int(getattr(config, "TICKS_PER_STEP", 0))

        # Use dynamic port if provided by the Actor, otherwise fallback to config
        active_port = rcon_port if rcon_port is not None else self.cfg.RCON_PORT

        self.receiver = bridge.Rcon_reciever(
            self.cfg.RCON_HOST,
            self.cfg.RCON_PASSWORD,
            active_port
        )
        self.current_bounds = None
        self.current_patches = []
        self.patch_nodes = []

        # Movement State Tracking
        self.move_state = {'active': False, 'target': (0.0, 0.0), 'timer': 0}
        self._reset_episode_state()

    # ------------------------------------------------------------------ episode bookkeeping
    def _reset_episode_state(self):
        self.milestones = set()
        self.max_total_production_seen = 0.0
        self.successful_crafts = 0
        self.patch_nodes = []
        self.reward_breakdown = self._init_reward_breakdown()
        self.move_state = {'active': False, 'target': (0.0, 0.0), 'timer': 0}

        # Potential-based shaping state
        self._phi_edges = 0.0
        self._phi_working = 0.0

        # Graph cache (functional hypergraph is only rebuilt when the set of buildings changes)
        self._current_edge_count = 0
        self._last_signature = None
        if hasattr(self, "_last_H_func"):
            del self._last_H_func
        self.graph_rebuilds = 0

        # Unshaped task metrics for evaluation / RQ1 comparisons
        self.steps = 0
        self.failed_actions = 0
        self.working_sum = 0
        self.raw_products = 0
        self.actions_by_type = Counter()
        self.failures_by_type = Counter()
        self.failure_reasons = Counter()

        # Game time per agent step
        self._last_tick = None
        self.tick_deltas = []

    def _init_reward_breakdown(self):
        """Helper to create a fresh reward tracker."""
        return {
            "failed_action": {"sum": 0.0, "count": 0},
            "crafting_reward": {"sum": 0.0, "count": 0},
            "edge_shaping": {"sum": 0.0, "count": 0},
            "working_shaping": {"sum": 0.0, "count": 0},
            "production_reward": {"sum": 0.0, "count": 0},
            "milestone_reward": {"sum": 0.0, "count": 0},
        }

    def _add(self, key, value, count=1):
        self.reward_breakdown[key]["sum"] += value
        self.reward_breakdown[key]["count"] += count
        return value

    # ------------------------------------------------------------------ reset
    def reset(self):
        self._reset_episode_state()

        try:
            self.receiver.connect()
            print("RCON Connected.")
            self.receiver.reset()
            time.sleep(5.0)  # Allow some time for the world to reset
            self.receiver.set_tick_mode(self.ticks_per_step)

            # 1. Scan Ores ONCE per episode
            raw_ores = self.receiver.scan_ore()

            time.sleep(2.0)
            # 2. Process into Patches (Midpoints)
            if raw_ores:
                detector = OrePatchDetector(raw_ores)
                patches = detector.process_patches()

                for p in patches:
                    center = p['center']
                    self.patch_nodes.append(
                        PatchNode(p['ore_type'], center[0], center[1])
                    )

                print(f"[actor {self.actor_id}] Processed {len(raw_ores)} ore entities into {len(self.patch_nodes)} patch centers.")
                self.current_patches = patches

            obs = self.get_observation()
            self._last_obs = obs
            self._record_tick()

            # Baselines so the agent is only rewarded for NEW progress
            self.max_total_production_seen = self._weighted_production()
            for item in self._last_raw_player.get("inventory", []):
                if item.get("count", 0) > 0:
                    self.milestones.add(item.get("name", "unknown"))
            self._phi_edges, self._phi_working = self._potentials()

            return obs
        except Exception as e:
            print(f"Connection failed: {e}")
            return None

    def close(self):
        self.receiver.disconnect()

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
        # 1. Fetch Data
        if scan_entities or not hasattr(self, '_last_raw_entities'):
            raw_entities = self.receiver.scan_entities()
            self._last_raw_entities = raw_entities
        else:
            raw_entities = self._last_raw_entities

        if char_info or not hasattr(self, '_last_raw_player'):
            raw_player = self.receiver.char_info()
            self._last_raw_player = raw_player
        else:
            raw_player = self._last_raw_player

        # 2. Parse & Features (node features carry status/energy/recipe, so they are rebuilt every step)
        machine_entities = [parse_entity(e['machine_name'], e) for e in raw_entities]
        all_entities = machine_entities + self.patch_nodes

        self.current_bounds = compute_bounds(all_entities, char_info=raw_player)
        player_info = map_items(raw_player, self.current_bounds)

        features = transform_entities(all_entities, bounds=self.current_bounds)
        # 3. Tensors
        # Player info is inserted here into node_features
        node_features = preprocess_features_for_gnn(features, player_info=player_info)
        total_nodes = node_features.shape[0]

        # 4. Hypergraphs
        p_pos = raw_player.get('pos', {'x': 0, 'y': 0})
        player_ent = Entity('player', int(p_pos.get('x', 0)), int(p_pos.get('y', 0)))

        grid_entities = all_entities + [player_ent]
        H_grid = create_grid_hypergraph(grid_entities, grid_size=10)

        # 5. Functional Hypergraph: only rebuilt (incl. the extra RCON bbox scan) when buildings changed
        signature = self._structure_signature(raw_entities)
        if (signature != self._last_signature or not hasattr(self, '_last_H_func')
                or self._last_H_func.shape[0] != total_nodes):
            functional_edges = Edging.translateEntitesToEdges(self.receiver, raw_entities=raw_entities)
            self._current_edge_count = self._count_functional_edges(functional_edges)

            # No zero row concatenation (dont ask lol)
            # We pass 'total_nodes' (which includes the player) directly to the creator
            H_func = create_functional_hypergraph(raw_entities, functional_edges, total_nodes=total_nodes)
            self._last_H_func = H_func
            self._last_signature = signature
            self.graph_rebuilds += 1
        else:
            H_func = self._last_H_func

        if H_grid.shape[0] != H_func.shape[0]:
            # This print helps debug if it happens again
            print(f"Shape Mismatch! Grid: {H_grid.shape}, Func: {H_func.shape}")
            if H_grid.shape[0] > H_func.shape[0]:
                padding = torch.zeros((H_grid.shape[0] - H_func.shape[0], H_func.shape[1]))
                H_func = torch.cat([H_func, padding], dim=0)

        H = torch.cat([H_grid, H_func], dim=1)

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

        # 1. Action Logic
        if action_idx == 0:  # Action: MOVE_TO
            if self.move_state['active']:
                # IGNORE NEW MOVE COMMANDS while moving (masked anyway)
                should_send_rcon = False
                log_msg = "Move ignored (Already moving)"
            else:
                self.move_state['active'] = True
                self.move_state['target'] = (final_x, final_y)
                self.move_state['timer'] = 0

        if should_send_rcon:
            log_msg = translateGNNtoFactorio(
                final_x, final_y, action_idx, item_idx, rotation_idx, self.receiver, verbose=self.cfg.VERBOSE
            )
        action_failed = "FAILED" in log_msg
        act_name = ID_TO_ACTION.get(action_idx, str(action_idx))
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
        tick_delta = self._record_tick()

        # 4. Update Movement State
        if self.move_state['active']:
            self.move_state['timer'] += 1
            px = self._last_raw_player.get('pos', {}).get('x', 0)
            py = self._last_raw_player.get('pos', {}).get('y', 0)
            tx, ty = self.move_state['target']
            if math.sqrt((px - tx) ** 2 + (py - ty) ** 2) < 2.0 or self.move_state['timer'] >= 50:
                self.move_state['active'] = False

        reward = self._compute_reward(action_failed, action_idx, item_idx)

        info = {
            "reward_breakdown": self.reward_breakdown,
            "action_failed": action_failed,
            "ticks_elapsed": tick_delta,
        }
        # No early termination: episodes are truncated at MAX_TIMESTEPS (done=False keeps bootstrapping
        # correct, and potential-based shaping would need Phi(terminal)=0 otherwise).
        return next_obs, reward, False, info

    # ------------------------------------------------------------------ reward pieces
    def _working_machines(self):
        return sum(
            1 for e in self._last_raw_entities
            if e.get('machine_name', '') in PRODUCTION_ENTITIES and int(e.get('status', 0) or 0) == STATUS_WORKING
        )

    def _weighted_production(self):
        total = 0.0
        raw = 0
        for e in self._last_raw_entities:
            finished = e.get('products_finished', 0)
            try:
                finished = int(finished)
            except (TypeError, ValueError):  # Lua sends "None" for some entities
                continue
            recipe = e.get('recipe_name', '')
            total += finished * REWARD["production"].get(recipe, REWARD["production_default"])
            raw += finished
        self._last_raw_products = raw
        return total

    def _potentials(self):
        phi_e = REWARD["edge_k"] * math.log1p(self._current_edge_count)
        phi_w = REWARD["working_k"] * self._working_machines()
        return phi_e, phi_w

    def _compute_reward(self, action_failed, action_idx, item_idx=0):
        reward = 0.0
        self.steps += 1

        # 1. Rejected actions
        if action_failed:
            self.failed_actions += 1
            reward += self._add("failed_action", REWARD["failed_action"])

        # 2. Useful hand crafting (decaying, capped)
        if action_idx == 2 and not action_failed:
            crafted_name = ID_TO_ITEM.get(item_idx, "none")
            if crafted_name in USEFUL_EARLY_CRAFTS and self.successful_crafts < REWARD["craft_cap"]:
                r = REWARD["craft_k"] / (1.0 + REWARD["craft_alpha"] * self.successful_crafts)
                reward += self._add("crafting_reward", r)
                self.successful_crafts += 1

        # 3. Potential-based shaping on topology (edges) and sustained operation (working machines)
        phi_e, phi_w = self._potentials()
        r_e = self.gamma * phi_e - self._phi_edges
        r_w = self.gamma * phi_w - self._phi_working
        if abs(r_e) > 1e-9:
            reward += self._add("edge_shaping", r_e)
        if abs(r_w) > 1e-9:
            reward += self._add("working_shaping", r_w)
        self._phi_edges, self._phi_working = phi_e, phi_w
        self.working_sum += self._working_machines()

        # 4. Automated production (high-water mark: mining & re-placing a machine cannot farm it)
        current = self._weighted_production()
        if current > self.max_total_production_seen:
            r = current - self.max_total_production_seen
            reward += self._add("production_reward", r)
            self.max_total_production_seen = current
        self.raw_products = max(self.raw_products, getattr(self, "_last_raw_products", 0))

        # 5. One-time inventory milestones
        for item in self._last_raw_player.get("inventory", []):
            name = item.get("name", "unknown")
            if item.get("count", 0) > 0 and name not in self.milestones:
                r = REWARD["milestones"].get(name, REWARD["milestone_default"])
                reward += self._add("milestone_reward", r)
                self.milestones.add(name)

        return reward

    # ------------------------------------------------------------------ evaluation
    def task_metrics(self):
        """
        Unshaped, representation-independent numbers to compare RQ1 variants on.
        Compare these, not the (shaped) episode return.
        """
        ticks = np.asarray(self.tick_deltas, dtype=np.float64)
        return {
            "working_machines_final": self._working_machines(),
            "working_machines_mean": self.working_sum / max(self.steps, 1),
            "functional_edges_final": self._current_edge_count,
            "production_weighted": round(self.max_total_production_seen, 3),
            "products_finished": self.raw_products,
            "milestones": len(self.milestones),
            "failed_action_rate": self.failed_actions / max(self.steps, 1),
            "graph_rebuilds": self.graph_rebuilds,
            # Per-action failure rates: tells you which masks let invalid actions through
            # (fixed column set so the CSV header stays the same every episode)
            **{f"fail_rate_{a}": (round(self.failures_by_type[a] / self.actions_by_type[a], 3)
                                  if self.actions_by_type[a] else None)
               for a in ID_TO_ACTION.values()},
            "top_failure_reasons": "; ".join(f"{r} x{c}" for r, c in self.failure_reasons.most_common(5)),
            "ticks_per_step_mean": float(ticks.mean()) if ticks.size else None,
            "ticks_per_step_std": float(ticks.std()) if ticks.size else None,
            "ticks_per_step_min": int(ticks.min()) if ticks.size else None,
            "ticks_per_step_max": int(ticks.max()) if ticks.size else None,
        }