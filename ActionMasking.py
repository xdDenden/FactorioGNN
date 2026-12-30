"""
Action masking: which (action, item, cell, rotation) choices are legal in the current state.

The network only ever picks among legal choices (train_dqn.select_action, dqn_update.masked_greedy_value), so
every rule here is one less way to waste a step on "[FAILED: ...]". The masks are deliberately close to what
the game itself would allow (and for building, ARE the game's own answer when /placeable works).

All cells are in the 17x17 view grid around the player (mappings.GRID): bounds are the player's tile +-8, so
the farthest cell is ~12 tiles away. There is no reach check, neither here nor in control.lua (it builds, mines
and inserts by script). There used to be two: a 30-tile one here and a 20-tile one in rcon_bridge, and neither
could ever fail. Measured in Dec 2026 over two short trainings (game paused per step and free-running): the
largest player-to-target distance in ~1750 actions was 12.1 tiles.
"""
import math
from typing import List, Dict, Tuple, Optional, Set

import numpy as np

from OrePatchDetector import OrePatchDetector
from mappings import (ITEM_MAP, ACTION_MAP, MACHINE_NAME_MAP, INSERT_MAP, GRID, CHEST,
                      MOVETO, MINE, CRAFT, BUILD, INSERT_INTO, TAKE, CHANGE_RECIPE, WAIT, DECONSTRUCT, CONNECT)

# Recipes the player can hand craft (ingredients per ONE craft), plus the assembler-only ones at the bottom

RECIPES = {
    # Buildings & Storage
    "wooden-chest": {"wood": 2},
    "storage-tank": {"iron-plate": 20, "steel-plate": 5},

    # Transport Belts
    "transport-belt": {"iron-plate": 1, "iron-gear-wheel": 1},
    "fast-transport-belt": {"iron-gear-wheel": 5, "transport-belt": 1},
    "underground-belt": {"iron-plate": 10, "transport-belt": 5},
    "fast-underground-belt": {"iron-gear-wheel": 40, "underground-belt": 2},
    "splitter": {"electronic-circuit": 5, "iron-plate": 5, "transport-belt": 4},
    "fast-splitter": {"electronic-circuit": 10, "iron-gear-wheel": 10, "splitter": 1},

    # Inserters
    "burner-inserter": {"iron-plate": 1, "iron-gear-wheel": 1},
    "inserter": {"electronic-circuit": 1, "iron-gear-wheel": 1, "iron-plate": 1},
    "long-handed-inserter": {"iron-gear-wheel": 1, "iron-plate": 1, "inserter": 1},
    "fast-inserter": {"electronic-circuit": 2, "iron-plate": 2, "inserter": 1},
    "bulk-inserter": {"electronic-circuit": 15, "iron-gear-wheel": 15, "advanced-circuit": 1, "fast-inserter": 1},

    # Power Poles
    "small-electric-pole": {"wood": 1, "copper-cable": 2},
    "medium-electric-pole": {"iron-stick": 4, "steel-plate": 2, "copper-cable": 2},
    "big-electric-pole": {"iron-stick": 8, "steel-plate": 5, "copper-cable": 4},

    # Pipes & Fluids
    "pipe": {"iron-plate": 1},
    "pipe-to-ground": {"iron-plate": 5, "pipe": 10},
    "boiler": {"stone-furnace": 1, "pipe": 4},
    "steam-engine": {"iron-gear-wheel": 8, "iron-plate": 10, "pipe": 5},

    # Mining & Extraction
    "burner-mining-drill": {"iron-gear-wheel": 3, "stone-furnace": 1, "iron-plate": 3},
    "electric-mining-drill": {"electronic-circuit": 3, "iron-gear-wheel": 5, "iron-plate": 10},
    "offshore-pump": {"iron-gear-wheel": 2, "pipe": 3},
    "pumpjack": {"electronic-circuit": 5, "iron-gear-wheel": 10, "steel-plate": 5, "pipe": 10},

    # Furnaces
    "stone-furnace": {"stone": 5},
    "steel-furnace": {"steel-plate": 6, "stone-brick": 10},

    # Production Buildings
    "assembling-machine-1": {"electronic-circuit": 3, "iron-gear-wheel": 5, "iron-plate": 9},
    "assembling-machine-2": {"iron-gear-wheel": 5, "electronic-circuit": 3, "steel-plate": 2,
                             "assembling-machine-1": 1},
    "oil-refinery": {"electronic-circuit": 10, "iron-gear-wheel": 10, "steel-plate": 15, "pipe": 10, "stone-brick": 10},
    "chemical-plant": {"electronic-circuit": 5, "iron-gear-wheel": 5, "steel-plate": 5, "pipe": 5},
    "lab": {"electronic-circuit": 10, "iron-gear-wheel": 10, "transport-belt": 4},

    # (Smelting happens in furnaces and oil processing in refineries, so neither is listed here)

    # Intermediate Products
    "iron-gear-wheel": {"iron-plate": 2},
    "iron-stick": {"iron-plate": 1},
    "copper-cable": {"copper-plate": 1},
    "electronic-circuit": {"iron-plate": 1, "copper-cable": 3},
    "advanced-circuit": {"electronic-circuit": 2, "plastic-bar": 2, "copper-cable": 4},
    "engine-unit": {"steel-plate": 1, "iron-gear-wheel": 1, "pipe": 2},

    # Science Packs
    "automation-science-pack": {"copper-plate": 1, "iron-gear-wheel": 1},
    "logistic-science-pack": {"transport-belt": 1, "inserter": 1},
    "chemical-science-pack": {"advanced-circuit": 3, "engine-unit": 2, "sulfur": 1},

    # Can't be hand crafted, but they're real recipes (CHANGE_RECIPE needs to know them). Fluids never show up in
    # the inventory, so the craft check below can never pass for these anyway
    "sulfur": {"water": 30, "petroleum-gas": 30},
    "plastic-bar": {"coal": 1, "petroleum-gas": 20},
    "empty-barrel": {"steel-plate": 1},
    "solid-fuel": {"light-oil": 10}, # Simplified
}

# Items one craft makes when it isn't 1 (Factorio 2.0). Only matters for intermediates (can_hand_craft)
RECIPE_YIELD = {"copper-cable": 2, "iron-stick": 2, "transport-belt": 2, "underground-belt": 2,
                "fast-underground-belt": 2, "pipe-to-ground": 2}


# Recipes the character can't make by hand (checked live against the character's crafting categories, Dec 2026):
# assembler/chemical plant only, or not a recipe of that name in 2.0 (barrel, solid-fuel-from-*)
NOT_HAND_CRAFTABLE = {"engine-unit", "sulfur", "plastic-bar", "empty-barrel", "solid-fuel"}


def can_hand_craft(item, inventory, unlocked, count=1, _depth=0):
    """
    Can the character hand craft `count` x `item` from this inventory, crafting missing intermediates on the way?
    That's what /craft does (LuaControl.begin_crafting queues the gears and the furnace for a burner drill by
    itself, checked live: 9 plates + 5 stone -> a drill after ~5 steps), so the mask has to allow the same.
    Before Dec 2026 the mask wanted the direct ingredients, i.e. 3 gears + a furnace + 3 plates in the inventory at
    once, which an agent starting from nothing has to line up first. `inventory` is consumed (pass a copy).
    """
    if item in NOT_HAND_CRAFTABLE:
        return False
    recipe = RECIPES.get(item)
    if recipe is None or item not in unlocked or _depth > 4:
        return False
    for ing, qty in recipe.items():
        need = qty * count
        have = inventory.get(ing, 0)
        use = min(have, need)
        inventory[ing] = have - use
        short = need - use
        if short > 0:
            crafts = -(-short // RECIPE_YIELD.get(ing, 1))  # ceil
            if not can_hand_craft(ing, inventory, unlocked, crafts, _depth + 1):
                return False
            inventory[ing] = inventory.get(ing, 0) + crafts * RECIPE_YIELD.get(ing, 1) - short  # leftovers
    return True


# Not craftable and not buildable until stage 3 starts (stages.py; get_action_masks power_tier=False). Nothing here
# is needed for a burner drill dropping into a furnace, nothing electric can run before he gets the energy
# interface, and in run 20261216_210505_linux inserters and belts were what the plates went into before the
# first drill. Stage 3 opens all of it at once.
# writing comments this detailed seemed so obtuse to me but its helping lowkey weird how
# ACTUALLY documenting things is  good lmfao
LOCKED_UNTIL_STAGE3 = {
    "small-electric-pole", "medium-electric-pole", "big-electric-pole", "electric-energy-interface",
    "electric-mining-drill", "assembling-machine-1", "assembling-machine-2",
    "burner-inserter", "inserter", "long-handed-inserter", "fast-inserter", "bulk-inserter",
    "transport-belt", "underground-belt", "splitter", "fast-transport-belt", "fast-underground-belt",
    "fast-splitter", CHEST,
}
# Never craftable or buildable for now: making power is not his job yet (stage 3 hands him an energy interface),
# and these were the side roads of run 20261216_024615_linux (2.5k boilers, 1k steam engines that never ran).
# Take a name out of here when the power tier is tackled for real.
LOCKED_FOR_NOW = {"boiler", "steam-engine", "offshore-pump", "pipe", "pipe-to-ground", "lab", "radar"}

# Entities that accept a recipe via /c_recipe (control.lua filters type = "assembling-machine")
RECIPE_MACHINES = {"assembling-machine-1", "assembling-machine-2"}

# Buildings that may only go onto a resource
MINING_DRILLS = {"burner-mining-drill", "electric-mining-drill"}
OIL_EXTRACTORS = {"pumpjack"}

# Recipes that exist in RECIPES but can't be set in an assembling machine (chemical plant / fluids). And the chest, which could:
# two pieces of wood, he doesn't need a machine for that
NON_ASSEMBLER_RECIPES = {"sulfur", "plastic-bar", "solid-fuel", "empty-barrel", CHEST}

# --- Insert compatibility (which machine accepts which item) ---
# Fuel item -> stack size. Burner fuel inventories have a single slot, so one stack is the cap.
FUEL_ITEMS = {"coal": 50, "wood": 100}
BURNER_ENTITIES = {"burner-mining-drill", "stone-furnace", "steel-furnace", "burner-inserter", "boiler"}
FURNACES = {"stone-furnace", "steel-furnace"}
SMELTABLE = {"iron-ore", "copper-ore", "stone"}  # + iron-plate once steel is researched
# Stone bricks are locked for now (Dec 20 2026): no stone into furnaces, no drills on stone. Nothing in stages 1-3
# needs a brick, and in run 20261218_163151_linux (10 per INSERT_INTO) he mined 131 stone and smelted 23 bricks
# per 1000 steps, a third of his episodes never smelted an iron plate, and furnaces sat full of stone. Stone is
# still mined by hand for furnaces and drills. Take it out of here when bricks are needed (walls, rails, ...)
LOCKED_ORES = {"stone"}
FURNACE_INPUT_STACK = 50
SCIENCE_PACKS = {"automation-science-pack", "logistic-science-pack", "chemical-science-pack"}


def _count(e: Dict, key: str) -> int:
    """Numeric field from a raw entity dict (missing / 'None' -> 0)."""
    try:
        return int(float(e.get(key) or 0))
    except (TypeError, ValueError):
        return 0


def is_powered(e: Dict) -> bool:
    """
    Does this electric machine have power right now? control.lua sends energy "True" while its energy buffer isn't
    empty. Checked live (Factorio 2.0.72): an assembler with power but no recipe reads True (status no_recipe),
    one without a pole or without a generator behind its pole reads False (status no_power), and it goes back to
    False within ~10 steps once the generator is gone. Machines that don't report energy at all (assembling-
    machine-2, see control.lua's scan) count as powered, i.e. they aren't gated.
    """
    if 'energy' not in e:  # control.lua only reports it for assembling-machine-1: no field, no gate
        return True
    return str(e.get('energy')).lower() in ("true", "1")


def machine_accepts(e: Dict, item_name: str, steel_unlocked: bool = False) -> bool:
    """
    Would `/insert_into` of one `item_name` into this machine succeed?
    Uses the contents reported by control.lua (fuel_count/fuel_item/input_count/input_item, recipe_name).
    Assemblers additionally need power (see is_powered and CHANGE_RECIPE in get_action_masks): the game would
    take the item, but it would just sit there.
    """
    name = e.get('machine_name', e.get('name', ''))

    # Fuel slot: empty, or same fuel with room left
    if item_name in FUEL_ITEMS and name in BURNER_ENTITIES:
        fuel = _count(e, 'fuel_count')
        if fuel == 0 or (e.get('fuel_item') == item_name and fuel < FUEL_ITEMS[item_name]):
            return True

    # Furnace source slot: empty, or the same ore with room left
    if name in FURNACES:
        smeltable = (SMELTABLE - LOCKED_ORES) | ({"iron-plate"} if steel_unlocked else set())
        if item_name in smeltable:
            inp = _count(e, 'input_count')
            if inp == 0 or (e.get('input_item') == item_name and inp < FURNACE_INPUT_STACK):
                return True

    # Assembler: only ingredients of the recipe that is set, and only while it has power
    if name in RECIPE_MACHINES and is_powered(e):
        recipe = e.get('recipe_name')
        if recipe and item_name in RECIPES.get(recipe, {}):
            return True

    if name == "lab" and item_name in SCIENCE_PACKS:
        return True

    return False


# ---------------------------------------------------------------- helpers
def world_to_grid(x: float, y: float, bounds: Tuple[int, int, int, int], grid_steps: int = GRID) -> Tuple[int, int]:
    """World position -> (gx, gy) cell of the view grid, clamped to the grid's edge."""
    min_x, max_x, min_y, max_y = bounds
    width = (max_x - min_x) or 1
    height = (max_y - min_y) or 1

    grid_x = int((x - min_x) / width * (grid_steps - 1))
    grid_y = int((y - min_y) / height * (grid_steps - 1))

    grid_x = max(0, min(grid_steps - 1, grid_x))
    grid_y = max(0, min(grid_steps - 1, grid_y))
    return grid_x, grid_y


def is_player_near_ore_patch_center(px, py, patches, distance_threshold=7.0):
    """Is the player within `distance_threshold` tiles of any patch's centre (patches: dicts with 'center')?"""
    for patch in patches:
        center_x, center_y = patch['center']
        distance = math.sqrt((px - center_x) ** 2 + (py - center_y) ** 2)
        if distance <= distance_threshold:
            return True
    return False



# ---------------------------------------------------------------- the masks
_SHARED_DETECTOR = OrePatchDetector(ore_data=[])  # only used for its point-in-patch test (no ores of its own)


def get_action_masks(
        entities: List[Dict],
        player_info: Dict,
        inventory: Dict[str, int],
        available_items: List[str],
        bounds: Tuple[int, int, int, int],
        grid_steps: int = GRID,
        patches: Optional[List[Dict]] = None,
        move_state: Optional[Dict] = None,
        blocked_walks: Optional[Set[Tuple[int, int]]] = None,
        locked_recipes: Optional[Set[Tuple[float, float]]] = None,
        locked_pickups: Optional[Set[Tuple[float, float]]] = None,
        tree_tiles: Optional[Set[Tuple[int, int]]] = None,
        placeable: Optional[Dict[int, np.ndarray]] = None,
        power_tier: bool = True,
        walk_places: Optional[Dict[int, Tuple[float, float]]] = None,
        connect: Optional[Dict[int, Dict[int, Dict[int, Tuple[int, int, int]]]]] = None,
        chest_tiles: Optional[Set[Tuple[int, int]]] = None
):
    """
    entities:        raw entity dicts from /scan_entities (machine_name, x, y, contents, recipe, ...)
    player_info:     /char_info (position), inventory: {item name: count}
    available_items: what research has unlocked (mappings.get_available_items)
    bounds:          the view window (features.compute_bounds), patches: ore patches (OrePatchDetector)
    move_state:      FactorioEnv.move_state (no new MOVETO while one is running)
    blocked_walks:   world tiles a MOVETO may not target (walks there just came back no_path, see
                     environment.WALK_BLOCK_STEPS)
    locked_recipes:  assembler (x, y) positions as scan_entities reports them whose recipe was just set, so
                     CHANGE_RECIPE skips them (see environment.RECIPE_LOCK_STEPS). Assemblers without power are
                     skipped anyway (is_powered)
    locked_pickups:  (x, y) positions as scan_entities reports them of buildings placed too recently to be picked up
                     (see environment.PICKUP_LOCK_STEPS)
    tree_tiles:      exact tiles with a tree on them
    placeable:       {item_id: [rotations, 289]} from the game's own placement check (None = centre-tile fallback)
    power_tier:      stage 3 has started (stages.py). False hides everything in LOCKED_UNTIL_STAGE3 from CRAFT and
                     BUILD. Default True: callers that don't know about stages get the masks as they were
    walk_places:     {item_id: (x, y)} a MOVETO can go to by name right now (environment._walk_places). None or empty =
                     only cells in view
    connect:         what CONNECT can do right now, {item_id: {cell of a machine: {side: ...}}} (connecting.spots). None = this run
                     doesn't have that action, then n_actions is 9 and connect_sides isn't there
    chest_tiles:     the tiles where a drill of his drops coal. A chest can only go there, he can put nothing into it himself. From
                     stage 3 on, and one at a time: he makes a new one when he has placed the last one. None = this run has no
                     chests (Config.SUPPLY)

    Returns (action_mask, item_mask, spatial_mask, item_spatial, item_rotations[, connect_sides]).
      action_mask  [n_actions]            legal actions
      item_mask    [n_actions, n_items]   legal items per action
      spatial_mask [n_actions, 289]       legal cells per action (union over items)
      item_spatial {(action, item): [289]} cells that are legal for that specific item
                   (build: placement rules per building, insert: which machines accept that item, moveto by name: one).
                   Falls back to spatial_mask[action] when a key is missing.
      item_rotations {item: [4, 289]} for buildings whose footprint depends on the rotation.
      connect_sides {item: [4, 289]} the sides of the machine on that cell where CONNECT can put this item.
    """
    num_actions = len(ACTION_MAP) if connect is not None else CONNECT  # (it's the last one)
    num_items = max(ITEM_MAP.values()) + 1
    grid_size = grid_steps * grid_steps

    # Everything starts illegal; each action below switches on what it can actually do
    action_mask = np.zeros(num_actions, dtype=np.float32)
    item_mask = np.zeros((num_actions, num_items), dtype=np.float32)
    spatial_mask = np.zeros((num_actions, grid_size), dtype=np.float32)
    item_spatial: Dict[Tuple[int, int], np.ndarray] = {}
    item_rotations: Dict[int, np.ndarray] = {}

    # Player position
    px = player_info.get('pos', {}).get('x', 0)
    py = player_info.get('pos', {}).get('y', 0)

    unlocked_set = (set(available_items) if available_items else set()) - LOCKED_FOR_NOW
    if chest_tiles is not None and not inventory.get(CHEST, 0):  # (the game has them from the start)
        unlocked_set.add(CHEST)
    if not power_tier:  # before stage 3: no crafting of what's locked (and no building it, see BUILD)
        unlocked_set -= LOCKED_UNTIL_STAGE3

    # Which cells hold something (build), a machine with an inventory (insert/take), an assembler (recipe)
    entity_grid = np.zeros((grid_steps, grid_steps), dtype=bool)
    recipe_grid = np.zeros((grid_steps, grid_steps), dtype=bool)
    pickup_grid = np.zeros((grid_steps, grid_steps), dtype=bool)  # DECONSTRUCT: his buildings not locked

    # Only entities INSIDE the observation window. world_to_grid clamps everything else onto the border
    # cells, which made the masks claim machines on edge cells that were actually empty.
    b_min_x, b_max_x, b_min_y, b_max_y = bounds
    insertable_cells: Dict[int, Dict] = {}  # flat cell index -> raw entity dict (for contents-aware masks)
    for e in entities:
        if not (b_min_x <= e['x'] < b_min_x + grid_steps and b_min_y <= e['y'] < b_min_y + grid_steps):
            continue
        gx, gy = world_to_grid(e['x'], e['y'], bounds, grid_steps)
        entity_grid[gy, gx] = True
        if not (locked_pickups and (e['x'], e['y']) in locked_pickups):
            pickup_grid[gy, gx] = True
        name = e.get('machine_name', e.get('name', ''))
        if name in INSERT_MAP or name == CHEST:  # (machine_accepts never lets anything into a chest)
            insertable_cells[gy * grid_steps + gx] = e
        # Recipes only on assemblers with power (an unpowered one can't make anything, whatever its recipe), and
        # not on one whose recipe was just set
        if (name in RECIPE_MACHINES and is_powered(e)
                and not (locked_recipes and (e['x'], e['y']) in locked_recipes)):
            recipe_grid[gy, gx] = True

    flat_empty_mask = ~entity_grid.flatten()
    flat_recipe_mask = recipe_grid.flatten()

    min_x, max_x, min_y, max_y = bounds
    # Must match how the env turns a grid index into a world coordinate:
    # x_norm = -1 + 2*gx/(grid_steps-1)  ->  unnormalize -> min_x + gx * (max_x-min_x)/(grid_steps-1)
    # (Dividing by grid_steps here made the mask check a different tile than the action lands on.)
    step_x = (max_x - min_x) / (grid_steps - 1) if max_x != min_x else 1.0
    step_y = (max_y - min_y) / (grid_steps - 1) if max_y != min_y else 1.0

    loaded_patches = patches if patches is not None else []

    # MOVETO: anywhere in view, unless a move is still running or the target just failed to path
    action_mask[MOVETO] = 0.0 if (move_state and move_state.get('active')) else 1.0
    item_mask[MOVETO, 0] = 1.0
    spatial_mask[MOVETO, :] = 1.0
    if blocked_walks:
        for gy in range(grid_steps):
            for gx in range(grid_steps):
                # The tile the env sends to /moveto for this cell (same rounding as MINE below)
                if (int(round(min_x + gx * step_x)), int(round(min_y + gy * step_y))) in blocked_walks:
                    spatial_mask[MOVETO, gy * grid_steps + gx] = 0.0
        if not spatial_mask[MOVETO].any():
            action_mask[MOVETO] = 0.0
    # ... or to the nearest X by name. The item says where, so there is nothing left to choose for the cell head: exactly
    # one cell is legal, his own (the env looks the place up again, it never uses that cell)
    if walk_places and not (move_state and move_state.get('active')):
        if not action_mask[MOVETO]:  # every cell in view is blocked, but the names still work
            action_mask[MOVETO] = 1.0
            item_mask[MOVETO, 0] = 0.0
        own_cell = np.zeros(grid_size, dtype=np.float32)
        own_cell[grid_steps // 2 * grid_steps + grid_steps // 2] = 1.0
        for item_id in walk_places:
            item_mask[MOVETO, item_id] = 1.0
            item_spatial[(MOVETO, item_id)] = own_cell

    # MINE
    # Ore patches: convex hull (our maps have contiguous patches without holes, and the hull test is cheap).
    # Trees: exact tiles. A forest hull is mostly empty ground, which made ~95% of mines fail.
    ore_patches = [p for p in loaded_patches if p['ore_type'] not in ('crude-oil', 'tree')]
    can_mine_any = False
    for gy in range(grid_steps):
        for gx in range(grid_steps):
            flat_idx = gy * grid_steps + gx
            wx = min_x + (gx * step_x) + (step_x / 2)
            wy = min_y + (gy * step_y) + (step_y / 2)
            # The tile the env actually sends to /mine for this cell (see FactorioEnv.step / unnormalize_coord)
            tile = (int(round(min_x + gx * step_x)), int(round(min_y + gy * step_y)))
            if (tree_tiles and tile in tree_tiles) or (
                    ore_patches and _SHARED_DETECTOR.is_position_in_patch(wx, wy, patches=ore_patches)):
                spatial_mask[MINE, flat_idx] = 1.0
                can_mine_any = True

    if can_mine_any:
        action_mask[MINE] = 1.0
    # MINE takes no item: force "none" so a random item never leaks into the item embedding / buffer
    item_mask[MINE, 0] = 1.0

    # CRAFT: every unlocked recipe the inventory can make, intermediates included (can_hand_craft; no target cell)
    can_craft_any = False
    for item_name, recipe_data in RECIPES.items():
        if item_name not in unlocked_set:
            continue
        if can_hand_craft(item_name, dict(inventory), unlocked_set):
            item_id = ITEM_MAP.get(item_name, 0)
            if item_id > 0:
                item_mask[CRAFT, item_id] = 1.0
                can_craft_any = True

    if can_craft_any:
        action_mask[CRAFT] = 1.0
        spatial_mask[CRAFT, :] = 1.0

    # BUILD: per building in the inventory, the empty cells where it fits (drills only on ore, pumpjacks on oil)
    valid_build_locs = flat_empty_mask
    miner_spatial_mask = np.zeros(grid_size, dtype=bool)
    pumpjack_spatial_mask = np.zeros(grid_size, dtype=bool)
    regular_spatial_mask = valid_build_locs.copy()

    # Drills only on ore (not inside a forest hull, which used to count as a "patch" too)
    player_near_ore_center = is_player_near_ore_patch_center(px, py, ore_patches, distance_threshold=7.0)
    player_near_oil = any(
        p['ore_type'] == 'crude-oil' and math.sqrt((px - p['center'][0]) ** 2 + (py - p['center'][1]) ** 2) < 7.0
        for p in loaded_patches
    )

    has_miner = any(inventory.get(n,0)>0 for n in MINING_DRILLS)
    has_pumpjack = any(inventory.get(n,0)>0 for n in OIL_EXTRACTORS)

    if (has_miner and player_near_ore_center) or (has_pumpjack and player_near_oil):
        for gy in range(grid_steps):
            for gx in range(grid_steps):
                flat_idx = gy * grid_steps + gx
                if not valid_build_locs[flat_idx]:
                    continue
                wx = min_x + (gx * step_x) + (step_x / 2)
                wy = min_y + (gy * step_y) + (step_y / 2)
                p_list = _SHARED_DETECTOR.is_position_in_patch(wx, wy, patches=loaded_patches)
                for p in p_list:
                    if p['ore_type'] == 'crude-oil' and has_pumpjack:
                        pumpjack_spatial_mask[flat_idx] = True
                    elif p['ore_type'] not in ('crude-oil', 'tree', *LOCKED_ORES) and has_miner:
                        miner_spatial_mask[flat_idx] = True

    combined_spatial = np.zeros(grid_size, dtype=bool)

    for item_name, count in inventory.items():
        if count <= 0 or item_name not in MACHINE_NAME_MAP:
            continue
        if item_name in LOCKED_FOR_NOW or (not power_tier and item_name in LOCKED_UNTIL_STAGE3):
            continue
        # ITEM_MAP ids, so they line up with the network's item head and ID_TO_ITEM
        item_id = ITEM_MAP.get(item_name, 0)
        if item_id <= 0:
            continue

        if item_name in MINING_DRILLS:
            cells = miner_spatial_mask if player_near_ore_center else None
        elif item_name in OIL_EXTRACTORS:
            cells = pumpjack_spatial_mask if player_near_oil else None
        elif item_name == CHEST:
            cells = np.zeros(grid_size, dtype=bool)
            for x, y in chest_tiles or ():
                if 0 <= x - b_min_x < grid_steps and 0 <= y - b_min_y < grid_steps:
                    cells[int((y - b_min_y) * grid_steps + x - b_min_x)] = True
            cells &= regular_spatial_mask
        else:
            cells = regular_spatial_mask
        if cells is None:
            continue
        # The game's own answer for the whole footprint (any rotation; the rotation is masked after the cell)
        fits = placeable.get(item_id) if placeable is not None else None
        if fits is not None:
            cells = cells & fits.any(axis=0)
        if np.any(cells):
            item_mask[BUILD, item_id] = 1.0
            item_spatial[(BUILD, item_id)] = cells.astype(np.float32)
            combined_spatial |= cells
            if fits is not None and fits.shape[0] == 4:
                item_rotations[item_id] = fits

    if np.any(item_mask[BUILD]) and np.any(combined_spatial):
        action_mask[BUILD] = 1.0
        spatial_mask[BUILD, :] = combined_spatial.astype(np.float32)

    # INSERT_INTO: per (item, machine) pair, the machine has to accept that item and have room for it
    # (it used to be any item into any machine, so wood went into assemblers a lot >_<)
    steel_unlocked = "steel-plate" in unlocked_set
    insert_union = np.zeros(grid_size, dtype=bool)
    for item_name, count in inventory.items():
        if count <= 0:
            continue
        item_id = ITEM_MAP.get(item_name, 0)
        if item_id <= 0:
            continue
        cells = np.zeros(grid_size, dtype=bool)
        for flat_idx, e in insertable_cells.items():
            if machine_accepts(e, item_name, steel_unlocked):
                cells[flat_idx] = True
        if np.any(cells):
            item_mask[INSERT_INTO, item_id] = 1.0
            item_spatial[(INSERT_INTO, item_id)] = cells.astype(np.float32)
            insert_union |= cells

    if np.any(insert_union):
        action_mask[INSERT_INTO] = 1.0
        spatial_mask[INSERT_INTO, :] = insert_union.astype(np.float32)

    # TAKE: only where finished output is waiting (control.lua's /take only empties output slots)
    take_cells = np.zeros(grid_size, dtype=bool)
    for flat_idx, e in insertable_cells.items():
        if _count(e, 'output_count') > 0:
            take_cells[flat_idx] = True
    if np.any(take_cells):
        action_mask[TAKE] = 1.0
        spatial_mask[TAKE, :] = take_cells.astype(np.float32)
    # TAKE takes no item: force "none"
    item_mask[TAKE, 0] = 1.0

    # DECONSTRUCT: any building in view, the same cells BUILD treats as taken. They're all his: our maps start with
    # nothing built (/deconstruct itself only ever takes force "AI" ones). No item: it picks up whatever stands
    # there, contents included. Not what he placed in the last PICKUP_LOCK_STEPS (environment.py)
    if pickup_grid.any():
        action_mask[DECONSTRUCT] = 1.0
        spatial_mask[DECONSTRUCT, :] = pickup_grid.flatten().astype(np.float32)
    item_mask[DECONSTRUCT, 0] = 1.0

    # CHANGE_RECIPE: on powered assemblers only (furnaces/drills/boilers have no recipe you can set), and never to
    # the recipe the machine already runs. Without the power check this was the free filler action: no assembler
    # ever ran in ~14.5k logged episodes (no generator was ever finished), yet the mostly-greedy actors changed
    # recipes on 5-18% of all steps (runs 20261212-20261214). It costs nothing and never fails, so once WAIT cost
    # something it took WAIT's place
    valid_recipe_targets = flat_recipe_mask
    if np.any(valid_recipe_targets):
        for name in RECIPES:
            if name not in unlocked_set or name in NON_ASSEMBLER_RECIPES:
                continue
            iid = ITEM_MAP.get(name, 0)
            if iid <= 0:
                continue
            cells = valid_recipe_targets.copy()
            for flat_idx, e in insertable_cells.items():
                if e.get('recipe_name') == name:
                    cells[flat_idx] = False
            if np.any(cells):
                item_mask[CHANGE_RECIPE, iid] = 1.0
                item_spatial[(CHANGE_RECIPE, iid)] = cells.astype(np.float32)
        if np.any(item_mask[CHANGE_RECIPE]):
            action_mask[CHANGE_RECIPE] = 1.0
            spatial_mask[CHANGE_RECIPE, :] = valid_recipe_targets.astype(np.float32)

    # WAIT: always legal, no item, no target (so there is always at least one legal action)
    action_mask[WAIT] = 1.0
    item_mask[WAIT, 0] = 1.0
    spatial_mask[WAIT, 0] = 1.0

    if connect is None:
        return action_mask, item_mask, spatial_mask, item_spatial, item_rotations

    # CONNECT: an item, the cell of one of his machines, and a side of it
    connect_sides: Dict[int, np.ndarray] = {}
    for item_id, machines in connect.items():
        sides_of = connect_sides[item_id] = np.zeros((4, grid_size), dtype=bool)
        for cell, sides in machines.items():
            sides_of[list(sides), cell] = True
        cells = sides_of.any(axis=0).astype(np.float32)
        action_mask[CONNECT] = item_mask[CONNECT, item_id] = 1.0
        item_spatial[(CONNECT, item_id)] = cells
        spatial_mask[CONNECT] = np.maximum(spatial_mask[CONNECT], cells)
    return action_mask, item_mask, spatial_mask, item_spatial, item_rotations, connect_sides
