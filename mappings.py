"""
Id tables shared by everything: Python, the network and the Lua mod all have to agree on these numbers.

    STATUS_MAP         Factorio's defines.entity_status value -> our one-hot index
    MACHINE_NAME_MAP   building name -> one-hot index (node feature "machine type")
    MINING_TARGET_MAP  ore name -> one-hot index
    RECIPE_MAP         recipe name -> one-hot index
    ITEM_MAP           item name -> id. Also the id the RCON commands use (/give, /craft, /build, ...), so it
                       must match item_list in rcon_bridge/control.lua (ids 0..50 do, see the note at "pump")
    ACTION_MAP         the 9 actions of the action head, and connect (only with Config.CONNECT_ACTION)
    RESEARCH_*         what each technology unlocks (for the craft masks)

Number 1 was the storage tank until Dec 30 2026. Nobody ever had one, so the wooden chest (Config.SUPPLY) could move in there:
the tables keep their size, and weights from before still fit.

Index 0 of STATUS/MINING_TARGET/RECIPE doubles as "not reported / none / unknown". FactorioHGNN puts nodes
without that field there, so no real category has to be the stand-in (that used to be the LAST index, which is
a real value: not_plugged_in, crude-oil, chemical-science-pack).

Plus the size of the agent's view, so "17" lives in exactly one place.
"""
from typing import Dict, List, Set, Union, Any

# ------------------------------------------------------------------ the agent's view
# Every positional action targets one cell of a GRID x GRID window centred on the player (VIEW_RADIUS tiles to
# each side). features.compute_bounds builds that window, the masks and the map head use the same grid.
VIEW_RADIUS = 8
GRID = 2 * VIEW_RADIUS + 1   # 17
GRID_CELLS = GRID * GRID     # 289 cells = outputs of the map head


def cell_to_norm(map_idx):
    """Map-head cell -> (x_norm, y_norm) in [-1, 1] (row-major, row = y). FactorioEnv.step turns it back into a tile."""
    y_grid, x_grid = map_idx // GRID, map_idx % GRID
    return -1.0 + (x_grid / (GRID - 1)) * 2.0, -1.0 + (y_grid / (GRID - 1)) * 2.0


# ------------------------------------------------------------------ one-hot tables
# Index 0 = no status reported (belts, poles, pipes, ... and the player)
STATUS_MAP: Dict[int, int] = {
    1: 1,   # working
    2: 2,   # normal
    54: 3,   # no_power
    53: 4,   # no_fuel
    18: 5,  # no_ingredients
    24: 6,  # no_input_fluid
    20: 7,  # no research in progress
    21: 8,  # no_minable_resources
    27: 9,  # full_output
    31: 10,  # missing_science_packs
    26: 11,  # item_ingredient_shortage
    25: 12,  # fluid_ingredient_shortage
    23: 13,  # low_input_fluid
    19: 14,  #no_recipe
    14: 15,  #low_power
    5: 16,   #not_plugged_in_electric_network
    34: 17,  # waiting_for_space_in_destination: a drill whose output tile is taken (checked live, 2.0.72). Wasn't
             # listed until Dec 2026, so a blocked drill looked "normal", in the one chain he can build >_<
    # a status that isn't listed here maps to 2 (normal), see features.map_status
}

MACHINE_NAME_MAP: Dict[str, int] = {
    "none": 0,
    "wooden-chest": 1,
    "transport-belt": 2,
    "fast-transport-belt": 3,
    "underground-belt": 4,
    "fast-underground-belt": 5,
    "splitter": 6,
    "fast-splitter": 7,
    "burner-inserter": 8,
    "inserter": 9,
    "long-handed-inserter": 10,
    "fast-inserter": 11,
    "bulk-inserter": 12,
    "small-electric-pole": 13,
    "medium-electric-pole": 14,
    "big-electric-pole": 15,
    "pipe": 16,
    "pipe-to-ground": 17,
    "boiler": 18,
    "steam-engine": 19,
    "burner-mining-drill": 20,
    "electric-mining-drill": 21,
    "offshore-pump": 22,
    "pumpjack": 23,
    "stone-furnace": 24,
    "steel-furnace": 25,
    "assembling-machine-1": 26,
    "assembling-machine-2": 27,
    "oil-refinery": 28,
    "chemical-plant": 29,
    "lab": 30,
    "pump": 31,
    # Stage 3's power source (stages.py): handed out once, never crafted. An endless generator from the base game
    "electric-energy-interface": 32,
}

# Index 0 = not mining anything / an ore we don't know
MINING_TARGET_MAP: Dict[str, int] = {
    "stone": 1,
    "iron-ore": 2,
    "copper-ore": 3,
    "coal": 4,
    "crude-oil": 5
}

# Index 0 = no recipe set / no recipe at all. 31..36 are unused (gaps are fine, the one-hot is just sized by the max)
RECIPE_MAP: Dict[str, int] = {
    "none": 0,
    "wooden-chest": 1,
    "transport-belt": 2,
    "fast-transport-belt": 3,
    "underground-belt": 4,
    "fast-underground-belt": 5,
    "splitter": 6,
    "fast-splitter": 7,
    "burner-inserter": 8,
    "inserter": 9,
    "long-handed-inserter": 10,
    "fast-inserter": 11,
    "bulk-inserter": 12,
    "small-electric-pole": 13,
    "medium-electric-pole": 14,
    "big-electric-pole": 15,
    "pipe": 16,
    "pipe-to-ground": 17,
    "boiler": 18,
    "steam-engine": 19,
    "burner-mining-drill": 20,
    "electric-mining-drill": 21,
    "offshore-pump": 22,
    "pumpjack": 23,
    "stone-furnace": 24,
    "steel-furnace": 25,
    "assembling-machine-1": 26,
    "assembling-machine-2": 27,
    "oil-refinery": 28,
    "chemical-plant": 29,
    "lab": 30,
    "iron-plate": 37,
    "copper-plate": 38,
    "steel-plate": 39,
    "basic-oil-processing": 40,
    "plastic-bar": 41,
    "sulfur": 42,
    "iron-gear-wheel": 43,
    "iron-stick": 44,
    "copper-cable": 45,
    "electronic-circuit": 46,
    "advanced-circuit": 47,
    "engine-unit": 48,
    "automation-science-pack": 49,
    "logistic-science-pack": 50,
    "chemical-science-pack": 51
}
# Also the ids of the RCON commands, see the module docstring
ITEM_MAP: Dict[str, int] = {
    "none": 0,
    "wooden-chest": 1,
    "transport-belt": 2,
    "fast-transport-belt": 3,
    "underground-belt": 4,
    "fast-underground-belt": 5,
    "splitter": 6,
    "fast-splitter": 7,
    "burner-inserter": 8,
    "inserter": 9,
    "long-handed-inserter": 10,
    "fast-inserter": 11,
    "bulk-inserter": 12,
    "small-electric-pole": 13,
    "medium-electric-pole": 14,
    "big-electric-pole": 15,
    "pipe": 16,
    "pipe-to-ground": 17,
    "boiler": 18,
    "steam-engine": 19,
    "burner-mining-drill": 20,
    "electric-mining-drill": 21,
    "offshore-pump": 22,
    "pumpjack": 23,
    "stone-furnace": 24,
    "steel-furnace": 25,
    "assembling-machine-1": 26,
    "assembling-machine-2": 27,
    "oil-refinery": 28,
    "chemical-plant": 29,
    "lab": 30,
    "iron-plate": 31,
    "copper-plate": 32,
    "steel-plate": 33,
    "plastic-bar": 34,
    "sulfur": 35,
    "iron-gear-wheel": 36,
    "iron-stick": 37,
    "copper-cable": 38,
    "electronic-circuit": 39,
    "advanced-circuit": 40,
    "engine-unit": 41,
    "automation-science-pack": 42,
    "logistic-science-pack": 43,
    "chemical-science-pack": 44,
    "wood": 45,
    "coal": 46,
    "stone": 47,
    "iron-ore": 48,
    "copper-ore": 49,
    "stone-brick": 50,
    # control.lua has "basic-oil-processing" at 51, not "pump". Harmless for now (the agent never gets a pump, and
    # rcon_bridge.placeable treats unknown buildings as "fits nowhere"), but keep it in mind before adding oil
    "pump": 51,
    # Stage 3's power source (stages.py, control.lua /power_tier): he gets ONE when stage 2 is done. Not a recipe
    "electric-energy-interface": 52,
}

CHEST = "wooden-chest"  # Config.SUPPLY: he can only take something out of it, what goes in is a drill's job

# Machines /insert_into and /take can target (the masks only offer these cells)
INSERT_MAP: Dict[str, int] = {
    "burner-inserter": 0,
    "boiler": 1,
    "burner-mining-drill": 2,
    "stone-furnace": 3,
    "steel-furnace": 4,
    "assembling-machine-1": 5,
    "assembling-machine-2": 6,
    "oil-refinery": 7,
    "chemical-plant": 8,
    "lab": 9
}
ACTION_MAP = {
    "moveto": 0,
    "mine": 1,
    "craft": 2,
    "build": 3,
    "insert_into": 4,
    "take": 5,
    "change_recipe": 6,
    # Explicit no-op: lets game time pass without touching anything. Always legal, zero reward.
    # (Without it the only always-safe action was moveto, so the agent learned to keep walking.)
    "wait": 7,
    # Picks one of his own buildings back up, contents and all (Dec 2026). Until then nothing he built could ever
    # be moved: in run 20261216_024615_linux the vanilla kit's only drill got placed with nothing in front of it,
    # worked 9 steps and stood blocked for the rest of the episode. Appended last so the old ids stay the same
    "deconstruct": 8,
    # Puts a building where it connects to one of his machines (connecting.py). Only with Config.CONNECT_ACTION, and the last one
    # on purpose: without it the masks and the network simply end before it
    "connect": 9,
}

# Action ids by name, so code reads `if act == BUILD` instead of `if act == 3`
MOVETO, MINE, CRAFT, BUILD, INSERT_INTO, TAKE, CHANGE_RECIPE, WAIT, DECONSTRUCT, CONNECT = (
    ACTION_MAP[a] for a in ("moveto", "mine", "craft", "build", "insert_into", "take", "change_recipe", "wait",
                            "deconstruct", "connect"))

# Which Q-heads an action uses: the item head only for actions that take an item, the rotation head only for build (which way it
# faces) and connect (which side of the machine), the map head for everything with a target cell (craft and wait have none).
# MOVETO is the odd one: it takes an item too if it can go to places by name (Config.WALK_TO_PLACES), and then has no cell to
# choose (dqn_update.head_usage)
ITEM_ACTIONS = (CRAFT, BUILD, INSERT_INTO, CHANGE_RECIPE, CONNECT)
ROTATION_ACTIONS = (BUILD, CONNECT)
NO_MAP_ACTIONS = (CRAFT, WAIT)

# ------------------------------------------------------------------ research
# Technology name -> id (only used to look up RESEARCH_UNLOCKS)
RESEARCH_MAP: Dict[str, int] = {
    "base": 0,  # Base game items available from start (including "steam-power", "electronics", "automation-science-pack")
    "automation": 1,
    "logistics": 2,
    "gun-turret": 3,
    "optics": 4,
    "stone-wall": 5,
    "military": 6,
    "steel-processing": 7,
    "logistic-science-pack": 8,
    "heavy-armor": 9,
    "fast-inserter": 10,
    "automation-2": 11,
    "electric-energy-distribution-1": 12,
    "advanced-material-processing": 13,
    "solar-energy": 14,
    "logistics-2": 15,
    "engine": 16,
    "fluid-handling": 17,
    "oil-processing": 18,
    "sulfur-processing": 19,
    "plastics": 20,
    "advanced-electronics": 21,
    "automobilism": 22,
    "explosives": 23,
    "battery": 24,
    "gate": 25,
    "landfill": 26,
    "circuit-network": 27,
    "toolbelt": 28,
    "steel-axe": 29,
    "electric-mining-drill": 30,  # its own tech in 2.0
}

# Technology id -> the items/buildings it unlocks. Our scope (red circuits) only ever needs the first few ^^
RESEARCH_UNLOCKS: Dict[int, List[str]] = {
    # Base items (Assumes "steam-power", "electronics", "automation-science-pack" are unlocked)
    0: [
        "iron-plate", "copper-plate", "wood", "stone", "coal", "stone-brick",
        "iron-gear-wheel", "copper-cable", "electronic-circuit", "iron-chest",
        "burner-inserter", "inserter",
        "small-electric-pole", "pipe", "pipe-to-ground",
        "boiler", "steam-engine", "offshore-pump",
        "burner-mining-drill",  # electric-mining-drill is a tech of its own in 2.0 (id 30, not researched here)
        "stone-furnace", "transport-belt",  # belts are enabled from the start in 2.0 (were under Logistics until
        "lab", "automation-science-pack",   # Dec 2026, so he could never craft one: didn't matter with 250 in the kit)
        "pistol", "firearm-magazine", "light-armor",
        "repair-pack", "radar"
    ],
    # Automation
    1: ["assembling-machine-1", "long-handed-inserter"],
    # Logistics
    2: ["underground-belt", "splitter"],
    # Electric mining drill (was a base item until Dec 2026: a CRAFT the game always refused)
    30: ["electric-mining-drill"],
    # Gun Turret
    3: ["gun-turret"],
    # Optics
    4: ["lamp"],
    # Stone Wall
    5: ["stone-wall"],
    # Military
    6: ["submachine-gun", "shotgun", "shotgun-shell"],
    # Steel Processing
    7: ["steel-plate"],
    # Logistic Science Pack
    8: ["logistic-science-pack"],
    # Heavy Armor
    9: ["heavy-armor"],
    # Fast Inserter
    10: ["fast-inserter"],
    # Automation 2
    11: ["assembling-machine-2"],
    # Electric Energy Distribution 1
    12: ["medium-electric-pole", "big-electric-pole"],
    # Advanced Material Processing
    13: ["steel-furnace"],
    # Solar Energy
    14: ["solar-panel"],
    # Logistics 2
    15: ["fast-transport-belt", "fast-underground-belt", "fast-splitter"],
    # Engine
    16: ["engine-unit"],
    # Fluid Handling
    17: ["storage-tank", "empty-barrel"], # Also barrels logic
    # Oil Processing
    18: ["oil-refinery", "chemical-plant", "solid-fuel"], # Unlocks Basic Oil Processing recipe
    # Sulfur Processing
    19: ["sulfur", "sulfuric-acid"],
    # Plastics
    20: ["plastic-bar"],
    # Advanced Electronics
    21: ["advanced-circuit"],
    # Automobilism
    22: ["car"],
    # Explosives
    23: ["explosives"],
    # Battery
    24: ["battery"],
    # Gate
    25: ["gate"],
    # Landfill
    26: ["landfill"],
    # Circuit Network
    27: ["red-wire", "green-wire", "arithmetic-combinator", "decider-combinator", "constant-combinator", "power-switch", "programmable-speaker"],
    # Toolbelt (Bonus only)
    28: [],
    # Steel Axe (Bonus only)
    29: []
}


def get_available_items(unlocked_research: Union[Dict[str, bool], List[Dict[str, Any]]]) -> List[str]:
    """
    Translates the output of scan_research into a list of items that are technologically possible to craft/build.

    Args:
        unlocked_research: Can be:
            1. A dictionary {tech_name: bool} (e.g. {"automation": True})
            2. A list of dicts (e.g. [{"name": "automation", "researched": True}, ...])

    Returns:
        A list of item names (strings) that the AI allows based on unlocked tech.
    """
    # 1. Start with the Base set (ID 0) which is always unlocked.
    available_items: Set[str] = set(RESEARCH_UNLOCKS[0])

    # 2. Normalize input to a Dictionary {name: is_unlocked}
    research_dict: Dict[str, bool] = {}

    if isinstance(unlocked_research, list):
        for item in unlocked_research:
            if isinstance(item, dict):
                # Expects keys like 'name' and 'researched' (standard Factorio API dump)
                name = item.get("name")
                # Default to False if 'researched' key is missing, unless implied otherwise
                researched = item.get("researched", False)
                if name:
                    research_dict[name] = researched
    elif isinstance(unlocked_research, dict):
        research_dict = unlocked_research
    else:
        # Fallback for unexpected types (return basic items only)
        print(f"Warning: Unexpected research format: {type(unlocked_research)}")
        return list(available_items)

    # 3. Process the normalized dictionary
    for tech_name, is_unlocked in research_dict.items():
        if is_unlocked:
            tech_id = RESEARCH_MAP.get(tech_name)
            if tech_id is not None:
                items = RESEARCH_UNLOCKS.get(tech_id, [])
                available_items.update(items)

    return list(available_items)


# ------------------------------------------------------------------ reverse lookups (id -> name, for logs and rewards)
ID_TO_ACTION = {v: k for k, v in ACTION_MAP.items()}
ID_TO_ITEM = {v: k for k, v in ITEM_MAP.items()}
ID_TO_RECIPE = {v: k for k, v in RECIPE_MAP.items()}
