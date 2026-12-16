"""
Parsed entities -> feature rows (plain dicts of ids and normalised numbers), plus the view window itself.

The view window ("bounds") is the player's tile +-VIEW_RADIUS. Positions inside it are normalised to [-1, 1]
(normalize_coord), and the network's cell choice goes back the same way (unnormalize_coord), so both
directions have to stay exact inverses of each other on the 17x17 grid.
"""
import math
from typing import Dict, List, Optional, Tuple, Any

from mappings import STATUS_MAP, MACHINE_NAME_MAP, MINING_TARGET_MAP, RECIPE_MAP, ITEM_MAP, VIEW_RADIUS
from parsers import Entity
from rcon_bridge.rcon_bridge import CharInfo


# ---------------------------------------------------------------- raw value -> id
def map_rotation(rot: Optional[int]) -> Optional[int]:
    if rot is None:
        return None
    v = int(rot) % 16
    return v // 4  # Factorio 2.0 has 16 directions; buildings only use the 4 main ones -> 0..3


def map_status(status: Optional[int]) -> Optional[int]:
    if status is None:
        return None
    return STATUS_MAP.get(int(status), 2)  # a status id we don't know counts as "normal" (2)


def bool_to_int(b: Optional[bool]) -> Optional[int]:
    if b is None:
        return None
    return 1 if b else 0


def map_machine(type_name: str) -> int:
    key = type_name.strip().lower()
    return MACHINE_NAME_MAP.get(key, 0)


def map_mining_target(name: Optional[str]) -> Optional[int]:
    if not name:
        return None
    return MINING_TARGET_MAP.get(name.strip().lower(), 0)


def map_recipe(name: Optional[str]) -> Optional[int]:
    if not name:
        return None
    return RECIPE_MAP.get(name.strip().lower(), 0)


def map_items(char_info: CharInfo, bounds: Tuple[int, int, int, int]) -> Dict[str, Any]:
    """The player node's input: normalised position and {item id: count} (unknown items are dropped)."""
    min_x, max_x, min_y, max_y = bounds

    pos = char_info.get("pos", {"x": 0, "y": 0})
    raw_x: float = pos.get("x", 0)
    raw_y: float = pos.get("y", 0)

    norm_x = normalize_coord(raw_x, min_x, max_x)
    norm_y = normalize_coord(raw_y, min_y, max_y)

    inventory_map = {}
    raw_inventory = char_info.get("inventory", [])

    for item in raw_inventory:
        name = item.get("name", "")
        count = item.get("count", 0)

        clean_name = name.strip().lower()
        item_id = ITEM_MAP.get(clean_name, 0)

        if item_id != 0:
            inventory_map[item_id] = inventory_map.get(item_id, 0) + count  # one entry per stack: sum them

    return {
        "x": norm_x,
        "y": norm_y,
        "inventory": inventory_map,
        # Hand crafts still queued (control.lua char_info "crafting"): a drill crafted from plates + stone takes
        # ~5 steps with its gears and furnace, and the inventory doesn't show it until it's done
        "crafting": int(char_info.get("crafting") or 0),
    }


# ---------------------------------------------------------------- the view window and coordinates
def compute_bounds(entities: List[Entity], char_info: Optional[CharInfo] = None, radius: int = VIEW_RADIUS) -> Tuple[
    int, int, int, int]:
    """(min_x, max_x, min_y, max_y): the player's tile +-radius (0, 0 without char_info). `entities` is unused."""
    pos = char_info.get("pos", {"x": 0, "y": 0}) if char_info else {"x": 0, "y": 0}

    # The player's tile (floor: int() rounds -3.4 to -3, but the player stands on tile -4)
    center_x = math.floor(pos.get("x", 0))
    center_y = math.floor(pos.get("y", 0))

    min_x = center_x - radius
    max_x = center_x + radius
    min_y = center_y - radius
    max_y = center_y + radius

    return (min_x, max_x, min_y, max_y)


def normalize_coord(v: float, min_v: int, max_v: int) -> float:
    """World position -> its tile -> [-1, 1] inside the window (outside the window it goes past +-1)."""
    v_i = math.floor(v)
    return -1.0 + 2.0 * ((v_i - min_v) / (max_v - min_v))


def unnormalize_coord(v_norm: float, min_v: int, max_v: int) -> int:
    """[-1, 1] -> the nearest world tile (inverse of normalize_coord)."""
    v_original = min_v + ((v_norm + 1.0) / 2.0) * (max_v - min_v)
    return int(round(v_original))


# ---------------------------------------------------------------- entity -> feature row


def to_feature_row(e: Entity, bounds: Tuple[int, int, int, int]) -> Dict[str, Any]:
    """
    One node's features. Everything the entity doesn't report stays None, and FactorioHGNN turns None into
    "not reported" (slot 0) instead of guessing.
    """
    min_x, max_x, min_y, max_y = bounds
    base = {
        "machine": map_machine(e.type),
        "x": normalize_coord(e.x, min_x, max_x),
        "y": normalize_coord(e.y, min_y, max_y),
        "status": None,
        "energy": None,
        "is_crafting": None,
        "recipe": None,
        "mining_target": None,
        "rotation": None,
        "products_finished": None,
        "fuel_count": None,
        "input_count": None,
        "output_count": None,
    }
    for field in ("fuel_count", "input_count", "output_count"):
        if hasattr(e, field):
            base[field] = getattr(e, field)

    if hasattr(e, "status"):
        base["status"] = map_status(getattr(e, "status"))
    if hasattr(e, "energy"):
        base["energy"] = bool_to_int(getattr(e, "energy"))
    if hasattr(e, "is_crafting"):
        base["is_crafting"] = bool_to_int(getattr(e, "is_crafting"))
    if hasattr(e, "recipe_name"):
        base["recipe"] = map_recipe(getattr(e, "recipe_name"))
    if hasattr(e, "mining_target"):
        base["mining_target"] = map_mining_target(getattr(e, "mining_target"))
    if hasattr(e, "rotation"):
        base["rotation"] = map_rotation(getattr(e, "rotation"))
    if hasattr(e, "products_finished"):
        pf = getattr(e, "products_finished")
        base["products_finished"] = int(pf) if pf is not None else None
    if hasattr(e, "ore_name"):  # ore patch nodes (environment.PatchNode): what the patch is made of
        base["mining_target"] = map_mining_target(getattr(e, "ore_name"))
    return base


def transform_entities(entities: List[Entity], bounds: Optional[Tuple[int, int, int, int]] = None) -> List[
    Dict[str, Any]]:
    """Feature rows for all entities (without bounds: a window around (0, 0), only useful for tests)."""
    if bounds is None:
        bounds = compute_bounds(entities)
    return [to_feature_row(e, bounds) for e in entities]