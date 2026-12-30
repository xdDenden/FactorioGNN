"""
Raw entity dicts from /scan_entities -> small typed objects (features.py turns those into feature rows).

control.lua sends every value as it comes out of the game, so numbers can arrive as "3", "3.0" or even "None"
(an entity that has no such value). Everything numeric goes through _int, so one odd value never crashes a step:
it simply counts as "not reported".
"""
import math
from dataclasses import dataclass
from typing import Dict, Callable, List, Optional, Any


# ---------------------------------------------------------------- entity types
@dataclass
class Entity:
    type: str
    x: float
    y: float


@dataclass
class AssemblingMachine(Entity):
    status: Optional[int] = None
    is_crafting: Optional[bool] = None
    recipe_name: Optional[str] = None
    energy: Optional[bool] = None
    products_finished: Optional[int] = None


@dataclass
class TransportBelt(Entity):
    rotation: Optional[int] = None


# ---------------------------------------------------------------- parser registry
Parser = Callable[[str, Dict[str, str]], Entity]
parsers: Dict[str, Parser] = {}  # entity name -> parser (anything not in here uses default_parser)


def register_many(type_names: List[str]):
    def deco(fn: Parser):
        for t in type_names:
            parsers[t] = fn
        return fn
    return deco


def register(type_name: str):
    def deco(fn: Parser):
        parsers[type_name] = fn
        return fn
    return deco


def to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("true", "1")


def _int(v: Any) -> Optional[int]:
    """"3" / "3.0" / 3 -> 3, anything else ("None", "", None) -> None."""
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _pos(kv: Dict[str, str]) -> Dict[str, int]:
    """
    The tile an entity's centre is on. Floor, not int(): int() rounds toward zero, so for x < 0 or y < 0 an
    entity at -3.5 landed on tile -3 while it covers tile -4 (and the masks, which floor, put it on -4). Half
    of every map is negative, so half of all buildings sat one tile off from where the masks say they are.
    """
    return {"x": math.floor(float(kv["x"])), "y": math.floor(float(kv["y"]))}


# ---------------------------------------------------------------- parsers
def default_parser(t: str, kv: Dict[str, str]) -> Entity:
    """
    Any entity without its own parser: a plain Entity plus whichever known fields it reports.
    Furnaces and drills go through here too. They used to have their own parsers that kept only status and
    is_crafting / mining_target, so the network never saw which way a drill faces (= where its output goes, the
    one thing a drill -> furnace chain depends on), nor a furnace's recipe, energy or products_finished, even
    though control.lua sends all of them.
    """
    e = Entity(type=t, **_pos(kv))
    if "status" in kv:
        setattr(e, "status", _int(kv["status"]))
    if "is_crafting" in kv:
        setattr(e, "is_crafting", to_bool(kv["is_crafting"]))
    if "recipe_name" in kv:
        setattr(e, "recipe_name", kv["recipe_name"])
    if "energy" in kv:
        setattr(e, "energy", to_bool(kv["energy"]))
    if "products_finished" in kv:
        setattr(e, "products_finished", _int(kv["products_finished"]))
    if "rotation" in kv:
        setattr(e, "rotation", _int(kv["rotation"]))
    if "mining_target" in kv:
        setattr(e, "mining_target", kv["mining_target"])
    return e


INVENTORY_FIELDS = ("fuel_count", "input_count", "output_count")


def parse_entity(type_name: str, kv: Dict[str, str]) -> Entity:
    """
    The registered parser for this entity name, else default_parser.
    Machine contents (fuel/input/output counts from control.lua) are attached to every entity, whichever parser
    built it, so the specific parsers don't have to list them.
    """
    e = parsers.get(type_name, default_parser)(type_name, kv)
    for field in INVENTORY_FIELDS:
        if field in kv and _int(kv[field]) is not None:
            setattr(e, field, _int(kv[field]))
    return e


@register("assembling-machine-1")
def parse_assembling_machine(t: str, kv: Dict[str, str]) -> Entity:
    return AssemblingMachine(
        type=t,
        **_pos(kv),
        status=_int(kv.get("status")),
        is_crafting=to_bool(kv["is_crafting"]) if "is_crafting" in kv else None,
        recipe_name=kv.get("recipe_name"),
        energy=to_bool(kv["energy"]) if "energy" in kv else None,
        products_finished=_int(kv.get("products_finished")),
    )


@register("transport-belt")
def parse_transport_belt(t: str, kv: Dict[str, str]) -> Entity:
    return TransportBelt(type=t, **_pos(kv), rotation=_int(kv.get("rotation")))


@register("wooden-chest")
def parse_chest(t: str, kv: Dict[str, str]) -> Entity:
    """What's in it goes where a drill says what it digs: the only place where the network can see that something is coal"""
    e = default_parser(t, kv)
    if kv.get("output_item"):
        setattr(e, "mining_target", kv["output_item"])
    return e


# Same fields, so same parser
register_many(["assembling-machine-2", "assembling-machine-3"])(parse_assembling_machine)
register_many(["fast-transport-belt", "express-transport-belt"])(parse_transport_belt)
