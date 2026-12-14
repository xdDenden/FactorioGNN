"""
Python side of the RCON bridge: every talk with a Factorio server goes through Rcon_reciever.

Each method sends one of control.lua's slash commands (/scan_entities, /build, /advance, ...) and returns its
reply, usually JSON or "OK: ..." / "ERROR: ...". The mod itself (control.lua, info.json, json.lua) is copied
into each actor's server by Actor.py. This file stays behind, Factorio only cares about the Lua.
"""
import json
import logging
import time
from typing import Any, Dict, List, Optional, TypedDict

import factorio_rcon
import numpy as np

import RunConfig
from mappings import GRID, ITEM_MAP

logger = logging.getLogger(__name__)

# Starting kit after every /reset: a bit more than vanilla, to make up for jimbo's "inefficiencies" :3
STARTING_ITEMS = {
    "burner-mining-drill": 50,
    "stone-furnace": 50,
    "wood": 250,
    "iron-plate": 100,
    "transport-belt": 250,
    "splitter": 50,
    "burner-inserter": 100,
    "coal": 500,
    "small-electric-pole": 100,
    "assembling-machine-1": 50,
}


# Shapes of the JSON replies (for type hints only)
class Position(TypedDict):
    x: float
    y: float


class InventoryItem(TypedDict):
    name: str
    count: int


class CharInfo(TypedDict):
    pos: Position
    inventory: List[InventoryItem]


class Coordinates(TypedDict):
    x: float
    y: float


class BoundingBox(TypedDict):
    left_top: Coordinates
    right_bottom: Coordinates


class EntityData(TypedDict):
    """One entry of /scan_entities_boundingboxes (control.lua sends the selection box as "bounding_box")."""
    machine_name: str
    x: float
    y: float
    bounding_box: BoundingBox


class Rcon_reciever:
    """One RCON connection to one Factorio server (host/password/port come from the run's Config)."""
    def __init__(self, host: str, password: str, port: int, timeout: float = 1.0):
        self.host = host
        self.password = password
        self.port = port
        self.timeout = timeout
        self._rcon: Optional[factorio_rcon.RCONClient] = None

    def connect(self) -> None:
        """(Re)connects. Raises if the server isn't reachable, so callers can decide to retry or give up."""
        if self._rcon:
            try:
                self._rcon.close()
            except Exception as e:
                logger.warning(f"Failed to close existing RCON connection: {e}")
            finally:
                self._rcon = None

        try:
            client = factorio_rcon.RCONClient(
                self.host,
                self.port,
                self.password,
                timeout=self.timeout
            )
            client.connect()
            self._rcon = client
            logger.info(f"Successfully connected to RCON at {self.host}:{self.port}")

        except Exception as e:
            logger.error(f"Failed to establish RCON connection: {e}")
            self._rcon = None
            raise

    def disconnect(self) -> None:
        if self._rcon:
            try:
                self._rcon.close()
            finally:
                self._rcon = None

    def _send_command_with_retry(self, command: str) -> str:
        """
        Sends one command and returns the reply. On a lost connection: reconnect and send it once more.
        On any other error: wait a moment and send it once more. A second failure raises.
        """
        if not self._rcon:
            self.connect()

        try:
            return self._rcon.send_command(command)
        except Exception as e:
            # By name, so it works whichever module the RCON client's exception classes come from
            error_name = type(e).__name__
            if "RCONNotConnected" in error_name or "ConnectionError" in error_name:
                print(f"RCON Connection lost ({e}). Attempting to reconnect...")
                try:
                    self.disconnect()
                    time.sleep(2.5)
                    self.connect()
                    time.sleep(2.5)
                    return self._rcon.send_command(command)
                except Exception as retry_e:
                    print(f"Reconnection failed: {retry_e}")
                    raise retry_e
            else:
                time.sleep(2.5)
                return self._rcon.send_command(command)

    # ---- observations ----
    def scan_entities(self) -> List[Dict[str, Any]]:
        """Every entity of the AI force with its status, contents and recipe (the env's main observation)."""
        response = self._send_command_with_retry("/scan_entities")
        if not response or not response.strip():
            return []
        try:
            entities = json.loads(response)
        except json.JSONDecodeError as e:
            print(f"JSON Decode Error: {e}")
            print(f"Partial response received: {response[:100]}...")
            return []
        return entities

    def scan_entities_boundingboxes(self) -> List[EntityData]:
        """Entities with their selection boxes (Edging.py and tools/graph_export.py)."""
        response = self._send_command_with_retry("/scan_entities_boundingboxes")

        if not response or not response.strip():
            return []

        try:
            entities_with_bounding_boxes: List[EntityData] = json.loads(response)
            return entities_with_bounding_boxes
        except json.JSONDecodeError:
            return []

    def move_to(self, x: int, y: int) -> str:
        """Starts a walk along a pathfinder path. The reply only says it started: /char_info's "walk" says how it went."""
        return self._send_command_with_retry(f"/moveto {x} {y}") or ""

    def char_info(self) -> CharInfo:
        response = self._send_command_with_retry("/char_info")
        if not response or not response.strip():
            return {"pos": {"x": 0, "y": 0}, "inventory": []}

        return json.loads(response)

    def give(self, itemIndex: int, amount: int) -> None:
        self._send_command_with_retry(f"/give {itemIndex} {amount}")

    # ---- actions ----
    # Each returns the server's reply: control.lua answers "OK: ..." or "ERROR: ..." through rcon.print, so the
    # env can tell whether the action actually did something.
    # (No reach check here: the targets are always within ~12 tiles, see the note at the top of ActionMasking.py.
    # There used to be one, and it cost an extra /char_info round trip per action without ever saying no.)
    def _action(self, x: float, y: float, command: str) -> str:
        return self._send_command_with_retry(command) or ""

    def craft(self, itemIndex: int, amount: int) -> str:
        return self._send_command_with_retry(f"/craft {itemIndex} {amount}") or ""

    def mine(self, x: float, y: float) -> str:
        return self._action(x, y, f"/mine {x} {y} ")

    def insert(self, x: float, y: float, itemIndex: int, amount: int) -> str:
        return self._action(x, y, f"/insert_into {x} {y} {itemIndex} {amount}")

    def take(self, x: float, y: float) -> str:
        return self._action(x, y, f"/take {x} {y} ")

    def change_recipe(self, x: float, y: float, itemIndex: int) -> str:
        return self._action(x, y, f"/c_recipe {x} {y} {itemIndex} ")

    def build(self, x: float, y: float, buildingIndex: int, rotation: int) -> str:
        message = self._action(x, y, f"/build {x} {y} {buildingIndex} {rotation} ")
        if "ERROR" in message and RunConfig.Config.VERBOSE:
            print(f"Build Error from server: {message}")
        return message

    def placeable(self, x0: int, y0: int, item_ids, grid: int = GRID) -> Dict[int, Any]:
        """
        {item_id: bool array [rotations, grid*grid]}: where the game would accept each building, with exactly
        the same check /build uses. 1 rotation for square buildings, 4 where the rotation changes the footprint.
        """
        if not item_ids:
            return {}
        reply = self._send_command_with_retry(f"/placeable {int(x0)} {int(y0)} " + " ".join(str(int(i)) for i in item_ids))
        result = {}
        for part in (reply or "").split():
            item, *rotations = part.split(":")
            rows = [np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8))[:grid * grid] for h in rotations]
            result[int(item)] = np.stack(rows).astype(bool)
        if item_ids and not result:
            raise ValueError(f"unexpected /placeable reply: {str(reply)[:80]}")
        # Items the mod can't build (e.g. "pump" is a building in mappings.py but not in control.lua's list):
        # nowhere legal. This used to raise, so one such item in the inventory switched the whole build mask
        # to the rough centre-tile fallback.
        for i in item_ids:
            result.setdefault(int(i), np.zeros((1, grid * grid), dtype=bool))
        return result

    # ---- game-time control (see /tick_mode, /advance in control.lua) ----
    def set_tick_mode(self, ticks_per_step: int) -> str:
        return self._send_command_with_retry(f"/tick_mode {int(ticks_per_step)}") or ""

    def advance_ticks(self, n: int, timeout: float = 5.0) -> bool:
        """Run exactly n game ticks and block until they are done."""
        self._send_command_with_retry(f"/advance {int(n)}")
        deadline = time.time() + timeout
        while time.time() < deadline:
            left = (self._send_command_with_retry("/ticks_left") or "").strip()
            if left.isdigit() and int(left) == 0:
                return True
            time.sleep(0.001)
        return False

    def rotate(self, x: float, y: float, direction: int) -> None:
        self._send_command_with_retry(f"/rotate {x} {y} {direction} ")

    def reset(self) -> None:
        """Fresh character on the loaded map, with STARTING_ITEMS in the inventory."""
        self._send_command_with_retry("/reset")
        time.sleep(1.0)
        for name, amount in STARTING_ITEMS.items():
            self.give(ITEM_MAP[name], amount)

    def scan_ore(self) -> List[Dict[str, Any]]:
        """Every resource tile on the map (OrePatchDetector turns them into patches)."""
        response = self._send_command_with_retry("/scan_ore")
        if not response or not response.strip():
            return []
        return json.loads(response)

    def scan_research(self) -> List[Dict[str, Any]]:
        """Researched technologies (mappings.get_available_items turns them into unlocked items)."""
        response = self._send_command_with_retry("/scan_research")
        if not response or not response.strip():
            return []
        return json.loads(response)
