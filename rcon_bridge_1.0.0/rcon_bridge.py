import json
import math
import time
from typing import List, Dict, Any, Optional
import logging as logger

import factorio_rcon
import numpy as np
from typing import TypedDict, Any, List

import RunConfig

HOST = "localhost"
PORT = 27015
PASSWORD = "eenie7Uphohpaim"
TIMEOUT = 1.0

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

# 2. Define the structure of the bounding box itself
class BoundingBox(TypedDict):
    left_top: Coordinates
    right_bottom: Coordinates

# 3. Define the main Entity structure
class EntityData(TypedDict):
    machine_name: str
    x: float
    y: float
    # Note: Your Lua script uses "selection_box", but your JSON example
    # uses "bounding_box". Ensure these match.
    bounding_box: BoundingBox

class Rcon_reciever:
    def __init__(self, host: str = HOST, password: str = PASSWORD , port: int = PORT,timeout: float = 1.0 ,):
        self.host = host
        self.password = password
        self.port = port
        self.timeout = timeout
        self._rcon: Optional[factorio_rcon.RCONClient] = None

    def connect(self) -> None:
        """Establishes or re-establishes the RCON connection"""

        # 1. Clean up existing connection
        if self._rcon:
            try:
                self._rcon.close()
            except Exception as e:
                # Log the actual error instead of a placeholder string
                logger.warning(f"Failed to close existing RCON connection: {e}")
            finally:
                # Ensure the reference is cleared regardless of success
                self._rcon = None

        # 2. Attempt new connection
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
            self._rcon = None  # Ensure state remains clean on failure
            raise  # Re-raise if the caller needs to handle the failure

    def disconnect(self) -> None:
        if self._rcon:
            try:
                self._rcon.close()
            finally:
                self._rcon = None

    def _send_command_with_retry(self, command: str) -> str:
        """
        Sends a command to the RCON server.
        If the connection is lost, it attempts to reconnect and resend the command once.
        """
        if not self._rcon:
            self.connect()

        try:
            return self._rcon.send_command(command)
        except Exception as e:
            # Check for RCONNotConnected or other connection errors
            # We check the exception name to be robust against import difference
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
                try:
                    time.sleep(2.5)
                    return self._rcon.send_command(command)
                except Exception as e:
                    raise e

    def scan_entities(self) -> List[Dict[str, Any]]:
        # 'mcrcon' uses .command(), 'rcon' uses .run()
        # Use the retry wrapper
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
        # Note: Ensure the Lua command string matches the function name in Lua
        response = self._send_command_with_retry("/scan_entities_boundingboxes")

        if not response or not response.strip():
            return []

        try:
            entities_with_bounding_boxes: List[EntityData] = json.loads(response)
            return entities_with_bounding_boxes
        except json.JSONDecodeError:
            return []

    def move_to(self, x: int, y: int) -> None:
        self._send_command_with_retry(f"/moveto {x} {y}")
        return None

    def char_info(self) -> CharInfo:
        response = self._send_command_with_retry("/char_info")
        if not response or not response.strip():
            return {"pos": {"x": 0, "y": 0}, "inventory": []}

        return json.loads(response)

    def give(self, itemIndex: int, amount: int) -> None:
        self._send_command_with_retry(f"/give {itemIndex} {amount}")

    # All action methods return the server's reply. control.lua prints "OK: ..." or "ERROR: ..."
    # via rcon.print, so the caller can tell whether the action actually did something.
    # (Before, these returned None and Lua only used game.print, which never reaches RCON.)
    OUT_OF_REACH = "ERROR: target out of reach"

    def _action(self, x: float, y: float, command: str) -> str:
        if not self.distanceCheck(x, y):
            return self.OUT_OF_REACH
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
        # BUG FIX: was `if "ERROR" or "FAILED" in message:` which is always True
        # ("ERROR" is a non-empty string), so every successful build was reported as failed.
        if "ERROR" in message and RunConfig.Config.VERBOSE:
            print(f"Build Error from server: {message}")
        return message

    def placeable(self, x0: int, y0: int, item_ids, grid: int = 17) -> Dict[int, Any]:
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

    def distanceCheck(self, x2: float, y2: float) -> bool:
        # We generally expect self._rcon to be set, but if it's broken,
        # char_info() will handle the reconnect inside its call.
        if not self._rcon:
             # If completely uninitialized, force connect (though _send_command_with_retry does this too)
             self.connect()

        char_info = self.char_info()
        x1 = char_info['pos']['x']
        y1 = char_info['pos']['y']
        dist = math.dist((x1, y1), (x2, y2))

        if dist <= 20.0:
            return True
        else:
            return False

    def rotate(self, x: float, y: float, direction: int) -> None:
        self._send_command_with_retry(f"/rotate {x} {y} {direction} ")

    def reset(self) -> None:
        #self._send_command_with_retry("/resetsurface")
        #time.sleep(2.0)
        self._send_command_with_retry("/reset")
        time.sleep(1.0)
        #starting times
        #slightly more items then vanilla to account for jimbo's "inefficiencies" :3
        self.give(20,50)
        self.give(24,50)
        self.give(45,250)
        self.give(31,100)
        self.give(2,250)
        self.give(6, 50)
        self.give(8, 100)
        self.give(46, 500)
        self.give(13, 100)
        self.give(26, 50)



    def scan_ore(self) -> List[Dict[str, Any]]:
        response = self._send_command_with_retry("/scan_ore")
        if not response or not response.strip():
            return []
        else:
            ores = json.loads(response)
            #ores = []
        return ores

    def scan_research(self) -> List[Dict[str, Any]]:
        response = self._send_command_with_retry("/scan_research")
        if not response or not response.strip():
            return []
        else:
            research = json.loads(response)
        return research



if __name__ == "__main__":
    receiver =  Rcon_reciever("localhost", "eenie7Uphohpaim", 27015)
    try:
        receiver.connect()
        #receiver.reset()
        entities = receiver.scan_entities()
        bbentities = receiver.scan_entities_boundingboxes()
        #ores = receiver.scan_ore()
        inventory = receiver.char_info()
        print(entities)
        print(bbentities)
        #print(ores)
        print(inventory)
    finally:
        receiver.disconnect()