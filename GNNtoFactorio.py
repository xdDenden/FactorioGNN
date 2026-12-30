"""
The last step from the network's choice to the game: one (action, item, rotation, x, y) -> one RCON command.
"""
from ActionMasking import FUEL_ITEMS
from mappings import (ID_TO_ACTION, ID_TO_ITEM, MOVETO, MINE, CRAFT, BUILD, INSERT_INTO, TAKE, CHANGE_RECIPE,
                      DECONSTRUCT, CONNECT)

# How many items one INSERT_INTO moves (or all he has, if that's less: control.lua). It was 1 until run
# 20261218_025326_linux, where feeding was 22% of all his actions (~500 single ores and ~350 single fuels per
# episode) and his drills still stood without fuel ~90% of the time. 5 coal keep a burner drill going ~160 steps,
# 10 ore are ~40 steps of furnace work. Not a whole stack, so where his coal goes is still his decision
INSERT_FUEL = 5
INSERT_OTHER = 10


def insert_amount(item):
    """How many of this item (an ITEM_MAP id) one INSERT_INTO tries to move."""
    return INSERT_FUEL if ID_TO_ITEM.get(item) in FUEL_ITEMS else INSERT_OTHER


def generate_jimbo_thought(action_idx, item_idx, rotation_idx):
    """The human-readable part of the log line (plain strings, no RCON, no GPU)."""
    act_name = ID_TO_ACTION.get(action_idx, f"UNKNOWN_ACTION_{action_idx}")
    item_name = ID_TO_ITEM.get(item_idx, f"ITEM_{item_idx}")
    if action_idx == MOVETO and item_idx:  # by name, see environment._walk_places
        return f"Jimbo is off to the nearest {item_name}!"
    return f"Jimbo wants to {act_name} with {item_name} at rotation {rotation_idx}!"


def translateGNNtoFactorio(x, y, action, item, rotation, receiver, verbose) -> str:
    """
    Sends the action to the game and returns jimbo's log line. It contains "[FAILED: ...]" exactly when the game
    answered with an error (control.lua replies "OK: ..." or "ERROR: ..."), which is what the env and its failure
    statistics look for. WAIT (and anything unknown) sends nothing: the env only lets game time pass.
    """
    full_log = f"{generate_jimbo_thought(action, item, rotation)} (Target: {x:.1f}, {y:.1f})"

    reply = ""
    try:
        if action == MOVETO:
            reply = receiver.move_to(x, y)
        elif action == MINE:
            reply = receiver.mine(x, y)
        elif action == CRAFT:
            reply = receiver.craft(item, 1) if item else "ERROR: no item specified for crafting"
        elif action in (BUILD, CONNECT):  # (the env has worked out where that is, connecting.py)
            reply = receiver.build(x, y, item, rotation) if item else "ERROR: no building specified"
        elif action == INSERT_INTO:
            reply = (receiver.insert(x, y, item, insert_amount(item)) if item
                     else "ERROR: no item specified for inserting")
        elif action == TAKE:
            reply = receiver.take(x, y)
        elif action == CHANGE_RECIPE:
            reply = receiver.change_recipe(x, y, item) if item else "ERROR: no recipe specified"
        elif action == DECONSTRUCT:
            reply = receiver.deconstruct(x, y)

        if reply and "ERROR" in reply:
            full_log += f" [FAILED: {reply.strip()}]"
        elif action in (DECONSTRUCT, INSERT_INTO) and reply:
            full_log += f" [{reply.strip()}]"  # what got picked up, or how much went in (the env keeps count of both)

    except Exception as e:
        full_log += f" [FAILED: {e}]"

    if verbose:
        print(full_log)

    return full_log
