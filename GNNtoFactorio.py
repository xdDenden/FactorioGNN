"""
The last step from the network's choice to the game: one (action, item, rotation, x, y) -> one RCON command.
"""
from mappings import (ID_TO_ACTION, ID_TO_ITEM, MOVETO, MINE, CRAFT, BUILD, INSERT_INTO, TAKE, CHANGE_RECIPE,
                      DECONSTRUCT)


def generate_jimbo_thought(action_idx, item_idx, rotation_idx):
    """The human-readable part of the log line (plain strings, no RCON, no GPU)."""
    act_name = ID_TO_ACTION.get(action_idx, f"UNKNOWN_ACTION_{action_idx}")
    item_name = ID_TO_ITEM.get(item_idx, f"ITEM_{item_idx}")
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
        elif action == BUILD:
            reply = receiver.build(x, y, item, rotation) if item else "ERROR: no building specified"
        elif action == INSERT_INTO:
            reply = receiver.insert(x, y, item, 1) if item else "ERROR: no item specified for inserting"
        elif action == TAKE:
            reply = receiver.take(x, y)
        elif action == CHANGE_RECIPE:
            reply = receiver.change_recipe(x, y, item) if item else "ERROR: no recipe specified"
        elif action == DECONSTRUCT:
            reply = receiver.deconstruct(x, y)

        if reply and "ERROR" in reply:
            full_log += f" [FAILED: {reply.strip()}]"
        elif action == DECONSTRUCT and reply:
            full_log += f" [{reply.strip()}]"  # what got picked up (the env counts it per building)

    except Exception as e:
        full_log += f" [FAILED: {e}]"

    if verbose:
        print(full_log)

    return full_log
