from sympy import false

import rcon_bridge.rcon_bridge as rcon_bridge
from mappings import ID_TO_ACTION, ID_TO_ITEM

def generate_jimbo_thought(action_idx, item_idx, rotation_idx):
    """
    Pure string generation. Fast CPU operation.
    Does not touch RCON or the GPU.
    """
    act_name = ID_TO_ACTION.get(action_idx, f"UNKNOWN_ACTION_{action_idx}")
    # Use ITEM map for items, fallback to ID if missing
    item_name = ID_TO_ITEM.get(item_idx, f"ITEM_{item_idx}")

    return f"Jimbo wants to {act_name} with {item_name} at rotation {rotation_idx}!"


def translateGNNtoFactorio(x, y, action, item, rotation, receiver, verbose) -> str:
    """
    Executes the command and returns the Jimbo log string.
    The string contains "[FAILED: ...]" exactly when the game reported an error.

    Every receiver action returns the server reply; control.lua answers "OK: ..." or "ERROR: ...".
    (Previously: build was always reported as failed, change_recipe always failed,
    and mine/insert/take/craft could never fail because their replies were never checked.)
    """
    # 1. Generate the Personality String
    jimbo_msg = generate_jimbo_thought(action, item, rotation)

    # 2. Append specific coordinates for the final log
    full_log = f"{jimbo_msg} (Target: {x:.1f}, {y:.1f})"

    reply = ""
    try:
        match action:
            case 0:  # move_to
                receiver.move_to(x, y)
            case 1:  # mine
                reply = receiver.mine(x, y)
            case 2:  # craft
                reply = receiver.craft(item, 1) if item else "ERROR: no item specified for crafting"
            case 3:  # build
                reply = receiver.build(x, y, item, rotation) if item else "ERROR: no building specified"
            case 4:  # insert
                reply = receiver.insert(x, y, item, 1) if item else "ERROR: no item specified for inserting"
            case 5:  # take
                reply = receiver.take(x, y)
            case 6:  # change_recipe
                reply = receiver.change_recipe(x, y, item) if item else "ERROR: no recipe specified"
            case 7:  # wait: no command, the env just advances game time
                pass
            case _:
                pass  # No-op for unknown

        if reply and "ERROR" in reply:
            full_log += f" [FAILED: {reply.strip()}]"

    except Exception as e:
        full_log += f" [FAILED: {e}]"

    if verbose:
        print(full_log)

    return full_log