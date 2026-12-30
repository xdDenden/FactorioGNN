"""
Functional connections between buildings: which belt feeds which belt, which inserter takes from what and drops
into what, which pipes touch, which pole powers what. Each one becomes an edge, and FactorioHGNN turns the edges
into the functional hypergraph (the "what is actually hooked up" view, next to the purely spatial grid one).

Rotations are Factorio 2.0's 16 directions: 0 = north, 4 = east, 8 = south, 12 = west.
Every edge is a dict: from_name/from_x/from_y -> to_name/to_x/to_y (+ relation_type for power).
"""
import math
from typing import Any


# ---------------------------------------------------------------- helpers
# Burner drill drop point relative to its centre, per facing (measured in 2.0.72 via LuaEntity.drop_position).
# It's NOT straight ahead: the output sits half a tile to the side. Until Dec 2026 we looked 2 tiles straight
# ahead, which only hit the furnace when it happened to cover that point too, e.g. a north-facing drill with its
# furnace placed on the drop point never got an edge (3 of 4 legal setups found in the live test). Every missed one
# was invisible to the working-edge reward, the hand-fed/automated split and the functional hypergraph >_<
BURNER_DRILL_DROP = {0: (-0.5, -1.3), 4: (1.3, -0.5), 8: (0.5, 1.3), 12: (-1.3, 0.5)}
# The electric one is three tiles wide and does drop straight ahead (measured the same way, Dec 30 2026)
DRILL_DROP = {"burner-mining-drill": BURNER_DRILL_DROP,
              "electric-mining-drill": {0: (0.0, -1.85), 4: (1.85, 0.0), 8: (0.0, 1.85), 12: (-1.85, 0.0)}}


def get_search_coords(x, y, rotation, distance=1):
    """Return the coordinates at a certain distance in the direction of rotation."""
    if rotation == 0:
        return x, y - distance
    elif rotation == 4:
        return x + distance, y
    elif rotation == 8:
        return x, y + distance
    elif rotation == 12:
        return x - distance, y
    return x, y


def is_point_in_selection_box(px, py, selection_box):
    """Check if a point (px, py) is inside the selection box."""
    left_top = selection_box['left_top']
    right_bottom = selection_box['right_bottom']
    return (left_top['x'] <= px <= right_bottom['x'] and
            left_top['y'] <= py <= right_bottom['y'])


# ---------------------------------------------------------------- belts, inserters, undergrounds, drills
def find_edges(machine_list, check_from, check_to, max_distance=1, strict_rotation=False, check_selection_box=False,
               is_underground_belt=False, is_inserter=False, is_pipe_to_ground=False, is_burner_miner=False):
    """
    Edges from every entity in `check_from` to what it feeds. The flags pick the rule (at most one is set):
      is_inserter          pickup tile in front -> inserter -> drop tile behind (long-handed: 2 tiles)
      is_pipe_to_ground    pipe-to-ground pairs (underground, up to max_distance) and touching entrances
      is_underground_belt  underground belt pairs, up to max_distance
      is_burner_miner      a drill's drop point (DRILL_DROP) into a furnace, belt or chest
      (none)               the next tile(s) ahead in the facing direction; strict_rotation = same direction only,
                           otherwise side-loading (+-90 degrees) counts too; check_selection_box = the target's
                           box has to cover that tile (multi-tile targets)
    """
    edges = []

    if is_inserter:
        # Only things an inserter can actually take from / put into, so trees, walls and poles never even get
        # into the inner loop
        interactable_targets = []
        for m in machine_list:
            name = m['machine_name']
            if (name.startswith('assembling') or
                    'belt' in name or
                    'chest' in name or
                    'lab' in name or
                    'furnace' in name or
                    'chemical' in name or
                    name in ['roboport', 'beacon', 'boiler', 'steam-engine', 'rocket-silo']):
                interactable_targets.append(m)

        for machine in machine_list:
            if machine['machine_name'] not in check_from: continue


            raw_rot = machine.get('rotation')
            if raw_rot is None or raw_rot == "None":
                rotation = 0
            else:
                try:
                    rotation = int(raw_rot)
                except ValueError:
                    rotation = 0

            x, y = machine['x'], machine['y']
            is_long = machine['machine_name'] == 'long-handed-inserter'
            pickup_dist = 2 if is_long else 1
            drop_dist = 2 if is_long else 1

            # The game's inserter direction points at the pickup side; it drops on the opposite side
            front_x, front_y = get_search_coords(x, y, rotation, distance=pickup_dist)
            behind_rotation = (rotation + 8) % 16
            behind_x, behind_y = get_search_coords(x, y, behind_rotation, distance=drop_dist)

            front_entity, behind_entity = None, None

            for other in interactable_targets:
                if other == machine: continue

                # Cheap pre-check before the box test: reach (<= 2) + half a big machine is ~3 tiles
                if abs(other['x'] - x) > 3 or abs(other['y'] - y) > 3:
                    continue

                if is_point_in_selection_box(front_x, front_y, other['selection_box']):
                    front_entity = other
                if is_point_in_selection_box(behind_x, behind_y, other['selection_box']):
                    behind_entity = other

            if front_entity:
                edges.append({"from_name": front_entity['machine_name'], "from_x": front_entity['x'],
                              "from_y": front_entity['y'],
                              "to_name": machine['machine_name'], "to_x": x, "to_y": y})
            if behind_entity:
                edges.append({"from_name": machine['machine_name'], "from_x": x, "from_y": y,
                              "to_name": behind_entity['machine_name'], "to_x": behind_entity['x'],
                              "to_y": behind_entity['y']})
        return edges

    if is_pipe_to_ground:
        coord_lookup = {(m['x'], m['y']): m for m in machine_list}
        for machine in machine_list:
            if machine['machine_name'] not in check_from: continue
            x, y, rotation = machine['x'], machine['y'], machine['rotation']

            if rotation is None:
                rotation = 0
            opposite_rotation = (rotation + 8) % 16

            # Two entrances facing each other on touching tiles (each pair only once: from the smaller coordinate)
            check_x, check_y = get_search_coords(x, y, rotation, distance=1)
            adjacent = coord_lookup.get((check_x, check_y))
            if adjacent and adjacent['machine_name'] in check_to:
                if adjacent['rotation'] == opposite_rotation:
                    if (x, y) < (check_x, check_y):
                        edges.append({"from_name": machine['machine_name'], "from_x": x, "from_y": y,
                                      "to_name": adjacent['machine_name'], "to_x": check_x, "to_y": check_y})

            # The underground partner: the first one behind us, 2..max_distance tiles away. One facing our way
            # (same rotation) blocks the search, like in the game
            for distance in range(2, max_distance + 1):
                sx, sy = get_search_coords(x, y, opposite_rotation, distance)
                other = coord_lookup.get((sx, sy))
                if other and other['machine_name'] in check_to:
                    if other['rotation'] == rotation: break
                    if other['rotation'] == opposite_rotation:
                        edges.append({"from_name": machine['machine_name'], "from_x": x, "from_y": y,
                                      "to_name": other['machine_name'], "to_x": sx, "to_y": sy})
                        break
        return edges

    if is_underground_belt:
        coord_lookup = {(m['x'], m['y']): m for m in machine_list}
        for machine in machine_list:
            if machine['machine_name'] not in check_from: continue
            x, y, rotation = machine['x'], machine['y'], machine['rotation']

            for distance in range(1, max_distance + 1):
                sx, sy = get_search_coords(x, y, rotation, distance)
                other = coord_lookup.get((sx, sy))
                if other and other['machine_name'] in check_to:
                    if other['rotation'] == rotation:
                        edges.append({"from_name": machine['machine_name'], "from_x": x, "from_y": y,
                                      "to_name": other['machine_name'], "to_x": sx, "to_y": sy})
                        break
        return edges

    if is_burner_miner:
        valid_targets = [m for m in machine_list if m['machine_name'] in check_to]

        for machine in machine_list:
            if machine['machine_name'] not in check_from: continue
            x, y, rotation = machine['x'], machine['y'], machine['rotation']

            # Where the drill really drops its ore (see BURNER_DRILL_DROP), not "2 tiles straight ahead"
            dx, dy = DRILL_DROP[machine['machine_name']].get(rotation, (0.0, 0.0))
            sx, sy = x + dx, y + dy

            for other in valid_targets:
                if other == machine: continue

                if abs(other['x'] - sx) > 1.5 or abs(other['y'] - sy) > 1.5:
                    continue

                if is_point_in_selection_box(sx, sy, other['selection_box']):
                    edges.append({"from_name": machine['machine_name'], "from_x": x, "from_y": y,
                                  "to_name": other['machine_name'], "to_x": other['x'], "to_y": other['y']})
                    break
        return edges

    # Default: the tile(s) straight ahead
    coord_lookup = {(m['x'], m['y']): m for m in machine_list}

    for machine in machine_list:
        if machine['machine_name'] not in check_from: continue
        x, y, rotation = machine['x'], machine['y'], machine['rotation']

        if rotation is None:
            rotation = 0
        valid_rotations = [rotation] if strict_rotation else [rotation, (rotation + 4) % 16, (rotation - 4) % 16]

        for distance in range(1, max_distance + 1):
            sx, sy = get_search_coords(x, y, rotation, distance)
            other = coord_lookup.get((sx, sy))

            if other and other['machine_name'] in check_to:
                if check_selection_box and not is_point_in_selection_box(sx, sy, other['selection_box']):
                    continue

                if other['rotation'] in valid_rotations:
                    edges.append({"from_name": machine['machine_name'], "from_x": x, "from_y": y,
                                  "to_name": other['machine_name'], "to_x": sx, "to_y": sy})
    return edges


# ---------------------------------------------------------------- pipes, splitters, power
def find_pipe_edges(machine_list):
    """Pipe-to-pipe connections: plain pipes connect to all 4 neighbours (each pair once)."""
    edges = []
    coord_lookup = {(m['x'], m['y']): m for m in machine_list if m['machine_name'] == 'pipe'}
    seen = set()

    for machine in machine_list:
        if machine['machine_name'] != 'pipe': continue
        x, y = machine['x'], machine['y']

        directions = [(x, y - 1), (x + 1, y), (x, y + 1), (x - 1, y)]

        for cx, cy in directions:
            other = coord_lookup.get((cx, cy))
            if other:
                coord1, coord2 = (x, y), (cx, cy)
                edge_key = tuple(sorted([coord1, coord2]))

                if edge_key not in seen:
                    seen.add(edge_key)
                    edges.append({"from_name": machine['machine_name'], "from_x": x, "from_y": y,
                                  "to_name": other['machine_name'], "to_x": cx, "to_y": cy})
    return edges


def find_belt_to_splitter_edges(machine_list):
    """Belts going into a splitter (from behind, same direction) and coming out of it (in front)."""
    edges = []
    splitters = [m for m in machine_list if 'splitter' in m['machine_name']]
    belts = [m for m in machine_list if 'transport-belt' in m['machine_name']]  # includes fast/express

    for splitter in splitters:
        x, y, rotation = splitter['x'], splitter['y'], splitter['rotation']
        if rotation is None:
            rotation = 0
        opposite_rotation = (rotation + 8) % 16

        lx, ly = get_search_coords(x, y, opposite_rotation, 1)  # behind: input
        rx, ry = get_search_coords(x, y, rotation, 1)           # in front: output

        for belt in belts:
            if is_point_in_selection_box(lx, ly, belt['selection_box']):
                if belt['rotation'] == rotation:
                    edges.append({"from_name": belt['machine_name'], "from_x": belt['x'], "from_y": belt['y'],
                                  "to_name": splitter['machine_name'], "to_x": x, "to_y": y})

            if is_point_in_selection_box(rx, ry, belt['selection_box']):
                if belt['rotation'] != opposite_rotation:
                    edges.append({"from_name": splitter['machine_name'], "from_x": x, "from_y": y,
                                  "to_name": belt['machine_name'], "to_x": belt['x'], "to_y": belt['y']})
    return edges


def find_power_edges(machine_list):
    """
    Power: pole-to-pole wires ("power_wire", within the shorter of the two wire reaches) and pole-to-consumer
    ("power_supply", the consumer's box overlaps the pole's supply area). Burner and passive buildings are skipped.
    """
    edges = []
    pole_stats = {
        'small-electric-pole': {'reach': 7.5, 'area_size': 5},
        'medium-electric-pole': {'reach': 9.0, 'area_size': 7},
        'big-electric-pole': {'reach': 32.0, 'area_size': 4},
        'substation': {'reach': 18.0, 'area_size': 18}
    }

    no_power = {"wooden-chest", "storage-tank", "transport-belt", "fast-transport-belt",
                "underground-belt", "fast-underground-belt", "splitter", "fast-splitter",
                "burner-inserter", "pipe", "pipe-to-ground", "boiler", "burner-mining-drill",
                "stone-furnace", "steel-furnace", "offshore-pump"}

    poles = [m for m in machine_list if m['machine_name'] in pole_stats]
    consumers = [m for m in machine_list if m['machine_name'] not in no_power and m['machine_name'] not in pole_stats]

    for i, p1 in enumerate(poles):
        for j in range(i + 1, len(poles)):
            p2 = poles[j]
            dist = math.sqrt((p1['x'] - p2['x']) ** 2 + (p1['y'] - p2['y']) ** 2)
            max_reach = min(pole_stats[p1['machine_name']]['reach'], pole_stats[p2['machine_name']]['reach'])

            if dist <= max_reach:
                edges.append({"from_name": p1['machine_name'], "from_x": p1['x'], "from_y": p1['y'],
                              "to_name": p2['machine_name'], "to_x": p2['x'], "to_y": p2['y'],
                              "relation_type": "power_wire"})

    def boxes_overlap(box1, box2):
        l1, r1 = box1['left_top'], box1['right_bottom']
        l2, r2 = box2['left_top'], box2['right_bottom']
        return not (l1['x'] >= r2['x'] or l2['x'] >= r1['x'] or l1['y'] >= r2['y'] or l2['y'] >= r1['y'])

    for p in poles:
        size = pole_stats[p['machine_name']]['area_size']
        half = size / 2.0
        supply_box = {'left_top': {'x': p['x'] - half, 'y': p['y'] - half},
                      'right_bottom': {'x': p['x'] + half, 'y': p['y'] + half}}

        for m in consumers:
            if 'selection_box' in m and boxes_overlap(supply_box, m['selection_box']):
                edges.append({"from_name": p['machine_name'], "from_x": p['x'], "from_y": p['y'],
                              "to_name": m['machine_name'], "to_x": m['x'], "to_y": m['y'],
                              "relation_type": "power_supply"})
    return edges


# ---------------------------------------------------------------- fluid machines
# Each machine has its pipe connections at fixed offsets from its centre, per rotation. A pipe-to-ground only
# connects if it faces the machine (req_rot).
def _find_machine_fluid_edges(machine_list, target_name, config_map):
    """Pipes on one of `target_name`'s connection points (config_map: rotation -> [{offset, req_rot}])."""
    edges = []
    coord_lookup = {(m['x'], m['y']): m for m in machine_list if m['machine_name'] in ('pipe', 'pipe-to-ground')}

    for machine in machine_list:
        if machine['machine_name'] != target_name: continue
        x, y, rotation = machine['x'], machine['y'], machine['rotation']

        connections = config_map.get(rotation, [])

        for conn in connections:
            ox, oy = conn['offset']
            check_x, check_y = x + ox, y + oy
            pipe = coord_lookup.get((check_x, check_y))

            if pipe:
                is_valid = False
                if pipe['machine_name'] == 'pipe':
                    is_valid = True
                elif pipe['machine_name'] == 'pipe-to-ground' and pipe['rotation'] == conn['req_rot']:
                    is_valid = True

                if is_valid:
                    edges.append({"from_name": pipe['machine_name'], "from_x": check_x, "from_y": check_y,
                                  "to_name": machine['machine_name'], "to_x": x, "to_y": y})
    return edges


def find_pump_pipe_edges(machine_list):
    """
    Pipes on a pump's input (behind) and output (in front). The pump is 1x2, so its centre is on a tile edge
    (.0) along its direction while pipes sit at .5: both connection tiles are 1.5 away from the centre.
    """
    edges = []
    coord_lookup = {(m['x'], m['y']): m for m in machine_list if m['machine_name'] in ('pipe', 'pipe-to-ground')}

    for machine in machine_list:
        if machine['machine_name'] != 'pump': continue
        x, y, rotation = machine['x'], machine['y'], machine['rotation']

        if rotation == 0:  # north
            front_x, front_y = x, y - 1.5
            back_x, back_y = x, y + 1.5
        elif rotation == 4:  # east
            front_x, front_y = x + 1.5, y
            back_x, back_y = x - 1.5, y
        elif rotation == 8:  # south
            front_x, front_y = x, y + 1.5
            back_x, back_y = x, y - 1.5
        elif rotation == 12:  # west
            front_x, front_y = x - 1.5, y
            back_x, back_y = x + 1.5, y
        else:
            continue  # not one of the 4 directions

        # In front: a pipe-to-ground there has to face the pump (opposite rotation)
        opposite_rotation = (rotation + 8) % 16
        front_pipe = coord_lookup.get((front_x, front_y))

        if front_pipe:
            is_valid = False
            if front_pipe['machine_name'] == 'pipe':
                is_valid = True
            elif front_pipe['machine_name'] == 'pipe-to-ground' and front_pipe['rotation'] == opposite_rotation:
                is_valid = True

            if is_valid:
                edges.append({"from_name": front_pipe['machine_name'], "from_x": front_x, "from_y": front_y,
                              "to_name": machine['machine_name'], "to_x": x, "to_y": y})

        # Behind: a pipe-to-ground there has the pump's own rotation
        back_pipe = coord_lookup.get((back_x, back_y))

        if back_pipe:
            is_valid = False
            if back_pipe['machine_name'] == 'pipe':
                is_valid = True
            elif back_pipe['machine_name'] == 'pipe-to-ground' and back_pipe['rotation'] == rotation:
                is_valid = True

            if is_valid:
                edges.append({"from_name": machine['machine_name'], "from_x": x, "from_y": y,
                              "to_name": back_pipe['machine_name'], "to_x": back_x, "to_y": back_y})

    return edges


def find_chemical_plant_pipe_edges(machine_list):
    config = {
        0: [{'offset': (-1, -2), 'req_rot': 8}, {'offset': (1, -2), 'req_rot': 8},
            {'offset': (-1, 2), 'req_rot': 0}, {'offset': (1, 2), 'req_rot': 0}],
        4: [{'offset': (2, -1), 'req_rot': 12}, {'offset': (2, 1), 'req_rot': 12},
            {'offset': (-2, -1), 'req_rot': 4}, {'offset': (-2, 1), 'req_rot': 4}],
        8: [{'offset': (1, 2), 'req_rot': 0}, {'offset': (-1, 2), 'req_rot': 0},
            {'offset': (1, -2), 'req_rot': 8}, {'offset': (-1, -2), 'req_rot': 8}],
        12: [{'offset': (-2, 1), 'req_rot': 4}, {'offset': (-2, -1), 'req_rot': 4},
             {'offset': (2, 1), 'req_rot': 12}, {'offset': (2, -1), 'req_rot': 12}]
    }
    return _find_machine_fluid_edges(machine_list, 'chemical-plant', config)


def find_oil_ref_pipe_edges(machine_list):
    config = {
        0: [{'offset': (2, -3), 'req_rot': 8}, {'offset': (1, 3), 'req_rot': 0}],
        4: [{'offset': (3, 2), 'req_rot': 12}, {'offset': (-3, 1), 'req_rot': 4}],
        8: [{'offset': (-1, 3), 'req_rot': 0}, {'offset': (-2, -3), 'req_rot': 8}],
        12: [{'offset': (-3, -1), 'req_rot': 4}, {'offset': (3, -2), 'req_rot': 12}]
    }
    return _find_machine_fluid_edges(machine_list, 'oil-refinery', config)


def find_steam_engine_pipe_edges(machine_list):
    config = {
        0: [{'offset': (0, -3), 'req_rot': 8}, {'offset': (0, 3), 'req_rot': 0}],
        4: [{'offset': (3, 0), 'req_rot': 12}, {'offset': (-3, 0), 'req_rot': 4}],
        8: [], 12: []
    }
    return _find_machine_fluid_edges(machine_list, 'steam-engine', config)


def find_boiler_pipe_edges(machine_list):
    config = {
        0: [{'offset': (0, -1.5), 'req_rot': 8}, {'offset': (2, 0.5), 'req_rot': 12},
            {'offset': (-2, 0.5), 'req_rot': 4}],
        4: [{'offset': (1.5, 0), 'req_rot': 12}, {'offset': (-0.5, 2), 'req_rot': 0},
            {'offset': (-0.5, -2), 'req_rot': 8}],
        8: [{'offset': (0, 1.5), 'req_rot': 0}, {'offset': (-2, -0.5), 'req_rot': 4},
            {'offset': (2, -0.5), 'req_rot': 12}],
        12: [{'offset': (-1.5, 0), 'req_rot': 4}, {'offset': (0.5, -2), 'req_rot': 8},
             {'offset': (0.5, 2), 'req_rot': 0}]
    }
    return _find_machine_fluid_edges(machine_list, 'boiler', config)


def find_offshore_pipe_edges(machine_list):
    config = {
        0: [{'offset': (0, 1), 'req_rot': 0}],
        4: [{'offset': (-1, 0), 'req_rot': 4}],
        8: [{'offset': (0, -1), 'req_rot': 8}],
        12: [{'offset': (1, 0), 'req_rot': 12}]
    }
    return _find_machine_fluid_edges(machine_list, 'offshore-pump', config)


def find_pumpjack_pipe_edges(machine_list):
    config = {
        0: [{'offset': (1, -2), 'req_rot': 8}],
        4: [{'offset': (2, -1), 'req_rot': 12}],
        8: [{'offset': (-1, 2), 'req_rot': 0}],
        12: [{'offset': (-2, 1), 'req_rot': 4}]
    }
    return _find_machine_fluid_edges(machine_list, 'pumpjack', config)


def find_ground_pipe_pipe_edges(machine_list):
    config = {
        0: [{'offset': (0, -1), 'req_rot': 0}],
        4: [{'offset': (1, 0), 'req_rot': 4}],
        8: [{'offset': (0, 1), 'req_rot': 8}],
        12: [{'offset': (-1, 0), 'req_rot': 12}]
    }
    return _find_machine_fluid_edges(machine_list, 'pipe-to-ground', config)


# ---------------------------------------------------------------- everything at once
def translateEntitesToEdges(reciever, raw_entities=None, supply=False) -> list[Any] | None:
    """
    All functional edges of the current factory. Uses raw_entities when they already carry selection boxes
    (the env's /scan_entities does), otherwise asks the server via /scan_entities_boundingboxes.
    supply (Config.SUPPLY): also an electric drill that drops into a furnace, and any drill that drops into a chest. Until
    Dec 30 2026 nobody noticed the first one (only onto belts), so his electric drills counted for nothing.
    """
    if raw_entities and len(raw_entities) > 0 and 'selection_box' in raw_entities[0]:
        machines = raw_entities
    else:
        machines = reciever.scan_entities_boundingboxes()
    if not machines:
        return []

    all_edges = []

    # Belts, drills onto belts, belts into undergrounds, underground pairs, burner drills, splitters
    all_edges.extend(
        find_edges(machines, check_from=('transport-belt', 'fast-transport-belt', 'express-transport-belt'),
                   check_to=('transport-belt', 'fast-transport-belt', 'express-transport-belt')))

    all_edges.extend(find_edges(machines, check_from=('electric-mining-drill',),
                                check_to=('transport-belt', 'fast-transport-belt', 'express-transport-belt'),
                                max_distance=2, check_selection_box=True))

    all_edges.extend(find_edges(machines, check_from=('transport-belt',),
                                check_to=('underground-belt',), strict_rotation=True))

    all_edges.extend(find_edges(machines, check_from=('underground-belt',),
                                check_to=('underground-belt',), max_distance=5, is_underground_belt=True))
    all_edges.extend(find_edges(machines, check_from=('fast-underground-belt',),
                                check_to=('fast-underground-belt',), max_distance=7, is_underground_belt=True))
    all_edges.extend(find_edges(machines, check_from=('burner-mining-drill',),
                                check_to=('stone-furnace', 'transport-belt', 'fast-transport-belt',
                                          'express-transport-belt'), max_distance=1, is_burner_miner=True))
    if supply:
        all_edges.extend(find_edges(machines, check_from=('electric-mining-drill',), check_to=('stone-furnace',),
                                    is_burner_miner=True))
        all_edges.extend(find_edges(machines, check_from=tuple(DRILL_DROP), check_to=('wooden-chest',), is_burner_miner=True))

    all_edges.extend(find_belt_to_splitter_edges(machines))

    # Inserters (check_to is decided inside, by what an inserter can touch)
    all_edges.extend(find_edges(machines,
                                check_from=('inserter', 'fast-inserter', 'long-handed-inserter', 'stack-inserter',
                                            'burner-inserter', 'bulk-inserter'),
                                check_to=None,
                                is_inserter=True))

    # Fluids
    all_edges.extend(find_edges(machines, check_from=('pipe-to-ground',),
                                check_to=('pipe-to-ground',), max_distance=10, is_pipe_to_ground=True))

    all_edges.extend(find_pipe_edges(machines))
    all_edges.extend(find_ground_pipe_pipe_edges(machines))
    all_edges.extend(find_chemical_plant_pipe_edges(machines))
    all_edges.extend(find_oil_ref_pipe_edges(machines))
    all_edges.extend(find_steam_engine_pipe_edges(machines))
    all_edges.extend(find_boiler_pipe_edges(machines))
    all_edges.extend(find_offshore_pipe_edges(machines))
    all_edges.extend(find_pump_pipe_edges(machines))
    all_edges.extend(find_pumpjack_pipe_edges(machines))

    # Power
    all_edges.extend(find_power_edges(machines))

    return all_edges
