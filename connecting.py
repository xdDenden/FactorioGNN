"""
CONNECT, the tenth action (Config.CONNECT_ACTION): he picks something from his inventory, one of his machines and a side of it,
and this file knows which tile that is.

    inserter    feeds this assembler from the furnace or assembler on that side, if there's exactly one tile between them. With
                two of them there it's the one closer to the middle
    assembler   goes next to this furnace or assembler on that side, with one tile in between for an inserter
    power pole  brings this machine power, if one pole next to it is enough. It stands on that side
  and with Config.SUPPLY
    electric drill  drops its ore into this furnace, if there's iron or copper ore on that side, and power, or a place for the one
                pole that brings it. It stands on that side
    chest       goes where this drill on coal drops it. That's only possible on the side the drill looks at

The sides are the four rotations of the network's last head: 0 north, 1 east, 2 south, 3 west. spots() only offers what the game
would accept right now. Whether it makes sense (the right plates, a recipe, enough coal) is still up to him, and with BUILD he
can put everything anywhere, as always.

Only assemblers get an inserter: a furnace can't use anything another machine makes, as long as there's no steel.
"""
import math
from collections import Counter
from types import SimpleNamespace

from ActionMasking import FURNACES, world_to_grid
from Edging import DRILL_DROP
from mappings import CHEST, GRID, ITEM_MAP
from stages import ASSEMBLERS, POWER_SOURCE

SIDES = ((0, -1), (1, 0), (0, 1), (-1, 0))
INSERTERS = ("burner-inserter", "inserter")  # the ones he can have that reach one tile
POLE, POLE_REACH, POLE_WIRE = "small-electric-pole", 2.5, 7.5  # how far it brings power (square), and to the next pole (round)
ELECTRIC = "electric-mining-drill"
SIZE = {**dict.fromkeys((*FURNACES, "burner-mining-drill", POWER_SOURCE), 2),
        **dict.fromkeys((*ASSEMBLERS, ELECTRIC), 3)}  # tiles, everything else counts as 1
HANDS_ON = (*FURNACES, *ASSEMBLERS)  # an inserter gets something out of these
NEEDS_POWER = (*ASSEMBLERS, ELECTRIC, "inserter", "long-handed-inserter")
TREE = SimpleNamespace(name="tree")
DIGS = {"burner-mining-drill": 0, ELECTRIC: 1}  # how many tiles further than its own ones a drill digs
ENOUGH_ORE = 5  # tiles of ore an electric drill should reach (of 25), or it's not worth it


class Box:
    """One of his buildings: its name and the tiles it stands on, from (x, y) on."""

    def __init__(self, entity):
        self.name, self.entity = entity["machine_name"], entity
        self.size = SIZE.get(self.name, 1)
        self.x, self.y = round(entity["x"] - self.size / 2), round(entity["y"] - self.size / 2)

    def tiles(self):
        return [(self.x + i, self.y + j) for i in range(self.size) for j in range(self.size)]

    def beside(self, side, away=1, past=0):
        """The tiles along that side, `away` tiles from it, and `past` tiles further at both ends. The ones in the middle first."""
        dx, dy = SIDES[side]
        row = sorted(range(-past, self.size + past), key=lambda k: abs(k - (self.size - 1) / 2))
        if dx:
            x = self.x + self.size - 1 + away if dx > 0 else self.x - away
            return [(x, self.y + k) for k in row]
        y = self.y + self.size - 1 + away if dy > 0 else self.y - away
        return [(self.x + k, y) for k in row]


class Power:
    """His power network: the poles that are wired to the energy interface, however many wires away."""

    def __init__(self, boxes):
        self.sources = [b for b in boxes if b.name == POWER_SOURCE]
        rest = {(b.x + 0.5, b.y + 0.5) for b in boxes if b.name == POLE}
        self.poles = [p for p in rest if any(self.covers(p, s) for s in self.sources)]
        rest -= set(self.poles)
        for p in self.poles:  # (grows while it runs)
            near = {q for q in rest if math.dist(p, q) <= POLE_WIRE}
            self.poles += near
            rest -= near

    @staticmethod
    def covers(pole, box):
        """Does a pole there bring this building power (or get some from the energy interface)?"""
        middle = box.size / 2
        return max(abs(pole[0] - box.x - middle), abs(pole[1] - box.y - middle)) < POLE_REACH + middle

    def reaches(self, box):
        return any(self.covers(p, box) for p in self.poles)

    def reaches_pole(self, tile):
        """Would a new pole on this tile be part of it?"""
        p = (tile[0] + 0.5, tile[1] + 0.5)
        return any(self.covers(p, s) for s in self.sources) or any(math.dist(p, q) <= POLE_WIRE for q in self.poles)


def drop_tile(box):
    """The tile a drill drops on, None if the scan doesn't say which way it looks."""
    try:
        dx, dy = DRILL_DROP[box.name][int(box.entity.get("rotation")) % 16]
    except (KeyError, TypeError, ValueError):
        return None
    return math.floor(box.entity["x"] + dx), math.floor(box.entity["y"] + dy)


def digs(x, y, size, further, ore):
    """What a drill of this size with its top left tile at (x, y) digs most, and on how many tiles. (None, 0): nothing"""
    found = Counter(ore.get((x + i, y + j)) for i in range(-further, size + further) for j in range(-further, size + further))
    del found[None]
    return found.most_common(1)[0] if found else (None, 0)


def coal_drops(entities, ore):
    """The tiles where his drills on coal drop it: where a chest goes (what stands there already isn't looked at)."""
    drills = (Box(e) for e in entities if e.get("machine_name") in DIGS)
    return {drop_tile(b) for b in drills if digs(b.x, b.y, b.size, DIGS[b.name], ore)[0] == "coal"} - {None}


def spots(entities, inventory, bounds, placeable, trees=(), ore=None):
    """
    {item id: {cell of a machine in his view: {side: (tile x, tile y, rotation)}}}: everything CONNECT can do right now.
    entities: /scan_entities, inventory: {name: count}, bounds: his view, placeable: {item id: [rotations, 289]}, the game's own
    answer to where a building fits (environment._get_placeable). trees: the tiles with one on them, no inserter fits there.
    ore: {tile: what lies there}, only with Config.SUPPLY. Then electric drills and chests can be connected as well.
    """
    boxes = [Box(e) for e in entities]
    x0, y0 = math.floor(bounds[0]), math.floor(bounds[2])
    at = dict.fromkeys({(x0 + i, y0 + j) for i in range(GRID) for j in range(GRID)}.intersection(trees), TREE)
    at.update((tile, b) for b in boxes for tile in b.tiles())
    finders = {**dict.fromkeys(INSERTERS, _inserter), **dict.fromkeys(ASSEMBLERS, _assembler), POLE: _pole}
    if ore is not None:
        fed = {drop_tile(b) for b in boxes if b.name == ELECTRIC}
        finders[ELECTRIC] = lambda b, side, free, at, power: _electric_drill(b, side, free, at, power, ore, fed)
        finders[CHEST] = lambda b, side, free, at, _: _chest(b, side, free, ore)
    out = {}
    for item, find in finders.items():
        fits = placeable.get(ITEM_MAP.get(item)) if inventory.get(item, 0) > 0 else None
        if fits is None:
            continue
        fits = fits.any(axis=0)

        def free(tile):  # (not only the game's answer: it would also swap an inserter for another one on the same tile)
            gx, gy = tile[0] - x0, tile[1] - y0
            return 0 <= gx < GRID and 0 <= gy < GRID and tile not in at and bool(fits[gy * GRID + gx])
        power, machines = Power(boxes) if item in (POLE, ELECTRIC) else None, {}
        for b in boxes:
            if x0 <= b.entity["x"] < x0 + GRID and y0 <= b.entity["y"] < y0 + GRID:
                sides = {side: spot for side in range(4) if (spot := find(b, side, free, at, power))}
                if sides:
                    gx, gy = world_to_grid(b.entity["x"], b.entity["y"], bounds)
                    machines[gy * GRID + gx] = sides
        if machines:
            out[ITEM_MAP[item]] = machines
    return out


def _inserter(b, side, free, at, _power):
    if b.name in ASSEMBLERS:
        for tile, behind in zip(b.beside(side), b.beside(side, 2)):
            if behind in at and at[behind].name in HANDS_ON and free(tile):
                return (*tile, side)  # an inserter's rotation is where it takes from
    return None


def _assembler(b, side, free, at, _power):
    if b.name in HANDS_ON:
        gap = {t for t in b.beside(side) if t not in at}  # where the inserter could go
        for x, y in b.beside(side, 3, past=1):  # its middle: one tile stays free, and the two still overlap by one
            along = {(gx, gy) for gx, gy in gap if abs(gy - y if SIDES[side][0] else gx - x) <= 1}
            if along and free((x, y)):
                return x, y, 0
    return None


def _electric_drill(b, side, free, at, power, ore, fed):
    if b.name in FURNACES and power.sources and not fed.intersection(b.tiles()):  # (one is more than a furnace can smelt)
        for x, y in b.beside(side, 2):  # its middle: right next to the furnace, and it drops on the tile in front of that
            what, tiles = digs(x - 1, y - 1, 3, DIGS[ELECTRIC], ore)
            if what in ("iron-ore", "copper-ore") and tiles >= ENOUGH_ORE and free((x, y)):
                new = Box({"machine_name": ELECTRIC, "x": x + 0.5, "y": y + 0.5})
                around = {t for s in range(4) for t in new.beside(s, past=1)}
                if power.reaches(new) or any(t not in at and power.reaches_pole(t) for t in around):
                    return x, y, (side + 2) % 4  # it looks at the furnace
    return None


def _chest(b, side, free, ore):
    if b.name in DIGS and digs(b.x, b.y, b.size, DIGS[b.name], ore)[0] == "coal":
        tile = drop_tile(b)
        if tile and int(b.entity["rotation"]) % 16 == 4 * side and free(tile):
            return *tile, 0
    return None


def _pole(b, side, free, at, power):
    if b.name in NEEDS_POWER and power.sources and not power.reaches(b):
        tiles = b.beside(side, past=1)[::-1] + b.beside(side, 2, past=2)[::-1]  # the corners first, they're in nobody's way
        fine = [t for t in tiles if free(t) and power.reaches_pole(t)]
        between = [t for t in fine if _is_between(t, at)]
        return next(((*t, 0) for t in fine if t not in between), (*between[0], 0) if between else None)
    return None


def _is_between(tile, at):
    """Two machines face each other across this tile, so it's better left for an inserter."""
    x, y = tile
    return any(all(t in at and at[t].name in HANDS_ON for t in pair)
               for pair in (((x - 1, y), (x + 1, y)), ((x, y - 1), (x, y + 1))))
