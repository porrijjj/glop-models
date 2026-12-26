"""Turn named parts around a pin to see at which angle they cut into a neighbor, how deep and where.

python turned_part.py ARM.glb HAND.glb BODY.glb --turn ARM HAND --pin "Shoulder disc" --by -60 60 --out arm.png
python turned_part.py MODEL.glb --turn "Left jaw" --against "Right jaw" --pin Hinge --by -20 15 --out jaws.png
python turned_part.py MODEL.glb --turn Body Hair --pin 0 1.46 0 x --end 0 1.7 0 --by -30 30 --out nod.png

Preview only: no model file is written, and whether a cut is right is for you to decide against the reference.

Name a file, group or part, which means everything in it. If a name is in several places, put the names above it before it:
GROUP/PART, FILE/GROUP or FILE/GROUP/PART. After --turn or --against, name every part that moves together, such as a hand
with its arm; unnamed parts stay still.

--pin sets the turning axis in the easiest form:
  NAME          a round, straight part (pin, disc, shaft or ring); its axis is found from its shape. A half ring or hook works
                if it reaches about halfway around the pin (170°), and anything that reaches less, like a curved plate, does not
  X Y Z x       a point on the pin (from turnaround_sheet.py --ruler) and axis x, y or z
  X Y Z X Y Z   two points along an angled pin
  NAME x        the center of any part (such as a ball) and axis x, y or z
Positive angles tip the top forward around x, turn the front to the model's left around y, and tip the top to the
model's right around z. Between two points, positive angles turn clockwise looking from the first point to the second.

--by takes one or more angles (degrees). Each is drawn beside rest. Cuts are found at every angle between them and rest,
not only at the ones drawn.

What counts: clay that is free at rest and enters clay that is free at rest. A shaft in its socket or a ball turning in
place only fills what it filled before, so it is not told, and how deep a cut is counts from there. Each line is two parts
turning one way. It says where the cut starts, and how deep it is and where at the angle where they share the most clay.
Two parts can cut at more than one place, so these can be different places.

A flat end that is buried at rest and comes out into the open is told too, for each end. All parts that turn differently
bury it together, such as two halves of a socket. The line names the one that covers most of it.

--end only draws a rough bend of one continuous surface (such as an arm on a body or a head on a neck), beside rest.
Nothing is measured, as a real skeleton and skin bend differently. Put --pin in the joint center and --end at the far
end of what moves. List the bending body first after --turn; parts listed after it (hair, sleeve) follow the nearest clay.

Limits (what it misses):
  - cuts thinner than the two sizes named on the page: one between the angles drawn, and one beside clay that overlaps or
    touches at rest
  - a buried end that is thinner than the size named there, rounded, or in the open for less than a degree on the way. Where
    only a strip of an end comes out, as in a gap between two parts, it can be missed or told a degree or two late while
    the strip is narrower than about a thirtieth of the end
  - a second place where the same two parts cut, if it is neither the first nor the deepest at that angle
  - a part cutting into itself or into another part turning with it
  - a gap opening without a flat end showing (such as a rounded end leaving a hollow socket; watch the pictures)
  - yielding cloth or hair: cloth stays stiff, so a leg can pass through a skirt that would swing with it
  - more than one joint at once, and sliding parts
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np
from manifold3d import Manifold, OpType
from PIL import ImageDraw

from cross_sections import COLORS
from model import Unreadable, bounds, facing, joined, listed, named, spread, unit
from part_contacts import apart, close_ups, contact, corners, ends, inside, measurable, nearest_face, not_measured, placed
from picture import INK, LIGHT, PAPER, TROUBLE, Camera, close, close_up, closeness, command, draw, draw_all, in_rows, length, on_paper, page, ruler, run
from soft_clay import gap, sides
from surface import EXACT

TURN = 2 * np.pi
FINE = 1000      # circles across what turns
CLOSELY = 0.01   # degrees between the last angle seen free and the first that cuts
BESIDE = 3       # circles that a cut beside clay that overlaps at rest can be wide and still be missed
DRAWN = 4        # places on the page
SPOTS = 1024     # looked at on every buried end
CLOSE = 458      # pixels across a picture of one place
ROUND = 10       # degrees a face may lean off a round form
HALFWAY = 170    # degrees a round part has to reach around its line. A half ring as sculpted can be a little short of 180
STILL = "#bab4ac"


def round_axis(part):
    """The line a round part turns around without changing, as a place on it and its way, or None if it is not round. `way` is None for a ball."""
    points, faces = part.welded
    out = np.repeat(facing(points, faces), 3, 0)
    area, out = np.linalg.norm(out, axis=1), unit(out)
    # Three places spread over every face, as its middle alone says little about a large one.
    middle = ((np.eye(3) / 2 + 1 / 6) @ points[faces]).reshape(-1, 3)
    center = area @ middle / area.sum()
    size = np.sqrt(area @ ((middle - center) ** 2).sum(1) / area.sum())
    middle = (middle - center) / size
    # Turning a round part moves its surface only along itself, so never the way a face points. The turn that comes closest is the smallest
    # eigenvector. What does not fit it counts less each time, so a pin with a tab still shows its axis.
    rows, weight = np.hstack([out, np.cross(middle, out)]), area
    for _ in range(30):
        square = (rows * weight[:, None]).T @ rows / weight.sum()
        shift = -np.linalg.pinv(square[:3, :3], rcond=1e-6, hermitian=True) @ square[:3, 3:]
        left, ways = np.linalg.eigh(square[3:, 3:] + square[3:, :3] @ shift)
        way = ways[:, 0]
        off = np.abs(rows @ np.r_[shift @ way, way])
        weight = area / (1 + (off / 0.05) ** 2)
    place = np.cross(way, shift @ way)
    arm = middle - place
    far = np.linalg.norm(arm - np.outer(arm @ way, way), axis=1)
    side = np.linalg.norm(np.cross(out, way), axis=1) > 0.3
    if area[side & (off < far * np.sin(np.radians(ROUND)))].sum() <= 0.65 * area[side].sum():
        return None
    place = center + size * place
    if left[1] < 5e-3:
        return place, None
    # A curved plate is round too, around a line beside it. Only what reaches about halfway around its line can hold something there.
    x, y = np.linalg.svd(way[None])[2][1:] @ (points[np.unique(faces)] - place).T
    around = np.sort(np.degrees(np.arctan2(y, x)))
    open_side = np.diff(np.r_[around, around[0] + 360]).max()
    return (place, way * np.sign(way[np.abs(way).argmax()])) if 360 - open_side >= HALFWAY else None


@dataclass
class Pin:
    place: np.ndarray
    way: np.ndarray

    def turn(self, points, degrees, only_ways=False):
        """These places, or these directions, turned around the pin. `degrees` is one number or one for each."""
        turn, arm = np.radians(np.broadcast_to(degrees, len(points)))[:, None], points - (0 if only_ways else self.place)
        along = (arm @ self.way)[:, None] * self.way
        return points - arm + along + (arm - along) * np.cos(turn) + np.cross(self.way, arm) * np.sin(turn)

    def matrix(self, degrees):
        """The turn as Manifold takes it."""
        turn = self.turn(np.eye(3), degrees, True).T
        return np.column_stack([turn, self.place - turn @ self.place])


def find_pin(words, parts):
    """What --pin says: a round part, a part and an axis, a place and an axis, or two places."""
    *rest, last = words
    way = np.eye(3)["xyz".index(last)] if last in ("x", "y", "z") and rest else None
    try:
        numbers = [float(w) for w in (words if way is None else rest)]
    except ValueError:
        numbers = []
    if len(numbers) == 3 and way is not None and np.isfinite(numbers).all():
        return Pin(np.array(numbers), way)
    if len(numbers) == 6 and np.isfinite(numbers).all():
        start, end = np.reshape(numbers, (2, 3))
        if (start == end).all():
            raise Unreadable("The two places after --pin are the same. Give two different places on the pin.")
        return Pin((start + end) / 2, unit(end - start))
    if numbers or len(words if way is None else rest) != 1:
        raise Unreadable("Say --pin as the name of a round part, as X Y Z and the axis x, y or z, or as two places on the pin: X Y Z X Y Z.")
    some = named(words[:1], parts)
    if way is not None:
        return Pin(np.mean(bounds([parts[n] for n in some]), 0), way)
    if len(some) > 1:
        raise Unreadable(f"{words[0]} holds several parts: {listed(parts[n].title for n in some)}. Name the round one after --pin.")
    found = round_axis(parts[some[0]])
    if not found or found[1] is None:
        raise Unreadable(f"{words[0]} is {'a ball, which turns any way' if found else 'not round enough to find its axis, or reaches less than halfway around it'}. "
                         f"Add x, y or z to turn around its middle along that axis, or give two places on the pin: X Y Z X Y Z.")
    return Pin(*found)


class Rings:
    """Circles around the pin, `cell` apart outward and along it. A turn moves clay only along these circles, so how far apart two parts lie on
    one says at which angles they meet there. That gives every angle at once, and nothing can slip through between two of them."""

    def __init__(self, pin, cell, moving):
        self.pin, self.cell = pin, cell
        side = unit(np.cross(pin.way, np.eye(3)[np.abs(pin.way).argmin()]))
        self.axes = np.stack([side, np.cross(pin.way, side), pin.way], 1)
        spots = self.near(moving)
        self.low, self.high = (int(f(end)) for f, end in ((np.floor, spots[:, 2].min()), (np.ceil, spots[:, 2].max())))
        self.wide = int(np.hypot(*spots[:, :2].T).max()) + 3  # numbers from one level to the next, with room for a neighbor on both sides

    def near(self, points):
        """These places seen along the pin, in cells: two ways across and one along it."""
        return (points - self.pin.place) @ self.axes / self.cell

    def arcs(self, solid):
        """Where every circle is inside the solid: which circle, and the angles from and to, split at the angle 0."""
        mesh = solid.to_mesh64()
        corners = self.near(np.array(mesh.vert_properties)[:, :3])[np.array(mesh.tri_verts).astype(int)]
        # Every face cut at every level, from half a cell up. Each cut is a line between two of its sides.
        start, stop = (np.clip(np.ceil(f(1) - 0.5), self.low, self.high).astype(int) for f in (corners[..., 2].min, corners[..., 2].max))
        face, level = spread(stop - start)
        level += start[face]
        above = corners[face, :, 2] > level[:, None] + 0.5
        lone = (above == (above.sum(1) == 1)[:, None]).argmax(1)
        ends = []
        for other in (lone - 2, lone - 1):
            tops = above[np.arange(len(face)), lone]
            up, down = (corners[face, np.where(tops == way, lone, other)] for way in (True, False))
            ends.append(down[:, :2] + (up - down)[:, :2] * ((level + 0.5 - down[:, 2]) / (up - down)[:, 2])[:, None])
        # Every circle around the pin that this line meets, on both sides of the place where it is nearest to the pin.
        way = unit(ends[1] - ends[0])
        first, last = ((end * way).sum(1) for end in ends)
        foot = ends[0] - way * first[:, None]
        nearest, *out = (np.hypot(*spots.T) for spots in (foot, *ends))
        outward = facing(corners.reshape(-1, 3), np.arange(corners.size // 3).reshape(-1, 3))[face, :2]
        out_of = np.sign((outward * np.stack([-way[:, 1], way[:, 0]], 1)).sum(1))
        found = []
        for side, begin, end in ((-1, np.where(last < 0, out[1], nearest), np.where(first < 0, out[0], 0)),
                                 (1, np.where(first > 0, out[0], nearest), np.where(last > 0, out[1], 0))):
            begin, end = (np.minimum(np.ceil(v - 0.5), self.wide - 2).astype(int) for v in (begin, end))
            row, circle = spread(np.maximum(end - begin, 0))
            circle += begin[row]
            x, y = (foot[row] + way[row] * (side * np.sqrt(np.maximum((circle + 0.5) ** 2 - nearest[row] ** 2, 0)))[:, None]).T
            found.append((level[row] * self.wide + circle, np.arctan2(y, x) % TURN, -side * out_of[row]))
        ring, at, enters = map(np.concatenate, zip(*found))
        ring, at, count, last = counted(ring, at, enters)
        starts = np.flatnonzero(np.roll(last, 1))
        if len(starts):  # where the count goes below 0, the angle 0 was inside already
            count -= np.repeat(np.minimum(np.minimum.reduceat(count, starts), 0), np.diff(starts, append=len(ring)))
        inside, begun = count > 0, starts[count[last] > 0]
        ends = np.where(last, TURN, np.roll(at, -1))
        full = self.full(solid, ring)
        ring, begin, end = (np.concatenate(v) for v in ((ring[inside], ring[begun], full), (at[inside], 0 * at[begun], 0.0 * full),
                                                        (ends[inside], at[begun], 0 * full + TURN)))
        some = end > begin
        order = np.argsort(ring[some], kind="stable")
        return ring[some][order], begin[some][order], end[some][order]

    def full(self, solid, met):
        """The circles that are all inside the solid: they never meet its surface, and one place on them is inside."""
        inside = np.zeros((self.high - self.low, self.wide), int)
        side, far = self.axes[:, 0] * self.cell, self.wide + 1
        for n in range(self.low, self.high):
            start = self.pin.place + (n + 0.5) * self.cell * self.pin.way
            for hit in solid.ray_cast(tuple(start), tuple(start + far * side)):
                inside[n - self.low, :int(np.ceil(hit.distance * far - 0.5))] += 1 if np.dot(hit.normal, side) > 0 else -1
        inside[:, self.wide - 2:] = 0
        rings = np.flatnonzero(inside > 0) + self.low * self.wide
        return rings[~np.isin(rings, met)]

    def without(self, one, two):
        """The arcs of one part without what is inside the other or right beside it, where only the flat faces of round clay would seem to cut."""
        beside = np.concatenate([two[0] + up * self.wide + out for up in (-1, 0, 1) for out in (-1, 0, 1)])
        some = np.isin(beside, one[0])
        other = beside[some], *(np.tile(v, 9)[some] for v in two[1:])
        both = [(ring, at, np.full(len(ring), change)) for ring, begin, end, change in ((*one, 1), (*other, -1)) for at, change in ((begin, change), (end, -change))]
        ring, at, count, last = counted(*map(np.concatenate, zip(*both)))
        ends = np.roll(at, -1)
        keep = (count > 0) & ~last & (ends > at)
        return ring[keep], at[keep], ends[keep]

    def meet(self, one, two, way, far):
        """How the shared clay grows as one part turns against the other: the first angle, the place where the second one is met there, and the angle
        where they share most, or None if they never meet."""
        low, high = (np.searchsorted(two[0], one[0], side) for side in ("left", "right"))
        a, b = spread(high - low)
        b += low[a]
        start = (two[1][b] - one[2][a] if way > 0 else one[1][a] - two[2][b]) % TURN
        start[start > TURN - 1e-9] = 0
        some = start < far
        a, b, start = a[some], b[some], start[some]
        if not len(a):
            return None
        long, out = np.sort([one[2][a] - one[1][a], two[2][b] - two[1][b]], 0), one[0][a] % self.wide + 0.5
        # On every circle it grows evenly, stays until the shorter one is through, and shrinks again.
        bends, much = np.r_[start, start + long[0], start + long[1], start + long.sum(0)], np.r_[out, -out, -out, out]
        order = np.argsort(bends)
        bends, much = np.minimum(bends[order], far), much[order]
        shared = np.cumsum(much) * bends - np.cumsum(much * bends)
        k = start.argmin()
        (level, circle), turn = divmod(one[0][a[k]], self.wide), two[1 if way > 0 else 2][b[k]]
        place = np.array([(circle + 0.5) * np.cos(turn), (circle + 0.5) * np.sin(turn), level + 0.5])
        return start[k], self.pin.place + self.axes @ place * self.cell, bends[(shared > 0.999 * shared.max()).argmax()]


def counted(ring, at, change):
    """Changes in order along each circle, how many there are so far on it after each, and which is the last on its circle."""
    order = np.lexsort((-change, at, ring))
    ring, at, count = ring[order], at[order], np.r_[0, np.cumsum(change[order])]
    first = np.r_[True, ring[1:] != ring[:-1]][:len(ring)]
    starts = np.flatnonzero(first)
    return ring, at, count[1:] - np.repeat(count[starts], np.diff(starts, append=len(ring))), np.roll(first, -1)


def bent(parts, words, pin, end):
    """How much of a turn every point of these parts makes when only the clay from the pin out to `end` turns: all of it beyond a ball around the
    pin, none on the other side, and evenly more and more in between."""
    for count in range(1, len(words) + 1):  # a head that ends at the neck only bends together with the body named next
        solids = [solid for n in named(words[:count], parts) if (solid := measurable(parts[n])[0]) is not None]
        if not solids:
            continue
        clay = Manifold.batch_boolean(solids, OpType.Add)
        mesh = clay.refine_to_length(np.ptp(np.reshape(clay.bounding_box(), (2, 3)), 0).max() / 60).to_mesh64()
        points, faces = np.array(mesh.vert_properties)[:, :3], np.array(mesh.tri_verts).astype(int)
        edges, far = sides(faces, len(points))[1], np.linalg.norm(points - pin.place, axis=1)
        piece = joined(len(points), edges)
        main = piece == piece[far.argmin()]  # the hand can be a piece of its own in a sleeve, but what bends is at the pin
        start = np.where(main, np.linalg.norm(points - end, axis=1), np.inf).argmin()
        for wide in far[main].min() * np.array([1.5, 2, 2.5, 3, 4, 6]):
            out = main & (far > wide)
            apart = joined(len(points), edges[out[edges].all(1)])
            goes = out & (apart == apart[start])
            if goes[start] and (stays := out & ~goes).sum() > 0.02 * out.sum():
                much, soft = goes.astype(float), np.flatnonzero(main & ~out)
                still, free = (np.concatenate([gap(some, points[ones & (far < 3 * wide)]).min(1) for some in np.array_split(points[soft], len(soft) // 1000 + 1)])
                               for ones in (stays, goes))
                much[soft] = still / (still + free)
                faces = faces[main[faces].all(1)]
                found = {}
                for n in named(words, parts):
                    # Every point goes along with the nearest place on this clay, by how much its three corners turn.
                    spots, face = nearest_face(parts[n].points, points[faces])
                    a, b, c = points[faces[face]].transpose(1, 0, 2)
                    out = np.cross(b - a, c - a)
                    share = np.stack([(np.cross(q - p, spots - p) * out).sum(1) for p, q in ((b, c), (c, a), (a, b))], 1) / (out ** 2).sum(1)[:, None]
                    x = np.clip((share * much[faces[face]]).sum(1), 0, 1)
                    found[n] = x * x * (3 - 2 * x)
                return found
    raise Unreadable("The clay does not come apart in two around the pin, so nothing can bend there. Give a place in the middle of the joint after "
                     "--pin and the far end of what moves after --end, or leave out --end to turn the parts as they are.")


class Move:
    """Parts and what turns them."""

    def __init__(self, args, parts):
        self.parts, self.way = parts, np.zeros(len(parts), int)
        self.way[named(args.turn, parts)] = 1
        for n in named(args.against, parts):
            if self.way[n] > 0:
                raise Unreadable(f"{parts[n].title} is named after both --turn and --against. Name it once.")
            self.way[n] = -1
        self.hidden = named(args.hide, parts)
        self.pin = find_pin(args.pin, parts)
        self.share = {}
        if args.end:
            if args.against:
                raise Unreadable("--end bends one side of the clay, so it cannot be used with --against.")
            self.share = bent(parts, args.turn, self.pin, np.array(args.end))
        self.colors = [STILL if not way or not np.max(self.share.get(n, 1)) else COLORS[0] if way > 0 else COLORS[1] for n, way in enumerate(self.way)]
        turns = {n: np.broadcast_to(self.share.get(n, 1), len(parts[n].points)) > 0 for n in np.flatnonzero(self.way)}
        self.moving = [(n, np.unique(parts[n].faces[some[parts[n].faces].any(1)])) for n, some in turns.items()]
        self.size = np.ptp(np.concatenate([parts[n].points[rows] for n, rows in self.moving]), 0).max()

    def at(self, degrees, some=None):
        """Every part, or some of them, turned this far."""
        shown = []
        for n in range(len(self.parts)) if some is None else some:
            p, turn = self.parts[n], self.way[n] * degrees * self.share.get(n, 1)
            if self.way[n] and degrees:
                normals = p.normals
                if normals is not None:
                    normals = self.pin.turn(normals.reshape(-1, 3), np.broadcast_to(turn, len(p.points))[p.faces].ravel(), True).reshape(-1, 3, 3)
                p = replace(p, points=self.pin.turn(p.points, turn), normals=normals)
            shown.append(p)
        return shown


@dataclass
class Place:
    """Where two parts cut in, or a buried end of the first comes out, on the way in one direction."""
    pair: tuple
    cuts: bool
    first: float  # degrees
    most: float
    far: float
    spots: tuple  # at `most`: the two ends of it and where to look
    sure: bool = False  # the first angle is exact, as they were apart at rest
    start: np.ndarray = None  # at `first`


def comes_out(move, solids, beyond, broken, n, end, cell):
    """Every flat end of part `n` that is buried at rest in the parts that turn differently, all together, and comes into the open on the way. `beyond`
    gives the solid of each still part out of reach, which can cover some of a still part's end all the way. One that would matter and has none joins the
    `broken`."""
    along, others = ([k for k in solids if k != n and (move.way[k] == move.way[n]) == same] for same in (True, False))
    turns = {k: move.way[n] - move.way[k] for k in others}
    for spots, ways, _ in ends(solids[n], BESIDE * cell, SPOTS) if others else ():
        hair = ways * EXACT * move.size * 4
        for k in along:  # what goes along covers its spots all the way
            left = ~inside(spots + hair, solids[k])
            spots, hair = spots[left], hair[left]
        spots = spots + hair
        over = {k: inside(spots, solids[k]) & inside(spots - 2 * hair, solids[k]) for k in others}  # not only right against it
        buried = np.any(list(over.values()), 0)
        for k in beyond if buried.any() and not move.way[n] else ():
            low, high = bounds([move.parts[k]])
            if not ((spots > low) & (spots < high)).all(1)[~buried].any():
                continue
            if (solid := beyond[k]()) is None:
                broken.add(k)
            else:
                left = buried | ~inside(spots, solid)
                spots, buried, over = spots[left], buried[left], {k: some[left] for k, some in over.items()}
        if not len(spots) or not buried.all():
            continue
        around = sorted((k for k in others if over[k].any()), key=lambda k: -over[k].sum())

        def free(degrees):
            """The spots of this end that are in the open there."""
            left = np.arange(len(spots))
            for k in dict.fromkeys([*around, *others]):
                left = left[~inside(move.pin.turn(spots[left], turns[k] * degrees), solids[k])] if len(left) else left
            return spots[left]
        out = [angle for angle in np.linspace(0, end, int(np.ceil(abs(end))) + 1)[1:] if len(free(angle))]
        if out:
            here, theirs = move.pin.turn(free(out[-1]), move.way[n] * out[-1]), []
            for k in around:
                there = nearest_face(move.pin.turn(here, -move.way[k] * out[-1]), corners(solids[k]))[0]
                theirs.append(move.pin.turn(there, move.way[k] * out[-1]))
            far = np.linalg.norm(np.array(theirs) - here, axis=2)
            k = far.min(0).argmax()
            if far[:, k].min() > cell:
                yield Place((n, around[0]), False, out[0], out[-1], far[:, k].min(), (here[[k]], theirs[far[:, k].argmin()][[k]], here))


def measured(move, stops):
    """Every place found, the solids of what is within reach, the parts there that are open or broken, and the two parts that come closest without a cut."""
    pin, parts, cell = move.pin, move.parts, move.size / FINE
    rings = Rings(pin, cell, np.concatenate([parts[n].points[rows] for n, rows in move.moving]))
    solids, beyond, broken, found, closest = {}, {}, set(), [], (move.size / 10, None, None)
    for n, part in enumerate(parts):
        low, high = (f(rings.near(part.points[np.unique(part.faces)]), 0) for f in (np.min, np.max))
        if low[2] < rings.high and high[2] > rings.low and np.hypot(*np.maximum(np.maximum(low, -high), 0)[:2]) < rings.wide:
            solid = measurable(part)[0]
            if solid is None:
                broken.add(n)
            else:
                solids[n] = solid
        else:
            beyond[n] = lru_cache(None)(lambda part=part: measurable(part)[0])
    arcs = {n: rings.arcs(solid) for n, solid in solids.items()}
    farthest = [end for end in (max(stops), min(stops)) if end]
    for one, two in product(solids, repeat=2):
        turn = move.way[one] - move.way[two]  # how one moves as seen from the other
        if turn <= 0:
            continue
        a, b, on_a, on_b = solids[one], solids[two], arcs[one], arcs[two]
        buried, never = a.min_gap(b, 2 * EXACT * move.size) <= EXACT * move.size, True  # what only touches is a joint too
        if buried:
            a, b, on_a, on_b = a - b, b - a, rings.without(on_a, on_b), rings.without(on_b, on_a)

        def both(degrees):
            """The free clay that both share there."""
            return a.transform(pin.matrix(turn * degrees)) ^ b

        def cuts(degrees):
            """Whether that is more than rounding."""
            clay = both(degrees)
            return clay.volume() > EXACT * move.size * clay.surface_area()

        def deepest(degrees):
            """How deep the free clay of one is in the other there, and the spots for it in place."""
            far, *spots, _, rim = contact(a.transform(pin.matrix(turn * degrees)), b, cell)
            return max(-far, 0), tuple(pin.turn(np.atleast_2d(spot), move.way[two] * degrees) for spot in (*spots, rim))
        for end in farthest:
            start = None
            if met := rings.meet(on_a, on_b, end, min(np.radians(abs(turn * end)), TURN)):
                first, most = np.degrees([met[0], met[2]]) / turn * np.sign(end)
                start = met[1]
                if not cuts(most):  # they only touch
                    continue
                far, spots = deepest(most)
            else:  # what is too narrow for the circles still shows at the angles drawn
                shown = [(*deepest(stop), stop) for stop in stops if stop * end > 0 and cuts(stop)]
                far, spots, most = max(shown, key=lambda s: s[0], default=(0, None, 0))
                first = most
                if not shown or far <= BESIDE * cell * buried:
                    continue
            free, never = first if buried else 0.0, False  # what is free at rest first touches somewhere before the angle found, so halve the way to it
            while abs(first - free) > CLOSELY:
                middle = (free + first) / 2
                free, first = (free, middle) if cuts(middle) else (middle, first)
            if not buried and (pieces := both(first).decompose()):
                start = np.reshape(max(pieces, key=lambda piece: piece.volume()).bounding_box(), (2, 3)).mean(0)
            found.append(Place((one, two), True, first, most, far, spots, not buried, None if start is None else pin.turn(start[None], move.way[two] * first)[0]))
        if never and not buried:
            for stop in stops:
                clay = a.transform(pin.matrix(turn * stop))
                (low, high), (start, end) = (np.reshape(solid.bounding_box(), (2, 3)) for solid in (clay, b))
                if (np.maximum(low - end, start - high) < closest[0]).all() and (near := apart(clay, b, closest[0])) < closest[0]:
                    closest = near, stop, (one, two)
    found += [place for n in solids for end in farthest for place in comes_out(move, solids, beyond, broken, n, end, cell)]
    return sorted(found, key=lambda p: (not p.cuts, -p.far)), solids, broken, closest


def end_on(way):
    """The view from which the pin points straight at the camera."""
    up = float(np.degrees(np.arcsin(np.clip(way[1], -1, 1))))
    return (0.0 if abs(up) > 89.9 else round(float(np.degrees(np.arctan2(way[0], way[2]))), 1) % 360), round(up, 1) + 0.0


def best_views(move, parts, drawn, center, tall):
    """Straight along the pin and from beside it, each from where most of what turns is in sight. Also which part hides it, if less than a third is."""
    size, seen = (96, 96), {}
    turning, still = ([n for n in drawn if (move.colors[n] != STILL) == turns] for turns in (True, False))

    def near(numbers, view):
        some = [parts[n] for n in numbers]
        return closeness(some, Camera(*view, tuple(center), tall), size, (0, 0, *size), size) if some else np.full(size, -np.inf)

    def shown(view):
        moving, over = near(turning, view), near(still, view)
        seen[view] = (moving > over).sum() / max(np.isfinite(moving).sum(), 1)
        return (moving > over).sum() * (1 + 0.1 * Camera(*view).axes()[2, 2])  # of two views as good, the one nearer the front
    beside = [(yaw, up) for up in (15, -20, 45) for yaw in range(0 if up == 15 else 45, 360, 45 if up == 15 else 90) if abs(Camera(yaw, up).axes()[:, 2] @ move.pin.way) < 0.8]
    views = [max(some, key=shown) for some in ([end_on(move.pin.way), end_on(-move.pin.way)], beside)]
    if seen[views[1]] > 1 / 3 or not still:
        return views, None
    moving = near(turning, views[1])
    return views, max(still, key=lambda n: (near([n], views[1]) >= moving)[np.isfinite(moving)].sum())


def pin_line(tile, camera, pin, long):
    """Where the pin runs, drawn over the clay: a line, or a cross where it points at the camera."""
    ends = camera.project(pin.place + np.outer([-long, long], pin.way), tile.size)[:, :2]
    pen, (x, y) = ImageDraw.Draw(tile), ends.mean(0)
    cross = np.linalg.norm(ends[1] - ends[0]) < 12
    for color, wide in ((PAPER, 5), (INK, 2)):
        for line in ([(x - 7, y, x + 7, y), (x, y - 7, x, y + 7)] if cross else [ends.ravel().tolist()]):
            pen.line(line, color, wide)


def turned_part(args, parts):
    stops = sorted({0.0, *args.by})
    if not np.isfinite(stops).all() or not 0 < np.abs(stops).max() <= 360:
        raise Unreadable("Angles after --by must be degrees from -360 to 360, and not only 0.")
    if args.end and not np.isfinite(args.end).all():
        raise Unreadable("The place after --end must be three numbers: X Y Z.")
    move = Move(args, parts)
    found, solids, broken, closest = ([], {}, set(), (0, 0, None)) if args.end else measured(move, stops)

    def degrees(turn):
        return f"{round(turn, 1) + 0.0:g}°"
    names, place = [p.title for p in parts], placed(parts)

    # The whole move, a row for every view, with every angle that was asked for.
    poses = {stop: move.at(stop) for stop in stops}
    if args.around:
        center, tall, _ = close(parts, args.around)
    else:
        moved = np.concatenate([poses[stop][n].points[rows] for stop in stops for n, rows in move.moving])
        center = (moved.min(0) + moved.max(0)) / 2
        tall = 2.2 * np.linalg.norm(moved - center, axis=1).max()
    drawn = [n for n in range(len(parts)) if n not in move.hidden]
    views, over = ([tuple(a) for a in args.angle], None) if args.angle else best_views(move, poses[max(stops, key=abs)], drawn, center, tall)
    across = min(max(len(stops), 3), 6)
    size = ((1402 - 14 * (across - 1)) // across,) * 2
    shots = [(Camera(*view, tuple(center), tall), stop) for view in views for stop in stops]
    tiles = []
    asked = [([poses[stop][n] for n in drawn], camera, size, [(LIGHT, None)], None, [move.colors[n] for n in drawn]) for camera, stop in shots]
    for (camera, stop), (picture,) in zip(shots, draw_all(asked)):
        tile = ruler(on_paper(picture), camera) if args.ruler else on_paper(picture)
        pin_line(tile, camera, move.pin, 0.6 * move.size)
        tiles.append((tile, f"{degrees(stop) if stop else 'At rest'}.  {camera.label}"))
    rows = [row for n in range(len(views)) for row in in_rows(tiles[n * len(stops):(n + 1) * len(stops)], across)]

    words = []
    for number, p in enumerate(found, 1):
        both, (here, there, rim) = " + ".join(names[n] for n in p.pair), p.spots
        first, most, far = f"{p.first:.2f}°" if p.sure else f"about {degrees(p.first)}", degrees(p.most), length(p.far, 2)
        if not p.cuts:
            said = f"a buried end comes out at {first}, {far} out at {most}"
        elif p.first == p.most:
            said = f"cuts in at {most}, {far} deep"
        else:
            said = f"starts cutting at {first} near {place(p.start)}, most at {most}, {far} deep"
        words.append(f"{number}. {both}: {said} near {place(here[0])}")
        if number <= DRAWN:
            tint, rest, turned = [move.colors[n] for n in p.pair], move.at(0, p.pair), move.at(p.most, p.pair)
            after, cut, camera, squares = close_ups(turned, (-p.far if p.cuts else p.far, here[0], there[0], 0, rim), 2 * move.size, tint, CLOSE)
            before = on_paper(draw(rest, camera, (CLOSE, CLOSE), paint=tint))
            rows.append([(before, f"{number}. {both}, at rest"), (after, f"{degrees(p.most)}.  {camera.label}"), (cut, f"{degrees(p.most)}, sliced. {squares}")])

    along = "xyz"[np.abs(move.pin.way).argmax()] if np.abs(move.pin.way).max() > 1 - 1e-6 else " ".join(f"{x:.3f}" for x in move.pin.way)
    facts = [f"Turned around the line through {place(move.pin.place)} along {along}, drawn as a line or a cross. "
             f"Seen from {Camera(*end_on(move.pin.way)).label}, positive angles turn blue counterclockwise. "
             f"Blue turns{', orange turns the opposite way by the same angle,' if args.against else ''} and gray stays still."]
    if args.end:
        facts.append(("Rough bend, only to look at. Nothing was measured, and a real skeleton and skin bend differently.", TROUBLE))
    else:
        fine, wide = (length(n * move.size / FINE, 2) for n in (1, BESIDE))
        limit = (f"Cuts thinner than {fine} can be missed between the angles drawn, as can cuts beside clay that overlaps or touches at rest and buried ends that "
                 f"are thinner than {wide}.")
        if broken:
            facts.append(not_measured([names[n] for n in sorted(broken)]))
        if found:
            facts.append(f"{len(found)} {'place' if len(found) == 1 else 'places'} where parts cut in deeper than at rest, or a buried end comes out, deepest cut first. "
                         f"The angle where a cut starts is exact to {CLOSELY}°, except where it says about. "
                         f"Whether a cut is right is for you to decide against the reference. {limit}")
        elif len({move.way[n] for n in solids}) > 1:
            some = " between the parts that were measured" * bool(broken)
            facts.append(f"No cut found{some} from {degrees(stops[0])} to {degrees(stops[-1])}, and no buried flat end comes out. {limit}")
        elif not broken:
            facts.append("Nothing else is within reach on the way.")
    far, stop, pair = closest
    if pair:
        facts.append(f"Closest parts that never cut in, at the angles drawn: {' + '.join(names[n] for n in pair)} ({length(far, 2)} apart at {degrees(stop)}).")
    if over is not None:
        facts.append((f"Most of what turns is hidden. Add --hide \"{names[over]}\" to leave that out of the pictures. It is still measured.", TROUBLE))
    if words:
        facts.append(f"{f'The first {DRAWN} places are shown with only their' if len(words) > DRAWN else 'Each place is shown with only its'} two parts: at rest, turned, and sliced straight down. Dark shading marks where both overlap. "
                     "A red ring on untouched clay points to a spot hidden behind it." + " The printed text lists every place." * (len(words) > DRAWN))
    facts = [(fact, None) if isinstance(fact, str) else fact for fact in facts]
    return page("Turned part", [text if color is None else (text, color) for text, color in facts] + [(word, INK) for word in words[:DRAWN]], rows), "\n".join([text for text, _ in facts] + words), True


if __name__ == "__main__":
    ap = command(__doc__)
    ap.add_argument("--turn", nargs="+", required=True, metavar="PART", help="the parts that turn, all together")
    ap.add_argument("--against", nargs="+", default=[], metavar="PART", help="parts that turn the other way by as much, such as the second jaw on one pin")
    ap.add_argument("--pin", nargs="+", required=True, metavar="PIN", help="what they turn around: a round part, X Y Z and x, y or z, two places X Y Z X Y Z, or any part and x, y or z")
    ap.add_argument("--by", nargs="+", type=float, required=True, metavar="DEGREES", help="how far. Every angle gets a picture, and everything between them and rest is looked at too")
    ap.add_argument("--end", nargs=3, type=float, metavar=("X", "Y", "Z"), help="only draw a rough bend at the pin of the clay from there out to this place. Nothing is measured")
    ap.add_argument("--hide", nargs="+", default=[], metavar="PART", help="leave these out of the pictures of the whole move, but still measure them")
    ap.add_argument("--angle", type=float, nargs=2, action="append", default=[], metavar=("YAW", "ELEVATION"), help="draw the whole move from here instead (repeat for several views)")
    close_up(ap)
    run(turned_part, ap)
