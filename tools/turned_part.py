"""Turn named parts around a pin to see at which angle they cut into a neighbor, how deep and where.

python turned_part.py ARM.glb HAND.glb BODY.glb --turn ARM HAND --pin "Shoulder disc" --by -60 60 --out arm.png
python turned_part.py MODEL.glb --turn "Left jaw" --against "Right jaw" --pin Hinge --by -20 15 --out jaws.png
python turned_part.py MODEL.glb --turn Body Hair --pin 0 1.46 0 x --end 0 1.7 0 --by -30 30 --out nod.png

Preview only: no model file is written, and whether a cut is right is for you to decide against the reference.

--turn and --against take part, group or file names (write GROUP/PART when two groups share a part name). Name every
part that moves together, such as a hand with its arm; unnamed parts stay still.

--pin sets the turning axis in the easiest form:
  NAME          a round part (pin, disc, shaft or ring); its axis is found from its shape
  X Y Z x       a point on the pin (from turnaround_sheet.py --ruler) and axis x, y or z
  X Y Z X Y Z   two points along an angled pin
  NAME x        the center of any part (such as a ball) and axis x, y or z
Positive angles tip the top forward around x, turn the front to the model's left around y, and tip the top to the
model's right around z. Between two points, positive angles turn clockwise looking from the first point to the second.

--by takes one or more angles (degrees). Each is drawn beside rest, and the sweep between rest and each angle is measured.

--end gives a rough bend on one continuous surface (such as an arm on a body or a head on a neck). Put --pin in the
joint center and --end at the far end of what moves; clay beyond the pin turns and clay around the joint bends. List
the bending body first after --turn; parts listed after it (hair, sleeve) follow the nearest clay. Leave out any skirt
or belt you want to inspect, or a nearby hand will pull it along. Real skeletons and skin bend differently.

What counts: overlap already present at rest (a shaft in its socket, a ball turning in place) is ignored unless clay
that sat outside at rest enters another part where nothing sat before, buried clay sinks more than twice as deep, or a
buried flat end pulls out and leaves a gap.

Limits (what it misses):
  - brief hits between sample steps (step size is printed) and cuts smaller than the printed cutoff
  - a part cutting into itself or into another part turning with it (such as a chin on the same body's chest)
  - a gap opening without a flat end showing (such as a rounded end leaving a hollow socket; watch the pictures)
  - yielding cloth or hair: cloth stays stiff, so a leg can pass through a skirt that would swing with it
  - more than one joint at once, and sliding parts
"""
from dataclasses import dataclass, replace
from itertools import combinations, permutations

import numpy as np
from manifold3d import Error, Manifold, Mesh64, OpType
from PIL import ImageDraw

from cross_sections import COLORS
from model import Part, Unreadable, bounds, facing, joined, known_parts, unit
from part_contacts import close_ups, ends, nearest_face, skin
from picture import INK, LIGHT, PAPER, TROUBLE, Camera, close, close_up, closeness, command, draw, draw_all, in_rows, length, on_paper, page, ruler, run
from soft_clay import gap, sides
from surface import EXACT

SLIGHT = 1000    # what cuts in less than this part of the moving clay's size is not told
FINE = 60        # points on every side stand no farther apart than this part of the moving clay's size
EVERY = 3        # degrees from one look to the next, or more on a long way
MANY = 500       # points of one side measured at a time
PAIRS = 4        # on one page
ROUGHLY = 5      # the same where clay bends
LOOKS = 60       # at most, before looking closer at where something first cuts in
CLOSE = 458      # pixels across a picture of one place
ROUND = 10       # degrees a face may lean off a round form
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
    return center + size * place, None if left[1] < 5e-3 else way * np.sign(way[np.abs(way).argmax()])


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


def find_pin(words, parts, named):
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
    some = named(words[:1])
    if way is not None:
        return Pin(np.mean(bounds([parts[n] for n in some]), 0), way)
    if len(some) > 1:
        raise Unreadable(f"{words[0]} holds several parts: {', '.join(parts[n].name for n in some)}. Name the round one after --pin.")
    found = round_axis(parts[some[0]])
    if not found or found[1] is None:
        raise Unreadable(f"{words[0]} is {'a ball, which turns any way' if found else 'not round enough to find its axis'}. "
                         f"Add x, y or z to turn around its middle along that axis, or give two places on the pin: X Y Z X Y Z.")
    return Pin(*found)


class Side:
    """Clay that moves as one: its outer skin at rest, and which part every face belongs to, or -1 where the clay was only cut off to save time.
    `way` is 1 for what turns, -1 for what turns against it and 0 for what stays. `share` is how much of the turn every point makes."""

    def __init__(self, way, points, faces, owner, share=1):
        self.way, self.points, self.share = way, points, share
        middle = points[faces].mean(1)
        cells = np.floor((middle - middle.min(0)) / max(np.ptp(middle, 0).max(), 1e-300) * 31.99).astype(int) @ [1024, 32, 1]
        order = np.lexsort((cells, owner < 0))  # faces close to each other stand together, and what was cut off comes last
        self.faces, self.owner = faces[order], owner[order]
        self.count = int((owner >= 0).sum())
        self.first = np.arange(0, max(self.count, 1), 128)
        self.held = {}  # at rest, and as it was looked at last

    def turned(self, pin, degrees):
        """The points turned this far, the same as a solid, and the corners of its faces with the box around every group of them."""
        degrees = degrees * abs(self.way)
        if degrees not in self.held:
            points = pin.turn(self.points, self.way * degrees * self.share) if degrees else self.points
            corners = points[self.faces[:self.count]]
            boxes = [f.reduceat(g(1), self.first) for f, g in ((np.minimum, corners.min), (np.maximum, corners.max))] if self.count else (None, None)
            self.held = {n: held for n, held in self.held.items() if n == 0} | {degrees: (points, solid(points, self.faces, self.way + 1), corners, boxes)}
        return self.held[degrees]


FIRST = Manifold.reserve_ids(1 << 20)  # numbers for parts and sides


def solid(points, faces, number):
    """Clay whose every face remembers where it came from, through any cut."""
    return Manifold(Mesh64(points, faces.astype("u8", order="C"), run_index=np.array([0, faces.size], "u8"),
                           run_original_id=np.array([FIRST + number], "u4"), face_id=np.arange(len(faces), dtype="u8")))


def traced(clay):
    """The points and faces of cut clay, and for every face the number of the solid it came from and which face it was there."""
    mesh = clay.to_mesh64()
    faces = np.array(mesh.tri_verts).astype(int)
    run = np.searchsorted(np.asarray(mesh.run_index), 3 * np.arange(len(faces)), "right") - 1
    whose = np.asarray(mesh.run_original_id).astype(int)[run] - FIRST if len(faces) else np.empty(0, int)
    return np.array(mesh.vert_properties)[:, :3], faces, whose, np.asarray(mesh.face_id).astype(int)


def whole(part):
    """A part as a solid without the faces buried inside it, or None if its surface is open or broken."""
    points, faces = part.welded
    clay = Manifold(Mesh64(points, faces.astype("u8", order="C")))
    if clay.status() != Error.NoError or clay.volume() <= 0:
        return None
    return skin(clay) if len(clay.decompose()) > 1 else clay


def merged(solids):
    """The outer skin of several solids: points, faces, and the number of the solid each face is from."""
    return traced(Manifold.batch_boolean([solid(*traced(clay)[:2], number) for number, clay in solids.items()], OpType.Add))[:3]


def trimmed(points, faces, owner, box=None, fine=None):
    """The same with only what is in the box, where the faces of that cut belong to nobody, and with no edge longer than `fine`."""
    clay = solid(points, faces, 0)
    if box is not None:
        clay = clay ^ Manifold.cube(box[1] - box[0]).translate(box[0])
    points, faces, whose, face = traced(clay.refine_to_length(fine) if fine else clay)
    return points, faces, np.where(whose == 0, owner[np.minimum(face, len(owner) - 1)], -1)


def outside(spots, clay):
    """Which of these spots are not inside the clay."""
    past = clay.bounding_box()[3] + 1
    hits = [clay.ray_cast((x, y, z), (past, y, z)) for x, y, z in spots]
    return np.array([n for n, hit in enumerate(hits) if not hit or hit[0].normal[0] <= 0], int)


def evened(values, edges, free):
    """The values with every free point halfway between its neighbors, found by conjugate gradients. The others keep theirs."""
    a, b = np.r_[edges, edges[:, ::-1]].T
    a, b = a[free[a]], b[free[a]]
    count = np.bincount(a, minlength=len(values))

    def pull(x):
        return np.where(free, count * x - np.bincount(a, x[b], len(values)), 0)
    values = values.copy()
    left = -pull(values)
    way, size = left, left @ left
    for _ in range(500):
        if size < 1e-10 * len(values):
            break
        step = pull(way)
        much = size / (way @ step)
        values, left = values + much * way, left - much * step
        size, before = left @ left, size
        way = left + size / before * way
    return values


def nearby(places, spots, values, soft):
    """What the values of these spots come to at other places. The nearest spot counts most, and one three times `soft` farther off hardly at all."""
    found = []
    for some in np.array_split(places, len(places) // 1000 + 1):
        far = gap(some, spots)
        weight = np.exp((far.min(1, keepdims=True) - far) / soft)
        found.append(weight @ values / weight.sum(1))
    return np.concatenate(found)


class Bend:
    """How much of a turn every place makes when only the clay from the pin out to `end` turns: all of it beyond a ball around the pin, none
    on the other side, and evenly more and more in between."""

    @classmethod
    def of(cls, points, faces, pin, end):
        """The bend of this clay, or None if it does not come apart in two around the pin."""
        edges = sides(faces, len(points))[1]
        piece = joined(len(points), edges)
        far = np.linalg.norm(points - pin.place, axis=1)
        main = piece == piece[far.argmin()]  # the hand can be a piece of its own in a sleeve, but what bends is at the pin
        start = np.where(main, np.linalg.norm(points - end, axis=1), np.inf).argmin()
        for wide in far[main].min() * np.array([1.5, 2, 2.5, 3, 4]):
            out = main & (far > wide)
            apart = joined(len(points), edges[out[edges].all(1)])
            goes = out & (apart == apart[start])
            if goes[start] and (stays := out & ~goes).sum() > 0.02 * out.sum():
                break
        else:
            return None
        x = np.clip(evened(goes.astype(float), edges, main & ~out), 0, 1)
        return cls(points[main], (x * x * (3 - 2 * x))[main], wide / 4)

    def __init__(self, points, much, cell):
        self.cell = cell
        order = np.argsort(key := mixed(points))
        self.keys, self.known, self.much = key[order], points[order], much[order]
        cells = np.unique(np.floor(self.known / self.cell), axis=0, return_inverse=True)[1].ravel()
        self.spots, self.values = (np.array([np.bincount(cells, column) for column in np.atleast_2d(v.T)]) / np.bincount(cells) for v in (self.known, self.much))
        self.spots, self.values = self.spots.T, self.values[0]

    def __call__(self, points, faces=None, body=None):
        """Places on this clay know their share. `body` says which points are of the same parts: those hidden in other clay go along evenly
        between the ones that know. Anything else, such as cloth or an eye, takes the share of the clay it is nearest to."""
        at = np.minimum(np.searchsorted(self.keys, mixed(points)), len(self.keys) - 1)
        much, loose = self.much[at].copy(), (self.known[at] != points).any(1)
        if not loose.any():
            return much
        base, part = np.divmod(points[loose] / self.cell, 1)
        nodes, near = np.unique(np.concatenate([base + corner for corner in np.ndindex(2, 2, 2)]), axis=0), 0
        values, keys = nearby(nodes * self.cell, self.spots, self.values, self.cell / 3), mixed(nodes)
        order = np.argsort(keys)
        for corner in np.ndindex(2, 2, 2):
            near += np.where(corner, part, 1 - part).prod(1) * values[order[np.searchsorted(keys[order], mixed(base + corner))]]
        much[loose] = np.clip(near * 1.1 - 0.05, 0, 1)
        if body is not None and (body & ~loose).any():
            edges = sides(faces, len(points))[1]
            edges = edges[body[edges].all(1)]
            piece = joined(len(points), edges)
            much = evened(much, edges, loose & body & np.isin(piece, piece[body & ~loose]))
        return much


def mixed(points):
    """One number for every place, the same for the same place."""
    return points[:, 0] + points[:, 1] * 0.7548776662466927 + points[:, 2] * 0.5698402909980532


def kept(corners, points, faces):
    """Which point each of these corners is, given the face it lies in, or -1 for the new ones a cut made."""
    same = (corners[:, :, None] == points[faces][:, None]).all(3)
    return np.where(same.any(2), np.take_along_axis(faces, same.argmax(2), 1), -1)


class Meeting:
    """Two sides, and how deep the points of one lay in the other at rest."""

    def __init__(self, move, one, two):
        self.pin, self.slight, self.holds, self.sides = move.pin, move.slight, move.holds, (one, two)
        self.own, self.coarse = [], []
        for s in self.sides:
            own = np.full(len(s.points), -1)
            own[s.faces] = s.owner[:, None]
            self.own.append(own)
            coarse = np.zeros(len(s.points), int)  # how many times the cells can double in size with this point still the first in its cell
            for n in range(1, 12):
                cells = np.floor(s.points[coarse == n - 1] / (self.slight * 2 ** n))
                coarse[np.flatnonzero(coarse == n - 1)[np.unique(cells, axis=0, return_index=True)[1]]] = n
            self.coarse.append(coarse)
        self.rest = [np.zeros(len(s.points)) for s in self.sides]  # NaN is for not measured yet
        for rest, rows in zip(self.rest, self.inside(0)):
            rest[rows] = np.nan

    def inside(self, degrees):
        """For each side, which of its points are inside the other."""
        clays = [s.turned(self.pin, degrees) for s in self.sides]
        spots, faces, whose, face = traced(clays[0][1] ^ clays[1][1])
        for own, side, (points, *_) in zip(self.own, self.sides, clays):
            mine = whose == side.way + 1
            rows = np.unique(kept(spots[faces[mine]], points, side.faces[face[mine]]))
            yield rows[(rows >= 0) & (own[rows] >= 0)]

    def nearest(self, spots, side, degrees):
        """How far these spots are from the surface of a side turned this far, the nearest places on it, and the faces those are on."""
        _, _, corners, (low, high) = side.turned(self.pin, degrees)
        most = np.sqrt(((spots[:, None] - corners[side.first, 0]) ** 2).sum(2).min(1))
        close = ((np.maximum(np.maximum(low - spots[:, None], spots[:, None] - high), 0) ** 2).sum(2) <= most[:, None] ** 2 * (1 + 1e-9)).any(0)
        close = np.flatnonzero(np.repeat(close, np.diff(side.first, append=len(corners))))
        places, which = nearest_face(spots, corners[close])
        return np.linalg.norm(places - spots, axis=1), places, close[which]

    def moved(self, n, spots, faces, degrees):
        """How far these spots of one side, inside the other near these faces of it, are from any place in it that this side filled at rest. A ball that
        turns in its socket fills the same places all the time, though its points come in and go out."""
        side, other = self.sides[n], self.sides[1 - n]
        spots = self.pin.turn(spots, -other.way * degrees * np.broadcast_to(other.share, len(other.points))[other.faces[faces, 0]])
        far, out = np.zeros(len(spots)), outside(spots, side.turned(self.pin, 0)[1])
        if len(out) and side.count:
            far[out] = self.nearest(spots[out], side, 0)[0]
        return far

    def deeper(self, degrees):
        """What cuts in beyond how it sat at rest: {two parts: (how much deeper, the place there, and the nearest one on the surface)}."""
        found = {}

        def look(n, rows):
            side, other = self.sides[n], self.sides[1 - n]
            unknown = rows[np.isnan(self.rest[n][rows])]
            if len(unknown):
                self.rest[n][unknown] = self.nearest(side.points[unknown], other, 0)[0]
            rest, here = self.rest[n][rows], side.turned(self.pin, degrees)[0][rows]
            deep, there, faces = self.nearest(here, other, degrees)
            whose = other.owner[faces]
            more = np.where(deep > 2 * rest, deep - rest, 0)  # what was already buried only counts once it is twice as deep
            new = np.flatnonzero(more > self.slight)
            more[new] = np.minimum(more[new], self.moved(n, here[new], faces[new], degrees))
            best = {}
            for k in np.argsort(more)[::-1]:
                if more[k] <= self.slight:
                    break
                best.setdefault((self.own[n][rows[k]], whose[k]), k)
            for (mine, near), k in best.items():
                pair = tuple(sorted((mine, self.holds(near, other, degrees, here[k]))))
                if more[k] > found.get(pair, (0,))[0]:
                    found[pair] = more[k], here[k], there[k]
            return rows[list(best.values())]
        for n, rows in enumerate(self.inside(degrees)):
            for some in (rows[self.rest[n][rows] == 0], rows[self.rest[n][rows] != 0]):
                if not len(some) or not self.sides[1 - n].count:
                    continue
                # Where many points are inside, a few spread over them come first, and then more and more beside the deepest of those.
                coarse, points = self.coarse[n][some], self.sides[n].points[some]
                level = next(k for k in range(13) if (coarse >= k).sum() <= MANY)
                near = np.ones(len(some), bool)
                while level >= 0 and (now := near & (coarse >= level)).any():
                    tops = look(n, some[now])
                    near = np.zeros(len(some), bool)
                    for top in tops:
                        near |= np.linalg.norm(points - self.sides[n].points[top], axis=1) < 2 * self.slight * 2 ** level
                    level = max(level - 2, 0) if level else -1
        return found


def bend_part(bend, part, body):
    """The share of every point of a part. Points at one place move as one."""
    points, faces = part.places
    order = np.argsort(key := mixed(points))
    return bend(points, faces[part.whole], np.full(len(points), body))[order[np.searchsorted(key[order], mixed(part.points))]]


class Move:
    """Parts and what turns them. Gives every part and every solid at any angle."""

    def __init__(self, args, parts):
        names = [(p.name, p.group[1], f"{p.group[1]}/{p.name}") for p in parts]

        def named(words):
            known_parts(words, list(dict.fromkeys(name for kind in zip(*names) for name in kind[:len(parts)])))
            return [n for n, some in enumerate(names) if not set(words).isdisjoint(some)]
        self.parts, self.way = parts, np.zeros(len(parts), int)
        self.way[named(args.turn)] = 1
        if (self.way[against := named(args.against)] > 0).any():
            raise Unreadable(f"{names[next(n for n in against if self.way[n] > 0)][0]} is named after both --turn and --against. Name it once.")
        self.way[against] = -1
        self.hidden = named(args.hide)

        def pinned(words):
            """Two arms can both have a disc of this name. The one that turns is meant."""
            some = named(words)
            return [n for n in some if self.way[n]] or some
        self.pin = find_pin(args.pin, parts, pinned)
        solids = {n: whole(p) for n, p in enumerate(parts)}
        self.broken = [n for n, clay in solids.items() if clay is None]
        solids = {n: clay for n, clay in solids.items() if clay is not None}
        turning, against, still = ({n: clay for n, clay in solids.items() if self.way[n] == way} for way in (1, -1, 0))
        self.share = {}
        if args.end:
            if args.against:
                raise Unreadable("--end bends one side of the clay, so it cannot be used with --against.")
            clay = merged(turning) if turning else [np.zeros((1, 3))]
            fine, bend = np.ptp(clay[0], 0).max() / FINE / 2, None
            for count in range(1, len(args.turn) + 1):  # a head that ends at the neck only bends together with the body named next
                first = [n for n in named(args.turn[:count]) if n in turning]
                bend = first and Bend.of(*trimmed(*merged({n: turning[n] for n in first}), fine=fine)[:2], self.pin, np.array(args.end))
                if bend:
                    break
            else:
                raise Unreadable("The clay does not come apart in two around the pin, so nothing can bend there. Give a place in the middle of the joint after "
                                 "--pin and the far end of what moves after --end, or leave out --end to turn the parts as they are.")
            clay = trimmed(*clay, fine=fine)
            self.share = {n: bend_part(bend, parts[n], n in first) for n in np.flatnonzero(self.way)}
            moving = clay[0][bend(clay[0]) > 0]
        else:
            moving = np.concatenate([parts[n].points[parts[n].faces].reshape(-1, 3) for n in np.flatnonzero(self.way)])
        self.size = np.ptp(moving, 0).max()
        fine, self.slight = self.size / FINE, self.size / SLIGHT
        # Everything the moving parts reach on the way. The rest of a large model is left out.
        cells = np.unique((moving / fine).round(), axis=0) * fine
        way = np.linspace(min(0, *args.by), max(0, *args.by), int(np.ptp([0, *args.by]) // 5) + 2)
        reach = [self.pin.turn(cells, turn * sign) for turn in way for sign in ((1, -1) if args.against else (1,))]
        box = np.min([r.min(0) for r in reach], 0) - 3 * fine, np.max([r.max(0) for r in reach], 0) + 3 * fine
        self.sides = []
        if args.end:
            points, faces, owner = trimmed(*clay, box)
            body = np.zeros(len(points), bool)
            body[faces[np.isin(owner, first)]] = True
            self.sides.append(Side(1, points, faces, owner, bend(points, faces, body)))
        for way, some in ((1, turning), (-1, against), (0, still)):
            if some and not (way == 1 and args.end):
                self.sides.append(Side(way, *trimmed(*merged(some), box if way < 1 else None, fine)))
        self.sides = [side for side in self.sides if len(side.faces)]
        self.meetings = [Meeting(self, one, two) for one, two in combinations(self.sides, 2)]
        self.solids, self.bent, self.seen, self.colors = solids, {}, {}, [STILL] * len(parts)
        for n in np.flatnonzero(self.way):
            if np.max(self.share.get(n, 1)) > 0:
                self.colors[n] = COLORS[0] if self.way[n] > 0 else COLORS[1]
        self.ends = self.buried(solids, bend if args.end else None)

    def at(self, degrees, some=None):
        """Every part, or some of them, turned this far."""
        shown = []
        for n in range(len(self.parts)) if some is None else some:
            p, turn = self.parts[n], self.way[n] * degrees * self.share.get(n, 1)
            if self.way[n] and degrees:
                normals = p.normals if p.normals is None else self.pin.turn(p.normals.reshape(-1, 3), np.broadcast_to(turn, len(p.points))[p.faces].ravel(), True)
                p = replace(p, points=self.pin.turn(p.points, turn), normals=normals if normals is None else normals.reshape(-1, 3, 3))
            shown.append(p)
        return shown

    def ordered(self, pair):
        """What turns first, then what turns against it."""
        return tuple(sorted(pair, key=lambda n: (-abs(self.way[n]), -self.way[n], n)))

    def holds(self, near, side, degrees, spot):
        """Which part of a side this spot is inside. Where parts overlap, the nearest surface can be another part's."""
        for n in [near, *(n for n in np.unique(side.owner[side.owner >= 0]) if n != near)]:
            clay, there = self.solids[n], self.pin.turn(spot[None], -self.way[n] * degrees)
            if n in self.share:
                if (degrees, n) not in self.bent:
                    self.bent = {key: held for key, held in self.bent.items() if key[0] == degrees} | {(degrees, n): whole(*self.at(degrees, [n]))}
                clay, there = self.bent[degrees, n], spot[None]
            if clay and not len(outside(there, clay)):
                return n
        return near

    def buried(self, solids, bend):
        """Every flat end that is all inside clay of another side at rest: its side, its part, spots on it and how much of the turn each makes."""
        found = []
        for side, other in permutations(self.sides, 2):
            low, high = bounds([Part("", other.points, other.faces)])
            for n in np.unique(side.owner[side.owner >= 0]):
                box = np.reshape(solids[n].bounding_box(), (2, 3))
                if (np.maximum(box[0] - high, low - box[1]) < 0).all():
                    for spots, *_ in ends(solids[n]):
                        if not len(outside(spots, other.turned(self.pin, 0)[1])):
                            found.append((side, other, n, spots, bend(spots) if bend and side.way else 1))
        return found

    def closest(self, stops, cutting):
        """Of all parts that do not touch at rest and never cut in, the gap of the two that come closest at these angles, the angle and the two parts."""
        best = self.size / 10, None, None
        if self.share:
            return None  # what bends is not kept as solids
        turned = {stop: {n: clay.transform(self.pin.matrix(self.way[n] * stop)) for n, clay in self.solids.items()} for stop in stops}
        for pair in combinations(self.solids, 2):
            pair = self.ordered(pair)
            if self.way[pair[0]] == self.way[pair[1]] or pair in cutting:
                continue
            boxes = [[np.reshape(turned[stop][n].bounding_box(), (2, 3)) for n in pair] for stop in stops]
            near = [stop for stop, (a, b) in zip(stops, boxes) if (np.maximum(a[0] - b[1], b[0] - a[1]) < best[0]).all()]
            if near and turned[0][pair[0]].min_gap(turned[0][pair[1]], best[0]) > EXACT * np.abs(boxes).max():
                gaps = [(turned[stop][pair[0]].min_gap(turned[stop][pair[1]], best[0]), stop, pair) for stop in near]
                best = min(best, *gaps, key=lambda g: g[0])
        return best if best[2] else None

    def rim(self, degrees, here, deep):
        """The clay two sides share near a place, or that place."""
        found = np.concatenate([here[None], *(traced(one.turned(self.pin, degrees)[1] ^ two.turned(self.pin, degrees)[1])[0] for one, two in combinations(self.sides, 2))])
        far = np.linalg.norm(found - here, axis=1)
        return found[far <= max(1.5 * far[1:].min(initial=0), 3 * deep)][:3000]

    def seen_at(self, degrees):
        """What happens there beyond how it sat at rest, for every two parts: (parts, True) for what cuts in and (parts, False) for a buried end that comes out."""
        if degrees not in self.seen:
            found = {}
            for meeting in self.meetings:
                for pair, what in meeting.deeper(degrees).items():
                    found[self.ordered(pair), True] = what
            for side, other, n, spots, share in self.ends:
                spots = self.pin.turn(spots, side.way * degrees * share)
                _, clay, corners, _ = other.turned(self.pin, degrees)
                rows = outside(spots, clay)
                if len(rows):
                    places, which = nearest_face(spots[rows], corners)
                    far = np.linalg.norm(places - spots[rows], axis=1)
                    k, key = far.argmax(), (self.ordered((n, other.owner[which[far.argmax()]])), False)
                    if far[k] > max(self.slight, found.get(key, (0,))[0]):
                        found[key] = far[k], spots[rows[k]], places[k]
            self.seen[degrees] = found
        return self.seen[degrees]


def ways(way):
    """The view from which the pin points straight at the camera."""
    up = float(np.degrees(np.arcsin(np.clip(way[1], -1, 1))))
    return (0.0 if abs(up) > 89.9 else round(float(np.degrees(np.arctan2(way[0], way[2]))), 1) % 360), round(up, 1) + 0.0


def simpler(part, cell):
    """The part with everything smaller than a cell drawn together, to look at from far away quickly."""
    _, first, same = np.unique(mixed(np.floor(part.points / cell)), return_index=True, return_inverse=True)
    faces = np.sort(same.ravel()[part.faces], axis=1)
    faces = faces[(np.diff(faces, axis=1) > 0).all(1)]
    return Part(part.name, part.points[first], np.unique(faces, axis=0))


def best_views(move, parts, drawn, center, tall):
    """Straight along the pin and from beside it, each from where most of what turns is in sight. Also which part hides it, if less than a third is."""
    size, seen = (96, 96), {}
    parts = {n: simpler(parts[n], tall / 192) for n in drawn}
    turning, still = ([n for n in drawn if (move.colors[n] != STILL) == turns] for turns in (True, False))

    def near(numbers, view):
        some = [parts[n] for n in numbers]
        return closeness(some, Camera(*view, tuple(center), tall), size, (0, 0, *size), size) if some else np.full(size, -np.inf)

    def shown(view):
        moving, over = near(turning, view), near(still, view)
        seen[view] = (moving > over).sum() / max(np.isfinite(moving).sum(), 1)
        return (moving > over).sum() * (1 + 0.1 * Camera(*view).axes()[2, 2])  # of two views as good, the one nearer the front
    beside = [(yaw, up) for up in (15, -20, 45) for yaw in range(0 if up == 15 else 45, 360, 45 if up == 15 else 90) if abs(Camera(yaw, up).axes()[:, 2] @ move.pin.way) < 0.8]
    views = [max(some, key=shown) for some in ([ways(move.pin.way), ways(-move.pin.way)], beside)]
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


def happens(move, stops):
    """What cuts in or comes out on the way, both ways around: (parts and which of the two, the last angle without it, the first with it, the angle where it is most, what is there)."""
    found, every = [], max(ROUGHLY if move.share else EVERY, (max(stops) - min(stops)) / LOOKS)
    for end in (max(stops), min(stops)):
        looks = sorted({*np.linspace(0, end, int(np.ceil(abs(end) / every)) + 1), *(s for s in stops if s * end > 0)}, key=abs)
        some = {}
        for before, now in zip(looks, looks[1:]):
            for what, there in move.seen_at(now).items():
                first, _, most = some.get(what, ((before, now), now, (0,)))
                some[what] = (first, now, there) if there[0] > most[0] else (first, *some[what][1:])
        for what, ((clean, first), most, there) in some.items():
            for _ in range(0 if move.share else 4):
                middle = (clean + first) / 2
                clean, first = (clean, middle) if what in move.seen_at(middle) else (middle, first)
            found.append((what, clean, first, most, there))
    return sorted(found, key=lambda f: -f[4][0]), every


def turned_part(args, parts):
    stops = [0.0, *args.by]
    if not np.isfinite(stops).all() or not 0 < np.abs(stops).max() <= 360:
        raise Unreadable("Angles after --by must be degrees from -360 to 360, and not only 0.")
    if args.end and not np.isfinite(args.end).all():
        raise Unreadable("The place after --end must be three numbers: X Y Z.")
    stops = sorted(set(stops))
    move = Move(args, parts)
    found, every = happens(move, stops)
    pages = max(1, int(np.ceil(len(found) / PAIRS)))
    if not 1 <= args.page <= pages:
        raise Unreadable(f"There is no page {args.page}. The last one is {pages}.")

    def degrees(turn):
        return f"{turn:.0f}°" if abs(turn - round(turn)) < 0.05 else f"{turn:.1f}°"
    names = [p.name if p.name == p.group[1] else f"{p.group[1]} ({p.name})" for p in parts]
    digits = max(0, 3 - int(np.floor(np.log10(np.ptp(bounds(parts), 0).max()))))

    def place(spot):
        return " ".join(f"{round(x, digits) + 0.0:.{digits}f}" for x in spot)

    # The whole move, a row for every view, with every angle that was asked for.
    poses = {stop: move.at(stop) for stop in stops}
    if args.around:
        center, tall, _ = close(parts, args.around)
    else:
        moves = {n: np.unique(parts[n].faces[(np.broadcast_to(move.share.get(n, 1), len(parts[n].points)) > 0)[parts[n].faces].any(1)]) for n in np.flatnonzero(move.way)}
        moved = np.concatenate([poses[stop][n].points[rows] for stop in stops for n, rows in moves.items()])
        center = (moved.min(0) + moved.max(0)) / 2
        tall = 2.2 * np.linalg.norm(moved - center, axis=1).max()
    drawn = [n for n in range(len(parts)) if n not in move.hidden]
    views, over = ([tuple(a) for a in args.angle], None) if args.angle else best_views(move, poses[max(stops, key=abs)], drawn, center, tall)
    across = min(max(len(stops), 3), 6)
    size = ((1402 - 14 * (across - 1)) // across,) * 2
    shots = [(Camera(*view, tuple(center), tall), stop) for view in views for stop in stops]
    tiles = []
    for (camera, stop), (picture,) in zip(shots, draw_all([([poses[stop][n] for n in drawn], c, size, [(LIGHT, None)], None, [move.colors[n] for n in drawn]) for c, stop in shots])):
        tile = ruler(on_paper(picture), camera) if args.ruler else on_paper(picture)
        pin_line(tile, camera, move.pin, 0.6 * move.size)
        tiles.append((tile, f"{degrees(stop) if stop else 'At rest'}.  {camera.label}"))
    rows = [row for n in range(len(views)) for row in in_rows(tiles[n * len(stops):(n + 1) * len(stops)], across)]

    words = []
    for number, ((pair, inside), clean, first, most, (far, here, there)) in list(enumerate(found, 1))[(args.page - 1) * PAIRS:args.page * PAIRS]:
        since = f"between {degrees(clean)} and {degrees(first)}" if args.end else f"at {degrees(first)}"
        said = f"starts cutting {since}, up to {length(far, 2)} deep" if inside else f"a buried end comes out {since}, up to {length(far, 2)}"
        words.append(f"{number}. {' + '.join(names[n] for n in pair)}: {said} at {degrees(most)}, near {place(here)}")
        rest, turned = move.at(0, pair), move.at(most, pair)
        tint = [move.colors[n] for n in pair]
        after, cut, camera, squares = close_ups(turned, (-far if inside else far, here, there, 0, move.rim(most, here, far)), 2 * move.size, tint, CLOSE)
        before = on_paper(draw(rest, camera, (CLOSE, CLOSE), paint=tint))
        rows.append([(before, f"{number}. {' + '.join(names[n] for n in pair)}, at rest"), (after, f"{degrees(most)}.  {camera.label}"),
                     (cut, f"{degrees(most)}, sliced. {squares}")])

    along = "xyz"[np.abs(move.pin.way).argmax()] if np.abs(move.pin.way).max() > 1 - 1e-6 else " ".join(f"{x:.3f}" for x in move.pin.way)
    facts = [f"Turned around the line through {place(move.pin.place)} along {along}, drawn as a line or a cross. "
             f"Seen from {Camera(*ways(move.pin.way)).label}, positive angles turn blue counterclockwise. "
             f"Blue turns{', orange turns the opposite way by the same angle,' if args.against else ''} and gray stays still."]
    if args.end:
        facts.append("Rough bend: the clay bends evenly around the pin, unlike a real skeleton and skin. Focus on large cuts and ignore small scrapes.")
    if found:
        facts.append(f"{len(found)} {'place' if len(found) == 1 else 'places'} where parts cut in deeper than at rest, or a buried end comes out, deepest first. "
                     "Whether a cut is right is for you to decide against the reference.")
    else:
        facts.append("Nothing cuts in deeper than at rest, and no buried flat end comes out." if len(move.sides) > 1 else "Nothing else is near enough to cut into.")
    if close_by := move.closest(stops, {pair for (pair, _), *_ in found}):
        gap, stop, pair = close_by
        apart = f"{length(gap, 2)} apart" if gap > EXACT * move.size else "touching"
        facts.append(f"Closest parts that never cut in, at the angles drawn: {' + '.join(names[n] for n in pair)} ({apart} at {degrees(stop)}).")
    if over is not None:
        facts.append((f"Most of what turns is hidden. Add --hide \"{parts[over].name}\" to leave that out of the pictures. It is still measured.", TROUBLE))
    if move.broken:
        facts.append((f"Not measured (open or broken surface): {', '.join(names[n] for n in move.broken)}. See file_summary.py.", TROUBLE))
    facts.append(f"Measured every {every:.3g}°. Cuts smaller than {length(move.slight, 2)} are left out." + (f" Page {args.page} of {pages}." if pages > 1 else ""))
    if words:
        facts.append("Each place is shown with only its two parts: at rest, turned, and sliced straight down. Dark shading marks where both overlap. "
                     "A red ring on untouched clay points to a spot hidden behind it.")
    notes = [*facts, *((word, INK) for word in words)]
    return page("Turned part", notes, rows), "\n".join(n if isinstance(n, str) else n[0] for n in notes), True


if __name__ == "__main__":
    ap = command(__doc__)
    ap.add_argument("--turn", nargs="+", required=True, metavar="PART", help="the parts that turn, all together")
    ap.add_argument("--against", nargs="+", default=[], metavar="PART", help="parts that turn the other way by as much, such as the second jaw on one pin")
    ap.add_argument("--pin", nargs="+", required=True, metavar="PIN", help="what they turn around: a round part, X Y Z and x, y or z, two places X Y Z X Y Z, or any part and x, y or z")
    ap.add_argument("--by", nargs="+", type=float, required=True, metavar="DEGREES", help="how far. Every angle gets a picture, and everything between them and rest is looked at too")
    ap.add_argument("--end", nargs=3, type=float, metavar=("X", "Y", "Z"), help="turn only the clay from the pin out to this place, and bend it at the pin")
    ap.add_argument("--hide", nargs="+", default=[], metavar="PART", help="leave these out of the pictures of the whole move, but still measure them")
    ap.add_argument("--angle", type=float, nargs=2, action="append", default=[], metavar=("YAW", "ELEVATION"), help="draw the whole move from here instead (repeat for several views)")
    ap.add_argument("--page", type=int, default=1, help=f"which page of places to list and draw (up to {PAIRS} on each)")
    close_up(ap)
    run(turned_part, ap)
