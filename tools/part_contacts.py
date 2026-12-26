"""Find where parts overlap, touch or almost touch, and show the spots most worth a look first.

python part_contacts.py BODY.glb COAT.glb STRAP.glb --out contacts.png [--near 0.02] [--page 2]
python part_contacts.py MODEL.glb --out contacts.png [--only Coat Strap]

With several files, each file counts as one part; with one file, each named part counts as one part. Only different parts
are compared. Pass one part alone, or name it with --only, to compare the separate shapes inside it, even if they have no
names of their own.

A model with hundreds of shapes, such as hair, takes a few minutes, and all its pages in one run up to a quarter of an hour.
Name the parts you need with --only to make it quick.

Spots appear in priority order (up to 8 per page; use --page for more, or --only to focus on specific parts):
  1. Open ends that stop short: flat cut ends (such as a hair lock root or strap end) stopping just short of another part
     with a visible gap.
  2. Parts touching nothing, shown beside their nearest neighbor. That is right for what is meant to hang or turn free.
  3. What is unlike the rest between every two parts, closest to touching first. Contacts float near, touch, overlap or are
     wholly inside. What only a few of them do comes here whole, as one buried rivet of sixteen. Of what many do, the
     narrowest and widest gap and the shallowest and deepest overlap come here, with any few that stand apart from the
     rest. So does everything that comes out on the other side, as a knee through cloth or a pin through a plate.
  4. All other pairs between the same parts, such as the rest of forty locks of hair on one head. The page says where they
     start and what they do. Skim them too, all in one run with --page 6-12: a rivet in the wrong place looks like all
     others here. Many are drawn small on a page, beside those that do the same. Name two parts with --only to see them large.

A line "Not near ..." names the few shapes of a part that stay away from what the rest of it meets, as one lifted scale of
many. That is right for what sits on its own part, as the sole of a boot. To see one, name both with --only and a larger
--near. It names none when more than a quarter of the part's shapes or more than eight are that far away, or when a part's
shapes are spread over several others.

No open ends on page 1 does not mean all contacts are right: rounded tips that stop short, wide flat ends that leave only a
thin slit, cloth standing off all around, and clay that bulges through cloth without a separate patch showing do not
appear first. Overlap depth is the farthest point of one part's surface inside the other. Compare every contact against the
reference; the tool only measures.
"""
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import combinations, pairwise

import numpy as np
from manifold3d import Error, Manifold, Mesh64
from PIL import Image

from cross_sections import COLORS, SIZE, cut_picture
from file_summary import CROSSING
from model import Unreadable, bounds, facing, joined, listed, unit
from picture import PAPER, TROUBLE, Camera, closeness, command, draw, in_rows, length, mark, on_paper, page, run, step
from surface import EXACT, surface

NEAR = 0.01      # of the model's longest side
AT_ONCE = 20_000  # pairs of a point and a face worked on together. More are split into points closer together first
PAIRS = 8        # on one page
SMALL = 24       # on one page of the rest
STATES = ["only near", "touching", "overlapping", "wholly inside"]
JUMP = 2         # times as deep or as far off as the next: the few beyond it stand apart from the rest
SLIVER = 64      # of the distance looked at: what is thinner does not come out on the other side
MANY = 200       # shapes, from which on it takes minutes
SAME = 1000      # what two solids share is this much deeper than either goes under the other when they are the same
SHARP = 40       # degrees a surface turns by at the rim of an end
SPOTS = 64       # looked at on every end
ROUNDS = 4       # of a closer look around the deepest or narrowest spot
KEPT = 64        # faces in each
VIEWS = [(yaw, elevation) for elevation in (15, -30, 50) for yaw in range(0, 360, 45)]


def nearest(points, corners):
    """The place on these faces that is nearest to each point."""
    return nearest_face(points, corners)[0]


def nearest_face(points, corners):
    """The same, and which face it is on."""
    middle, found, faces = corners.mean(1), np.empty_like(points), np.empty(len(points), int)
    reach, hair = np.linalg.norm(corners - middle[:, None], axis=2).max(1), 1e-9 * max(np.ptp(points, 0).max(), 1e-300)
    waiting = [(np.arange(len(points)), np.arange(len(corners)))]
    while waiting:  # points close together, so most faces are too far for all of them
        rows, close = waiting.pop()
        some = points[rows]
        center = (some.min(0) + some.max(0)) / 2
        away = np.linalg.norm(middle[close] - center, axis=1)
        close = close[away - reach[close] <= away.min() + 2.001 * np.linalg.norm(some - center, axis=1).max() + hair]
        if len(rows) > 8 and len(rows) * len(close) > AT_ONCE:
            along = np.argsort(some[:, np.ptp(some, 0).argmax()])
            waiting += [(half, close) for half in np.array_split(rows[along], 2)]
            continue
        for few in np.array_split(np.arange(len(rows)), len(rows) * len(close) // (100 * AT_ONCE) + 1):
            away = np.linalg.norm(some[few, None] - middle[close], axis=2)
            row, face = np.nonzero(away - reach[close] <= away.min(1, keepdims=True) * (1 + 1e-9))
            places = on_face(some[few[row]], *corners[close[face]].transpose(1, 0, 2))
            order = np.lexsort((np.linalg.norm(places - some[few[row]], axis=1), row))
            best = order[np.unique(row[order], return_index=True)[1]]
            found[rows[few]], faces[rows[few]] = places[best], close[face[best]]
    return found, faces


def on_face(points, a, b, c):
    """The place on each face that is nearest to its point: straight below it, or on one of the three sides."""
    across, sides = np.cross(b - a, c - a), ((a, b), (b, c), (c, a))
    flat = points - across * (((points - a) * across).sum(1) / np.maximum((across ** 2).sum(1), 1e-300))[:, None]
    inside = np.all([(np.cross(q - p, flat - p) * across).sum(1) > 0 for p, q in sides], 0)
    places = [p + (q - p) * np.clip(((points - p) * (q - p)).sum(1) / np.maximum(((q - p) ** 2).sum(1), 1e-300), 0, 1)[:, None] for p, q in sides]
    places = np.where(inside[:, None], flat, places)
    return places[np.linalg.norm(places - points, axis=2).argmin(0), np.arange(len(points))]


def skin(solid):
    """The solid with its own shapes merged, so no face buried inside it counts as its surface. Clay is where there are more shapes than hollows."""
    shapes = solid.decompose()
    meshes = [shape.to_mesh64() for shape in shapes if shape.volume() < 0]
    hollows = [Manifold(Mesh64(np.array(m.vert_properties), np.array(m.tri_verts[:, ::-1], order="C"))) for m in meshes]

    def shared(some):
        """Where at least one of them is, at least two, and so on, up to one more than there are hollows."""
        levels = [Manifold()] * (len(hollows) + 1)
        for shape in some:
            for n, level in enumerate(levels):
                if shape.is_empty():
                    break
                levels[n], shape = level + shape, level ^ shape
        return levels
    return sum((clay - hollow for clay, hollow in zip(shared(s for s in shapes if s.volume() > 0), shared(hollows))), Manifold())


def measurable(part):
    """The part as a solid without the faces buried inside it, or None if its surface is open or broken. Also how many shapes it has."""
    points, faces = part.welded
    solid = Manifold(Mesh64(points, faces.astype("u8")))
    found, shape = surface(part)
    count = max(1, sum(s.volume() > 0 for s in solid.decompose()))
    if solid.status() != Error.NoError or any(len(v) for k, v in found.items() if k != CROSSING):
        return None, count
    return skin(solid) if np.ptp(shape) else solid, count


def corners(solid):
    mesh = solid.to_mesh64()
    return mesh.vert_properties[:, :3][mesh.tri_verts.astype(int)]


def search(solid, measure):
    """The point on the solid's surface where `measure` is largest, in the middle if there are many, and the first points tried with their measures."""
    cell = np.ptp(np.reshape(solid.bounding_box(), (2, 3)), 0).max() / 16
    faces = corners(solid.refine_to_length(cell))
    # In a thin sheet every corner is on one side or the other, and only the middles of the edges are in between.
    points = np.concatenate([faces, (faces + np.roll(faces, 1, 1)) / 2]).reshape(-1, 3)
    tried, most = None, -np.inf
    for fine in (cell, cell / 4, cell / 16):
        first, cells = np.unique(np.round(points / fine), axis=0, return_index=True, return_inverse=True)[1:]
        some, cells = points[first], cells.ravel()
        far = measure(some)
        tried = tried or (some, far)
        if far.max() > most:
            most, top = far.max(), some[far >= far.max() - 0.01 * abs(far.max()) - 1e-12]
        # Nowhere does the measure change faster than the place does, so most of the rest cannot win.
        points = points[far[cells] + np.linalg.norm(points - some[cells], axis=1) > most + 0.01 * abs(most)]
        if not len(points):
            break
    middle = top[np.linalg.norm(top - top.mean(0), axis=1).argmin()]
    # Between the points tried it can be a little more, so the faces around the best one are cut into four again and again.
    for _ in range(ROUNDS):
        faces = faces[np.linalg.norm(faces - middle, axis=2).min(1).argsort()[:KEPT]]
        halves = (faces + np.roll(faces, -1, 1)) / 2
        some = np.unique(halves.reshape(-1, 3), axis=0)
        far = measure(some)
        if far.max() > most + 0.001 * abs(most):
            most, middle = far.max(), some[far.argmax()]
        faces = np.concatenate([halves, *(np.stack([faces[:, n], halves[:, n], halves[:, n - 1]], 1) for n in range(3))])
    return middle, *tried


def separate(part):
    """Every shape in a part as a part of its own, the largest first. A hollow stays with the smallest shape around it."""
    points, faces = part.places
    shape = np.full(len(faces), -1)
    shape[part.whole] = surface(part)[1]
    a, b, c = points[faces].transpose(1, 0, 2)
    volume = {n: (a * np.cross(b, c)).sum(1)[shape == n].sum() / 6 for n in np.unique(shape[part.whole])}

    def clay(n, way=1):
        return Manifold(Mesh64(points, faces[shape == n][:, ::way].astype("u8", order="C")))
    for hollow in [n for n in volume if volume[n] < 0]:
        around = [(not (clay(hollow, -1) - clay(n)).is_empty(), volume[n], n) for n in volume if volume[n] > 0]
        if around:
            shape[shape == hollow] = min(around)[2]
            del volume[hollow]
    rows = [shape == n for n in sorted(volume, key=lambda n: -volume[n])]
    names = [f"{part.title} {n}" for n in range(1, len(rows) + 1)]
    return [replace(part, name=name, title=name, faces=part.faces[some], normals=None if part.normals is None else part.normals[some], group=(name, name)) for name, some in zip(names, rows)]


def ends(solid, least=None, spots=SPOTS):
    """Every small flat side of a solid with a sharp rim, but not the long edge of a sheet: spots spread evenly over it, the way it faces at each,
    and how wide it is. With `least`, every flat side that is wider than that."""
    mesh = solid.to_mesh64()
    points, faces = mesh.vert_properties[:, :3], mesh.tri_verts.astype(int)
    way = facing(points, faces)
    area, way = np.linalg.norm(way, axis=1) / 2, unit(way)
    sides = np.sort(np.stack([faces, np.roll(faces, -1, 1)], 2).reshape(-1, 2), 1)
    order = np.lexsort(sides.T).reshape(-1, 2)  # in a closed solid, two sides share each edge
    pairs, long = order // 3, np.linalg.norm(np.subtract(*points[sides[order[:, 0]]].transpose(1, 0, 2)), axis=1)
    sharp = (way[pairs[:, 0]] * way[pairs[:, 1]]).sum(1) < np.cos(np.radians(SHARP))
    side = joined(len(faces), pairs[~sharp])
    size, rim = np.bincount(side, area, len(faces)), np.bincount(side[pairs[sharp]].ravel(), np.repeat(long[sharp], 2), len(faces))
    flat = np.linalg.norm([np.bincount(side, area * x, len(faces)) for x in way.T], axis=0)
    step = np.arange(spots) + 0.5  # so none lies on a corner
    u, v = np.sqrt(step * 0.7548776662 % 1), step * 0.5698402910 % 1  # fills any triangle evenly
    fits = (rim ** 2 < 40 * size) & (size < area.sum() / 10) if least is None else 4 * size > least * rim  # a square has 16
    for n in np.flatnonzero((rim > 0) & fits & (flat > 0.9 * size)):
        rows = np.flatnonzero(side == n)
        rows = rows[np.searchsorted(np.cumsum(area[rows])[:-1], step / spots * size[n])]
        yield np.einsum("ij,ijk->ik", np.stack([1 - u, u * (1 - v), u * v], 1), points[faces[rows]]), way[rows], 4 * size[n] / rim[n]


def inside(spots, clay):
    """Which of these spots are inside the clay."""
    low, high = np.reshape(clay.bounding_box(), (2, 3))
    found = ((spots > low) & (spots < high)).all(1)
    way = (high - low).max() * np.array([2, 0.02, 0.03])  # a little off, so no edge or flat side lies along it. Any more would be slow
    for n in np.flatnonzero(found):
        hit = clay.ray_cast(tuple(spots[n]), tuple(spots[n] + way))
        found[n] = bool(hit) and np.dot(hit[0].normal, way) > 0
    return found


def open_ends(number, solids, parts, near):
    """The ends of a solid that stop short of another part and show: which part, the gap, both ends of it, no overlaps, and the spots that show."""
    names, boxes = list(solids), np.array([np.reshape(s.bounding_box(), (2, 3)) for s in solids.values()])
    exact, far = 4 * EXACT * np.abs(boxes).max(), 2 * np.ptp(boxes, (0, 1)).max()
    others = boxes[[parts[n].group != parts[number].group for n in solids]]
    looks = [Camera(*view).axes()[:, 2] for view in VIEWS]

    def met(start, way, far):
        """The first surface of every solid on the way out: how far off it is, and which one it is."""
        sides = np.sort((boxes - start) / np.where(way, way, 1e-300), 1)  # where the way goes into each box and out again
        for n in np.flatnonzero(np.maximum(sides[:, 0].max(1), 0) <= np.minimum(sides[:, 1].min(1), far)):
            if hits := solids[names[n]].ray_cast(tuple(start), tuple(start + far * way)):
                yield hits[0].distance * far, names[n]
    for spots, ways, wide in ends(solids[number]):
        reach = min(near, wide)  # farther off than it is wide, an end is just free
        if wide < near / 4 or not (np.maximum(others[:, 0] - spots.max(0), spots.min(0) - others[:, 1]).max(1) < reach).any():
            continue
        out, short = spots + ways * exact, []
        free = np.full(len(out), True)
        for n in np.flatnonzero((np.maximum(boxes[:, 0] - out.max(0), out.min(0) - boxes[:, 1]) < 0).all(1)):
            free &= ~inside(out, solids[names[n]])
        for spot, way in zip(out[free], ways[free]):
            gap, other = min(met(spot, way, reach), default=(far, number))
            if parts[other].group != parts[number].group:
                short.append((spot, way, gap, other))
        if len(short) < max(free.sum() / 2, SPOTS / 8):  # most of what is not buried has to face the other part, and most of that gap has to show
            continue
        # A slit that shows only from exactly along it is a close fit.
        seen = [(spot, other) for spot, way, gap, other in short if any(abs(way @ look) > 0.1 and not any(met(spot + way * gap / 2, look, far)) for look in looks)]
        if len(seen) >= max(len(short) / 2, SPOTS / 8):
            other = Counter(other for _, other in seen).most_common(1)[0][0]
            spots = np.array([spot for spot, which in seen if which == other])
            there = nearest(spots, corners(solids[other]))
            gap = np.linalg.norm(there - spots, axis=1)
            middle = gap.argsort()[len(gap) // 2]
            yield other, (gap[middle], spots[middle], there[middle], 0, spots)


def comes_out(one, two, least):
    """Where a solid goes through another and shows again behind it: a place on every piece that is cut off when the other is taken away, without the
    largest of each shape. Slivers do not count."""
    def pieces(solid):
        return sorted((p for p in solid.decompose() if 2 * p.volume() > least * p.surface_area()), key=lambda p: -p.volume())
    shapes = one.decompose()
    if min(shape.volume() for shape in shapes) < 0:  # a hollow belongs to the shape around it
        shapes = [one]
    spots = [corners(piece) for shape in shapes for piece in pieces(shape - two)[len(pieces(shape)):]]
    return [nearest((c.min((0, 1)) + c.max((0, 1)))[None] / 2, c)[0] for c in spots]


def reachable(low, high, corners):
    """The faces that can be the nearest to a place in this box."""
    middle = corners.mean(1)
    away = np.linalg.norm(middle - (low + high) / 2, axis=1)
    return corners[away - np.linalg.norm(corners - middle[:, None], axis=2).max(1) <= away.min() + 1.001 * np.linalg.norm(high - low)]


def few(things):
    """How many of these are few enough to be odd."""
    return min(len(things) // 4, PAIRS)


def unlike(some, states, sizes):
    """Which of the pairs between two parts are unlike the rest. `some` is sorted by size. What at most a quarter of them do comes whole. Of what more
    do, both ends come, with the few beyond a clear jump."""
    found = []
    for state, name in enumerate(STATES):
        alike = [pair for pair in some if states[pair] == state]
        if len(alike) <= few(some):
            found += alike
        elif name == "touching":
            found.append(alike[0])
        else:
            for line in (alike, alike[::-1]):
                jumps = [max(a, b) / min(a, b) for a, b in pairwise(sizes[pair] for pair in line[:few(alike) + 1])]
                found += line[:max((n for n, jump in enumerate(jumps, 1) if jump > JUMP), default=1)]
    return found


def apart(one, two, near):
    """How far apart two solids are, or `near` if that is less. It looks close by first, as looking far is slow on fine clay."""
    for part in (64, 16, 4, 1):
        if (gap := one.min_gap(two, near / part)) < near / part:
            break
    return gap


def contact(one, two, near):
    """How two solids meet, or None if they are not near: the gap or minus the depth, both ends of it, how many places overlap, and where to look.

    Solids that overlap completely, with one surface on the other, count no places.
    """
    a, b = corners(one), corners(two)
    exact = EXACT * max(np.abs(a).max(), np.abs(b).max())

    def deepest(solid):
        here, tried, deep = search(solid, lambda points: np.max([np.linalg.norm(nearest(points, c) - points, axis=1) for c in skins], 0))
        there = max((nearest(here[None], c)[0] for c in skins), key=lambda p: np.linalg.norm(p - here))
        rim = tried[deep < exact]  # where one surface goes under the other
        return -np.linalg.norm(there - here), here, there, rim if len(rim) else here[None]
    shared = one ^ two
    if not shared.is_empty():
        low, high = np.reshape(shared.bounding_box(), (2, 3))
        skins = [reachable(low, high, c) for c in (a, b)]
        *found, rim = deepest(shared)
        if -found[0] < (high - low).min() / SAME:  # maybe one surface lies on the other. Then only slices of what they share show how deep it is
            along = np.eye(3)[(high - low).argmax()]
            thick = (high - low) * (1 - along * 15 / 16)
            slices = sum((Manifold.cube(thick).translate(low + 2 * n * thick * along) for n in range(8)), Manifold())
            *inner, around = deepest(shared ^ slices)
            if inner[0] < min(SAME * found[0], -exact):
                return *inner, 0, around
        if -found[0] > exact:
            return *found, len(shared.decompose()), rim
    gap = apart(one, two, near)
    if gap >= near:
        return None
    low, high = np.reshape(two.bounding_box(), (2, 3))
    close = one ^ Manifold.cube(high - low + 2 * near).translate(low - near)
    here, *_ = search(close, lambda points: -np.linalg.norm(nearest(points, b) - points, axis=1))
    a, b = (reachable(here - near, here + near, c) for c in (a, b))
    for _ in range(20):  # back and forth to the narrowest spot
        there = nearest(here[None], b)[0]
        here = nearest(there[None], a)[0]
    return gap if gap > exact else 0, here, there, 0, (here + there)[None] / 2


def fact(amount, places, inside):
    """What was measured, in words. `inside` is "first" or "second" if that part lies inside the other."""
    size = length(abs(amount), 2)
    if not amount:
        return "touching"
    if amount > 0:
        return f"{size} gap"
    if not places:
        return f"overlap completely, up to {size} deep"
    if inside:
        return f"{inside} is inside {'second' if inside == 'first' else 'first'}, up to {size} deep"
    return f"overlap in {places} places, up to {size} deep" if places > 1 else f"overlap {size} deep"


def close_ups(pair, found, whole, paint=COLORS, size=SIZE):
    """The two parts around their contact in clay, from the side that shows it best, and cut straight down through it. Also the camera,
    and what to say below the cut."""
    amount, here, there, _, rim = found
    middle, way = (here + there) / 2, unit(there - here)
    tall = np.clip(10 * abs(amount), whole / 40, max(whole / 8, 3 * abs(amount)))
    # The cut is as close as the gap or overlap needs. The clay also has room for all of the smaller part, up to a third of the model.
    # Where one part hides the other, it steps back until both show, or until all of both fits.
    small, large = sorted(2.2 * np.linalg.norm(p.points[p.faces].reshape(-1, 3) - middle, axis=1).max() for p in pair)
    wide = max(3 * tall, min(small, whole / 3))

    def both_shown(view):
        """How much of the part that shows least is in sight, where 1 is enough."""
        size = (48, 48)
        one, two = (closeness([p], Camera(*view, tuple(middle), wide), size, (0, 0, *size), size) for p in pair)
        # Enough is a twentieth of the picture, or all of a part that is smaller than that. A part too thin to draw here is not counted as hidden.
        return min([1, *((a > b).sum() / min(np.isfinite(a).sum(), a.size / 20) for a, b in ((one, two), (two, one)) if np.isfinite(a).any())])

    def spot_shown(view):
        """How much of the spot is in sight, best seen from the side."""
        camera, size = Camera(*view, tuple(middle), 3 * tall), (96, 96)
        spots = camera.project(rim, size)
        spots = spots[((spots[:, :2] >= 0) & (spots[:, :2] < 96)).all(1)]
        near = closeness(pair, camera, size, (0, 0, *size), size)
        seen = spots[:, 2] * 96 / camera.height > near[spots[:, 1].astype(int), spots[:, 0].astype(int)] - 1.5
        return seen.sum() / len(rim) - 0.3 * abs(way @ camera.axes()[:, 2])

    while max(both := [both_shown(view) for view in VIEWS]) < 0.5 and wide < large:
        wide = min(1.5 * wide, large)
    best = max(range(len(VIEWS)), key=lambda n: spot_shown(VIEWS[n]) + 0.3 * both[n])
    camera = Camera(*VIEWS[best], tuple(middle), wide)
    across = np.cross(way, (0, 1, 0)) if np.hypot(way[0], way[2]) > 0.1 else np.array([0, 0, 1])
    across = across * (1 if across @ camera.axes()[:, 2] >= 0 else -1)  # from the same side as the clay
    side = Camera(np.degrees(np.arctan2(across[0], across[2])), 0, tuple(middle), tall)
    ends = np.stack([here, there])
    tile = on_paper(draw(pair, camera, (size, size), paint=paint))
    mark(tile, camera.project(ends, tile.size))

    near, cuts = size // 20, []

    def shown(insides):
        """How much of the picture beside the spot both parts are in, or for a gap, how much of one is at each end of it."""
        spots = side.project(ends, (2 * size, 2 * size))[:, :2].astype(int)
        one, two = ([inside[max(y - near, 0):y + near, max(x - near, 0):x + near] for x, y in spots] for inside in insides)
        return (one[0] & two[0]).sum() if amount < 0 else max(min(one[0].sum(), two[1].sum()), min(two[0].sum(), one[1].sum()))
    # A spot at the very edge of a part has no clay on one side, so the cut moves over by up to as much as it is deep until it shows both parts.
    alone = [replace(p, group=(n,)) for n, p in enumerate(pair)]  # two parts of one group would share a color
    for over in (0, *(way / 2 ** n for n in range(5, -1, -1) for way in (1, -1))):
        cut, _, insides, _ = cut_picture(alone, side, middle @ side.axes()[:, 2] + over * abs(amount), paint, size=size)
        cuts.append((shown(insides), cut))
        if cuts[-1][0] > near ** 2 / 2:
            break
    clay, cut = max(cuts, key=lambda c: c[0])
    mark(cut, side.project(ends, cut.size))
    return tile, cut, camera, f"Squares are {length(step(tall))}" + ". Too thin to show here" * bool(clay < near ** 2 / 10)


def placed(parts):
    """A function that writes a place as finely as suits the size of the model."""
    digits = max(0, 3 - int(np.floor(np.log10(np.ptp(bounds(parts), 0).max()))))
    return lambda spot: " ".join(f"{round(x, digits) + 0.0:.{digits}f}" for x in spot)


def not_measured(names):
    return f"Not measured (open or broken surface): {', '.join(names)}. See file_summary.py.", TROUBLE


def part_contacts(args, parts):
    if len(parts) == 1:
        parts = separate(parts[0])
    if len(parts) < 2:
        raise Unreadable("Need at least two parts to compare, or one part that contains two or more separate shapes.")
    if len(parts) > MANY:
        print(f"{len(parts)} shapes take a few minutes. Name the parts you need with --only to make it quick.", file=sys.stderr, flush=True)
    whole = np.ptp(bounds(parts), 0).max()
    near = NEAR * whole if args.near is None else args.near
    if not 0 < near < np.inf:
        raise Unreadable("Distance after --near must be a number greater than zero.")
    names, place = [p.title for p in parts], placed(parts)
    solids, inside = {}, Counter()
    for number, part in enumerate(parts):
        solid, count = measurable(part)
        inside[part.group] += count
        if solid is not None:
            solids[number] = solid
    exact, close, beside, through, met, states = EXACT * np.abs(bounds(parts)).max(), [], [], {}, {}, {}
    for pair in combinations(solids, 2):
        one, two = (solids[n] for n in pair)
        (low, high), (start, end) = (np.reshape(s.bounding_box(), (2, 3)) for s in (one, two))
        far, other = np.maximum(low - end, start - high).max(), parts[pair[0]].group != parts[pair[1]].group
        # Hair can be hundreds of shapes in one part. Which of those touch is enough here, and how far apart they are is only measured for what is loose.
        reach = near if other else 2 * exact
        gap = reach if far >= reach else apart(one, two, near) if other else one.min_gap(two, reach)
        states[pair] = int(gap <= exact)
        if not gap and other and not (one ^ two).is_empty():
            met[pair] = contact(one, two, near)
            close.append((abs(met[pair][0]), pair, True))
            if met[pair][0] < 0:
                states[pair] = 2 + ((low >= start).all() and (high <= end).all() and (one - two).is_empty() or (start >= low).all() and (end <= high).all() and (two - one).is_empty())
                if out := {n: spots for n, a, b in ((pair[0], one, two), (pair[1], two, one)) if (spots := comes_out(a, b, near / SLIVER))}:
                    through[pair] = out
        elif gap < reach:
            close.append((gap, pair, gap <= exact))
        elif far < near and not other:
            beside.append(pair)

    # Whatever touches nothing, next to its nearest neighbor. The piece with the most clay is what the rest should touch.
    piece = joined(len(parts), np.array([pair for _, pair, touch in close if touch], int).reshape(-1, 2))
    clay = {}
    for n, solid in solids.items():
        clay[piece[n]] = clay.get(piece[n], 0) + solid.volume()
    loose = [[k for k in solids if piece[k] == n] for n in clay if clay[n] < max(clay.values())]
    single = set(sum(loose, []))
    close += [(gap, pair, False) for pair in beside if piece[pair[0]] != piece[pair[1]] and single & {*pair} and (gap := apart(*(solids[n] for n in pair), near)) < near]
    close.sort()
    pairs = [pair for _, pair, _ in close if parts[pair[0]].group != parts[pair[1]].group]
    beside = [next((pair for _, pair, _ in close if (pair[0] in some) != (pair[1] in some)), None) for some in loose]
    between, sizes, differ = {}, {pair: size for size, pair, _ in close}, set(through)
    for pair in pairs:
        between.setdefault(frozenset(parts[n].group for n in pair), []).append(pair)
    alone = []  # the few shapes that do not meet what the rest of their part meets
    for some in between.values():
        differ |= set(unlike(some, states, sizes))
        groups = dict.fromkeys(parts[n].group for n in some[0])
        for group in groups:
            mine = {n for n in solids if parts[n].group == group}
            missing = mine - {*sum(some, ())}
            if len(missing) <= few(mine) and (missing := sorted(missing - single)):
                alone.append(f"Not near {' + '.join(g[1] for g in groups if g != group)}, unlike the rest of {group[1]}: {listed([names[n] for n in missing], 4)}.")
    short = [((n, other), found) for n in solids for other, found in open_ends(n, solids, parts, near)]
    first = dict.fromkeys(filter(None, [*beside, *(pair for pair in pairs if pair in differ)]))
    same = [pair for some in between.values() for pair in sorted(some, key=states.get) if pair not in first]  # each beside its own kind, doing the same
    shown = sorted(short, key=lambda p: -p[1][0]) + [(pair, None) for pair in [*first, *same]]

    large = len(shown) - len(same) if len(same) > PAIRS else len(shown)
    numbered = list(enumerate(shown, 1))
    pages = [*in_rows(numbered[:large], PAIRS), *in_rows(numbered[large:], SMALL)] or [[]]
    asked = re.fullmatch(r"(\d+)(?:-(\d+))?", str(args.page))
    start, stop = (int(asked[1]), int(asked[2] or asked[1])) if asked else (0, 0)
    if not asked or stop < start:
        raise Unreadable("Write one page after --page, such as 6, or several, such as 6-12.")
    if not (start and stop <= len(pages)):
        raise Unreadable(f"There is no page {stop if start else start}. The last one is {len(pages)}.")

    def called(some):
        """The names of a piece: a part whose shapes are all in it once, and otherwise each shape."""
        own = Counter(parts[n].group for n in some)
        found = list(dict.fromkeys(group[1] if own[group] == size[group] else names[n] for n in some for group in [parts[n].group]))
        return " with ".join(found[:3]) + " and more" * (len(found) > 3)

    def both(pair):
        """The two parts of the asset that a pair is between."""
        return " + ".join(dict.fromkeys(parts[n].group[1] for n in sorted(pair)))
    facts, size = [], Counter(p.group for p in parts)
    if short:
        facts.append((f"{len(short)} open {'end stops' if len(short) == 1 else 'ends stop'} just short of another part with a visible gap (shown first, even if left on purpose for moving parts).", TROUBLE))
    if loose:
        facts.append(f"Not touching any other part: {listed([called(some) for some in loose], 4)}. "
                     "That is right for what is meant to hang or turn free, and a fault where the reference or notes show contact, or where the part should rest on something.")
    count = f"{len(pairs)} {'pair' if len(pairs) == 1 else 'pairs'}" if pairs else "No pairs"
    facts.append(f"{count} overlapping, touching or less than {length(near, 2)} apart.")
    if len(pairs) > len(between) > 1:
        facts[-1] += f" By part: {listed([f'{name} ({count})' for name, count in Counter(map(both, pairs)).most_common()], 4)}."
    if alone:
        facts.append(" ".join(alone) + " That is right for what sits on its own part. To see one, name both with --only and a larger --near.")
    if same:
        rest, at = Counter(states[pair] for pair in same), next(n for n, page in enumerate(pages, 1) if page[-1][0] > len(shown) - len(same))
        facts.append(f"The first {len(shown) - len(same)} show what is unlike the rest between every two parts: what only a few of them do, the narrowest and widest gap, the shallowest and "
                     f"deepest overlap, and all that comes out on the other side. The other {len(same)} start with number {len(shown) - len(same) + 1} on page {at}: "
                     f"{', '.join(f'{rest[n] or 'none'} {state}' for n, state in enumerate(STATES))}."
                     + f" Add --page {at}-{len(pages)} to see them all in one run, which measures only once." * (at < len(pages)))
    if held := [f"{name} ({count})" for (_, name), count in inside.most_common() if count > 1]:
        facts.append(f"Shapes inside the same part are not compared: {listed(held, 4)}. Add --only PART to compare the shapes inside one part.")
    if len(solids) < len(parts):
        facts.append(not_measured([name for number, name in enumerate(names) if number not in solids]))
    words, spots = [f if isinstance(f, str) else f[0] for f in facts], {}
    if len(pages) > 1:
        words.append(f"Page {start} of {len(pages)}." + (f" Add --page {start + 1} for the next pairs." if start < len(pages) else "") if start == stop else
                     f"Pages {start} to {stop} of {len(pages)} are in {args.out.stem}-{start}.png to {args.out.stem}-{stop}.png.")
    for number, ((i, j), end) in sum(pages[start - 1:stop], []):
        key = min((i, j), (j, i))
        found = end or met.get(key) or contact(solids[i], solids[j], near)
        within = [which for which, m, n in (("first", i, j), ("second", j, i)) if found[3] and states[key] == 3 and (solids[m] - solids[n]).is_empty()]
        seen = f"open end stops about {length(found[0], 2)} short" if end else fact(found[0], found[3], within and within[0])
        out, some = through.get(key, {}), between.get(frozenset(parts[n].group for n in (i, j)), ())
        words.append(f"{number}. {names[i]} + {names[j]}: {seen}, near {place((found[1] + found[2]) / 2)}"
                     + "".join(f"; {names[n]} comes out on the other side near {listed([place(spot) for spot in spots], 4)}" for n, spots in out.items())
                     + f" (one of {len(some)} between {both((i, j))}, {sum(states[pair] == states[key] for pair in some)} of them {STATES[states[key]]})" * (len(some) > 3))
        spots[number] = [parts[i], parts[j]], found, f"{number}. {names[i]} + {names[j]}", seen + "".join(f", {names[n]} comes out on the other side" for n in out)

    def drawn(number):
        """One page. The rest is smaller, so that many of a kind are side by side."""
        small, some = number > len(in_rows(numbered[:large], PAIRS)), [spots[n] for n, _ in pages[number - 1]]
        with ThreadPoolExecutor(4) as pool:
            pictures = list(pool.map(lambda spot: close_ups(*spot[:2], whole, size=SIZE * 3 // 5 if small else SIZE), some))
        tiles = []
        for (tile, cut, _, squares), (*_, name, seen) in zip(pictures, some):
            if small:
                two = Image.new("RGB", (2 * tile.width + 4, tile.height), PAPER)
                two.paste(tile, (0, 0))
                two.paste(cut, (tile.width + 4, 0))
                tiles.append((two, f"{name}: {seen}"))
            else:
                tiles += [(tile, name), (cut, f"{seen[0].upper()}{seen[1:]}. {squares}")]
        notes = [*facts, f"Page {number} of {len(pages)}."] if len(pages) > 1 else [*facts]
        if tiles:
            notes.append("Each pair is shown alone, then sliced straight down. The first part named is blue, the second is orange, and dark shading marks overlap. "
                         "Red rings circle the narrowest gap, deepest overlap or open end.")
        return page("Part contacts", notes, in_rows(tiles, 4))
    return drawn(start) if start == stop else ((f"-{n}", drawn(n)) for n in range(start, stop + 1)), "\n".join(words), True


if __name__ == "__main__":
    ap = command(__doc__)
    ap.add_argument("--near", type=float, metavar="METERS", help="skip pairs farther apart than this (default: one hundredth of the model's longest side)")
    ap.add_argument("--page", default="1", metavar="PAGE", help="which page of contacts to list and draw, or several at once, such as 6-12. Several are saved as contacts-6.png, contacts-7.png and so on")
    run(part_contacts, ap)
