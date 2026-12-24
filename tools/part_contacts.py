"""Find where parts overlap, touch or almost touch, and show each place up close.

python part_contacts.py BODY.glb COAT.glb STRAP.glb --out contacts.png [--near 0.02] [--page 2]
python part_contacts.py MODEL.glb --out contacts.png [--only Coat Strap]

With several files, each file is one part; with one file, each named part and every shape inside it counts as one part. Only different parts are compared.
Pass one part alone, or name it with --only, to compare the separate shapes inside it.
Pairs closest to just touching come first, then wider gaps and deeper overlaps. The printed list includes every pair; each picture page shows up to 8.
Overlap depth is the farthest point of one part's surface inside the other. Whether a contact is right is for you to decide against the reference.
"""
from collections import Counter
from itertools import combinations

import numpy as np
from manifold3d import Error, Manifold, Mesh64

from cross_sections import COLORS, SIZE, cut_picture
from file_summary import CROSSING
from model import Unreadable, bounds, unit
from picture import TROUBLE, Camera, closeness, command, draw, in_rows, length, mark, on_paper, page, run, step
from surface import EXACT, surface

NEAR = 0.01      # of the model's longest side
AT_ONCE = 1_000_000  # pairs of a point and a face worked on together, to limit memory
PAIRS = 8        # on one page
SAME = 1000      # what two solids share is this much deeper than either goes under the other when they are the same
VIEWS = [(yaw, elevation) for elevation in (15, -30, 50) for yaw in range(0, 360, 45)]


def nearest(points, corners):
    """The place on these faces that is nearest to each point."""
    middle, found = corners.mean(1), np.empty_like(points)
    reach = np.linalg.norm(corners - middle[:, None], axis=2).max(1)
    low, size = points.min(0), max(np.ptp(points, 0).max(), 1e-300)
    group = np.unique(np.floor((points - low) / size * 3.99), axis=0, return_inverse=True)[1].ravel()
    for number in range(group.max() + 1):  # points close together, so most faces are too far for all of them
        rows = np.flatnonzero(group == number)
        center = points[rows].mean(0)
        away = np.linalg.norm(middle - center, axis=1)
        close = np.flatnonzero(away - reach <= away.min() + 2.001 * np.linalg.norm(points[rows] - center, axis=1).max() + 1e-9 * size)
        for some in np.array_split(rows, len(rows) * len(close) // AT_ONCE + 1):
            away = np.linalg.norm(points[some, None] - middle[close], axis=2)
            row, face = np.nonzero(away - reach[close] <= away.min(1, keepdims=True) * (1 + 1e-9))
            places = on_face(points[some[row]], *corners[close[face]].transpose(1, 0, 2))
            order = np.lexsort((np.linalg.norm(places - points[some[row]], axis=1), row))
            found[some] = places[order[np.unique(row[order], return_index=True)[1]]]
    return found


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
    return top[np.linalg.norm(top - top.mean(0), axis=1).argmin()], *tried


def contact(one, two, near):
    """How two solids meet, or None if they are not near: the gap or minus the depth, both ends of it, how many places overlap, and where to look.

    Solids that overlap completely, with one surface on the other, count no places.
    """
    a, b = corners(one), corners(two)
    exact = EXACT * max(np.abs(a).max(), np.abs(b).max())

    def depth(points):
        return np.max([np.linalg.norm(nearest(points, c) - points, axis=1) for c in (a, b)], 0)

    def deepest(solid):
        here, tried, deep = search(solid, depth)
        there = max((nearest(here[None], c)[0] for c in (a, b)), key=lambda p: np.linalg.norm(p - here))
        rim = tried[deep < exact]  # where one surface goes under the other
        return -np.linalg.norm(there - here), here, there, rim if len(rim) else here[None]
    shared = one ^ two
    if not shared.is_empty():
        low, high = np.reshape(shared.bounding_box(), (2, 3))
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
    gap = one.min_gap(two, near)
    if gap >= near:
        return None
    low, high = np.reshape(two.bounding_box(), (2, 3))
    close = one ^ Manifold.cube(high - low + 2 * near).translate(low - near)
    here, *_ = search(close, lambda points: -np.linalg.norm(nearest(points, b) - points, axis=1))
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


def close_ups(pair, found, whole):
    """The two parts around their contact in clay, from the side that shows it best, and cut straight down through it."""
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
    tile = on_paper(draw(pair, camera, (SIZE, SIZE), paint=COLORS))
    mark(tile, camera.project(np.stack([here, there]), tile.size))
    across = np.cross(way, (0, 1, 0)) if np.hypot(way[0], way[2]) > 0.1 else np.array([0, 0, 1])
    across = across * (1 if across @ camera.axes()[:, 2] >= 0 else -1)  # from the same side as the clay
    camera = Camera(np.degrees(np.arctan2(across[0], across[2])), 0, tuple(middle), tall)
    cut, *_ = cut_picture(pair, camera, middle @ camera.axes()[:, 2], COLORS)
    mark(cut, camera.project(np.stack([here, there]), cut.size))
    return tile, cut, step(tall)


def part_contacts(args, parts):
    if len(parts) < 2:
        raise Unreadable("Give at least two parts.")
    whole = np.ptp(bounds(parts), 0).max()
    near = NEAR * whole if args.near is None else args.near
    if not 0 < near < np.inf:
        raise Unreadable("Distance after --near must be a number greater than zero.")
    names = [p.name if p.name == p.group[1] else f"{p.group[1]} ({p.name})" for p in parts]
    solids = {}
    for number, part in enumerate(parts):
        points, faces = part.welded
        solid = Manifold(Mesh64(points, faces.astype("u8")))
        found, shapes = surface(part)
        if solid.status() == Error.NoError and not any(len(v) for k, v in found.items() if k != CROSSING):
            solids[number] = skin(solid) if shapes > 1 else solid
    pairs = []
    for i, j in combinations(solids, 2):
        if parts[i].group == parts[j].group:
            continue
        (low, high), (start, end) = (np.reshape(solids[n].bounding_box(), (2, 3)) for n in (i, j))
        found = None if (np.maximum(low - end, start - high) >= near).any() else contact(solids[i], solids[j], near)
        if found:
            inside = [which for which, m, n in (("first", i, j), ("second", j, i)) if found[3] and (solids[m] - solids[n]).is_empty()]
            pairs.append(((i, j), found, f"{names[i]} + {names[j]}", fact(found[0], found[3], inside and inside[0])))
    pairs.sort(key=lambda p: abs(p[1][0]))

    pages = max(1, int(np.ceil(len(pairs) / PAIRS)))
    if not 1 <= args.page <= pages:
        raise Unreadable(f"There is no page {args.page}. The last one is {pages}.")
    broken = [name for number, name in enumerate(names) if number not in solids]
    count = f"{len(pairs)} {'pair' if len(pairs) == 1 else 'pairs'}" if pairs else "No pairs"
    facts = [f"{count} overlapping, touching or less than {length(near, 2)} apart."]
    if held := [f"{name} ({count})" for (_, name), count in Counter(p.group for p in parts).most_common() if count > 1]:
        more = f" and {len(held) - 4} more" if len(held) > 4 else ""
        facts.append(f"Shapes inside the same part are not compared: {', '.join(held[:4])}{more}. Add --only PART to compare the shapes inside one part.")
    if broken:
        facts.append((f"Not measured (open or broken surface): {', '.join(broken)}. See file_summary.py.", TROUBLE))
    if pages > 1:
        facts.append(f"Page {args.page} of {pages}." + (f" Add --page {args.page + 1} for the next pairs." if args.page < pages else ""))
    digits = max(0, 3 - int(np.floor(np.log10(whole))))
    places = [" ".join(f"{x:.{digits}f}" for x in (here + there) / 2) for _, (_, here, there, *_), *_ in pairs]
    words = [f if isinstance(f, str) else f[0] for f in facts] + [f"{n}. {p[2]}: {p[3]}, near {at}" for n, (p, at) in enumerate(zip(pairs, places), 1)]

    tiles = []
    for number, ((i, j), found, both, seen) in list(enumerate(pairs, 1))[(args.page - 1) * PAIRS:args.page * PAIRS]:
        tile, cut, squares = close_ups([parts[i], parts[j]], found, whole)
        tiles += [(tile, f"{number}. {both}"), (cut, f"{seen[0].upper()}{seen[1:]}. Squares are {length(squares)}")]
    if tiles:
        facts.append("Each pair is shown alone, then cut straight down. The first part named is blue, the second orange, and dark shading marks overlap. "
                     "Red rings mark the narrowest gap or deepest overlap.")
    return page("Part contacts", facts, in_rows(tiles, 4)), "\n".join(words), True


if __name__ == "__main__":
    ap = command(__doc__)
    ap.add_argument("--near", type=float, metavar="METERS", help="leave out parts farther apart than this. Without it, a hundredth of the model's longest side")
    ap.add_argument("--page", type=int, default=1, help=f"page of pairs to draw; each page shows up to {PAIRS}")
    run(part_contacts, ap)
