"""Cut straight through a model and draw every cut at one scale, one color per part.

python cross_sections.py MODEL.glb --out sections.png [--across y] [--at 0.4 0.9]
python cross_sections.py ARM.glb SLEEVE.glb --facing 90 25 --count 8 --out sleeve.png
python cross_sections.py MODEL.glb --around 0.1 0.45 0.2 0.12 --out elbow.png

Each cut is seen from the side it faces. Without --at, the cuts are spread evenly along the model,
or along the area given with --around. A cut through an open surface is marked open.

To see how far a badge or clasp stands out from what it sits on, cut once through its highest point, at a right angle to the
surface under it: --around X Y Z HEIGHT --count 1 --ruler --facing YAW 0, where YAW is 90 more than the side that surface
faces (117 for a flap that faces 27). A horizontal cut (--across y) shows how the surface is turned. Measure square to the surface
in the picture; along the ruler, a tilted surface reads too much.
"""
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

from model import Unreadable, bounds
from picture import INK, PAPER, QUIET, TROUBLE, Camera, angle, close, close_up, command, draw, font, in_rows, length, mark, on_paper, page, ruler, run, spread, step

FACING = {"y": (0, 90), "x": (90, 0), "z": (0, 0)}
COLORS = ["#3b7dd8", "#e08a1e", "#2f9e6e", "#8a5fd0", "#c2528b", "#4aa3b5", "#9a7b2f", "#6d7681"]
SIZE = 330


def colors(count):
    """A color for every part. After the first few, each new one is as far as possible from all before it."""
    steps = np.arange(24, 232, 8)
    pool = np.stack(np.meshgrid(steps, steps, steps), -1).reshape(-1, 3)
    pool = pool[pool @ [0.3, 0.59, 0.11] < 165]  # paler ones are hard to see on white
    used = [np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in (INK, TROUBLE, *COLORS[:count])]
    far = np.full(len(pool), np.inf)
    for number in range(count + 2):
        if number == len(used):
            used.append(pool[far.argmax()])
        # The eye tells greens apart best and reds least.
        far = np.minimum(far, (pool - used[number]) ** 2 @ [2, 4, 3])
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in used[2:]]


def cut(part, axes, at):
    """Where the plane crosses the part: line ends in the plane, with the inside always on the left."""
    points, faces = part.welded
    q = points @ axes
    above = q[:, 2] > at
    faces = faces[(above[faces].sum(1) % 3) > 0]
    a, b = faces, np.roll(faces, -1, 1)
    out, back = above[a] & ~above[b], ~above[a] & above[b]

    def crossing(which):
        i, j = a[which], b[which]
        # Always measure from the same end, so faces that share an edge meet exactly.
        i, j = np.minimum(i, j), np.maximum(i, j)
        t = (at - q[i, 2]) / (q[j, 2] - q[i, 2])
        return q[i, :2] + (q[j, :2] - q[i, :2]) * t[:, None]
    return np.stack([crossing(out), crossing(back)], 1)


def filled(lines, w, h):
    """Which pixels are inside a closed outline."""
    turns = np.zeros((h, w + 1), int)
    (x0, y0), (x1, y1) = lines[:, 0].T, lines[:, 1].T
    first, last = np.ceil(np.minimum(y0, y1) - 0.5).astype(int), np.ceil(np.maximum(y0, y1) - 0.5).astype(int)
    i, row = spread(np.maximum(last - first, 0))
    row += first[i]
    x = x0[i] + (row + 0.5 - y0[i]) / (y1[i] - y0[i]) * (x1[i] - x0[i])
    keep = (row >= 0) & (row < h)
    np.add.at(turns, (row[keep], np.clip(np.ceil(x[keep] - 0.5), 0, w).astype(int)), np.where(y1 > y0, 1, -1)[i][keep])
    return np.cumsum(turns, 1)[:, :w] != 0


def openings(lines):
    """The shortest lines that close the outline, each from where it stops to where it goes on. A closed surface needs none."""
    ends, which = np.unique(lines.reshape(-1, 2) @ [1, 1j], return_inverse=True)
    more = np.bincount(which, np.tile([1, -1], len(lines)), len(ends)).astype(int)
    stops, starts, found = np.repeat(ends, np.maximum(-more, 0)), np.repeat(ends, np.maximum(more, 0)), [np.empty((0, 2))]
    while len(stops):
        far = np.abs(stops[:, None] - starts)
        i, j = np.arange(len(stops)), far.argmin(1)
        both = far.argmin(0)[j] == i  # each is the nearest to the other
        found.append(np.stack([stops[both], starts[j[both]]], 1))
        stops, starts = stops[~both], np.delete(starts, j[both])
    found = np.concatenate(found)
    return np.stack([found.real, found.imag], 2)


def apart(places, gap, end):
    """Move numbers along a line until they are readable, each as near its place as it can be. `places` go up."""
    steps = gap * np.arange(len(places))
    slack = places - steps
    slack = (np.maximum.accumulate(slack) + np.minimum.accumulate(slack[::-1])[::-1]) / 2
    return np.clip(slack, 0, end - steps[-1]) + steps


def cut_planes(parts, axes, yaw, places, low, high):
    """The whole model from the side, with each cut marked on it."""
    whole = bounds(parts)
    size = np.linalg.norm(np.subtract(*whole))
    side, past = Camera(yaw - 90, 0, tuple(np.mean(whole, 0)), size * 1.25), size * 0.03
    ends = np.array([[(low + high)[0] / 2, up, at] for at in places for up in (low[1] - past, high[1] + past)]) @ axes.T
    middle = SIZE / 2
    lines = side.project(ends, (SIZE, SIZE))[:, :2].reshape(-1, 2, 2) - middle
    along = lines[0, 1] - lines[0, 0]
    along /= np.linalg.norm(along)
    down = np.array([-along[1], along[0]])
    # Leave room for a number past the end of every cut.
    room, away = middle - 8, 25
    smaller = max(1, (np.abs(lines).max((0, 1)) / (room - (away + 1) * np.abs(along))).max())
    side, lines = replace(side, height=side.height * smaller), lines / smaller
    # The numbers sit on a line of their own, as far as it stays inside the picture. When they cannot all fit, some are left out.
    row = lines[0, 1] @ along + away
    with np.errstate(divide="ignore"):
        inside = np.sort((np.array([[-room], [room]]) - row * along) / down, 0)
    first, last = inside[0].max(), inside[1].min()
    gap = 13 + 5 * abs(down[0])
    order = np.argsort(lines[:, 1] @ down)[::int(np.ceil(gap * (len(places) - 1) / (last - first))) or 1]
    numbers = row * along + (apart(lines[order, 1] @ down - first, gap, last - first) + first)[:, None] * down

    key = on_paper(draw(parts, side, (SIZE, SIZE)))
    pen = ImageDraw.Draw(key)
    for start, end in lines + middle:
        pen.line([*start, *end], INK, 1)
    for number, end, spot in zip(order, lines[order, 1] + middle, numbers + middle):
        pen.line([*end, *(end + along * 2), *(spot - along * 9)], QUIET, 1)
        pen.text(tuple(spot), str(number + 1), INK, font(12), "mm", stroke_width=2, stroke_fill=PAPER)
    return key


def cut_picture(parts, camera, at, paint, numbers=False, size=SIZE):
    """One cut through the parts on a grid, the ends of every opening in it in pixels, which pixels of twice the size are inside each group, and
    whether each group shows at all. `paint` is for each group."""
    groups = list(dict.fromkeys(p.group for p in parts))
    which = np.array([groups.index(p.group) for p in parts])
    axes, reach, big = camera.axes(), camera.height, size * 2
    middle, grid = np.array(camera.center) @ axes[:, :2], step(reach)

    def pixels(xy):
        return (xy - middle) / reach * [big, -big] + big / 2
    tile = Image.new("RGB", (big, big), "white")
    pen = ImageDraw.Draw(tile)
    for i in range(-20, 21):
        x, y = pixels(np.round(middle / grid) * grid + i * grid)
        pen.line([(x, 0), (x, big)], "#e6e8ea", 2)
        pen.line([(0, y), (big, y)], "#e6e8ea", 2)
    cuts = [cut(p, axes, at) for p in parts]
    gaps = [openings(lines) for lines in cuts]
    cuts, loose = [pixels(lines) for lines in cuts], pixels(np.concatenate(gaps))
    insides = np.array([filled(np.concatenate([lines, pixels(gap)]), big, big) for lines, gap in zip(cuts, gaps)])
    insides = [insides[which == number].any(0) for number in range(len(groups))]
    for color, inside in zip(paint, insides):
        tile.paste(color, mask=Image.fromarray(inside * np.uint8(110)))
    shared = np.sum(insides, 0) > 1
    tile.paste(INK, mask=Image.fromarray(shared * np.uint8(150)))
    shows = [bool(inside.any()) for inside in insides]  # a part can fill the picture, with its outline outside it
    for number, lines in zip(which, cuts):
        shows[number] |= bool(((lines.max(1) > 0) & (lines.min(1) < big)).all(1).any())
        for (a, b) in lines:
            pen.line([tuple(a), tuple(b)], paint[number], 4)
    tile = tile.resize((size, size), Image.Resampling.BOX)
    if numbers:
        ruler(tile, camera, lines=False)
    return tile, loose / 2, insides, shows


def cross_sections(args, parts):
    size = np.subtract(*bounds(parts)[::-1])
    across = args.across or max(FACING, key=lambda a: size["xyz".index(a)])
    yaw, elevation = args.facing or FACING[across]
    axes = Camera(yaw, elevation).axes()
    q = np.concatenate([p.points[np.unique(p.faces)] for p in parts]) @ axes
    low, high = q.min(0), q.max(0)
    reach, middle, words = (high - low)[:2].max() * 1.1, (low + high)[:2] / 2, ""
    if args.around:
        point, reach, words = close(parts, args.around)
        point = np.array(point) @ axes
        middle = point[:2]
        low, high = np.maximum(low, point - reach / 2), np.minimum(high, point + reach / 2)
    places = args.at or list(low[2] + (np.arange(args.count) + 0.5) / args.count * (high[2] - low[2]))
    ends = q[:, 2].min(), q[:, 2].max()
    outside = [p for p in places if not ends[0] < p < ends[1]]
    if outside:
        raise Unreadable(f"{length(outside[0])} is outside the model bounds ({length(ends[0])} to {length(ends[1])} along this axis).")
    for digits in range(3, 9):  # until cuts close together read differently
        names = [length(p, digits) for p in places]
        if len(set(names)) == len(set(places)):
            break
    groups = list(dict.fromkeys(p.group for p in parts))
    paint, camera = colors(len(groups)), Camera(yaw, elevation, tuple(axes[:, :2] @ middle), reach)

    overlap, opened, ringed, tiles, met = False, 0, False, [], np.zeros(len(groups), bool)
    for number, (at, name) in enumerate(zip(places, names), 1):
        tile, loose, insides, shows = cut_picture(parts, camera, at, paint, args.ruler)
        met |= shows
        overlap |= (np.sum(insides, 0) > 1).any()
        if len(loose):
            opened += 1
            rings = np.linspace(loose[:, 0], loose[:, 1], 20)
            for ring in rings.transpose(1, 0, 2):
                mark(tile, ring)
            ringed |= ((rings >= 0) & (rings <= SIZE)).all(2).any()
        tiles.append((tile, (f"{number}.  {name}, open", TROUBLE) if len(loose) else f"{number}.  {name}"))

    way = f"facing {angle(yaw, elevation)}" if args.facing else f"across {across}"
    about = f"{len(places)} {'cut' if len(places) == 1 else 'cuts'} {way}. {words}One scale. Grid squares are {length(step(reach))}{', numbers are meters' * args.ruler}."
    notes = [about + (" Dark shading marks overlapping parts." if overlap else "")]
    if opened:
        where = "Rings mark where the outline breaks." if ringed else "The outline breaks outside this close-up."
        notes.append((f"{opened} {'cut crosses' if opened == 1 else 'cuts cross'} an open surface. {where}", TROUBLE))
    else:
        notes.append("Every cut outline is closed. Empty space inside an outline marks a dip or hollow.")
    said = " ".join(n if isinstance(n, str) else n[0] for n in notes)
    if len(parts) > 1:
        notes += [(name, color) for (_, name), color, one in zip(groups, paint, met) if one]
    key = cut_planes(parts, axes, yaw, places, low, high)
    return page("Cross sections", notes, in_rows([(key, "Cut planes"), *tiles], 4)), f"{args.out}: {said}", True


if __name__ == "__main__":
    ap = command(__doc__)
    way = ap.add_mutually_exclusive_group()
    way.add_argument("--across", choices=FACING, help="cut across this axis. y gives level cuts. Leave out for the model's longest")
    way.add_argument("--facing", type=float, nargs=2, metavar=("YAW", "ELEVATION"),
                     help="cut at an angle by giving the view direction looking straight onto the cut. "
                          "To cut across an arm pointing to the model's left and 30 degrees down, look from the hand: 90 -30")
    ap.add_argument("--at", type=float, nargs="+", metavar="METERS", help="where to cut, along that direction")
    ap.add_argument("--count", type=int, default=7, choices=range(1, 24), metavar="1-23", help="how many cuts when --at is left out")
    close_up(ap)
    run(cross_sections, ap)
