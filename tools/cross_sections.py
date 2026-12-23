"""Cut straight through a model and draw every cut at one scale, one color per part.

python cross_sections.py MODEL.glb --out sections.png [--across y] [--at 0.4 0.9]
python cross_sections.py ARM.glb SLEEVE.glb --facing 90 25 --count 8 --out sleeve.png

Each cut is seen from the side it faces. Without --at, the cuts are spread evenly along the model.
"""
import numpy as np
from PIL import Image, ImageDraw

from model import Unreadable
from picture import INK, PAPER, Camera, command, draw, font, in_rows, length, on_paper, page, run, spread

FACING = {"x": (90, 0), "y": (0, 90), "z": (0, 0)}
COLORS = ["#3b7dd8", "#e08a1e", "#2f9e6e", "#8a5fd0", "#c2528b", "#4aa3b5", "#9a7b2f", "#6d7681"]
SIZE = 330


def cut(part, axes, at):
    """Where the plane crosses the part: line ends in the plane, with the inside always on the left."""
    q = part.points @ axes
    above = q[:, 2] > at
    faces = part.faces[(above[part.faces].sum(1) % 3) > 0]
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
    """Which pixels are inside. A row the outline never closes on stays empty."""
    turns = np.zeros((h, w + 1), int)
    (x0, y0), (x1, y1) = lines[:, 0].T, lines[:, 1].T
    first, last = np.ceil(np.minimum(y0, y1) - 0.5).astype(int), np.ceil(np.maximum(y0, y1) - 0.5).astype(int)
    i, row = spread(np.maximum(last - first, 0))
    row += first[i]
    x = x0[i] + (row + 0.5 - y0[i]) / (y1[i] - y0[i]) * (x1[i] - x0[i])
    keep = (row >= 0) & (row < h)
    np.add.at(turns, (row[keep], np.clip(np.ceil(x[keep] - 0.5), 0, w).astype(int)), np.where(y1 > y0, 1, -1)[i][keep])
    closed = turns.sum(1) == 0
    return (np.cumsum(turns, 1)[:, :w] != 0) & closed[:, None]


def cross_sections(args, parts):
    yaw, elevation = args.facing or FACING[args.across]
    axes = Camera(yaw, elevation).axes()
    q = np.concatenate([p.points[np.unique(p.faces)] for p in parts]) @ axes
    low, high = q.min(0), q.max(0)
    places = args.at or list(low[2] + (np.arange(args.count) + 0.5) / args.count * (high[2] - low[2]))
    outside = [p for p in places if not low[2] < p < high[2]]
    if outside:
        raise Unreadable(f"{outside[0]:g} is outside the model, which runs from {low[2]:.4g} to {high[2]:.4g} in this direction")

    reach = (high - low)[:2].max() * 1.1
    middle = (low + high)[:2] / 2
    grid = min((s * 10.0 ** e for e in range(-6, 4) for s in (1, 2, 5)), key=lambda g: abs(np.log(g * 8 / reach)))
    big = SIZE * 2

    def pixels(xy):
        return (xy - middle) / reach * [big, -big] + big / 2

    overlap, tiles = False, []
    for number, at in enumerate(places, 1):
        tile = Image.new("RGB", (big, big), "white")
        pen = ImageDraw.Draw(tile)
        for i in range(-20, 21):
            x, y = pixels(np.round(middle / grid) * grid + i * grid)
            pen.line([(x, 0), (x, big)], "#e6e8ea", 2)
            pen.line([(0, y), (big, y)], "#e6e8ea", 2)
        cuts = [pixels(cut(p, axes, at)) for p in parts]
        insides = [filled(lines, big, big) for lines in cuts]
        for i, inside in enumerate(insides):
            tile.paste(COLORS[i % len(COLORS)], mask=Image.fromarray(inside * np.uint8(110)))
        shared = np.sum(insides, 0) > 1
        overlap |= shared.any()
        tile.paste(INK, mask=Image.fromarray(shared * np.uint8(150)))
        for i, lines in enumerate(cuts):
            for (a, b) in lines:
                pen.line([tuple(a), tuple(b)], COLORS[i % len(COLORS)], 4)
        tiles.append((tile.resize((SIZE, SIZE), Image.Resampling.BOX), f"{number}.  {at:.3f} m"))

    # A view from the side, with each cut marked on it.
    side = Camera(yaw - 90, 0, tuple(axes @ ((low + high) / 2)), np.linalg.norm(high - low) * 1.1)
    key = on_paper(draw(parts, side, (SIZE, SIZE)))
    pen = ImageDraw.Draw(key)
    for number, at in enumerate(places, 1):
        ends = np.array([[*(low + high)[:2] / 2, at]] * 2)
        ends[:, 1] = low[1] - 0.03 * reach, high[1] + 0.03 * reach
        (x0, y0, _), (x1, y1, _) = side.project(ends @ axes.T, (SIZE, SIZE))
        pen.line([(x0, y0), (x1, y1)], INK, 1)
        pen.text((x1, y1), str(number), INK, font(12), "mb", stroke_width=2, stroke_fill=PAPER)

    notes = [f"One scale. Grid squares are {length(grid)}." + (" Dark shading marks overlapping parts." if overlap else "")]
    if len(parts) > 1:
        notes += [(p.name, COLORS[i % len(COLORS)]) for i, p in enumerate(parts)]
    return page("Cross sections", notes, in_rows([(key, "Cut planes"), *tiles], 4)), f"{args.out}: {len(places)} cuts. {notes[0]}", True


if __name__ == "__main__":
    ap = command(__doc__)
    way = ap.add_mutually_exclusive_group()
    way.add_argument("--across", choices=FACING, default="y", help="cut across this axis. y gives level cuts")
    way.add_argument("--facing", type=float, nargs=2, metavar=("YAW", "ELEVATION"), help="cut at an angle, facing this way")
    ap.add_argument("--at", type=float, nargs="+", metavar="METRES", help="where to cut, along that direction")
    ap.add_argument("--count", type=int, default=7, choices=range(1, 24), metavar="1-23", help="how many cuts when --at is left out")
    run(cross_sections, ap)
