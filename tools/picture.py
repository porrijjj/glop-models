"""Draw parts as plain clay from any camera, and arrange the pictures on one page.

Yaw 0 looks at the front. Yaw 90 looks at the model's own left side, 180 at its back.
Elevation is how far the camera is raised: 90 looks straight down.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from model import Unreadable, bounds, read

PAPER, INK, QUIET, TROUBLE = "#f5f5f3", "#1f2428", "#6b7278", "#d92d20"
CLAY = np.array([186, 180, 172.0])
LIGHT = np.array([-0.45, 0.6, 0.66])
SMOOTH = 2          # drawn this many times larger, then shrunk
AT_ONCE = 2_000_000  # pixels worked on together, to limit memory
SIDES = {0: "Front", 45: "Front left", 90: "Left", 135: "Back left", 180: "Back", 225: "Back right", 270: "Right", 315: "Front right"}


@dataclass(frozen=True)
class Camera:
    yaw: float = 0
    elevation: float = 0
    center: tuple = (0, 0, 0)  # the point in the middle of the picture
    height: float = 1          # metres from the picture's bottom to its top, at that point
    roll: float = 0
    fov: float = 0             # top to bottom, in degrees. 0 draws without perspective

    def axes(self):
        """Columns: right, up, and toward the camera."""
        y, e, r = np.radians([self.yaw, self.elevation, self.roll])
        toward = np.array([np.sin(y) * np.cos(e), np.sin(e), np.cos(y) * np.cos(e)])
        right = np.array([np.cos(y), 0, -np.sin(y)])
        up = np.cross(toward, right)
        return np.column_stack([right * np.cos(r) + up * np.sin(r), up * np.cos(r) - right * np.sin(r), toward])

    def project(self, points, size):
        """Pixels across, pixels down, and closeness, which is larger for nearer points."""
        q = (points - np.asarray(self.center)) @ self.axes()
        near = np.ones(len(q))
        if self.fov:
            away = self.height / 2 / np.tan(np.radians(self.fov) / 2)
            if q[:, 2].max() > 0.98 * away:
                raise Unreadable("The camera is inside the model. Use a smaller field of view.")
            near = 1 / (1 - q[:, 2] / away)
        k = size[1] / self.height
        return np.column_stack([size[0] / 2 + q[:, 0] * near * k, size[1] / 2 - q[:, 1] * near * k, near if self.fov else q[:, 2]])

    @property
    def label(self):
        side = {90: "Top", -90: "Bottom"}.get(self.elevation) or SIDES.get(self.yaw % 360, "")
        return f"{side}  {angle(self.yaw, self.elevation)}".strip()


def angle(yaw, elevation):
    return f"{yaw:g}°" + (f", {abs(elevation):g}° {'up' if elevation > 0 else 'down'}" if elevation else "")


def twice_area(a, b, c):
    """Of flat triangles. The sign says which way around their corners go."""
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def fragments(xy, faces, size):
    """Yield the pixels each face covers, in batches: face row, pixel, and the weight of each corner.

    Works along each face's own rows, so a long thin face costs no more than the pixels it fills.
    """
    corners = xy[faces]
    double = twice_area(*corners.transpose(1, 0, 2))
    first = np.maximum(np.ceil(corners[..., 1].min(1) - 0.5), 0).astype(int)
    last = np.minimum(np.floor(corners[..., 1].max(1) - 0.5), size[1] - 1).astype(int)
    tall = np.where(double != 0, np.maximum(last - first + 1, 0), 0)
    f, y = spread(tall)
    y += first[f]
    # Each corner's weight changes evenly along a row: slope * x + start. A pixel is inside where all three are positive.
    b, c = corners[:, [1, 2, 0]], corners[:, [2, 0, 1]]
    slope = ((b - c)[..., 1] / np.where(double, double, 1)[:, None])[f]
    across = ((c - b)[..., 0] / np.where(double, double, 1)[:, None])[f]
    start = across * (y[:, None] + 0.5 - b[f, :, 1]) - slope * b[f, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        edge = -start / slope
    low = np.where(slope > 0, edge, np.where((slope == 0) & (start < 0), np.inf, -np.inf)).max(1)
    high = np.where(slope < 0, edge, np.inf).min(1)
    left = np.ceil(np.clip(low, 0, size[0] + 1) - 0.5).astype(int)
    right = np.floor(np.clip(high, -1, size[0]) - 0.5).astype(int)
    wide = np.maximum(right - left + 1, 0)
    for some in np.split(np.arange(len(f)), np.flatnonzero(np.diff(np.cumsum(wide) // AT_ONCE)) + 1):
        i, x = spread(wide[some])
        i = some[i]
        x += left[i]
        yield f[i], y[i] * size[0] + x, slope[i] * (x[:, None] + 0.5) + start[i]


def spread(counts):
    """Row i repeated counts[i] times, and which repeat each one is."""
    rows = np.repeat(np.arange(len(counts)), counts)
    return rows, np.arange(len(rows)) - np.repeat(np.cumsum(counts) - counts, counts)


def draw(parts, camera, size, crop=None):
    """The clay on a clear background. Faces seen from behind are red.

    `size` is the whole picture. `crop` is left, top, zoom, width and height of the area to draw.
    """
    left, top, zoom, w, h = crop or (0, 0, 1, *size)
    w, h, zoom = round(w * SMOOTH), round(h * SMOOTH), zoom * SMOOTH
    axes = camera.axes()
    nearest, color = np.full(w * h, -np.inf), np.zeros((w * h, 4))
    for part in parts:
        xyz = camera.project(part.points, size)
        xyz[:, :2] = (xyz[:, :2] - [left, top]) * zoom
        a, b, c = xyz[part.faces][:, :, :2].transpose(1, 0, 2)
        behind = twice_area(a, b, c) > 0
        for f, pixel, weight in fragments(xyz[:, :2], part.faces, (w, h)):
            depth = (weight * xyz[part.faces[f], 2]).sum(1)
            np.maximum.at(nearest, pixel, depth)
            seen = depth == nearest[pixel]
            f, pixel, weight = f[seen], pixel[seen], weight[seen]
            n = np.einsum("ij,ijk->ik", weight, part.normals[f]) @ axes
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
            color[pixel, :3] = np.where(behind[f][:, None], (217, 45, 32), shade(n))
            color[pixel, 3] = 255
    picture = Image.fromarray(color.reshape(h, w, 4).round().astype("u1"), "RGBA")
    return picture.resize((round(w / SMOOTH), round(h / SMOOTH)), Image.Resampling.BOX)


def shade(n):
    """One soft light over the viewer's left shoulder, so the same form always reads the same."""
    light = np.clip(n @ (LIGHT / np.linalg.norm(LIGHT)) * 0.5 + 0.5, 0, 1) ** 1.6
    return CLAY * (0.22 + 0.95 * light[:, None])


def frame(parts, views, size, margin=1.08):
    """The views as cameras that share one scale, and the size all of them fit in."""
    low, high = bounds(parts)
    center = (low + high) / 2
    points = np.concatenate([p.points[np.unique(p.faces)] for p in parts]) - center
    reach = np.max([np.abs(points @ Camera(*v).axes()[:, :2]).max(0) for v in views], axis=0) * 2 * margin
    if not reach.max() > 0:
        raise Unreadable("The model has no size")
    reach = np.maximum(reach, reach.max() / 3)
    w, h = np.ceil(reach / reach.max() * size).astype(int)
    return [Camera(*v, tuple(center), reach.max() * h / size) for v in views], (int(w), int(h))


def on_paper(picture):
    paper = Image.new("RGB", picture.size, PAPER)
    paper.paste(picture, mask=picture.getchannel("A"))
    return paper


def solid(picture):
    """Only the outline, filled in."""
    paper = Image.new("RGB", picture.size, PAPER)
    paper.paste(INK, mask=picture.getchannel("A"))
    return paper


def font(size):
    return ImageFont.load_default(size)


def page(title, notes, rows):
    """Rows of (picture, caption) under a title and lines of notes. A note is text, or (text, color)."""
    gap, line = 14, 22
    pen = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    notes = [n if isinstance(n, tuple) else (n, QUIET) for n in notes]
    words = [(title, INK, 20), *[(n, c, 15) for n, c in notes]]
    wide = max([sum(p.width + gap for p, _ in row) for row in rows] + [round(pen.textlength(t, font(s))) + gap for t, _, s in words]) + gap
    top = gap + 8 + line * len(words)
    tall = top + sum(max(p.height for p, _ in row) + line + gap for row in rows)
    sheet = Image.new("RGB", (wide, tall), PAPER)
    pen = ImageDraw.Draw(sheet)
    for i, (text, color, size) in enumerate(words):
        pen.text((gap, gap + i * line + (4 if i else 0)), text, color, font(size))
    y = top
    for row in rows:
        x = gap
        for picture, caption in row:
            pen.text((x, y), caption, INK, font(14))
            sheet.paste(picture, (x, y + line))
            x += picture.width + gap
        y += max(p.height for p, _ in row) + line + gap
    return sheet


def in_rows(things, count):
    return [things[i:i + count] for i in range(0, len(things), count)]


def length(metres):
    return f"{metres:.3g} m" if metres >= 1 else f"{metres * 100:.3g} cm" if metres >= 0.01 else f"{metres * 1000:.3g} mm"


def command(doc):
    """The options every tool shares."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", type=Path, nargs="+", metavar="MODEL.glb", help="several files are drawn together, in place")
    ap.add_argument("--out", type=Path, required=True, metavar="PICTURE.png")
    ap.add_argument("--only", nargs="+", default=[], metavar="PART", help="leave out every other part")
    return ap


def run(tool, ap):
    """Run a tool on its options. A problem with a file ends in one plain sentence."""
    args = ap.parse_args()
    try:
        if args.out.suffix.lower() != ".png":
            raise Unreadable("Name the picture something.png")
        sheet, words, fine = tool(args, read(args.models, args.only))
    except Unreadable as e:
        raise SystemExit(str(e)) from None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(words)
    raise SystemExit(0 if fine else 1)
