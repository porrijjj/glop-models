"""Draw parts as plain clay from any camera, and arrange the pictures on one page.

Yaw 0 looks at the front. Yaw 90 looks at the model's own left side, 180 at its back.
Elevation is how far the camera is raised: 90 looks straight down.
"""
import argparse
import json
import sys
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

from model import Unreadable, bounds, read, spread

PAPER, INK, QUIET, TROUBLE = "#f5f5f3", "#1f2428", "#6b7278", "#d92d20"
CLAY = np.array([186, 180, 172.0])
LIGHT = np.array([-0.45, 0.6, 0.66])
SMOOTH = 2          # drawn this many times larger, then shrunk
AT_ONCE = 2_000_000  # pixels worked on together, to limit memory
# For letters the built-in font lacks. Each is looked for by name where the system keeps its fonts.
FONTS = ["segoeui.ttf", "YuGothM.ttc", "malgun.ttf", "msyh.ttc", "Nirmala.ttc", "Nirmala.ttf", "LeelawUI.ttf", "seguiemj.ttf",
         "Arial Unicode.ttf", "NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"]
SIDES = {0: "Front", 45: "Front left", 90: "Left", 135: "Back left", 180: "Back", 225: "Back right", 270: "Right", 315: "Front right"}
VIEWS = {"front": (0, 0), "back": (180, 0), "left": (90, 0), "right": (270, 0), "top": (0, 90), "bottom": (0, -90)}


@dataclass(frozen=True)
class Camera:
    yaw: float = 0
    elevation: float = 0
    center: tuple = (0, 0, 0)  # the point in the middle of the picture
    height: float = 1          # meters from the picture's bottom to its top, at that point
    roll: float = 0            # turns the picture clockwise
    fov: float = 0             # top to bottom, in degrees. 0 draws without perspective

    def axes(self):
        """Columns: right, up, and toward the camera."""
        (y, e, r), (Y, E, R) = np.sin(turn := np.radians([self.yaw, self.elevation, self.roll])).tolist(), np.cos(turn).tolist()
        right, up = np.array([Y, 0, -y]), np.array([-y * e, E, -Y * e])
        return np.array([right * R + up * r, up * R - right * r, [y * E, e, Y * E]]).T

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

    def place(self, pixel, closeness, size):
        """The place that `project` puts there."""
        away = self.height / 2 / np.tan(np.radians(self.fov) / 2) if self.fov else 1
        near, deep = (closeness, away * (1 - 1 / closeness)) if self.fov else (1, closeness)
        across, up = (np.asarray(pixel) - np.divide(size, 2)) * (1, -1) * self.height / size[1] / near
        return self.center + self.axes() @ [across, up, deep]

    def ruler(self):
        """What a ruler along the picture's bottom reads, and one up its side: the model's own axis where it runs along one."""
        for name, way in zip(("across", "up"), self.axes().T):
            axis = np.abs(way).argmax()
            yield ("xyz"[axis], np.eye(3)[axis]) if abs(way[axis]) > 1 - 1e-9 else (name, way)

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
    # Rounding could leave a pixel right between two faces out of both, so each reaches a billionth of a pixel past its sides.
    b, c = corners[:, [1, 2, 0]], corners[:, [2, 0, 1]]
    slope = ((b - c)[..., 1] / np.where(double, double, 1)[:, None])[f]
    across = ((c - b)[..., 0] / np.where(double, double, 1)[:, None])[f]
    start = across * (y[:, None] + 0.5 - b[f, :, 1]) - slope * b[f, :, 0]
    hair = 1e-9 * (np.abs(slope) + np.abs(across))
    with np.errstate(divide="ignore", invalid="ignore"):
        edge = -(start + hair) / slope
    low = np.where(slope > 0, edge, np.where((slope == 0) & (start < -hair), np.inf, -np.inf)).max(1)
    high = np.where(slope < 0, edge, np.inf).min(1)
    left = np.ceil(np.clip(low, 0, size[0] + 1) - 0.5).astype(int)
    right = np.floor(np.clip(high, -1, size[0]) - 0.5).astype(int)
    wide = np.maximum(right - left + 1, 0)
    for some in np.split(np.arange(len(f)), np.flatnonzero(np.diff(np.cumsum(wide) // AT_ONCE)) + 1):
        i, x = spread(wide[some])
        i = some[i]
        x += left[i]
        yield f[i], y[i] * size[0] + x, slope[i] * (x[:, None] + 0.5) + start[i]


def draw(parts, camera, size, crop=None, paint=None):
    """The clay on a clear background. Faces seen from behind are red.

    `size` is the whole picture. `crop` draws a piece of it larger: where the piece starts in the whole picture (left and top),
    how many times larger, and the width and height of the finished picture, after zooming. `paint` has a color for every part.
    """
    left, top, zoom, w, h = crop or (0, 0, 1, *size)
    shows = [(*view, [p.name for p in parts]) for view in shown((round(w), round(h)), (left, top, zoom), astuple(camera), size)]
    w, h, zoom = round(w * SMOOTH), round(h * SMOOTH), zoom * SMOOTH
    axes = camera.axes()
    nearest, color = np.full(w * h, -np.inf), np.zeros((w * h, 4))
    for number, part in enumerate(parts):
        tint = np.divide(ImageColor.getrgb(paint[number]), CLAY) if paint else 1
        xyz = camera.project(part.points, size)
        xyz[:, :2] = (xyz[:, :2] - [left, top]) * zoom
        a, b, c = xyz[part.faces][:, :, :2].transpose(1, 0, 2)
        behind = twice_area(a, b, c) > 1e-14 * np.abs(xyz[:, :2]).max() ** 2  # rounding alone can turn a face that is exactly edge-on
        for f, pixel, weight in fragments(xyz[:, :2], part.faces, (w, h)):
            # Along an outline the face turned away is as near as the one in front, which must win.
            depth = (weight * xyz[part.faces[f], 2]).sum(1) - behind[f] * 1e-6 * camera.height
            np.maximum.at(nearest, pixel, depth)
            seen = depth == nearest[pixel]
            f, pixel, weight = f[seen], pixel[seen], weight[seen]
            n = np.einsum("ij,ijk->ik", weight, part.shading[f]) @ axes
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
            color[pixel, :3] = np.where(behind[f][:, None], (217, 45, 32), np.minimum(shade(n) * tint, 255))
            color[pixel, 3] = 255
    picture = Image.fromarray(color.reshape(h, w, 4).round().astype("u1"), "RGBA")
    picture = picture.resize((round(w / SMOOTH), round(h / SMOOTH)), Image.Resampling.BOX)
    picture.info["views"] = shows
    return picture


def shown(size, crop, camera=None, whole=None):
    """What a picture shows, kept in its file so a pixel of it can be found on the model, or without a camera in the reference. `whole` is the size of
    the whole picture, or for a reference that was turned back from its mirror image, how wide it is."""
    return [(0, 0, *size, crop, camera, whole)]


def closeness(parts, camera, size, area, shape):
    """How near the model is at every pixel of an area, in pixels of that area. -inf where there is none."""
    zoom = shape[0] / (area[2] - area[0])
    unit = size[1] / camera.height * zoom * (camera.height / 2 / np.tan(np.radians(camera.fov) / 2) if camera.fov else 1)
    nearest = np.full(shape[0] * shape[1], -np.inf)
    for part in parts:
        xyz = camera.project(part.points, size)
        xyz[:, :2] = (xyz[:, :2] - area[:2]) * zoom
        for f, pixel, weight in fragments(xyz[:, :2], part.faces, shape):
            np.maximum.at(nearest, pixel, (weight * xyz[part.faces[f], 2]).sum(1) * unit)
    return nearest.reshape(shape[::-1])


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
        raise Unreadable("The model has no size.")
    reach = np.maximum(reach, reach.max() / 3)
    w, h = np.ceil(reach / reach.max() * size).astype(int)
    return [Camera(*v, tuple(center), reach.max() * h / size) for v in views], (int(w), int(h))


def on_paper(picture):
    paper = Image.new("RGB", picture.size, PAPER)
    paper.info.update(picture.info)
    paper.paste(picture, mask=picture.getchannel("A"))
    return paper


def solid(picture):
    """Only the outline, filled in."""
    paper = Image.new("RGB", picture.size, PAPER)
    paper.paste(INK, mask=picture.getchannel("A"))
    return paper


@contextmanager
def pen_over(picture):
    """A pen for smooth lines on a picture. It works on a sheet SMOOTH times larger, laid over the picture at the end."""
    big = Image.new("RGBA", (picture.width * SMOOTH, picture.height * SMOOTH))
    yield ImageDraw.Draw(big)
    big = big.resize(picture.size, Image.Resampling.BOX)
    picture.paste(big, mask=big.getchannel("A"))


def mark(picture, spots, color=TROUBLE, dashed=False):
    """Draw one ring around all these spots, just large enough to hold them."""
    turn = np.linspace(0, 2 * np.pi, 49) % (2 * np.pi)  # ends exactly where it starts
    way = np.stack([np.cos(turn), np.sin(turn)])
    ring = spots[(spots[:, :2] @ way).argmax(0), :2].T + 7 * way
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring), axis=0))]
    steps = np.linspace(0, along[-1], 2 * round(along[-1] / 8) + 1)
    pen = ImageDraw.Draw(picture)
    for a, b in list(pairwise(zip(*(np.interp(steps, along, x) for x in ring))))[::1 + dashed]:
        pen.line([*a, *b], color, 3)


def labels(picture, points, places=(), half=0, found=(), lines=()):
    """A numbered circle at the place of each bend, then the points' names on top. `points` has where each one is.
    A name stands as near its point as it can without covering a ring, a circle, a line or another name. A thin line leads to one that is further off."""
    names, busy = [], []
    full = [(x - r, y - r, x + r, y + r) for some, r in ((points.values(), 10), (places, half + 10), *((line, 2) for line in lines)) for x, y in some]
    pen, (wide, tall) = ImageDraw.Draw(picture), picture.size
    for name, (x, y) in points.items():
        kind, tries = font(14, name), []
        long = kind.getlength(name) + 4
        for away in (11, 24, 40, 60, 85, 115):
            for across, down in ((1, 0), (-1, 0), (1, -1), (-1, -1), (1, 1), (-1, 1), (0, -1), (0, 1)):
                left, top = x + across * away + (across - 1) * long / 2, y + down * away + (down - 1) * 8
                over = sum(left < d and left + long > a and top < e and top + 16 > b for a, b, d, e in full)
                tries.append((over + 9 * (left < 0 or top < 0 or left + long > wide or top + 16 > tall), len(tries), away, left, top))
        *_, away, left, top = min(tries)
        left, top = min(max(left, 0), max(wide - long, 0)), min(max(top, 0), tall - 16)
        full.append((left, top, left + long, top + 16))
        names.append((name, kind, left + 2, top + 13))
        busy += [(x, y), *((left + t, top + 8) for t in np.linspace(0, long, int(long // 12) + 2))]
        if away > 11:
            end = np.clip((x, y), (left, top), (left + long, top + 16))
            pen.line([*((x, y) + (end - (x, y)) * 9 / max(np.hypot(*(end - (x, y))), 9)), *end], INK, 1)
    for place, (number, bend) in zip(places, found):
        ring(picture, number, place, half, bend.doubt, busy)
    for name, kind, x, y in names:
        pen.text((x, y), name, INK, kind, "ls", stroke_width=2, stroke_fill=PAPER)


def ring(picture, number, at, half, doubt, busy):
    """The number stands at the first corner that is free of names and other numbers."""
    turn = np.exp(1j * np.linspace(0, 2 * np.pi, 49))
    mark(picture, at + half * np.stack([turn.real, turn.imag], 1), TROUBLE, dashed=bool(doubt))
    spots = np.clip(at + (half + 17) * 0.71 * np.array([(-1, -1), (1, -1), (-1, 1), (1, 1)]), (8, 10), np.subtract(picture.size, (8, 10)))
    free = [min([28, *[np.hypot(*(spot - b)) for b in busy]]) for spot in spots]
    x, y = spots[np.argmax(free)]
    busy.append((x, y))
    ImageDraw.Draw(picture).text((x, y), str(number), TROUBLE, font(20), "mm", stroke_width=3, stroke_fill=PAPER)


def step(tall):
    """How far apart the lines of a ruler are in a picture this tall: 1, 2 or 5 of something."""
    return min((s * 10.0 ** e for e in range(-6, 4) for s in (1, 2, 5)), key=lambda g: abs(np.log(g * 8 / tall)))


def ruler(picture, camera, unit=1, lines=True):
    """Write places along the bottom and up the left of a whole picture without perspective, with thin lines across it."""
    size, gap = picture.size, step(camera.height / unit) * unit
    over = Image.new("RGBA", size)
    pen = ImageDraw.Draw(over)
    for side, ((name, way), sign) in enumerate(zip(camera.ruler(), (1, -1))):
        middle, turn = way @ np.asarray(camera.center), sign * np.sign(way @ camera.axes()[:, side])
        half, free = size[side] / size[1] * camera.height / 2, 0
        for i in range(int(np.ceil((middle - half) / gap)), int(np.floor((middle + half) / gap)) + 1)[::int(turn)]:
            at = size[side] / 2 + turn * (i * gap - middle) * size[1] / camera.height
            if lines:
                pen.line([(at, 0), (at, size[1])] if side == 0 else [(0, at), (size[0], at)], (31, 36, 40, 45))
            text = f"{name} {i * gap / unit:.6g}".strip()
            wide = font(11).getlength(text) if side == 0 else 11
            if max(free, 14) < at < size[side] - 22 and (side or at - wide / 2 > free):
                name, free = "", at + wide / 2 + 4  # the first number says which way the ruler runs
                pen.text((max(at, 4 + wide / 2), size[1] - 3) if side == 0 else (3, at), text, INK, font(11), "ms" if side == 0 else "lm", stroke_width=2, stroke_fill=PAPER)
    picture.paste(over, mask=over)
    return picture


@lru_cache(None)
def font(size, text=""):
    """The built-in font, or the first one on this computer that has every letter in the text."""
    fonts = [ImageFont.load_default(size)]
    for name in FONTS:
        if not lacking(fonts[-1], text):
            return fonts[-1]
        try:
            fonts.append(ImageFont.truetype(name, size))
        except OSError:
            continue
    return min(fonts, key=lambda f: lacking(f, text))


def lacking(kind, text):
    """How many letters the font would draw as its empty box."""
    def shape(letter):
        mask = kind.getmask(letter)
        return mask.size, bytes(mask)
    box = shape("\U0010ffff")
    return sum(shape(letter) == box for letter in set(text) if not letter.isspace())


def wrapped(text, kind, wide):
    """The text as lines that fit. A word that is too long is broken."""
    lines = [""]
    for word in text.split(" "):
        longer = f"{lines[-1]} {word}" if lines[-1] else word
        if kind.getlength(longer) <= wide:
            lines[-1] = longer
            continue
        lines += [""] if lines[-1] else []
        for letter in word:
            if lines[-1] and kind.getlength(lines[-1] + letter) > wide:
                lines.append("")
            lines[-1] += letter
    return lines


def page(title, notes, rows):
    """Rows of (picture, caption) under a title and lines of notes. A note or caption is text, or (text, color)."""
    gap, line = 14, 22
    rows = [[(p, *(c if isinstance(c, tuple) else (c, INK))) for p, c in row] for row in rows]
    widths = [[max(p.width, round(font(14, text).getlength(text))) for p, text, _ in row] for row in rows]
    wide = max([700, *[sum(w) + gap * (len(w) - 1) for w in widths]])
    words = [(title, INK, 20)]
    for note in notes:
        text, color = note if isinstance(note, tuple) else (note, QUIET)
        words += [(piece, color, 15) for piece in wrapped(text, font(15, text), wide)]
    top = gap + 8 + line * len(words)
    tall = top + sum(max(p.height for p, *_ in row) + line + gap for row in rows)
    sheet = Image.new("RGB", (wide + 2 * gap, tall), PAPER)
    pen, views = ImageDraw.Draw(sheet), sheet.info.setdefault("views", [])
    for i, (text, color, size) in enumerate(words):
        pen.text((gap, gap + 16 + i * line + (4 if i else 0)), text, color, font(size, text), "ls")
    y = top
    for row, across in zip(rows, widths):
        x = gap
        for (picture, caption, color), width in zip(row, across):
            pen.text((x, y + 14), caption, color, font(14, caption), "ls")
            sheet.paste(picture, (x, y + line))
            views += [(x + left, y + line + top, *shows) for left, top, *shows in picture.info.get("views", ())]
            x += width + gap
        y += max(p.height for p, *_ in row) + line + gap
    return sheet


def legend(names, paint):
    """Every name after a square of its color, side by side."""
    kind, places, x, y, wide = font(14, "".join(names)), [], 0, 0, 1402
    for name in names:
        long = 20 + round(kind.getlength(name))
        if x and x + long > wide:
            x, y = 0, y + 22
        places.append((x, y))
        x += long + 18
    key = Image.new("RGB", (wide, y + 22), PAPER)
    pen = ImageDraw.Draw(key)
    for name, color, (x, y) in zip(names, paint, places):
        pen.rectangle([x, y + 3, x + 13, y + 16], color)
        pen.text((x + 20, y + 15), name, INK, kind, "ls")
    return key


def in_rows(things, count):
    return [things[i:i + count] for i in range(0, len(things), count)]


def length(meters, digits=3):
    size = abs(meters)
    value, unit = (meters, "m") if size >= 1 or not size else (meters * 100, "cm") if size >= 0.01 else (meters * 1000, "mm")
    whole, _, rest = f"{float(f'{value:.{digits}g}'):,.9f}".partition(".")
    return f"{whole}.{rest.rstrip('0')}".rstrip(".") + f" {unit}"


def command(doc, models="+"):
    """The options every tool shares."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", type=Path, nargs=models, metavar="MODEL.glb", help="several files are drawn together, in place")
    ap.add_argument("--out", type=Path, required=True, metavar="PICTURE.png")
    ap.add_argument("--only", nargs="+", default=[], metavar="PART", help="leave out every other part")
    return ap


def close_up(ap):
    """The options to show a small area of the model and to read places off the picture."""
    ap.add_argument("--ruler", action="store_true", help="draw a meter ruler on every view so you can read where to place brush strokes")
    ap.add_argument("--around", type=float, nargs=4, metavar=("X", "Y", "Z", "HEIGHT"),
                    help="show only the area around this point, this many meters tall")


def close(parts, around):
    """The point and height of a close-up, and how to say it."""
    *point, tall = around
    if not tall > 0:
        raise Unreadable("Height after --around must be greater than zero.")
    away = [np.abs(np.clip(point, p.points[p.faces].min(1), p.points[p.faces].max(1)) - point).max(1).min() for p in parts if len(p.faces)]
    if not min(away) <= tall / 2:
        raise Unreadable("No geometry found near that point.")
    return tuple(point), tall, f"Close-up around {' '.join(f'{x:g}' for x in point)}. "


def start(tool, ap):
    """Run a tool on its options and print what it says. A problem with a file ends in one plain sentence."""
    for stream in (sys.stdout, sys.stderr):  # Windows cannot pipe every name otherwise
        stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        print(tool(ap.parse_args()))
    except Unreadable as e:
        raise SystemExit(str(e)) from None


def spare(out, *paths):
    """Never save over a file the tool reads."""
    for path in paths:
        if path.exists() and out.exists() and path.samefile(out):
            raise Unreadable(f"--out would overwrite {path.name}. Choose a different output path.")


def run(tool, ap):
    """Run a tool that draws a picture."""
    def drawn(args):
        if args.out.suffix.lower() != ".png":
            raise Unreadable("Name the picture something.png.")
        spare(args.out, *args.models, *filter(None, [getattr(args, "reference", None)]))
        sheet, words, fine = tool(args, read(args.models, args.only))
        note = PngInfo()
        note.add_text("views", json.dumps(sheet.info.get("views", ()), default=float))
        if args.only:
            note.add_text("only", "yes")
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(args.out, pnginfo=note)
        except OSError as e:
            raise Unreadable(f"Could not save {args.out.name}: {e.strerror or e}.") from None
        print(words)
        raise SystemExit(0 if fine else 1)
    start(drawn, ap)
