"""Draw parts as plain clay from any camera, and arrange the pictures on one page.

Yaw 0 looks at the front. Yaw 90 looks at the model's own left side, 180 at its back.
Elevation is how far the camera is raised: 90 looks straight down.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from functools import lru_cache
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

from model import Unreadable, bounds, facing, read, spread, unit

PAPER, INK, QUIET, TROUBLE = "#f5f5f3", "#1f2428", "#6b7278", "#d92d20"
CLAY = np.array([186, 180, 172.0])
LIGHT, OTHER_LIGHT = np.array([(-0.45, 0.6, 0.66), (0.45, 0.6, 0.66)])  # over the viewer's left shoulder, and over the right one
SMOOTH = 2          # drawn this many times larger, then shrunk
AT_ONCE = 250_000  # pixels worked on together, to limit memory
REACH = 0.1          # how far around a place other clay can darken it, as a share of the picture's longer side
WAYS, STEPS = 6, 6   # how many ways each pixel looks for that clay, and how often along each
# The pixels of a 4 by 4 block in an order that keeps numbers close to each other apart
ORDER = sorted(product(range(4), repeat=2), key=lambda p: (0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5)[p[0] * 4 + p[1]])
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

    @property
    def away(self):
        """Meters from the point in the middle to the camera. Without perspective, so far that every line to it runs the same way."""
        return self.height / 2 / np.tan(np.radians(self.fov) / 2) if self.fov else 1e9

    def toward(self, places):
        """From these places to the camera, one meter long."""
        return unit(self.axes()[:, 2] * self.away + self.center - places)

    def project(self, points, size):
        """Pixels across, pixels down, and closeness, which is larger for nearer points."""
        q = (points - np.asarray(self.center)) @ self.axes()
        near = np.ones(len(q))
        if self.fov:
            if q[:, 2].max() > 0.98 * self.away:
                raise Unreadable("The camera is inside the model. Use a smaller field of view.")
            near = 1 / (1 - q[:, 2] / self.away)
        k = size[1] / self.height
        return np.column_stack([size[0] / 2 + q[:, 0] * near * k, size[1] / 2 - q[:, 1] * near * k, near if self.fov else q[:, 2]])

    def place(self, pixel, closeness, size):
        """The place that `project` puts there."""
        near, deep = (closeness, self.away * (1 - 1 / closeness)) if self.fov else (1, closeness)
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


def fragments(xyz, faces, size, back):
    """Yield the pixels each face covers, in batches: face row, pixel, and how close the face is there. Faces seen from behind are put `back` a little.

    Works along each face's own rows, so a long thin face costs no more than the pixels it fills.
    """
    # Most faces of fine clay lie outside the picture, or between two rows or columns of pixels, and cover none.
    use = np.ones(len(faces), bool)
    for line in np.ceil(np.clip(xyz[:, :2].T - 0.5, -1, np.reshape(size, (2, 1)))).astype("i4"):
        a, b, c = line[faces.T]
        use &= (a != b) | (b != c)
    use = np.flatnonzero(use)
    corners = xyz[faces[use]]
    double = twice_area(*corners.transpose(1, 0, 2))
    first = np.maximum(np.ceil(corners[..., 1].min(1) - 0.5), 0).astype(int)
    last = np.minimum(np.floor(corners[..., 1].max(1) - 0.5), size[1] - 1).astype(int)
    f, y = spread(np.where(double != 0, np.maximum(last - first + 1, 0), 0))
    y += first[f]
    slope, start = weights(corners, double, f, y)
    # Rounding could leave a pixel right between two faces out of both, so each reaches a billionth of a pixel past its sides.
    b, c = corners[:, [1, 2, 0]], corners[:, [2, 0, 1]]
    hair = 1e-9 * ((np.abs(b - c)[..., 0] + np.abs(b - c)[..., 1]) / np.where(double, np.abs(double), 1)[:, None])[f]
    with np.errstate(divide="ignore", invalid="ignore"):
        edge = -(start + hair) / slope
    low = np.where(slope > 0, edge, np.where((slope == 0) & (start < -hair), np.inf, -np.inf)).max(1)
    high = np.where(slope < 0, edge, np.inf).min(1)
    left = np.ceil(np.clip(low, 0, size[0] + 1) - 0.5).astype(int)
    right = np.floor(np.clip(high, -1, size[0]) - 0.5).astype(int)
    wide = np.maximum(right - left + 1, 0)
    slope, start = (np.einsum("ij,ij->i", v, corners[f, :, 2]) for v in (slope, start))
    start -= behind(corners, xyz)[f] * back
    for some in np.split(np.arange(len(f)), np.flatnonzero(np.diff(np.cumsum(wide) // AT_ONCE)) + 1):
        i, x = spread(wide[some])
        i = some[i]
        x += left[i]
        yield use[f[i]], y[i] * size[0] + x, slope[i] * (x + 0.5) + start[i]


def weights(corners, double, f, y):
    """The weight of each corner changes evenly along a row of pixels: slope * x + start. A pixel is inside where all three are positive."""
    b, c = corners[:, [1, 2, 0]], corners[:, [2, 0, 1]]
    slope = ((b - c)[..., 1] / np.where(double, double, 1)[:, None])[f]
    across = ((c - b)[..., 0] / np.where(double, double, 1)[:, None])[f]
    return slope, across * (y[:, None] + 0.5 - b[f, :, 1]) - slope * b[f, :, 0]


def seen(parts, camera, size, corner, zoom, shape):
    """What the camera sees at every pixel of an area `zoom` times larger that starts at `corner`: how close it is, -inf where there is nothing, and
    the number of the face, counted through all parts. Also gives where the points of every part fall."""
    near, face, before, spots = np.full(shape[0] * shape[1], -np.inf), np.zeros(shape[0] * shape[1], int), 0, []
    for part in parts:
        xyz = camera.project(part.points, size)
        xyz[:, :2] = (xyz[:, :2] - corner) * zoom
        spots.append(xyz)
        # Along an outline the face turned away is as near as the one in front, which must win.
        for f, pixel, depth in fragments(xyz, part.faces, shape, 1e-6 * camera.height):
            top = depth >= near[pixel]
            f, pixel, depth = f[top], pixel[top], depth[top]
            np.maximum.at(near, pixel, depth)
            top = depth == near[pixel]
            face[pixel[top]] = before + f[top]
        before += len(part.faces)
    return near, face, spots


def behind(corners, xyz):
    """Which of these faces are seen from behind. Rounding alone can turn a face that is exactly edge-on."""
    return twice_area(*corners.transpose(1, 0, 2)) > 1e-14 * np.abs(xyz[:, :2]).max() ** 2


def draw(parts, camera, size, crop=None, paint=None):
    """The clay on a clear background. Faces seen from behind are red.

    `size` is the whole picture. `crop` draws a piece of it larger: where the piece starts in the whole picture (left and top),
    how many times larger, and the width and height of the finished picture, after zooming. `paint` has a color for every part.
    """
    return draw_each(parts, camera, size, [(LIGHT, None)], crop, paint)[0]


def draw_each(parts, camera, size, looks, crop=None, paint=None):
    """The same picture in several looks: a light, and nothing or a `wear` that lays other colors over the clay. From places on the clay and the
    way it faces there, `wear` gives a color for each and how much of it shows."""
    left, top, zoom, w, h = crop or (0, 0, 1, *size)
    shows = [(*view, [p.path for p in parts], any(len(parts) < p.among for p in parts)) for view in shown((round(w), round(h)), (left, top, zoom), astuple(camera), size)]
    w, h, zoom = round(w * SMOOTH), round(h * SMOOTH), zoom * SMOOTH
    near, face, spots = seen(parts, camera, size, (left, top), zoom, (w, h))
    hit, axes, before = np.flatnonzero(near > -np.inf), camera.axes(), 0
    (row, column), face = np.divmod(hit, w), face[hit]
    normal, flat, places, tint = np.ones((4, len(hit), 3))
    back = np.zeros(len(hit), bool)
    for number, part in enumerate(parts):
        mine = np.flatnonzero((face >= before) & (face < before + len(part.faces)))
        rows = face[mine] - before
        corners = spots[number][part.faces[rows]]
        double, longest = twice_area(*corners.transpose(1, 0, 2)), np.hypot(*(corners - corners[:, [1, 2, 0]])[..., :2].transpose(2, 0, 1)).max(1)
        slope, start = weights(corners, double, slice(None), row[mine])
        weight = slope * (column[mine] + 0.5)[:, None] + start
        back[mine] = behind(corners, spots[number])
        normal[mine] = unit(np.einsum("ij,ijk->ik", weight, part.shading[rows]))
        # A sliver thinner than a pixel can face anywhere without a bump to see, so it counts as facing the way it is shaded.
        sliver = np.abs(double) < SMOOTH * longest
        flat[mine] = np.where(sliver[:, None], normal[mine], unit(facing(part.points, part.faces[rows])))
        if any(wear for _, wear in looks):
            places[mine] = np.einsum("ij,ijk->ik", weight, part.points[part.faces[rows]])
        if paint:
            tint[mine] = np.divide(ImageColor.getrgb(paint[number]), CLAY)
        before += len(part.faces)
    depth = (np.log(near[hit]) if camera.fov else near[hit]) * pixels_deep(camera, size, zoom / SMOOTH)
    light_in = (1 - covered_at(row, column, depth, flat @ axes, (h, w))[:, None]) ** 2
    pictures = []
    for light, wear in looks:
        over, much = wear(places, normal) if wear else (0, 0)
        color = np.zeros((w * h, 4))
        color[hit, :3] = np.where(back[:, None], (217, 45, 32), np.minimum(shade(normal @ axes, light) * tint, 255) * light_in * (1 - much) + over * much)
        color[hit, 3] = 255
        picture = Image.fromarray(color.reshape(h, w, 4).round().astype("u1"), "RGBA")
        pictures.append(picture.resize((round(w / SMOOTH), round(h / SMOOTH)), Image.Resampling.BOX))
        pictures[-1].info["views"] = shows
    return pictures


def draw_all(jobs):
    """`draw_each` with each of these lists of options, a few at a time so the computer stays usable."""
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda job: draw_each(*job), jobs))


def covered_at(row, column, depth, flat, shape):
    """How much the clay around them covers these pixels. It is worked out for one of the pixels that are shrunk into one. Beside an edge, the others
    take it from the neighbor that lies about as deep and faces about the same way, so from the same form."""
    one = (row % SMOOTH == 0) & (column % SMOOTH == 0)
    low, high = np.divide((row, column), SMOOTH).astype(int), np.ceil(np.divide((row, column), SMOOTH)).astype(int)
    small = [-(-n // SMOOTH) for n in shape]
    deep, faces = np.full(small, -np.inf), np.zeros((*small, 3))
    deep[tuple(low[:, one])], faces[tuple(low[:, one])] = depth[one], flat[one]
    covers = covered(deep, faces)

    def apart(some, at):
        """In pixels. Facing square to each other counts as 8."""
        return np.abs(depth[some] - deep[at]) + 8 * (1 - (flat[some] * faces[at]).sum(1))
    found, off = covers[tuple(low)], apart(slice(None), tuple(low))
    stray = np.flatnonzero(off > 2)
    for down, right in ((low, high), (high, low), (high, high)):
        at = np.minimum(down[0, stray], small[0] - 1), np.minimum(right[1, stray], small[1] - 1)
        far = apart(stray, at)
        better = far < off[stray]
        found[stray[better]], off[stray[better]] = covers[at][better], far[better]
    return found


def covered(deep, flat):
    """How much of the open space over each pixel the clay around it covers, from 0 on flat or bulging clay to 1 at the bottom of a deep hole.

    Looks `WAYS` ways from each pixel for whatever rises highest above the surface there. `deep` is how near the clay is, in pixels, and `flat` the
    way its faces point. Each pixel in a block of 4 by 4 looks other ways than its neighbors, and the end averages along the surface.
    """
    tall, wide = deep.shape
    reach = max(REACH * max(deep.shape), 4)
    edge, h, w = int(reach) + 4, -(-tall // 4) * 4, -(-wide // 4) * 4
    z = np.full((h + 2 * edge, w + 2 * edge), -1e6, "f4")
    z[edge:edge + tall, edge:edge + wide] = np.maximum(deep, -1e6)
    face = np.zeros((h, w, 3), "f4")
    face[:tall, :wide] = flat * (1, -1, 1)

    def rise(row, column, by, x, y):
        """How far the clay some pixels away rises above the surface here, and how far away it is, squared."""
        n = face[row::by, column::by]
        there, here = (z[edge + row + down:edge + h + down, edge + column + right:edge + w + right][::by, ::by][:n.shape[0], :n.shape[1]] for right, down in ((x, y), (0, 0)))
        up = there - here
        return n[..., 0] * x + n[..., 1] * y + n[..., 2] * up, x * x + y * y + up * up
    found = np.zeros((h, w), "f4")
    for number, (row, column) in enumerate(ORDER):
        for way in range(WAYS):
            turn, highest = 2 * np.pi * (way + number / 16) / WAYS, 0
            for step in range(STEPS):
                far = 1.5 * (reach / 1.5) ** ((step + number * 7 % 16 / 16) / STEPS)
                up, square = rise(row, column, 4, round(far * np.cos(turn)), round(far * np.sin(turn)))
                highest = np.maximum(highest, up / np.sqrt(square) * np.maximum(1 - square / (2 * reach) ** 2, 0))
            found[row::4, column::4] += highest ** 2 / WAYS
    padded, faces, alike = np.zeros_like(z), np.pad(face, ((edge, edge), (edge, edge), (0, 0))), {}
    for low in (-2, -1):
        padded[edge:edge + h, edge:edge + w], total, count = found, 0, 1e-6
        for y, x in product(range(low, low + 4), repeat=2):
            there = np.s_[edge + y:edge + h + y, edge + x:edge + w + x]
            if (y, x) not in alike:  # how much both lie on one surface and face the same way
                same = np.maximum(np.einsum("ijk,ijk->ij", face, faces[there]), 0)
                alike[y, x] = np.maximum(1 - np.abs(rise(0, 0, 1, x, y)[0]) / 2, 0) * np.square(np.square(same))
            total, count = total + alike[y, x] * padded[there], count + alike[y, x]
        found = total / count
    return found[:tall, :wide]


def shown(size, crop, camera=None, whole=None):
    """What a picture shows, kept in its file so a pixel of it can be found on the model, or without a camera in the reference. `whole` is the size of
    the whole picture, or for a reference that was turned back from its mirror image, how wide it is."""
    return [(0, 0, *size, crop, camera, whole)]


def pixels_deep(camera, size, zoom):
    """How many pixels one step of closeness is, in a picture this many times larger."""
    return size[1] / camera.height * zoom * (camera.away if camera.fov else 1)


def closeness(parts, camera, size, area, shape):
    """How near the model is at every pixel of an area, in pixels of that area. -inf where there is none."""
    zoom = shape[0] / (area[2] - area[0])
    return (seen(parts, camera, size, area[:2], zoom, shape)[0] * pixels_deep(camera, size, zoom)).reshape(shape[::-1])


def shade(n, light=LIGHT):
    """One soft light over the viewer's left shoulder, or over the right one, so the same form always reads the same."""
    bright = np.clip(n @ (light / np.linalg.norm(light)) * 0.5 + 0.5, 0, 1) ** 1.6
    return CLAY * (0.22 + 0.95 * bright[:, None])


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
    ap.add_argument("--only", nargs="+", default=[], metavar="PART", help="leave out every other part. Give a file, group or part, which means everything in it. If a name is in several places, put the names above it before it: GROUP/PART, FILE/GROUP or FILE/GROUP/PART")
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
    """Run a tool that draws a picture, or several, each with what to add to the name of its file."""
    def drawn(args):
        if args.out.suffix.lower() != ".png":
            raise Unreadable("Name the picture something.png.")
        spare(args.out, *args.models, *filter(None, [getattr(args, "reference", None)]))
        parts = read(args.models, args.only)
        sheets, words, fine = tool(args, parts)
        for page, sheet in [("", sheets)] if isinstance(sheets, Image.Image) else sheets:
            file, note = args.out.with_stem(args.out.stem + page), PngInfo()
            note.add_text("views", json.dumps(sheet.info.get("views", ()), default=float))
            try:
                file.parent.mkdir(parents=True, exist_ok=True)
                sheet.save(file, pnginfo=note)
            except OSError as e:
                raise Unreadable(f"Could not save {file.name}: {e.strerror or e}.") from None
        print(words)
        raise SystemExit(0 if fine else 1)
    start(drawn, ap)
