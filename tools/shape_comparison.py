"""Compare a model's relative proportions and outline curves with one or more reference pictures, at any size, turn or side.

python shape_comparison.py MODEL.glb --marks marks.json --yaw 90 --out shape.png [--elevation 10]

Use it when the pictures do not show one exact design, or when a curve looks off and a full overlay misses it. Mark the same
few points on the model and in each picture. The tool turns and scales everything until two chosen points match, then compares
relative distances and outline curves.

    {"points": {"nose": [0, 1.5, 0.3], "brow": [0, 1.62, 0.24], "crown": [0, 1.75, 0.1], "chin": [0, 1.4, 0.22]},
     "base": ["nose", "crown"],
     "outline": ["nose", "crown"],
     "pictures": [
       {"file": "one.png", "points": {"nose": [120, 560], "brow": [205, 370], "crown": [430, 160], "chin": [250, 720]}},
       {"file": "two.jpg", "points": {"nose": [900, 610], "brow": [815, 440], "crown": [610, 250]}, "mirror": true,
        "outline": [[900, 610], [880, 570], [850, 510], [820, 455], [812, 410], [790, 350], [740, 300], [680, 265], [610, 250]]}]}

  points    On the model, places in meters. In a picture, pixels from its top left corner. A picture can leave out a hidden
            point, except points used in "base" or "outline".
  base      Two points aligned across every picture. Every distance is shown as a share of the span between them. Pick two
            firm points far apart on the same solid form, away from any feature you doubt.
  pairs     Pairs of points to compare, like [["crown", "chin"]]. Leave out to compare every pair.
  outline   Points where the compared outline starts and ends. Add a point between them if it wraps the wrong way around.
            Start and end well past the curves you want to inspect. Leave out to compare distances only.
  pictures  "file" is looked for beside the marks file. "mirror" true flips a picture taken from the other side. "off" is the
            mark margin in pixels (defaults to 1% of the widest point span).
            A picture on a transparent background uses its own silhouette. For any other, trace solid form (not loose hair) in
            "outline": pixels in order, about 20 or more, closer together on tight curves.

Each curve angle is measured between two straight lines, drawn from the middle of the circle to where the outline leaves it on
each side (0° is a straight outline). Each circle spans one sixteenth of the outline on either side, and a matching curve up
to 2.5% further along is ignored. A dashed circle means a small camera tilt or spread among the pictures could explain it,
or that not every picture shows the place (named at the top of the page). Circles and distance bars are hints for where to
look, never a verdict; compare by eye against the pictures. Pose, lens and fur also shift outlines, a crease only a few pixels
wide can look sharper or softer than it is, and a camera more than 5° off can hide or invent a difference.
"""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from build_clay import known, numbers, opened
from cross_sections import COLORS
from model import Unreadable, bounds
from picture import INK, PAPER, QUIET, TROUBLE, Camera, closeness, command, draw, font, in_rows, mark, on_paper, page, run, spare
from reference_overlay import load

TILT = 5       # degrees the camera of a picture can be off
OFF = 0.01     # of the widest distance between the marks: how wrong each can be
FINE = 1000    # pixels across the area where the model's outline is found
STEPS = 400    # along the model's outline
SOFT = 8       # steps. Pixel stairs and the corners of a traced line are smoothed over this much
REACH = 25     # steps before and after a place that say how much the outline turns there
SLACK = 10     # steps along the outline that the same bend can lie elsewhere
LEAST = 8      # degrees. Smaller differences are not circled, as tracing alone can make them
MOST = 4       # circles
PIXELS = 150   # of outline in a picture. With fewer, pixel stairs alone can make circles
WIDE = 340


@dataclass
class Shape:
    """The marked points and the outline of the model from one camera, or of one picture. Places are across + down * 1j."""
    name: str
    points: dict
    off: float
    line: np.ndarray = None
    path: Path = None
    picture: Image.Image = None
    mirror: bool = False

    def onto(self, base, want):
        """Turn, scale and move it until its base lies on these two places. The rest of the tool only sees it like that."""
        a, b = (self.points[name] for name in base)
        self.turn = (want[1] - want[0]) / (b - a)
        self.move = want[0] - self.turn * a
        self.points = {name: self.turn * z + self.move for name, z in self.points.items()}
        self.off *= abs(self.turn)
        if self.line is not None:
            self.line = self.turn * self.line + self.move
        return self

    def share(self, pair, base):
        """The distance between two points as a share of the base, and the least and most it could be with every mark a little off."""
        far, whole = (abs(self.points[a] - self.points[b]) for a, b in (pair, base))
        return far / whole, max(far - 2 * self.off, 0) / (whole + 2 * self.off), (far + 2 * self.off) / max(whole - 2 * self.off, 1e-9)


@dataclass
class Bend:
    """A place where the model's outline bends further to one side than every picture. Its degrees are to that side, so below 0 is the other side."""
    at: complex
    model: float
    pictures: list  # the least first
    doubt: str      # what else could explain it
    shown: tuple = ()  # for every picture, whether it covers the place

    def words(self):
        if self.model < LEAST / 2:  # nearly straight, or bent like the pictures but less
            how, side = "Softer curve", -1
        else:
            how, side = "Sharper curve", 1
            if self.pictures[-1] <= -LEAST / 2:
                how, side = "Opposite curve", 0
        return f"{how}: model {degrees([self.model], side)}, picture{'s' if len(self.pictures) > 1 else ''} {degrees(self.pictures, side)}"


def degrees(bends, side):
    """The least to the most of these bends. Side is the one the words are about, 1 or -1. With 0 they already say that it is the other one."""
    low, high = sorted(round(v * side if side else abs(v)) for v in (min(bends), max(bends)))
    if high <= 0 > low:
        return degrees([-low, -high], 1) + " the other way"
    return f"{high}°" if low == high else f"{-low}° the other way to {high}°" if low < 0 else f"{low}° to {high}°"


# Reading the marks

def read_marks(path):
    marks = opened(path)
    if not isinstance(marks, dict) or not isinstance(marks.get("points"), dict) or not isinstance(marks.get("pictures"), list) or not marks["pictures"]:
        raise Unreadable('The marks need "points" on the model and a list of one or more "pictures".')
    known("The marks", marks, ["points", "base", "pairs", "outline", "pictures"])
    names = list(marks["points"])
    marks["points"] = {name: numbers(f'"{name}" on the model', at, 3) for name, at in marks["points"].items()}

    def chosen(what, value, least, most):
        if not isinstance(value, list) or not least <= len(value) <= most or not all(isinstance(v, str) for v in value) or len(set(value)) < len(value):
            raise Unreadable(f"{what} must be a list of {'two' if most == 2 else 'two or more'} different points.")
        for name in value:
            if name not in names:
                raise Unreadable(f"{what} names {name}, which is not a point on the model. Points: {', '.join(names)}.")
        return value
    marks["base"] = chosen('"base"', marks.get("base"), 2, 2)
    marks["outline"] = chosen('"outline"', marks["outline"], 2, 99) if "outline" in marks else []
    pairs = marks.get("pairs", [p for p in combinations(names, 2) if set(p) != set(marks["base"])])
    if not isinstance(pairs, list):
        raise Unreadable('"pairs" must be a list of pairs of points.')
    marks["pairs"] = [chosen(f"Pair {i}", list(p) if isinstance(p, tuple) else p, 2, 2) for i, p in enumerate(pairs, 1)]
    marks["pictures"] = [read_picture(path.parent, i, given, names, marks) for i, given in enumerate(marks["pictures"], 1)]
    return marks


def read_picture(folder, place, given, names, marks):
    if not isinstance(given, dict) or not isinstance(given.get("file"), str) or not isinstance(given.get("points"), dict):
        raise Unreadable(f'Picture {place} needs a "file" and its "points".')
    file = Path(given["file"])
    known(file.name, given, ["file", "points", "outline", "mirror", "off"])
    known(f'"points" of {file.name}', given["points"], names)
    for name in [*marks["base"], *marks["outline"]]:
        if name not in given["points"]:
            raise Unreadable(f"{file.name} needs {name}, as it is part of the base or the outline.")
    if given.get("mirror", False) not in (True, False):
        raise Unreadable(f'{file.name}: "mirror" must be true or false.')
    points = {name: complex(*numbers(f"{file.name}: {name}", at, 2)) for name, at in given["points"].items()}
    off = numbers(f'{file.name}: "off"', given["off"], least=0) if "off" in given else OFF * widest(points)
    shape, line, wanted = Shape(file.name, points, off, path=folder / file, picture=load(folder / file), mirror=given.get("mirror", False)), given.get("outline"), marks["outline"]
    if wanted and line is not None:
        if not isinstance(line, list) or len(line) < 3:
            raise Unreadable(f'{file.name}: "outline" needs three or more pixels.')
        line = np.array([complex(*numbers(f"{file.name}: outline pixel {i}", at, 2)) for i, at in enumerate(line, 1)])
        shape.line = between(line, [points[name] for name in wanted], traced=True)
    elif wanted:
        cover = np.asarray(shape.picture.getchannel("A")) / 255
        if cover.min() > 0.5:
            raise Unreadable(f'{file.name} has no transparent background. Trace its "outline" as a list of pixels from {wanted[0]} to {wanted[-1]}.')
        if cover.max() <= 0.5:
            raise Unreadable(f"{file.name} is empty.")
        line = shape.line = between(loop(cover, points[wanted[0]]), [points[name] for name in wanted])
        if min(line.real.min(), line.imag.min(), shape.picture.width - line.real.max(), shape.picture.height - line.imag.max()) < 0.6:
            raise Unreadable(f"{file.name} cuts the subject off between {wanted[0]} and {wanted[-1]}. Choose points before the cut.")
    if wanted:
        reaches(shape, wanted)
        if (long := np.abs(np.diff(shape.line)).sum()) < PIXELS:
            raise Unreadable(f'The outline in {file.name} is only {long:.0f} pixels long, too short to compare curves. Use a larger picture (at least {PIXELS} pixels along the outline), or leave out "outline".')
    if shape.mirror:
        shape.points = {name: z.conjugate() for name, z in points.items()}
        shape.line = None if shape.line is None else shape.line.conj()
    return shape


def apart(shape, base):
    long = abs(shape.points[base[0]] - shape.points[base[1]])
    if long < 1:
        raise Unreadable(f"{base[0]} and {base[1]} are at the same place in {shape.name}. Choose another base or angle.")
    return long


def widest(points):
    return max(abs(a - b) for a in points.values() for b in points.values())


def reaches(shape, wanted):
    """A mistake in the marks would look like a fault of the model."""
    for name, end in ((wanted[0], shape.line[0]), (wanted[-1], shape.line[-1])):
        if abs(end - shape.points[name]) > widest(shape.points) / 10 or len(shape.line) < 3:
            where = f"the outline of {shape.name}" if name == wanted[0] else f"the same outline as {wanted[0]} in {shape.name}"
            raise Unreadable(f"{name} is not on {where}. Move the point or trace the outline all the way to it.")


# Finding and comparing outlines

def loop(cover, start):
    """The closed line around what is solid, where the cover crosses a half, beginning at its place nearest to `start`."""
    cover = np.pad(np.asarray(cover, float), 1)
    solid, found = cover > 0.5, []
    for way in (1, 1j, -1, -1j):
        y, x = np.nonzero(solid & ~np.roll(solid, (-int(way.imag), -int(way.real)), (0, 1)))
        away = np.abs(x + 1j * y + way / 2 - start - 0.5 - 0.5j)
        found.append((away.min(), complex(x[away.argmin()], y[away.argmin()]), way))
    _, at, way = min(found, key=lambda f: f[0])
    first, line = (at, way), []
    while not line or (at, way) != first:  # keep the empty side on the same hand
        a, b = (cover[int(p.imag), int(p.real)] for p in (at, at + way))
        line.append(at + way * (a - 0.5) / (a - b) - 0.5 - 0.5j)
        side = way * 1j
        if not solid[int((at + side).imag), int((at + side).real)]:
            way = side
        elif not solid[int((at + side + way).imag), int((at + side + way).real)]:
            at += side
        else:
            at, way = at + side + way, -side
    return np.array(line)


def between(line, spots, traced=False):
    """The piece of a closed line from the first spot to the last: the way around that passes nearer to those in between.
    If both are as near, the shorter one, or for a traced line the one that does not jump from its last pixel to its first."""
    first, last = (np.abs(line - s).argmin() for s in (spots[0], spots[-1]))
    ways = [np.roll(line, -first)[:(last - first) % len(line) + 1], np.roll(line[::-1], first + 1)[:(first - last) % len(line) + 1]]
    jumps = first > last, first < last
    return min(zip(ways, jumps), key=lambda w: (sum(np.abs(w[0] - s).min() for s in spots[1:-1]), w[1] if traced else np.abs(np.diff(w[0])).sum()))[0]


def from_camera(parts, camera, marks):
    """The model as a shape. Its outline comes from an area around its points, which grows until the outline fits in.
    It is no finer than in the coarsest picture, as a deep crease looks sharper the finer it is."""
    size, wanted = (FINE, FINE), marks["outline"]
    xy = camera.project(np.array(list(marks["points"].values())), size)[:, :2]
    shape = Shape("the model", dict(zip(marks["points"], (xy @ [1, 1j]).tolist())), 0)
    shape.off = OFF * widest(shape.points)
    detail = min(apart(o, marks["base"]) for o in marks["pictures"]) / apart(shape, marks["base"])
    if not wanted:
        return shape
    spots = [shape.points[name] for name in wanted]
    ends = np.array([[z.real, z.imag] for z in spots])
    low, high = ends.min(0), ends.max(0)
    edge = (high - low).max() / 2
    if edge < 1:
        raise Unreadable("The outline points line up behind each other from this camera angle. Choose another angle.")
    while True:
        zoom = FINE / ((high - low).max() + 2 * edge)
        less = max(int(zoom / detail), 1)  # pixels drawn for each one that is used
        zoom = min(zoom, less * detail)
        corner, tall = complex(*(low - edge)), np.ceil((high - low + 2 * edge) * zoom).astype(int)
        seen = np.isfinite(closeness(parts, camera, size, (*(low - edge), *(high + edge)), tuple(tall)))
        wide, down = tall // less
        cover = seen[:down * less, :wide * less].reshape(down, less, wide, less).mean((1, 3))
        if (cover > 0.5).any():
            near = [(z - corner) * zoom / less for z in spots]
            line = less * between(loop(cover, near[0]), near)
            if min(line.real.min(), line.imag.min()) > 0 and line.real.max() < wide * less and line.imag.max() < down * less:
                shape.line = line / zoom + corner
                return shape
        elif edge > 4 * FINE:
            raise Unreadable("The marked points are far from the model.")
        edge *= 2


def even(line, step):
    """The same line with its points a step apart, and smooth."""
    along = np.r_[0, np.cumsum(np.abs(np.diff(line)))]
    line = np.interp(np.arange(0, along[-1], step), along, line)
    if len(line) <= 2 * REACH:
        raise Unreadable("One outline is far shorter than the model's. Confirm where it starts and ends.")
    hem = 3 * SOFT
    bell = np.exp(-(np.arange(-hem, hem + 1) / SOFT) ** 2 / 2)
    return np.convolve(np.r_[2 * line[0] - line[hem:0:-1], line, 2 * line[-1] - line[-2:-hem - 2:-1]], bell / bell.sum(), "valid")


def bends(line):
    """How many degrees the line turns at every point, to the right above 0 and to the left below. Not known at its ends."""
    turn = np.full(len(line), np.nan)
    turn[REACH:-REACH] = np.degrees(np.angle((line[2 * REACH:] - line[REACH:-REACH]) / (line[REACH:-REACH] - line[:-2 * REACH])))
    return turn


def beside(line, other):
    """For every point of a line, how another line bends at the place nearest to it, in the middle, and up to SLACK steps before and after."""
    ways = [np.gradient(x) for x in (line, other)]  # the far side of a thin form is near too, but runs the other way
    away = np.abs(line[:, None] - other) + REACH / 2 * np.abs(ways[0][:, None] - ways[1])
    return bends(other)[np.clip(away.argmin(1)[:, None] + np.arange(-SLACK, SLACK + 1), 0, len(other) - 1)]


def further(model, pictures, shown):
    """How many degrees further the model bends to the right than every picture, and to the left, at every place. The same bend can
    lie a little before or after on one of them. `shown` has the places each picture covers. Not known where none does."""
    found = []
    for side in (1, -1):
        here, there = side * model, np.where(shown[..., None], side * pictures, -np.inf)
        found.append(np.maximum(here[:, SLACK] - there.max((0, 2)), here.min(1) - there[..., SLACK].max(0)))
    return np.where(shown.any(0), found, np.nan)


def find_bends(views, others):
    """Where the model bends unlike every picture that covers the place, the largest difference first. Then whether another lies just
    beside those, and the share of the outline compared with any picture and with all. `views` has its line as it is, then with the camera a little off."""
    there, found, more = np.array([beside(views[0], o) for o in others]), [], False
    shown = np.isfinite(there).all(2)
    first, *tilted = (further(beside(views[0], v), there, shown) for v in views)
    score = np.nan_to_num(first)
    while score.max() >= LEAST:
        most = score.max()
        way, i = np.unravel_index(score.argmax(), score.shape)
        flat = np.flatnonzero(np.append(score[way, i:] < most - 0.01, True))[0]
        i += (flat - 1) // 2  # the middle of a flat top
        side, on = (1, -1)[way], shown[:, i]
        model, pictures = side * bends(views[0])[i], sorted(side * there[on, i, SLACK])
        left = min([most, *(np.nan_to_num(t[way, max(i - SLACK, 0):i + SLACK + 1]).max() for t in tilted)])
        doubts = [(left < most / 2, f"A camera {TILT}° off could explain it."), (pictures[-1] - pictures[0] >= model - pictures[-1], "The pictures differ just as much from each other."),
                  (not on.all(), f"Only {on.sum()} of {len(on)} pictures {'shows' if on.sum() == 1 else 'show'} this place.")]
        found.append(Bend(views[0][i], model, pictures, " ".join(words for so, words in doubts if so), tuple(on)))
        score[:, max(i - REACH, 0):i + REACH] = 0
        more |= score[:, max(i - 2 * REACH, 0):i + 2 * REACH].max() >= (most + LEAST) / 2  # a lone bump turns half as much the other way on both sides
        score[:, max(i - 2 * REACH, 0):i + 2 * REACH] = 0
    known = np.isfinite(first).all(0)
    return found, more, known.mean(), (known & shown.all(0)).mean()


# Drawing

def warped(shape, corner, zoom, size):
    """The area of a picture, once it is turned and scaled like its shape."""
    def back(z):
        z = (z / zoom + corner - shape.move) / shape.turn
        return z.conjugate() if shape.mirror else z
    zero = back(0)
    right, down = back(1) - zero, back(1j) - zero
    less = max(int(abs(right)), 1)  # shrinking averages, so fine lines stay
    return shape.picture.reduce(less).transform(size, Image.Transform.AFFINE, [v / less for v in (right.real, down.real, zero.real, right.imag, down.imag, zero.imag)],
                                                Image.Resampling.BICUBIC)


def lines(picture, shapes, corner, zoom, thick):
    """Draw outlines and points on a picture, each shape in its color."""
    big = Image.new("RGBA", (picture.width * 2, picture.height * 2))
    pen = ImageDraw.Draw(big)

    def at(z):
        z = (np.asarray(z) - corner) * zoom
        return np.stack([z.real, z.imag], -1)
    for color, shape in shapes:
        if shape.line is not None:
            pen.line([tuple(p) for p in at(shape.line) * 2], color, 2 * thick, "curve")
        for x, y in at(list(shape.points.values())) * 2:
            pen.ellipse([x - 9, y - 9, x + 9, y + 9], color, PAPER, 2)
    big = big.resize(picture.size, Image.Resampling.BOX)
    picture.paste(big, mask=big.getchannel("A"))
    return at


def labels(picture, points, places, half, found):
    """A numbered circle at the place of each bend, then the points' names on top. `points` has where each one is.
    A name stands to the right of its point, or to the left or lower where only that has room and is free of circles and other names."""
    names, busy = [], []
    for name, (x, y) in points.items():
        kind = font(14, name)
        long = kind.getlength(name)
        room, tries = picture.width - 4 - long, []
        for down in (max(y - 6, 16), min(y + 18, picture.height - 4)):
            for left in [left for left in (x + 9, x - 9 - long) if 4 <= left <= room] or [min(max(x + 9, 4), max(room, 4))]:
                along = [(left + t, down - 5) for t in np.linspace(0, long, int(long // 12) + 2)]
                free = all(np.hypot(*(place - spot)) > half + 16 for place in places for spot in along) and all(np.hypot(*np.subtract(spot, b)) > 14 for b in busy for spot in along)
                tries.append((not free, len(tries), left, down, along))
        *_, left, down, along = min(tries)
        names.append((name, kind, left, down))
        busy += [(x, y), *along]
    for place, (number, bend) in zip(places, found):
        ring(picture, number, place, half, bend.doubt, busy)
    for name, kind, x, y in names:
        ImageDraw.Draw(picture).text((x, y), name, INK, kind, "ls", stroke_width=3, stroke_fill=PAPER)


def ring(picture, number, at, half, doubt, busy):
    """The number stands at the first corner that is free of names and other numbers."""
    turn = np.exp(1j * np.linspace(0, 2 * np.pi, 49))
    mark(picture, at + half * np.stack([turn.real, turn.imag], 1), TROUBLE, dashed=bool(doubt))
    spots = np.clip(at + (half + 17) * 0.71 * np.array([(-1, -1), (1, -1), (-1, 1), (1, 1)]), (8, 10), np.subtract(picture.size, (8, 10)))
    free = [min([28, *[np.hypot(*(spot - b)) for b in busy]]) for spot in spots]
    x, y = spots[np.argmax(free)]
    busy.append((x, y))
    ImageDraw.Draw(picture).text((x, y), str(number), TROUBLE, font(20), "mm", stroke_width=3, stroke_fill=PAPER)


def distances(views, others, marks, wide, several):
    """A row for every pair: how much longer or shorter it is than halfway between the pictures. Also says each in words."""
    rows, said = [], []
    for pair in marks["pairs"]:
        there = [(COLORS[i % len(COLORS)], o.share(pair, marks["base"])) for i, o in enumerate(others) if set(pair) <= o.points.keys()]
        if not there:
            continue
        here = [v.share(pair, marks["base"]) for v in views]
        here = here[0][0], min(h[1] for h in here), max(h[2] for h in here)
        low, high = min(t[0] for _, t in there), max(t[0] for _, t in there)
        clear = "Longer" if here[1] > max(t[2] for _, t in there) else "Shorter" if here[2] < min(t[1] for _, t in there) else ""
        like = round(low, 2) <= round(here[0], 2) <= round(high, 2)
        verdict = f"{clear} than {'every' if several else 'the'} picture" if clear else ("In the pictures' range" if several else "Near the picture") if like else "Too close to tell"
        shares = f"model {here[0]:.0%}, picture{several} {low:.0%}" + (f" to {high:.0%}" if f"{low:.0%}" != f"{high:.0%}" else "")
        rows.append((" to ".join(pair), f"{verdict}: {shares}", bool(clear), np.log(np.maximum([(low + high) / 2, *here, *np.ravel([t for _, t in there])], 1e-3)), [INK, *[c for c, _ in there]]))
        said.append(f"{' to '.join(pair)}: {shares}. {verdict}.")
    if not rows:
        return None, []
    tall, half = 58, wide / 2 - 20
    sheet = Image.new("RGB", (wide, 34 + tall * len(rows)), PAPER)
    pen, reach = ImageDraw.Draw(sheet), np.clip(1.05 * max(np.abs(at - at[0]).max() for *_, at, _ in rows), 0.1, 1)
    pen.text((wide / 2, 14), f"< shorter      {'middle of the pictures' if several else 'the picture'}      longer >", QUIET, font(13), "mm")
    for i, (name, words, clear, at, paint) in enumerate(rows):
        y = 34 + tall * i
        pen.text((0, y + 14), name, INK, font(15, name), "ls")
        pen.text((wide, y + 14), words, TROUBLE if clear else QUIET, font(14), "rs")
        pen.line([(20, y + 34), (wide - 20, y + 34)], "#d5d8da", 1)
        pen.line([(wide / 2, y + 22), (wide / 2, y + 46)], "#d5d8da", 1)
        across = wide / 2 + half * np.clip((at[1:] - at[0]) / reach, -1, 1).reshape(-1, 3)
        for color, (x, low, high) in [*zip(paint, across)][::-1]:
            row = y + (40 if color == INK else 28)
            pen.line([(low, row), (high, row)], color, 2)
            pen.ellipse([x - 5, row - 5, x + 5, row + 5], color, PAPER)
    return sheet, said


def shape_comparison(args, parts):
    marks = read_marks(args.marks)
    base, others = marks["base"], marks["pictures"]
    spare(args.out, args.marks, *[o.path for o in others])
    low, high = bounds(parts)
    cameras = [Camera(args.yaw + a, args.elevation + b, tuple((low + high) / 2), 1.1 * np.linalg.norm(high - low))
               for a, b in ((0, 0), (-TILT, 0), (TILT, 0), (0, -TILT), (0, TILT))]
    views = [from_camera(parts, camera, marks) for camera in cameras]
    model = views[0]
    if marks["outline"]:
        reaches(model, marks["outline"])
    want = [model.points[name] for name in base]
    for shape in (*views, *others):
        shape.onto(base, want)

    found, every, turned = [], [], []
    if marks["outline"]:
        step = np.abs(np.diff(model.line)).sum() / STEPS
        for shape in (*views, *others):
            shape.line = even(shape.line, step)
        every, more, compared, whole = find_bends([v.line for v in views], [o.line for o in others])
        found = every[:MOST]
        sides = [((s.line - want[0]) / (want[1] - want[0])).imag.mean() for s in (model, *others)]  # how far to one side of the base, or the other
        turned = [f'{o.name} lies upside down on the model. Its "mirror" is wrong, two of its points are swapped, or its outline goes the other way around.' for o, side in zip(others, sides[1:])
                  if min(abs(side), abs(sides[0])) > 0.1 and side * sides[0] < 0]

    around = REACH * step if found else 0
    rings = [s.line[np.abs(s.line - b.at).argmin()] + around * way for b in found for s in (model, *others) for way in (1 + 1j, -1 - 1j)]
    seen = np.concatenate([rings, *[[*s.points.values(), *(s.line if s.line is not None else ())] for s in (model, *others)]])
    edge = 0.12 * max(np.ptp(seen.real), np.ptp(seen.imag))
    corner = complex(seen.real.min() - edge, seen.imag.min() - edge)
    span = np.array([np.ptp(seen.real), np.ptp(seen.imag)]) + 2 * edge
    colored = [(COLORS[i % len(COLORS)], o) for i, o in enumerate(others)]

    def frame(wide):
        zoom = wide / span.max()
        return zoom, tuple(int(v) for v in np.ceil(span * zoom))
    zoom, size = frame(WIDE)
    clay = on_paper(draw(parts, cameras[0], (FINE, FINE), (corner.real, corner.imag, zoom, *size)))
    tiles = [(clay, [(INK, model)], "Model")] + [(on_paper(warped(o, corner, zoom, size)), [(color, o)], (o.name + (", mirrored" if o.mirror else ""), color)) for color, o in colored]
    wide = 2 * WIDE + 14
    big, large = frame(wide)
    over = Image.new("RGB", large, "white")
    for n, (picture, shapes, scale) in enumerate([*((p, s, zoom) for p, s, _ in tiles), (over, [*colored, (INK, model)], big)]):
        at, shape = lines(picture, shapes, corner, scale, 2 if scale == zoom else 3), shapes[-1][1]
        here = [(i, b) for i, b in enumerate(found, 1) if not 0 < n <= len(others) or b.shown[n - 1]]
        places = [at(shape.line[np.abs(shape.line - b.at).argmin()]) for _, b in here]  # in a picture, the same place on its own outline
        labels(picture, {name: at(z) for name, z in shape.points.items()}, places, around * scale, here)
    several = "s" if len(others) > 1 else ""
    chart, said = distances(views, others, marks, wide, several)

    closer, told = [], []
    for i, bend in enumerate(found, 1):
        near = Image.new("RGB", (WIDE, WIDE), "white")
        half = max([2 * around, *[np.abs(o.line - bend.at).min() + around for o, on in zip(others, bend.shown) if on]])  # every outline that shows the place is in it
        at = lines(near, [*colored, (INK, model)], bend.at - half * (1 + 1j), WIDE / (2 * half), 4)
        labels(near, {}, [at(bend.at)], around * WIDE / (2 * half), [(i, bend)])
        text = f"{i}. {bend.words()}"
        closer.append((near, (text, TROUBLE)))
        place = np.asarray(cameras[0].center) + cameras[0].axes()[:, :2] @ [bend.at.real - FINE / 2, FINE / 2 - bend.at.imag] * cameras[0].height / FINE
        told.append(f"{text}, near {' '.join(f'{name} {way @ place:.3g}' for name, way in cameras[0].ruler())}. {bend.doubt}".rstrip())

    notes = [f"Turned and scaled until {base[0]} and {base[1]} match. Black is the model. Camera: {cameras[0].label}."]
    if marks["outline"]:
        them, fewer = f"{'every' if several else 'the'} picture", ""
        if compared - whole >= 0.05 or any(len(b.pictures) < len(others) for b in found):
            them, fewer = "every picture that shows the place", f" Only {whole:.0%} of the outline could be compared with every picture."
        beyond = " Look right beside a circle too: other differences sit too close to get their own." if more else ""
        if found:
            notes.append((f"Red circles are hints to inspect: the model's curve differs from {them} by at least {LEAST}°." + (f" Only the {MOST} clearest of {len(every)} are circled." if len(every) > MOST else "")
                          + beyond + fewer + "".join(f" {i} is dashed: {b.doubt[0].lower()}{b.doubt[1:]}" for i, b in enumerate(found, 1) if b.doubt), TROUBLE))
        elif compared:
            notes.append(f"No curve hints flagged along the {compared:.0%} of the outline compared: the model never clearly curves {LEAST}° further either way than {them}.{fewer}")
        if compared < 0.5:
            turned.append(f"{f'Only {compared:.0%}' if compared else 'None'} of the outline could be compared. Confirm the marks and where each outline starts and ends.")
    notes += [(text, TROUBLE) for text in turned]
    if said:
        notes.append(f"Distances are shares of {base[0]} to {base[1]} (if all drift the same way, that span is likely off). Bars show the margin for slight mark error, plus {TILT}° camera tilt on the model.")
    circled = f"{len(found) or 'no'}{f' of {len(every)}' if len(found) < len(every) else ''} {'place' if len(found) == 1 else 'places'} circled" + (f" along the {compared:.0%} of the outline compared.{beyond}{fewer}" if marks["outline"] else ", as no outline was given.")
    over, chart = (over, "Laid over each other"), [(chart, "Distances")] if chart else []
    rows = [[over, *closer[:2]], [*chart, *closer[2:]]] if closer else [[over, *chart]]
    rows = [*in_rows([(p, caption) for p, _, caption in tiles], 4), *filter(None, rows)]
    return page("Shape comparison", notes, rows), "\n".join([f"{args.out}: {circled}", *turned, *told, *said]), True


if __name__ == "__main__":
    ap = command(__doc__)
    ap.add_argument("--marks", type=Path, required=True, metavar="MARKS.json", help="JSON file listing points on the model and in each picture")
    ap.add_argument("--yaw", type=float, required=True, help="camera yaw in degrees (0 is front, 90 is the model's left side)")
    ap.add_argument("--elevation", type=float, default=0, help="camera elevation in degrees (default 0)")
    run(shape_comparison, ap)
