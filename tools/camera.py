"""Find the camera of a picture from points named on the model and in the picture, and from lines that run along the model's own directions."""
import json
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

from build_clay import known, numbers, opened
from model import Unreadable, bounds, listed, read, told_apart
from picture import SIDES, Camera, length, spare
from soft_clay import cast

WAYS = ["right to left", "bottom to top", "back to front"]  # of the model, along x, y and z
OFF = 0.01   # of the distance across the points: how far off a careful mark can be
SURE = 5     # degrees. A camera further off than this can hide or invent a difference
WIDEST = 80  # degrees of field of view, about the widest lens without a bent picture
NEAR = np.array(sorted(product(range(-3, 4), repeat=2), key=lambda p: p[0] ** 2 + p[1] ** 2))  # pixels around one, as a mark on an outline can just miss the clay


# Reading the points

def open_marks(path, twice=False):
    """What the marks file says. `twice` allows a picture that shows the subject from several sides, with marks for each."""
    marks = opened(path)
    if not isinstance(marks, dict) or not isinstance(marks.setdefault("points", {}), dict) or not isinstance(marks.get("pictures"), list) or not marks["pictures"]:
        raise Unreadable('The marks file needs a "pictures" list with one or more pictures, and "points" on the model unless it only uses "directions".')
    known("The marks file", marks, ["points", "off", "base", "pairs", "outline", "pictures"])
    files = set()
    for i, given in enumerate(marks["pictures"], 1):
        if not isinstance(given, dict) or not isinstance(given.get("file"), str) or not ("points" in given or "directions" in given) or not isinstance(given.setdefault("points", {}), dict):
            raise Unreadable(f'Picture {i} needs a "file" name and its "points" or "directions".')
        name, file = Path(given["file"]).name, (path.parent / given["file"]).resolve()
        known(name, given, ["file", "angle", "points", "directions", "outline", "mirror", "off"])
        known(f'"points" of {name}', given["points"], list(marks["points"]))
        if not isinstance(given.get("mirror", False), bool):
            raise Unreadable(f'{name}: "mirror" must be true or false.')
        if "angle" in given:
            given["angle"] = numbers(f'{name}: "angle"', given["angle"], 2, 3)
        ways = given.setdefault("directions", {})
        if not isinstance(ways, dict) or not all(isinstance(lines, list) and all(isinstance(line, list) and len(line) == 2 for line in lines) for lines in ways.values()):
            raise Unreadable(f'"directions" of {name} needs a list of lines for each direction, and two pixels for each line.')
        known(f'"directions" of {name}', ways, WAYS)
        if file in files and not twice:
            raise Unreadable(f"{path.name} lists {name} twice. Put the second set of marks in a marks file of its own.")
        files.add(file)
    return marks


def picture_names(files):
    """What to call each picture: its file name, with the folders that tell it from another file of that name, or a number when it is in the marks twice."""
    files, names = [f.resolve() for f in files], {}
    for name in {f.name for f in files}:
        alike = list(dict.fromkeys(f for f in files if f.name == name))
        folders = [f"{folder}/" for folder in told_apart([[f] for f in alike])] if len(alike) > 1 else [""]
        names |= {f: folder + name for f, folder in zip(alike, folders)}
    return [names[f] + f" ({files[:i].count(f) + 1})" * (files.count(f) > 1) for i, f in enumerate(files)]


def marks_of(args):
    """The marks file, and what it says about this picture. When every picture is asked for, `number` says which, as one file can be in there twice."""
    path, reference, number = args.marks, args.reference, getattr(args, "number", None)
    marks = open_marks(path, twice=number is not None)
    given = marks["pictures"][number] if number is not None else next((g for g in marks["pictures"] if (path.parent / g["file"]).resolve() == reference.resolve()), None)
    if not given:
        raise Unreadable(f"{path.name} has no marks for {reference.name}. Its pictures: {', '.join(g['file'] for g in marks['pictures'])}.")
    return marks, given


def read_point(what, at, folder, parts=None):
    """A place on the model, or without `parts` a pixel of a picture. Either can be a pixel on a sheet that shows it: [across, down, "sheet.png"]."""
    if not (isinstance(at, list) and len(at) == 3 and isinstance(at[2], str)):
        return numbers(what, at, 3 if parts else 2)
    pixel, sheet = numbers(what, at[:2], 2), folder / at[2]
    try:
        with Image.open(sheet) as picture:
            views, few = json.loads(picture.info["views"]), "only" in picture.info  # older sheets say it once for all views
    except KeyError:
        raise Unreadable(f"{sheet.name} has no saved camera data. Use a sheet saved directly by one of these tools.") from None
    except (OSError, SyntaxError, ValueError):
        raise Unreadable(f"Could not read the picture {sheet.name}.") from None
    for left, top, wide, tall, (*corner, zoom), camera, size, *shows in views:
        if 0 <= pixel[0] - left < wide and 0 <= pixel[1] - top < tall and bool(camera) == bool(parts):
            pixel = corner + (pixel - (left, top)) / zoom
            if parts and shows:  # another part can hide what the sheet shows
                parts = drawn(parts, *[*shows, few][:2], f"{what} was marked on {sheet.name}")
            elif size and not parts:  # a picture turned back from its mirror image
                pixel = (size, 0) + pixel * (-1, 1)
            places = seen_at(parts, Camera(*camera), size, pixel + NEAR / zoom) if parts else pixel[None]
            if (hit := np.isfinite(places).all(1)).any():
                return places[hit.argmax()]
    raise Unreadable(f"{what} misses {'the clay' if parts else 'the reference'} in {sheet.name}. Read pixels from the top-left corner of the whole sheet."
                     + f" If they are right, the clay has changed since {sheet.name} was made, or the sheet shows it turned. Mark this place on a new sheet, or take it out of the marks." * bool(parts))


def drawn(parts, paths, few, mark):
    """The parts a view on a sheet shows. `paths` lead to them, or on older sheets are only their names. `few` is whether it shows only some of the
    model's parts. When it shows the whole model, and that has other parts now, it is all of them."""
    paths = [(path,) if isinstance(path, str) else tuple(path) for path in paths]
    for end in [slice(-1, None)] if len(paths[0]) == 1 else [slice(None), slice(1, None)]:  # a file can have another name by now
        shown, there = (Counter(path[end] for path in some) for some in (paths, [p.path for p in parts]))
        gone = shown.keys() - there.keys()
        if not gone:
            break
    if gone and not few:
        return parts
    kept = [p for p in parts if p.path[end] in shown]
    places = Counter(path[end] for path in {p.path for p in kept})
    unclear = {path for path in shown if shown[path] < there[path] and (few or places[path] > 1)}
    if gone or unclear:
        raise Unreadable(f"{mark}, which shows {listed(sorted('/'.join(path) for path in gone or unclear))}. "
                         f"The model has {'no part of that name now, or the sheet is an older one' if gone else 'several parts of that name, and the sheet does not say which'}. Mark it on a new sheet.")
    return kept


def every_part(args, parts):
    """The marks lie on the whole model. --only decides just what is drawn."""
    return read(args.models) if getattr(args, "only", None) else parts


def read_pair(path, marks, given, parts, out, wide):
    """What the marks say about one picture: the places on the model by name, their pixels, and the way and two pixels of each line. Without a
    model, only the lines. The marks of a mirrored picture come turned back, as it is `wide` pixels wide."""
    folder, reference = path.parent, path.parent / given["file"]
    given = given if parts else {**given, "points": {}}
    lines = [(WAYS.index(way), ends) for way in WAYS for ends in given["directions"].get(way, [])]
    spare(out, path, reference, *[folder / at[-1] for at in [*marks["points"].values(), *given["points"].values(), *(at for _, ends in lines for at in ends)] if isinstance(at, list) and at and isinstance(at[-1], str)])

    def pixel(name, at):
        at = read_point(f"{reference.name}: {name}", at, folder)
        return (wide, 0) + at * (-1, 1) if given.get("mirror") else at
    return ({name: read_point(f'"{name}" on the model', marks["points"][name], folder, parts) for name in given["points"]},
            np.array([pixel(name, at) for name, at in given["points"].items()]).reshape(-1, 2), [(way, [pixel(WAYS[way], at) for at in ends]) for way, ends in lines])


def seen_at(parts, camera, size, pixels):
    """The places on the clay that a camera sees at these pixels. NaN where there is no clay."""
    corners = np.concatenate([camera.project(p.points, size)[p.faces] for p in parts])
    a, b, c = corners[..., :2].transpose(1, 0, 2)
    reach = (np.minimum(np.minimum(a, b), c) <= np.max(pixels, 0)) & (np.maximum(np.maximum(a, b), c) >= np.min(pixels, 0))
    corners = corners[reach[:, 0] & reach[:, 1]]
    high = [cast(corners, pixel)[0][:1] if len(corners) else () for pixel in pixels]
    return np.array([camera.place(pixel, near[0], size) if len(near) else np.full(3, np.nan) for pixel, near in zip(pixels, high)])


# Finding the camera

def aimed(camera, at):
    """The camera's right, up and toward, once it is turned to have this place in the middle. In perspective a place off to the side is seen from another side."""
    toward = camera.toward(at)
    up = np.cross(toward, camera.axes()[:, 0])
    return np.column_stack([np.cross(up, toward), up, toward]) / (np.linalg.norm(up), np.linalg.norm(up), 1)


def between(a, b, at=None):
    """Degrees from the side one camera sees this place from to another's, with their roll. Without a place, from the middle of each picture."""
    a, b = (aimed(c, c.center if at is None else at) for c in (a, b))
    return np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))


def side(camera, at):
    """The yaw and elevation this camera sees a place from."""
    toward = aimed(camera, at)[:, 2]
    return np.degrees([np.arctan2(toward[0], toward[2]), np.arcsin(np.clip(toward[1], -1, 1))]).round(1) + 0.0


def seen_from(yaw, elevation, roll):
    """In words, so a camera on the wrong side stands out."""
    straight = round(yaw / 90) * 90
    name = SIDES[(straight if abs(yaw - straight) <= 10 else int(yaw // 90) * 90 + 45) % 360].lower()
    height = f"{'slightly ' if abs(elevation) < 20 else 'far ' if abs(elevation) > 60 else ''}{'above' if elevation > 0 else 'below'}" if abs(elevation) >= 3 else "level with it"
    return f"the subject's {name}, {height}{', upside down' if abs((roll + 180) % 360 - 180) > 90 else ''}"


class Search:
    """Turns, moves and scales a camera until it sees places on the model at their pixels, and the model's own directions along the lines of the
    picture. Far misses count less than their square, so one wrong mark cannot pull it far. A camera here is seven numbers: yaw, elevation, roll,
    across, up, size, field of view. Two more can say how far the lens points beside the picture's middle, for a cropped picture. `lines` has a direction (0, 1 or 2 for x, y or z) and two pixels for each line."""
    def __init__(self, places, pixels, lines, size, held):
        self.places, self.pixels, self.size, self.held = places, pixels, size, held
        self.way, ends = np.array([way for way, _ in lines], int), np.array([ends for _, ends in lines], float).reshape(-1, 2, 2)
        self.step, self.halfway = np.diff(ends, axis=1)[:, 0] * (1, -1), (ends.mean(1) - np.divide(size, 2)) * (1, -1)
        self.long = np.linalg.norm(self.step, axis=1, keepdims=True)
        self.middle = places.mean(0) if len(places) else np.zeros(3)
        self.wide = max(np.linalg.norm(np.ptp(places, 0)), 1e-9) if len(places) else 1
        self.span = np.linalg.norm(np.ptp(pixels if len(places) else ends.reshape(-1, 2), 0))
        self.soft = max(OFF * self.span, 1)
        self.worth = np.array([2] * len(places) + [1] * len(lines))  # how many numbers each mark can settle
        self.free = np.array([v is None for v in held[:2]] + [False] + [len(places) > 0] * 3 + [False])

    def camera(self, x):
        turned = Camera(*x[:2], height=self.wide * np.exp(x[5]), roll=x[2], fov=x[6])
        return replace(turned, center=tuple(self.middle + turned.axes()[:, :2] @ x[3:5] * self.wide))

    def off(self, x):
        """How far the camera sees each place from its pixel, and then the ends of each line from where its direction would put them."""
        camera, beside = self.camera(x), np.r_[x[7:], 0, 0][:2] * self.span
        try:
            places = camera.project(self.places, self.size)[:, :2] + beside - self.pixels if len(self.places) else self.pixels
        except Unreadable:  # inside the model
            places = np.full(self.pixels.shape, 1e6)
        ways = camera.axes()[self.way]
        ways = ways[:, :2] + ways[:, 2:] * (self.halfway - beside * (1, -1)) * 2 * np.tan(np.radians(x[6]) / 2) / self.size[1]
        return np.concatenate([places, (ways / np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-9) * self.long - self.step) / 2 ** 0.5])

    def cost(self, off):
        return (np.sqrt(1 + (off ** 2).sum(-1) / self.soft ** 2) - 1).sum()

    def slope(self, x, free):
        """How every miss changes with each free number."""
        here = self.off(x)
        return np.stack([(self.off(x + step) - here) / 1e-5 for step in 1e-5 * np.eye(len(x))[free]], 2)

    def improve(self, x, free, steps, use=slice(None)):
        damp, off = 1e-2, self.off(x)[use]
        for _ in range(steps):
            weight = (1 + (off ** 2).sum(1) / self.soft ** 2) ** -0.25
            a, b = (self.slope(x, free)[use] * weight[:, None, None]).reshape(-1, free.sum()), (off * weight[:, None]).ravel()
            square, before = a.T @ a, self.cost(off)
            while damp < 1e8:
                new = x.copy()
                new[free] -= np.linalg.solve(square + np.diag(damp * np.diag(square) + 1e-12), a.T @ b)
                new[[1, 5, 6]] = np.clip(new[[1, 5, 6]], (-90, -9, 0), (90, 9, WIDEST))
                if self.cost(there := self.off(new)[use]) < before:
                    break
                damp *= 6
            else:
                break
            x, off, damp = new, there, max(damp / 10, 1e-9)  # two numbers can do the same, such as moving the lens and the camera without perspective
            if before - self.cost(off) < 1e-9 * before:
                break
        return x, self.cost(off)

    def everywhere(self, free):
        """The cameras that fit best near them, from all around the model, the best first."""
        yaw, elevation, roll, fov = self.held
        found, want = [], (self.pixels - self.pixels.mean(0)) @ [1, 1j] if len(self.places) else np.zeros(0)
        for y in range(0, 360, 45) if yaw is None else [yaw]:
            for e in (-50, 0, 50) if elevation is None else [elevation]:
                axes = Camera(y, e).axes()[:, :2] @ [1, -1j]
                flat = (self.places - self.middle) @ axes
                turn = np.degrees(np.angle(sum(np.vdot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9) for a, b in ((flat, want), (axes[self.way], self.step @ [1, -1j]))))) if free[2] else roll or 0
                pixels = np.linalg.norm(want) / max(np.linalg.norm(flat), 1e-9) if len(flat) else 1  # for each meter
                move = (np.divide(self.size, 2) - self.pixels.mean(0)) * (1, -1) / pixels / self.wide if len(flat) else (0, 0)
                found.append(self.improve(np.array([y, e, turn, *move, np.log(self.size[1] / pixels / self.wide) if len(flat) else 0, fov or 0], float), free, 6))
        return self.apart(self.improve(x, free, 40) for x in self.apart(found)[:6])

    def turn(self, a, b):
        return between(self.camera(a), self.camera(b), self.middle if len(self.places) else None)

    def apart(self, found):
        """The best camera, and every other one that looks from clearly elsewhere, the best first."""
        kept = []
        for x, _ in sorted(found, key=lambda f: f[1]):
            if all(self.turn(x, k) > 2 * SURE for k in kept):
                kept.append(x)
        return kept

    def spread(self, x, free, use=slice(None)):
        """How far off the marks are, squared, for as many numbers as are left to say so. A pixel is never more than chance."""
        return ((self.off(x)[use] ** 2).sum() + self.worth[use].sum() / 2) / max(self.worth[use].sum() - free.sum(), 1)

    def careful(self, x, free, use=slice(None)):
        """Whether careful marks could be this far off."""
        return self.spread(x, free, use) < (2 * self.soft) ** 2

    def doubt(self, x, free):
        """Degrees the camera can be off with careful marks. Lines know nothing of the clay, so when enough are left, their own misses say how careful
        they are."""
        slope, left = self.slope(x, free).reshape(-1, free.sum()), max(self.worth.sum() - free.sum(), 1)
        off = self.soft if len(self.places) else min(self.soft, 2 * (1 + 5 / left ** 2) * self.spread(x, free) ** 0.5)
        return off * np.sqrt(np.diag(np.linalg.inv(slope.T @ slope + 1e-9 * np.eye(free.sum())))[:free[:3].sum()].max(initial=0))

    def worse(self, found, free, x, more, extra=1):
        """Whether the marks clearly ask for the second camera. Every number more fits a little better, and much better by chance when few marks are
        left to say otherwise. So with 14 left, the squared misses have to be 1.7 times smaller, and with 3 left 14 times. That is also enough with
        fewer left when careful marks rule the first camera out."""
        left = max(self.worth.sum() - more.sum(), 1)
        chance = min(50 ** (2 / left * extra), np.inf if self.careful(found[0], free) else 14)
        return self.spread(found[0], free) * max(self.worth.sum() - free.sum(), 1) > self.spread(x, more) * left * chance

    def best(self):
        """The best camera, the others that look from elsewhere, and what was free to find them. It stands upright and has no perspective unless the
        marks clearly ask for it."""
        near = self.everywhere(self.free | (np.arange(7) == 2) & (self.held[2] is None))
        for roll, lens in product(*([False, True] if v is None else [False] for v in self.held[2:])):
            free = self.free | (np.arange(7) == 2) & roll | (np.arange(7) == 6) & lens
            if roll + lens and self.worth.sum() <= free.sum():
                continue
            keep = np.array([1, 1, roll or self.held[2] is not None, 1, 1, 1, 1])
            kept = self.apart(self.improve(x * keep + 25.0 * (np.arange(7) == 6) * lens, free, 60) for x in near)
            if not (roll or lens) or self.worse(*found, kept[0], free, free.sum() - found[1].sum()):
                found = kept, free
        return found


def settle(search, lines):
    """The best camera and the others, what was free to find them, which of roll and lens the marks asked for, and by how many degrees points and lines
    disagree. When they do, the camera follows the lines: they know nothing of the clay, so its faults cannot pull them."""
    found, free = search.best()
    if len(search.places) and len(set(search.way)) > 1:
        alone = Search(search.places[:0], search.pixels[:0], lines, search.size, search.held)
        (x, *_), used = alone.best()
        if alone.doubt(x, used) < SURE and alone.careful(x, used):
            points, apart = Search(search.places, search.pixels, [], search.size, (*search.held[:3], x[6])), 0
            if len(points.places) > 3:
                there, loose = points.best()
                apart = min(points.turn(t, np.r_[x[:3], t[3:6], x[6]]) for t in there)
                apart *= apart > max(SURE, 2 * points.doubt(there[0], loose))
            if apart or not search.careful(found[0], free):
                search = Search(search.places, search.pixels, lines, search.size, tuple(x[[0, 1, 2, 6]]))
                return search, search.best()[0], search.free, used, apart
    return search, found, free, free, None


def find_camera(parts, points, pixels, lines, size, held, close=None):
    """The camera, how well it fits, what may be wrong with the marks, how it was found, details to print, where it sees each mark, and the close-up to
    show when the points cover only a part. `points` are places on the model by name, `lines` the way and two pixels of each line, and `held` the yaw,
    elevation, roll and field of view set by hand, or None for each one to find. `close` is the pixel and height of a close-up set by hand. Without
    points only the angles and the lens mean something."""
    places, count = np.array(list(points.values())).reshape(-1, 3), [sum(w == way for w, _ in lines[:i]) + 1 for i, (way, _) in enumerate(lines)]
    names = [*points, *(f"{WAYS[way]} {i}" for (way, _), i in zip(lines, count))]
    marks = " and ".join(f"{len(some)} {kind}{'s' * (len(some) > 1)}" for some, kind in ((points, "point"), (lines, "line")) if len(some))
    if len(points) == 1 or (points or not lines) and 2 * len(points) + len(lines) < 5 + sum(v is None for v in held[:3]):
        raise Unreadable(f"Too few points to find a camera ({len(points)} given). Mark 8 or more points in this picture, spread across width, height and depth."
                         + ' If you know the side it is seen from, two are enough: add "angle": [yaw, elevation] to the picture.' * all(v is None for v in held))
    if not points and (len(lines) < 3 or len({way for way, _ in lines}) < 2):
        raise Unreadable("Too few lines to find a camera. Mark two or more lines along each of two or three directions.")
    search = Search(places, pixels, lines, size, held)
    line, broad, deep = np.linalg.svd(places - search.middle, full_matrices=False)[1] if points else (1, 1, 1)
    if search.span < 2 or line <= 1e-6 * np.abs(places).max(initial=0):
        raise Unreadable("All points sit at the same spot. Spread 8 or more points across width, height and depth.")
    search, (x, *others), free, used, follows = settle(search, lines)
    # Numbers a person can type. Only the place and size are fitted again.
    x[[0, 2]] = [v if h is not None else (v + 180) % 360 - 180 for v, h in zip(x[[0, 2]], (held[0], held[2]))]
    x[[0, 1, 2, 6]] = [v if h is not None else round(v, 1) + 0.0 for v, h in zip(x[[0, 1, 2, 6]], held)]
    if points:
        x, _ = search.improve(x, np.arange(7) // 3 == 1, 40)
    camera, off = search.camera(x), search.off(x)

    def average(off):
        return np.sqrt((off ** 2).sum(-1).mean())
    far, n, meter = np.linalg.norm(off, axis=1), len(points), camera.height / size[1]
    miss = average(off[:n] if points else off)
    ways = [" and ".join(f"{abs(v):.0f} {way[int(v > 0)]}" for v, way in zip(o, (("left", "right"), ("up", "down"))) if abs(v) >= 0.5) for o in off[:n]]
    poor = not search.careful(x, free) or follows is not None
    headline = (f"No clean camera match from {marks} (closest fit has an average miss of {miss:.1f} px" + (f", {miss / search.span:.1%} of the span across the points)." if points else ").")
                if poor else f"Camera matched from {marks}: average miss {miss:.1f} px" + (f" ({miss / search.span:.1%} of the span across the points)." if points else "."))
    if points:
        long, whole = np.ptp(pixels, 0).max(), np.concatenate([camera.project(p.points, size)[:, :2] for p in parts])
    part = bool(points) and long < np.ptp(whole, 0).max() / 2  # then its middle counts, or else the model's
    middle = search.middle if part else np.mean(bounds(parts), 0) if points else camera.center
    here = side(camera, middle)
    fine, wrong, about = [headline, f"Seen from {seen_from(*here, x[2])}."], [], []
    if worst := [i for i in np.argsort(-far, kind="stable")[:3] if far[i] >= 1]:
        fine.append(f"Largest miss{'es' * (len(worst) > 1)}: " + "; ".join(f"{names[i]} ({far[i]:.1f} px" + (f", ~{length(far[i] * meter, 2)}, {ways[i]}" if i < n else "") + ")" for i in worst) +
                    "." + " Inspect both the marks and the clay." * bool(points))
    if points:
        swapped = Search(places * (-1, 1, 1), pixels, [], size, held)
        behind = np.nansum((seen_at(parts, camera, size, pixels + off[:n]) - places) @ camera.axes()[:, 2] > 0.1 * search.wide)
        if behind > n / 2 or poor and average(swapped.off(swapped.best()[0][0])) < miss / 2:
            wrong.append('Left and right look swapped (the model\'s left sits on the right in a front view). If the picture is mirrored, add or remove "mirror": true.')
    turned, many = [], not points and search.doubt(x, free) > SURE
    for way in sorted({way for way, _ in lines}) if not many else ():
        other = Search(places, pixels, [(w, ends[::-1] if w == way else ends) for w, ends in lines], size, held)
        (y, *_), loose = other.best()
        if other.careful(y, loose) and 4 * other.spread(y, loose) < search.spread(x, used):
            turned.append((average(other.off(y)), f'"{WAYS[way]}" if the picture shows {seen_from(*side(other.camera(y), middle), y[2])}'))
    if turned:  # turning another direction round is the same as walking to the other side, so only the picture can tell which one it is
        less = min(turned)[0]
        likely = [text for miss, text in turned if miss < 1.5 * less + 0.5]
        likely = [text for text in likely if "upside" not in text] or likely
        wrong.append(f"One direction looks given the wrong way round: with its two pixels swapped, the average miss is {less:.1f} px instead of {average(off):.1f} px. Swap {', or '.join(likely)}.")

    def without(x, use):
        """For each of these marks, the best camera that leaves it out, how well that fits, and which marks it used."""
        rests = [(i, use & (np.arange(len(names)) != i)) for i in np.flatnonzero(use)]
        return [(*min((search.improve(start, free, 40, rest) for start in (x, *others[:1])), key=lambda t: t[1]), i, rest) for i, rest in rests]
    every, steady = np.ones(len(names), bool), ""
    if not (points and lines) and search.worth.sum() - free.sum() < (4 if points else 2 - used[6]):
        wrong.append(f"Camera is unreliable: with only {marks}, a bad mark {'or a fault in the clay will go unseen. Mark 8 or more points.' if points else 'will go unseen. Mark two or more lines along each direction.'}")
    else:
        tries, stand = without(x, every), []
        turns = [search.turn(x, t[0]) for t in tries]
        most = np.argmax(turns)
        if poor and not wrong:
            y, use = x, every
            while not search.careful(y, free, use) and len(stand) < len(names) // 3:
                y, _, i, use = min(tries, key=lambda t: t[1])
                stand.append(names[i])
                tries = without(y, use)
            stand = f"Without {' and '.join(filter(None, [', '.join(stand[:-1]), *stand[-1:]]))}, the rest fit." if stand and search.careful(y, free, use) else "The misses are spread across many marks." if stand else ""
            reason = ("Inspect the marks first. If they are right, a part is posed, the clay differs from the picture (from another animal or design it always does), or the picture is cropped or not drawn from one true camera."
                      if points else "Inspect the marks first. If they are right, the edges are not truly parallel on the subject, or the picture is cropped or not drawn from one true camera.")
            wrong.append(" ".join(filter(None, [
                f"Points and lines disagree{f' by {follows:.0f}°' if follows else ''}, so the camera follows the lines." if follows is not None else
                "The camera set by hand does not fit these marks." if any(v is not None for v in held) else f"No single camera explains these {'marks' if points and lines else 'points' if points else 'lines'}.",
                stand, reason,
                'If the picture has straight edges, add them under "directions" in the marks file to find the camera without relying on the clay.' if points and not lines else ""])))
        if turns[most] > SURE and not wrong:
            wrong.append(f"Camera is unreliable: leaving out {names[most]} shifts it by {turns[most]:.0f}°. Do not rely on small differences yet; fix the marks or add points spread across width, height and depth.")
        elif turns[most] >= 1.5:
            steady = f"Leaving out any one mark shifts the camera by at most {turns[most]:.0f}° (most for {names[most]})."
    said = {True: [], False: []}
    for name, i, h in (("roll", 2, held[2]), ("perspective", 6, held[3])):
        if h is None:
            said[bool(used[i])].append(name)
    if said[True]:
        about.append(f"{' and '.join(said[True]).capitalize()} {'were' if len(said[True]) > 1 else 'was'} fitted from the marks.")
    if said[False]:
        kept = "the camera stays upright with no perspective" if len(said[False]) > 1 else "the camera stays upright" if said[False][0] == "roll" else "no perspective is used"
        about.append(f"The marks do not clearly show {' or '.join(said[False])}, so {kept}.")
    if points and lines and follows is None:
        alone, some = Search(search.places[:0], search.pixels[:0], lines, size, held), Search(places, pixels, [], size, held)
        shift = search.turn(x, some.best()[0][0])
        if shift < 1 and alone.doubt(x, used & (np.arange(7) // 3 != 1)) > SURE:
            about.append(f"The direction lines add nothing here: without them the camera turns by only {shift:.1f}°.")
    if not used[6] and follows is None and free[:2].any():
        lenses = [(x[6], x)]
        for some in ((0,), (45, 30, 15)):  # none, and the widest that fits
            tries = (search.improve(np.r_[x[:6], lens], free, 60)[0] for lens in some if lens != x[6])
            lenses += [(y[6], y) for y in tries if not search.worse([y], free, x, free)][:1]
        turn = max(search.turn(x, y) for _, y in lenses)
        if turn >= 1:
            yaws = ", ".join(f"{side(search.camera(y), middle)[0]:g} {f'at {lens:g}°' if lens else 'with no perspective'}" for lens, y in sorted(lenses, key=lambda t: t[0]))
            text = f"ther fields of view fit about as well and turn the camera by up to {turn:.0f}° (yaw {yaws})."
            if turn > SURE and not poor:
                wrong.append(f"Camera is unreliable: o{text} Mark places farther apart, or {'pass --fov if you know the field of view' if held[3] is None else 'keep --fov only if you know it is right'}.")
            else:
                about.append(f"O{text}")

    if follows is None and held[3] != 0 and not wrong and search.worth.sum() > free.sum() + 3:
        # In a cropped photo the lens points beside the middle. A clay with other proportions can look the same, so the camera is not changed for it.
        loose = np.r_[free[:6], held[3] is None, True, True]
        y = min((search.improve(np.r_[x[:6], held[3] or lens, 0, 0], loose, 80) for lens in (20, 45)), key=lambda t: t[1])[0]
        less = average(search.off(y)[:n] if points else search.off(y))
        if less < miss / 2 and search.worse([x], free, y, loose, 3):
            wrong.append(f"The photo looks cropped, which bends the camera: with the lens pointing beside the picture's middle, the average miss is {less:.1f} px instead of {miss:.1f} px. "
                         f"Use the uncropped photo. If it is whole, make sure the pixels are in the file's own size, and {'compare the proportions of the clay' if points else 'inspect the lines'}.")

    other = next((search.camera(o) for o in others if average(search.off(o)) < 1.3 * average(off) + 0.003 * search.span), None)
    if other:
        wrong.append(f"Camera is unreliable: another angle (--yaw {(other.yaw + 180) % 360 - 180:.0f} --elevation {other.elevation:.0f}) fits nearly as well. Pass the angle matching the picture, or add a point farther forward or back.")
    if free[:2].any() and (why := f"the marked points span only {search.span:.0f} px; use a larger picture." if search.span < 60 else
                           f"these lines fit many different angles; {'mark longer lines, farther apart' if len(set(search.way)) > 2 else 'add lines along the third direction'}." if many else
                           "the marked points lie nearly in one straight line; add points off to the sides." if broad < 0.1 * line else
                           "the marked points lie nearly in one flat plane; add points farther forward or back." if deep < 0.1 * line else ""):
        wrong.append(f"Camera is unreliable: {why}")

    around, show, tall = None, middle, None
    if points:
        if part:
            around, tall = np.round([*(pixels.min(0) + pixels.max(0)) / 2, 1.6 * long]).tolist(), 1.5 * search.span * meter
            about.append("Marked points cover only one part, so this camera match holds only for that part.")
        if close:  # as deep as the marks
            show, tall = camera.place(close[:2], camera.project(search.middle[None], size)[0, 2], size), close[2] * meter
            here = side(camera, show)
    if steady and not wrong:
        about.insert(0, steady)
    more = [f"Camera: --yaw {x[0]:g} --elevation {x[1]:g} --roll {x[2]:g} --fov {x[6]:g}. Pass these with --marks to keep this camera after editing the clay.",
            f"This side in turnaround_sheet.py: --angle {here[0]:g} {here[1]:g}" +
            (" --around " + " ".join(f"{v:.{max(5 - int(np.floor(np.log10(search.wide))), 0)}f}" for v in [*show, tall]) if tall else "") +
            (". (Not the camera's own yaw: in perspective, a place away from the picture's middle is seen from another side.)" if np.linalg.norm(aimed(camera, show)[:, 2] - camera.axes()[:, 2]) > 0.01 else "")]
    ends = [(np.array(ends), np.mean(ends, 0) + np.outer((-0.5, 0.5), np.diff(ends, axis=0)[0] + o * (2 ** 0.5, -2 ** 0.5))) for (_, ends), o in zip(lines, off[n:])]
    return dict(camera=camera, fitted=" ".join(fine), wrong=wrong, about=" ".join(about), more=more, around=around,
                marks=dict(zip(points, np.stack([pixels, pixels + off[:n]], 1))), directions=dict(zip(names[n:], ends)))
