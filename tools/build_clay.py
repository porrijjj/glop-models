"""Make plain clay from a short list of shapes.

python build_clay.py SOURCE.json --out MODEL.glb
python build_clay.py SOURCE.json --only Seat --out SEAT.glb

This is one way to make a Blockout, never the only one. Inspect the model with the other tools, change
a few numbers and run it again. The same source always gives the same file.

    {"grain": 0.01,
     "parts": {
       "Seat": [
         {"name": "cushion", "box": [0.5, 0.12, 0.5], "at": [0, 0.45, 0], "round": 0.05, "blend": 0.02},
         {"name": "arm", "limb": [[0.24, 0.5, -0.2, 0.09], [0.26, 0.6, 0, 0.08], [0.24, 0.5, 0.2, 0.09]],
          "blend": 0.04, "mirror": true}],
       "Legs": [
         {"name": "front leg", "lathe": [[0, 0], [0.015, 0], [0.025, 0.4], [0, 0.4]], "at": [0.2, 0, 0.2], "mirror": true},
         {"name": "back leg", "box": [0.04, 0.4, 0.04], "at": [0.2, 0.2, -0.2], "mirror": true}]}}

Numbers are meters. Y is up, the front faces +Z and the model's own left is +X. Every size is measured all
the way across, never from the middle. To write pixels measured on a reference, add "unit": the meters one
pixel stands for. It applies to every length in the file, including "grain".

Each part has a name and a list of shapes. Parts stay separate and never blend. Use --only to save a part in
its own file. Each shape has a name and one of these:

  limb      Rows of [x, y, z, size] or [x, y, z, wide, tall, deep]. Every row is a ball at that place, and
            the clay stretches smoothly from one to the next. wide, tall and deep always run along x, y
            and z, however the limb bends, so moving a row never tilts it. The ends stick out by half a
            ball. A row that fits inside the ball before or after it changes nothing.
  ball      size, or [wide, tall, deep].
  box       size, or [wide, tall, deep]. "round" is the radius of its edges.
  outline   Three or more points in order around a flat shape, centered across "thick". "facing" says how
            it was traced: "front" (default) for [x, y], "left" for [z, y] or "top" for [x, z]. "round"
            is the radius of its corners; its rims stay sharp.
  lathe     Three or more points around half of an upright cut, [distance from Y, height], spun around Y.
            Put the ends at distance 0 for a solid center. "sides" defaults to 48; lower numbers like 6
            or 8 give flat sides, with a corner pointing to the model's left.

Any shape can also have:

  at        Where its middle goes, or where [0, 0, 0] of its points goes. Leave out for [0, 0, 0].
  turn      [x, y, z] degrees, applied in that order about "at". Around x its top tips to the front, around
            y its front swings to the model's left, around z its top tips to the model's right.
  mirror    true adds a mirrored copy across x = 0, after "at" and "turn". The two never blend with each
            other.
  cut       true removes the shape from everything above it in the part.

Limbs and balls are soft, and so is a box with "blend" above 0. Soft shapes melt into the soft shapes above
them. Everything else is hard, with exact flat faces and crisp joins. Soft shapes have two more numbers:

  blend     How wide the melted join is. Leave it out for a crease; below about 3 grains the join looks
            ragged. It also softens soft cuts, and cannot reach across a hard shape, so list soft
            shapes first. A gap narrower than half of it closes, and a film that thin melts away. To keep a
            tail off a leg, make only the end that joins with a wide blend, and the rest as another limb with
            a small one.
  square    0 (default) is fully round and 1 is nearly a box. For limbs and balls.

"grain" is how fine soft clay is. Start near 1/150 of the model's longest side. Half the grain makes four
times as many triangles. Soft shapes must be 3 grains thick or more, and so must walls left by a cut using
or sitting above "blend". For a thinner wall, cut without "blend" below every shape that uses it. Leave gaps of
3 grains or more between soft shapes too, as narrower ones can close. Give one number for all parts, or one per
soft part like {"Body": 0.01, "Ears": 0.004}. Parts with only hard shapes need none.
"""
import argparse
import json
import struct
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, FillRule, JoinType, Manifold, Mesh, Mesh64

from creases import normals_to_write
from model import Part, Unreadable, known_parts
from picture import length
from surface import surface

EVERY = {"at": [0, 0, 0], "turn": [0, 0, 0], "mirror": False, "cut": False}
KINDS = {"limb": {"blend": 0, "square": 0}, "ball": {"blend": 0, "square": 0}, "box": {"blend": 0, "round": 0},
         "outline": {"thick": None, "facing": "front", "round": 0}, "lathe": {"sides": 48}}
LENGTHS = {"points", "at", "blend", "round", "thick"}
FACING = {"front": np.eye(3), "left": np.eye(3)[[2, 1, 0]], "top": np.eye(3)[[0, 2, 1]]}  # columns: across, up and through the picture
CLAY = {"name": "Clay", "pbrMetallicRoughness": {"baseColorFactor": [0.6, 0.6, 0.6, 1], "metallicFactor": 0, "roughnessFactor": 0.9}}
THIN = 3                # grains. Anything thinner can fall between the points and break up
WALL = 2                # grains. The same for a wall that a cut leaves
STEADY = 1 / 3          # of the distance moved along a wall. Its thickness changes less than that, and faster toward an edge
EDGE = 6                # grains. An edge may be too thin for the grain this far in
MOST = 60_000_000       # points in one part, to limit memory
FAR = 1e6               # no clay anywhere near
ARC = 24                # flat sides around a full circle of a rounded edge
MISSES = "{} does not touch any clay above it, so it cuts nothing. Move it to overlap the clay, place it lower in the part, or remove it."
CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
EDGES = [(a, b) for a in range(8) for b in range(a, 8) if np.abs(CORNERS[a] - CORNERS[b]).sum() == 1]


# Reading the source

def load(path, only=()):
    """The parts in a source file: {name: (grain, shapes)}, in meters. `only` keeps the parts with those names, and never reads the rest."""
    source = opened(path)
    if not isinstance(source, dict) or not isinstance(source.get("parts"), dict) or not source["parts"]:
        raise Unreadable('The source needs "parts", with at least one named part holding a list of shapes.')
    known("The source", source, ["unit", "grain", "parts"])
    known_parts(only, source["parts"])
    unit, grains, parts = numbers('"unit"', source.get("unit", 1), above=0), source.get("grain"), {}
    if not isinstance(grains, dict):
        grains = {} if grains is None else dict.fromkeys(source["parts"], grains)
    known('"grain"', grains, source["parts"])
    for part in [name for name in source["parts"] if not only or name in only]:
        shapes = source["parts"][part]
        if not isinstance(shapes, list) or not shapes:
            raise Unreadable(f"{part} needs a list of one or more shapes. Add a shape or remove the part.")
        grain = numbers(f'{part}: "grain"', grains[part], above=0) if part in grains else None
        shapes = [read_shape(part, i, s, grain) for i, s in enumerate(shapes, 1)]
        for i, s in enumerate(shapes):
            if s["name"] in [other["name"] for other in shapes[:i]]:
                raise Unreadable(f'{part} has two shapes named "{s["name"]}". Rename one.')
            s.update({key: s[key] * unit for key in LENGTHS & s.keys()})
        parts[part] = grain and grain * unit, shapes
    return parts


def opened(path):
    """What a source file says, before any of it is checked."""
    try:
        return json.loads(path.read_text("utf-8-sig"), object_pairs_hook=once)
    except (OSError, UnicodeDecodeError) as e:
        raise Unreadable(f"Could not read {path.name}: {getattr(e, 'strerror', None) or 'it is not a text file'}.") from None
    except json.JSONDecodeError as e:
        raise Unreadable(f"{path.name} is not valid JSON at line {e.lineno}: {e.msg}.") from None


def once(pairs):
    names = [name for name, _ in pairs]
    for name in names:
        if names.count(name) > 1:
            raise Unreadable(f'"{name}" is written twice in the same place. Rename or remove one.')
        if not name.strip():
            raise Unreadable("Every part needs a name.")
    return dict(pairs)


def known(where, given, can):
    for key in given:
        if key not in can:
            raise Unreadable(f'{where} cannot have "{key}". It can have {", ".join(can)}.')


def numbers(what, value, *counts, above=-FAR, least=-FAR, most=FAR):
    """The value, once it is sure to be one number, or a list with one of these counts of them."""
    values = value if counts and isinstance(value, list) else [value]
    if len(values) not in (counts or (1,)) or not all(type(v) in (int, float) and above < v and least <= v <= most for v in values):
        limits = [f", {word} {limit:g}" for word, limit in (("above", above), ("at least", least), ("at most", most)) if abs(limit) < FAR]
        raise Unreadable(f"{what} must be {' or '.join(map(str, counts)) + ' numbers' if counts else 'a number'}{''.join(limits)}.")
    return np.array(values, float) if counts else value


def read_shape(part, place, given, grain):
    """A shape with everything filled in. "points" holds the numbers given for its kind."""
    if not isinstance(given, dict) or not isinstance(given.get("name"), str) or not given["name"].strip():
        raise Unreadable(f'{part}: shape {place} needs a "name".')
    where = f"{part}, {given['name']}"
    kinds = [k for k in KINDS if k in given]
    if len(kinds) != 1:
        raise Unreadable(f"{where} must have exactly one of {', '.join(KINDS)}.")
    kind, raw = kinds[0], given[kinds[0]]
    known(where, given, ["name", kind, *KINDS[kind], *EVERY])
    s = {**EVERY, **KINDS[kind], **given, "kind": kind, "part": part, "where": where}
    if kind in ("ball", "box"):
        points = sizes = np.ones((1, 3)) * numbers(f"{where}: the {kind}", raw, 1, 3, above=0)
    else:
        row, least, counts = ("row", 2, (4, 6)) if kind == "limb" else ("point", 3, (2,))
        if not isinstance(raw, list) or len(raw) < least:
            raise Unreadable(f"{where}: the {kind} needs {least} {row}s or more.")
        points = [numbers(f"{where}: {row} {i}", r, *counts) for i, r in enumerate(raw, 1)]
        if kind == "limb":
            points = [np.r_[r[:3], np.ones(3) * numbers(f"{where}: the size in row {i}", r[3:].tolist(), 1, 3, above=0)] for i, r in enumerate(points, 1)]
            sizes = np.array(points)[:, 3:]
            for i, (a, b) in enumerate(pairwise(points), 1):
                if (a[:3] == b[:3]).all():
                    raise Unreadable(f"{where}: rows {i} and {i + 1} are at the same place. Move or remove one.")
    s["points"] = np.array(points)
    limits = {"at": (3,), "turn": (3,), "blend": {"least": 0}, "square": {"least": 0, "most": 1}, "thick": {"above": 0}, "sides": {"least": 3, "most": 360},
              "round": {"least": 0, "most": s["points"].min() / 2 if kind == "box" else FAR}}
    for key in limits.keys() & s.keys():
        most = limits[key]
        s[key] = numbers(f'{where}: "{key}"', s[key], *most) if isinstance(most, tuple) else numbers(f'{where}: "{key}"', s[key], **most)
    for key, can in (("mirror", (True, False)), ("cut", (True, False)), ("facing", tuple(FACING)), ("sides", range(3, 361))):
        if key in s and s[key] not in can:
            raise Unreadable(f'{where}: "{key}" must be {"a whole number" if key == "sides" else " or ".join(map(json.dumps, can))}.')
    if kind == "lathe" and s["points"][:, 0].min() < 0:
        raise Unreadable(f"{where}: point {s['points'][:, 0].argmin() + 1} has a negative distance from the axis. The first number must be 0 or more.")
    s["soft"] = kind in ("limb", "ball") or s.get("blend", 0) > 0
    if s["soft"] and grain is None:
        raise Unreadable(f'{where} is soft, so {part} needs a "grain". Start near 1/150 of the model\'s longest side.')
    if s["soft"] and sizes.min() < THIN * grain * (1 - 1e-9):
        row = f" at row {sizes.min(1).argmin() + 1}" if kind == "limb" else ""
        raise Unreadable(f"{where} is {sizes.min():g} thick{row} and would break up. With grain {grain:g} it needs {THIN * grain:g}. "
                         f"Make it thicker or lower the grain to {np.floor(sizes.min() / THIN * 1e6) / 1e6:g}.")
    return s


def turned(degrees):
    """Around x first, then y, then z. Quarter turns are exact."""
    (cx, cy, cz), (sx, sy, sz) = (f(np.radians(degrees)).round(15) for f in (np.cos, np.sin))
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]] @ [[1, 0, 0], [0, cx, -sx], [0, sx, cx]])


# Soft shapes. Every point of a grid holds how far it is from the clay, below zero inside.

def curve(rows, grain):
    """Rows close together on a smooth line through the given ones. Sizes never go past the sizes beside them."""
    gap = np.linalg.norm(np.diff(rows[:, :3], axis=0), axis=1)[:, None]
    slope = np.diff(rows, axis=0) / gap
    if len(rows) > 2:
        a, b, before, after = slope[:-1], slope[1:], gap[:-1], gap[1:]
        middle = (a * after + b * before) / (before + after)
        with np.errstate(divide="ignore", invalid="ignore"):
            even = 3 * (before + after) / ((2 * after + before) / a + (after + 2 * before) / b)
        middle[:, 3:] = np.where(a * b > 0, even, 0)[:, 3:]
        slope = np.concatenate([1.5 * a[:1] - middle[:1] / 2, middle, 1.5 * b[-1:] - middle[-1:] / 2])
    else:
        slope = np.repeat(slope, 2, 0)
    made = [rows[:1]]
    for (a, b), start, end in zip(pairwise(rows), slope[:-1] * gap, slope[1:] * gap):
        count = int(np.ceil(np.linalg.norm(b[:3] - a[:3]) / (2 * grain)))
        t = (np.arange(1, count + 1) / count)[:, None]
        made.append(a + t * t * (3 - 2 * t) * (b - a) + t * (1 - t) ** 2 * start - t * t * (1 - t) * end)
    return np.concatenate(made)


def oval(point, half, power):
    """How far a point is from an oval around 0, given half its sizes. Only near the oval is it exact."""
    ratios = [np.abs(x) / h for x, h in zip(point, half)]
    reach = np.maximum(sum(r ** power for r in ratios) ** (1 / power), 1e-6)
    steep = np.sqrt(sum(((r / reach) ** (power - 1) / h) ** 2 for r, h in zip(ratios, half)))
    return (reach - 1) / np.maximum(steep, 1e-6)


def stretch(row, step, power):
    """The clay from one row to the next, a step away: every ball on the way, as one shape. Rows here hold half sizes."""
    first, half, along, change = *np.split(row, 2), *np.split(step, 2)

    def far(*point):
        # Find the ball that reaches each point best. From the middle, two of Newton's steps are enough for rows this close together.
        t = np.float32(0.5)
        for _ in range(2):
            down = curved = 0
            for x, f, h, a, c in zip(point, first, half, along, change):
                size = h + t * c
                ratio = (x - f - t * a) / size
                slope = (a + ratio * c) / size
                weight = slope if power == 2 else slope * np.abs(ratio) ** (power - 2)
                down, curved = down + weight * ratio, curved + weight * slope
            t = np.clip(t + down / np.maximum((power - 1) * curved, 1e-12), 0, 1)
        return oval([x - f - t * a for x, f, a in zip(point, first, along)], [h + t * c for h, c in zip(half, change)], power)
    return far


def spans(s, grain):
    """The boxes that hold a soft shape, each with a function for how far points are from the clay in it."""
    turn, at, power = turned(s["turn"]).astype("f4"), s["at"].astype("f4"), float(2 / (1 - 0.75 * s.get("square", 0)))
    half, edge = (s["points"][0, -3:] / 2).astype("f4"), float(s.get("round", 0))

    def rounded(*point):
        d = [np.abs(x) - h + edge for x, h in zip(point, half)]
        return np.sqrt(sum(np.maximum(x, 0) ** 2 for x in d)) + np.minimum(np.maximum(np.maximum(d[0], d[1]), d[2]), 0) - edge
    if s["kind"] == "limb":
        rows = (curve(s["points"], grain) * [1, 1, 1, 0.5, 0.5, 0.5]).astype("f4")
        found = [(np.minimum(a[:3] - a[3:], b[:3] - b[3:]), np.maximum(a[:3] + a[3:], b[:3] + b[3:]), stretch(a, b - a, power)) for a, b in pairwise(rows)]
    else:
        found = [(-half, half, rounded if s["kind"] == "box" else lambda *point: oval(point, half, power))]
    for low, high, far in found:
        middle, reach = turn @ ((low + high) / 2) + at, np.abs(turn) @ ((high - low) / 2)

        def there(*point, far=far):
            point = [x - a for x, a in zip(point, at)]
            return far(*point if not s["turn"].any() else [sum(x * k for x, k in zip(point, column)) for column in turn.T])
        yield middle - reach, middle + reach, there


def melt(shapes, grain, within, thin):
    """One closed skin around soft shapes, blended in order. Only the space `within` two corners counts. Walls that would break up go in `thin`."""
    reach = max(s["blend"] for s in shapes) + 2 * grain  # nothing blends farther than this
    boxes = [[(low - reach, high + reach, far) for low, high, far in spans(s, grain)] for s in shapes]
    solid = [box for s, found in zip(shapes, boxes) if not s["cut"] for box in found]
    # Points sit on whole grains, wherever the clay is, so a change in one place moves nothing in another.
    ends = np.array([np.min([low for low, _, _ in solid], 0), np.max([high for _, high, _ in solid], 0)])
    limits = np.reshape(within, (2, 3)) + [[-3 * grain], [3 * grain]]
    if any(s["mirror"] for s in shapes):  # then x = 0 is the middle of the grid
        for x in (ends, limits):
            x[:, 0] = np.abs(x[:, 0]).max() * np.array([-1, 1])
    low, high = np.clip(ends, *limits)
    first, last = np.floor(low / grain).astype(int), np.ceil(high / grain).astype(int)
    size = last - first + 1
    if size.prod() > MOST:
        raise Unreadable(f"{shapes[0]['part']} is too large for its grain. Make its grain at least {(size.prod() / MOST) ** (1 / 3):.2g} times larger.")
    level = np.full(size, FAR, "f4")
    for s, found in zip(shapes, boxes):
        d = np.full(size, FAR, "f4")
        for low, high, far in found:
            i = np.clip(np.floor(low / grain).astype(int) - first, 0, size)
            j = np.clip(np.ceil(high / grain).astype(int) + 1 - first, i, size)
            at = tuple(slice(*x) for x in zip(i, j))
            axes = np.meshgrid(*[((first[k] + np.arange(i[k], j[k])) * grain).astype("f4") for k in range(3)], indexing="ij", sparse=True)
            # An oval's distance can come out short. How far the point is from the box around the shape is the least it can be.
            away = np.sqrt(sum(np.maximum(np.maximum(a - x, x - b), 0) ** 2 for a, b, x in zip(low + reach, high - reach, axes)))
            near = far(*axes)
            d[at] = np.minimum(d[at], np.where(away > 0, np.maximum(near, away), near))
        if s["mirror"]:
            d = np.minimum(d, d[::-1])
        for cut, spots in thin.items():  # a wall that this shape covers or cuts away
            thin[cut] = spots[d[tuple((spots - first).T)] > 0]
        # Taking clay away is adding to the space around it.
        side, near = -1 if s["cut"] else 1, d < FAR
        a, b = side * level[near], d[near]
        after = np.minimum(a, b) - (np.maximum(s["blend"] - np.abs(a - b), 0) ** 2 / (4 * s["blend"]) if s["blend"] else 0)
        # A cut that touches the clay brings some point just inside it closer to the surface, or out.
        if s["cut"] and not ((a > 0) & (after < np.minimum(a, grain) - grain * 1e-3)).any():
            sound(thin, len)
            raise Unreadable(MISSES.format(s["where"]))
        if s["cut"]:
            at, meant = walls(-level, d, s["blend"], grain)
            thin |= {(s["where"], s["blend"], yes): first + at[meant == yes] for yes in (True, False)}
        level[near] = side * after
        if s["cut"] and not (level < 0).any():
            sound(thin, len)
            raise Unreadable(f"{s['where']} cuts away everything above it. Make it smaller or move it.")
    return skin(level, first, grain)


def walls(inside, beyond, blend, grain):
    """The points in the middle of every wall a cut leaves too thin for the grain, given how far each point is inside the clay and beyond the cut.

    Also says which of them only the blend made too thin. A wall stays about as thick as you move along it. The rim of a dent gets thicker right away.
    """
    thick, broken = inside + beyond, WALL * grain
    # Up to half the blend melts away, which is fine for a film but not for a wall of full size.
    # Twice the blend times the rest is the square of what is left.
    least, most = min(blend / 2, THIN * grain), broken if broken > blend else (blend + broken ** 2 / blend) / 2
    at = np.argwhere((thick > least) & (thick < most) & (np.abs(inside - beyond) < 1.1 * grain))  # a wall right between two points is one from both
    here, steps = thick[tuple(at.T)], np.eye(3, dtype=int)
    slope = [np.minimum(*(np.abs(thick[tuple((at + side * step).T)] - here) for side in (1, -1))) for step in steps]
    wall = np.linalg.norm(slope, axis=0) < min(STEADY * grain, (most - least) / EDGE)  # over one grain
    return at[wall], here[wall] >= broken


def sound(thin, count):
    """Refuse the first wall in `thin` that would break up or melt away, if any are left."""
    for (where, blend, meant), left in thin.items():
        if count(left):
            if meant:
                raise Unreadable(f'{where} leaves a wall too thin for its "blend", so the wall would break up or melt away. '
                                 'Lower "blend" or make the wall thicker.')
            fix = 'remove "blend" and place' if blend else "move"
            raise Unreadable(f"{where} leaves a wall too thin for the grain and would break up. "
                             f"Make the cut smaller, lower the grain, or {fix} it below every shape with \"blend\".")


def corners(grid, flat=None):
    """The eight corners of every cell of a grid, or the four of every square that is flat along one axis."""
    chosen = [c for c in CORNERS if flat is None or not c[flat]]
    return [grid[tuple(slice(None) if axis == flat else slice(k, n - 1 + k) for axis, (k, n) in enumerate(zip(c, grid.shape)))] for c in chosen]


def touching(inside):
    """The space around every spot where clay, or the gap in it, touches only itself corner to corner."""
    found = np.zeros_like(inside)
    for axis in range(3):
        a, b, c, d = corners(inside, axis)
        for v in corners(found, axis):
            v |= (a == d) & (b == c) & (a != b)
    cube = corners(inside)
    count = sum(v.astype("u1") for v in cube)
    for a, b in zip(cube[:4], cube[:3:-1]):
        for v in corners(found):
            v |= (count == 2) & a & b | (count == 6) & ~a & ~b
    return found & ~inside


def skin(level, first, grain):
    """A closed surface around every point below zero: one corner in each cell the surface goes through, joined four by four."""
    level[np.abs(level) < grain * 1e-3] = grain * 1e-3
    for axis in range(3):
        level[tuple([0, -1] if k == axis else slice(None) for k in range(3))] = FAR
    inside = level < 0
    # Fill those spots in, so the surface never meets itself in a line or a point.
    while (new := touching(inside)).any():
        inside |= new
        level[new] = -grain / 20

    count = sum(v.astype("u1") for v in corners(inside))
    cell = np.argwhere((count > 0) & (count < 8))
    place = np.full(count.shape, -1)
    place[tuple(cell.T)] = np.arange(len(cell))
    value = np.stack([level[tuple((cell + c).T)] for c in CORNERS], 1).astype(float)
    total, hits = np.zeros((len(cell), 3)), np.zeros((len(cell), 1))
    for a, b in EDGES:
        on = (value[:, a] < 0) != (value[:, b] < 0)
        t = value[on, a] / (value[on, a] - value[on, b])
        total[on] += CORNERS[a] + t[:, None] * (CORNERS[b] - CORNERS[a])
        hits[on] += 1
    points = (grain * (first + cell + total / hits)).astype("f4", "C")
    faces = []
    for axis in range(3):
        across, up = np.eye(3, dtype=int)[[axis - 2, axis - 1]]
        a = np.moveaxis(inside, axis, 0)
        at = np.argwhere(np.moveaxis(a[:-1] != a[1:], 0, axis))
        ring = np.stack([place[tuple((at - s).T)] for s in (across + up, up, 0 * up, across)], 1)
        faces.append(np.where(inside[tuple(at.T)][:, None], ring, ring[:, ::-1]))
    a, b, c, d = np.concatenate(faces).T
    short = np.linalg.norm(points[a] - points[c], axis=1) <= np.linalg.norm(points[b] - points[d], axis=1)
    return points, np.concatenate([np.where(short, (a, b, c), (b, c, d)).T, np.where(short, (a, c, d), (b, d, a)).T])


# Hard shapes, joined and cut exactly.

def solid(s):
    """A hard shape with flat faces and sharp edges."""
    points, edge = s["points"], s.get("round", 0)
    if s["kind"] == "box":
        points = points[0]
        if edge:
            # An eighth of a ball for each corner. Whole balls have points inside the hull, or right on its flat faces, that can tear it.
            ball = edge * Manifold.sphere(1, ARC).to_mesh64().vert_properties.round(9)
            made = Manifold.hull_points(np.concatenate([ball[(ball * (2 * c - 1) >= 0).all(1)] + (c - 0.5) * (points - 2 * edge) for c in CORNERS]))
        else:
            made = Manifold.cube(points, True)
    else:
        a, b = points.T
        area = (a * np.roll(b, -1) - np.roll(a, -1) * b).sum() / 2
        flat = CrossSection([points[::1 if area > 0 else -1]], FillRule.EvenOdd)
        if flat.is_empty() or abs(flat.area() - abs(area)) > 1e-7 * np.ptp(points, 0).sum():
            raise Unreadable(f"{s['where']}: the {s['kind']} crosses itself or has no area. List its points in order around the edge.")
        if s["kind"] == "lathe":
            made = Manifold.revolve(flat, int(s["sides"])).rotate((-90, 0, 0))
        else:
            if edge:
                whole = flat
                flat = flat.offset(-edge, JoinType.Miter).offset(2 * edge, JoinType.Round, 2, ARC).offset(-edge, JoinType.Round, 2, ARC)
                if flat.num_contour() != 1 or np.ptp(np.reshape(flat.bounds(), (2, 2)), 0).min() < np.ptp(np.reshape(whole.bounds(), (2, 2)), 0).min() / 2:
                    raise Unreadable(f"{s['where']}: \"round\" is too large for its thinnest place. Make it smaller.")
            made = Manifold.extrude(flat, s["thick"]).translate((0, 0, -s["thick"] / 2)).transform(np.column_stack([FACING[s["facing"]], np.zeros(3)]))
    return made.transform(np.column_stack([turned(s["turn"]), s["at"]]))


# Parts

def groups(shapes):
    """The soft shapes at the start that melt together, then every other shape alone, to join or cut exactly."""
    soft = next((i for i, s in enumerate(shapes) if not s["soft"]), len(shapes))
    for s in shapes[soft:]:
        if s.get("blend"):
            raise Unreadable(f"{s['where']} cannot blend here after a hard shape. Move it above the hard shapes, or remove \"blend\".")
    # A cut without a blend is cleaner done exactly, unless something still has to melt into what it leaves.
    alone = next((i for i, s in enumerate(shapes[:soft]) if s["cut"] and not any(later["blend"] for later in shapes[i:soft])), soft)
    return ([shapes[:alone]] if alone else []) + [[s] for s in shapes[alone:]]


def body(shapes, grain, within, thin):
    """Soft shapes melted together, or one hard shape, ready to join or cut exactly."""
    if shapes[0]["soft"]:
        points, faces = melt(shapes, grain, within, thin)
        return clean(Manifold(Mesh(points, faces.astype("u4", "C"))))
    made = clean(solid(shapes[0]))
    if made.is_empty():
        raise Unreadable(f"{shapes[0]['where']} is too thin to save. Make it thicker.")
    return made + made.mirror((1, 0, 0)) if shapes[0]["mirror"] else made


def clean(clay, close=0):
    """Rounded, so a cut flush with a face leaves no film. Then points this close become one, and flat areas need only a few faces."""
    return clay.warp_batch(lambda p: p.round(7)).as_original().simplify(close)


def specks(places, size):
    """A tiny cube at each place. Cutting shapes from them tells which places are left."""
    cube = Manifold.cube((size,) * 3, True).to_mesh64()
    points, faces = cube.vert_properties + places[:, None], cube.tri_verts + len(cube.vert_properties) * np.arange(len(places))[:, None, None]
    return Manifold(Mesh64(points.reshape(-1, 3), faces.reshape(-1, 3).astype("u8")))


def build(shapes, grain):
    """The points and faces of one part."""
    if shapes[0]["cut"]:
        raise Unreadable(f"{shapes[0]['where']} is a cut with nothing above it to cut. Move it below the clay it cuts.")
    clay, thin = Manifold(), {}
    for group in groups(shapes):
        spots = {}
        if group[0]["cut"]:
            made = body([{**group[0], "cut": False}], grain, clay.bounding_box(), spots)
            shared = clay ^ made
            if not shared.volume() > 1e-7 * shared.surface_area():  # thinner than what is rounded away
                sound(thin, Manifold.num_tri)
                raise Unreadable(MISSES.format(group[0]["where"]))
            clay -= made
            if clay.is_empty():
                raise Unreadable(f"{group[0]['where']} cuts away everything above it. Make it smaller or move it.")
        else:
            made = body(group, grain, (-FAR, -FAR, -FAR, FAR, FAR, FAR), spots)
            clay += made
        # A wall counts until a later shape covers it or cuts it away.
        thin = {wall: left - made for wall, left in thin.items()} | {wall: specks(at * grain, grain / 100) for wall, at in spots.items()}
    sound(thin, Manifold.num_tri)
    # Joins and cuts leave slivers, and saving in the file's 32-bit numbers would fold them, so points a few steps apart become one.
    # Very rarely that folds a face too. Then try a longer distance, and then none.
    step = float(np.spacing(np.float32(np.abs(clay.bounding_box()).max())))
    for close in (16, 64, 0):
        mesh = (clean(clay, close * step) if close else clay).to_mesh()
        part = Part(shapes[0]["part"], mesh.vert_properties.astype(float), mesh.tri_verts.astype(int))
        if not len(part.faces):
            raise Unreadable(f"{part.name} is too thin to save. Make it thicker.")
        if any(map(len, surface(part)[0].values())):
            continue
        return part.points, part.faces
    raise Unreadable(f"{part.name} came out with a broken surface, so nothing was saved. "
                     "Where two shapes only just touch, make them clearly overlap or leave a small gap.")


def pack(parts):
    """The bytes of a GLB with one node for each part."""
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(parts)))}],
           "nodes": [{"name": name, "mesh": i} for i, name in enumerate(parts)], "meshes": [], "materials": [CLAY], "accessors": [], "bufferViews": []}
    data = b""
    for name, (points, faces) in parts.items():
        made, more = primitive(doc, len(data), points, faces, normals_to_write(points, faces))
        data += more
        doc["meshes"].append({"name": name, "primitives": [{**made, "material": 0}]})
    return glb(doc, data)


def primitive(doc, start, points, faces, normals=None):
    """A surface as a GLB lists it, and its bytes, which go in the file from `start` on. `normals` are for every corner of every face."""
    # Corners at one place that face the same way are one. Adding 0 leaves only one kind of zero.
    held = {"POSITION": points[faces]} | ({} if normals is None else {"NORMAL": normals})
    corners = np.concatenate(list(held.values()), 2).reshape(len(faces) * 3, -1).astype("<f4") + 0
    _, first, corner = np.unique(corners.view(f"V{12 * len(held)}"), return_index=True, return_inverse=True)
    data, views, accessors = b"", doc["bufferViews"], doc["accessors"]
    for rows, kind, shape in (*((corners[first, 3 * k:3 * k + 3], 5126, "VEC3") for k in range(len(held))), (corner.astype("<u4").reshape(-1, 1), 5125, "SCALAR")):
        views.append({"buffer": 0, "byteOffset": start + len(data), "byteLength": rows.nbytes})
        accessors.append({"bufferView": len(views) - 1, "componentType": kind, "count": len(rows), "type": shape,
                          "min": rows.min(0).tolist(), "max": rows.max(0).tolist()})
        data += rows.tobytes()
    at = len(accessors) - 1 - len(held)
    return {"attributes": {name: at + k for k, name in enumerate(held)}, "indices": len(accessors) - 1}, data


def glb(doc, data):
    """The bytes of a GLB from its description and its numbers."""
    text = json.dumps({**doc, "buffers": [{"byteLength": len(data)}]}).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<4sIII4s", b"glTF", 2, 28 + len(text) + len(data), len(text), b"JSON") + text + struct.pack("<I4s", len(data), b"BIN\0") + data


def save(out, data):
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    except OSError as e:
        raise Unreadable(f"Could not save {out.name}: {e.strerror}.") from None


def build_clay(source, out, only=()):
    """Build the source, save it, and say what was made. `only` keeps the parts with those names."""
    start = time.perf_counter()
    if out.suffix.lower() != ".glb":
        raise Unreadable("Name the model something.glb.")
    parts = {name: build(shapes, grain) for name, (grain, shapes) in load(source, only).items()}
    save(out, pack(parts))
    points = np.concatenate([points for points, _ in parts.values()])
    wide, tall, deep = map(length, np.ptp(points, 0).tolist())
    counts = ", ".join(f"{name} {len(faces):,}" for name, (_, faces) in parts.items())
    return f"{out}: {wide} wide, {tall} tall, {deep} deep, made in {time.perf_counter() - start:.1f} s.\nTriangles: {counts}."


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):  # Windows cannot pipe every name otherwise
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, metavar="SOURCE.json")
    ap.add_argument("--out", type=Path, required=True, metavar="MODEL.glb")
    ap.add_argument("--only", nargs="+", default=[], metavar="PART", help="leave out every other part")
    args = ap.parse_args()
    try:
        print(build_clay(args.source, args.out, args.only))
    except Unreadable as e:
        raise SystemExit(str(e)) from None
