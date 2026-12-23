"""Push, pull, swell, sink or smooth the clay of a model you already have, with a soft edge.

python brush_clay.py MODEL.glb STROKES.json --out NEW.glb --show strokes.png

First look at the model: turnaround_sheet.py MODEL.glb --ruler --out turn.png. Find what is wrong and read its place off
the ruler in that picture. Write a stroke there, run this and look at strokes.png. Then change a number and run it again.
MODEL.glb is never changed, so strokes never add up, and the same strokes always give the same file.
For a finer ruler, add --around X Y Z HEIGHT to turnaround_sheet.py. If you do not know a part's name, any unknown name lists them all.

    {"parts": {
       "Head": [
         {"name": "eyes", "from": "front", "at": [0.036, 0.133], "wide": 0.03, "keep": true, "mirror": true},
         {"name": "dent in the crown", "from": [135, 30], "at": [0, 0.17], "wide": 0.09, "smooth": 1},
         {"name": "cheek", "from": [45, 0], "at": [-0.015, 0.095], "wide": 0.06, "swell": 0.007, "mirror": true},
         {"name": "brow", "from": "front", "at": [[0.014, 0.156], [0.034, 0.162], [0.052, 0.154]], "wide": 0.026,
          "move": [0, 0, 0.005], "mirror": true}]}}

Works on any closed GLB in plain clay and one material, from any program. Numbers are meters. Y is up, the front faces +Z and
the model's own left is +X. To write centimeters, add "unit": 0.01; it scales every length in the file. List strokes under the
name of their part. Each one works on the clay the ones above it left. Other parts do not change, and neither do points out of
a stroke's reach. Clay within a stroke gets as many triangles as it needs. A coarse model keeps its corners; "smooth" rounds them.

Each stroke has a name, "from", "at", "wide" and one of these:

  move      [x, y, z]. How far the clay in the middle goes. The rest follows less and less.
  swell     How far the clay rises out of its own surface. Below 0 it sinks. Use it to add or take away clay.
  smooth    Above 0, up to 1 for all the way. The clay around the stroke flows smoothly across it, filling dents and evening
            bumps. One place only (no path or "through"). Make "wide" a third wider than the dent; on a form that should bulge
            there, swell it a little afterwards.
  keep      true. Nothing within this stroke moves in the strokes below it, and clay just beside it moves less.

Where it lands:

  from      The view you read the place in: "front", "back", "left", "right", "top", "bottom", or [yaw, elevation] as written
            over the picture. The stroke lands on the clay you see there, even behind another part.
  at        The two numbers on the ruler: along the bottom, then up the side. A list of places makes one smooth path. It fades
            out half its width past each end.
  wide      How wide the stroke is, all the way across, measured along the surface. Halfway to its edge it moves half as far.
            A form that is only near stays put, like the other lip or a hand beside a hip.
  through   true also moves the clay behind, as deep as the stroke is wide. Use it for cloth, ears, fingers and walls; without it
            they thicken or tear. To bend a tip or hem, put "at" on its very end and make "wide" twice the length you want to bend.
  mirror    true repeats the stroke across x = 0. Where the two overlap they melt together.

If a stroke misses, or would push the clay through itself, nothing is saved. The message names it and says what to change.
"""
import argparse
import json
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

from build_clay import curve, glb, known, numbers, opened, primitive, save
from creases import normals_to_write
from file_summary import textured
from model import File, Part, Unreadable, facing, known_parts, unit
from picture import VIEWS, Camera, angle, draw, mark, on_paper, page, ruler
from reference_overlay import SPOT
from soft_clay import Clay, gap, onto, sides, turned
from surface import surface

DOES = "move", "swell", "smooth", "keep"
FINE = 24          # triangles across a stroke
MOST = 3_000_000   # triangles in one part, to limit memory
SPIKE = 5          # how many times its width a stroke may move the clay. Farther takes minutes and only makes a spike


# Reading the source

def load(path, names):
    source = opened(path)
    if not isinstance(source, dict) or not isinstance(source.get("parts"), dict) or not source["parts"]:
        raise Unreadable('The source needs "parts", with at least one part of the model holding a list of strokes.')
    known("The source", source, ["unit", "parts"])
    known_parts(source["parts"], names)
    unit = numbers('"unit"', source.get("unit", 1), above=0)
    for part, strokes in source["parts"].items():
        if names.count(part) > 1:
            raise Unreadable(f"The model has {names.count(part)} parts named {part}. Rename them so the strokes know which one is meant.")
        if not isinstance(strokes, list) or not strokes:
            raise Unreadable(f"{part} needs a list of one or more strokes. Add a stroke or remove the part.")
        source["parts"][part] = [read_stroke(part, i, s, unit) for i, s in enumerate(strokes, 1)]
    return unit, source["parts"]


def read_stroke(part, place, given, unit):
    if not isinstance(given, dict) or not isinstance(given.get("name"), str) or not given["name"].strip():
        raise Unreadable(f'{part}: stroke {place} needs a "name".')
    where = f"{part}, {given['name']}"
    does = [k for k in DOES if k in given]
    if len(does) != 1:
        raise Unreadable(f"{where} must have exactly one of {', '.join(DOES)}.")
    does = does[0]
    known(where, given, ["name", does, "from", "at", "wide", *(["through"] if does != "smooth" else []), "mirror"])
    s = {"through": False, "mirror": False, **given, "where": where, "does": does}
    for key in ("through", "mirror"):
        if not isinstance(s[key], bool):
            raise Unreadable(f'{where}: "{key}" must be true or false.')

    view = given.get("from")
    if isinstance(view, str) and view in VIEWS:
        s["from"] = Camera(*VIEWS[view])
    elif isinstance(view, list):
        s["from"] = Camera(*numbers(f'{where}: "from"', view, 2))
    else:
        raise Unreadable(f'{where}: "from" must be {", ".join(VIEWS)}, or [yaw, elevation].')

    path = isinstance(given.get("at"), list) and given["at"] and isinstance(given["at"][0], list)
    rows = given["at"] if path else [given.get("at")]
    s["at"] = np.array([numbers(f"{where}: place {i}" if path else f'{where}: "at"', row, 2) for i, row in enumerate(rows, 1)]) * unit
    if any((a == b).all() for a, b in pairwise(s["at"])):
        raise Unreadable(f"{where}: two places in a row are the same. Move or remove one.")
    if does == "smooth" and len(rows) > 1:
        raise Unreadable(f'{where}: "smooth" works around one place. Write a stroke for each.')

    s["wide"] = numbers(f'{where}: "wide"', given.get("wide"), above=0) * unit
    if does == "move":
        s["move"] = numbers(f'{where}: "move"', s["move"], 3) * unit
    elif does == "swell":
        s["swell"] = numbers(f'{where}: "swell"', s["swell"]) * unit
    elif does == "smooth":
        s["smooth"] = numbers(f'{where}: "smooth"', s["smooth"], above=0, most=1)
    elif s["keep"] is not True:
        raise Unreadable(f'{where}: "keep" must be true.')
    if does in ("move", "swell") and (times := np.linalg.norm(s[does]) / s["wide"]) > SPIKE:
        raise Unreadable(f'{where} moves the clay {times:.0f} times as far as the stroke is wide, which only makes a spike. Make it wider, or "{does}" smaller.')
    return s


# Where a stroke lands

def land(clay, s, flip, say):
    """The places on the surface that a stroke goes through, close together, and those behind them where the clay ends.

    Those behind are never deeper than the stroke is wide, or one on an ear would come out at the other ear. `flip` is for its mirrored copy.
    """
    view, over = s["from"], np.array([-1 if flip else 1, 1, 1])
    axes = view.axes() * over[:, None]
    seen, found = clay.points[clay.faces] @ axes, []
    for place in curve(s["at"] @ [way * over for _, way in view.ruler()], s["wide"] / FINE) @ axes:
        high = cast(seen, place[:2])
        if len(high) < 2 and flip:
            raise Unreadable(f'{s["where"]} lands, but its mirrored copy misses. Move it, or remove "mirror" and add a stroke for the other side.')
        if len(high) < 2:
            spots, far = onto(seen * [1, 1, 0], place * [1, 1, 0])
            there = spots[far.argmin()]
            raise Unreadable(f"{s['where']} misses. In that view there is no clay at {say(read_off(axes @ place, view))}. "
                             f"The nearest is at {say(read_off(axes @ there, view))}.")
        found.append([[*place[:2], z] for z in (high[0], max(high[1], high[0] - s["wide"]))])
    front, back = (np.array(found) @ axes.T).transpose(1, 0, 2)
    for a, b in pairwise(front):
        if np.linalg.norm(b - a) > s["wide"] / 2:
            raise Unreadable(f"{s['where']} jumps from one form to another, from {say(a)} to {say(b)}. "
                             "End it before that and give the other form a stroke of its own.")
    return front, back


def seeded(front, back, through, wide):
    """The places a stroke is measured from. With `through` some lie inside the clay, so all of it moves as one."""
    deep = np.linalg.norm(back - front, axis=1).max() / wide if through else 0
    rows = []
    for t in np.linspace(0, 1, int(np.ceil(8 * deep)) + 1):
        # On the surface they are so close together that the sides of a path do not come out rippled.
        close = t == 0 or t == 1 and deep < 0.99
        rows.append(curve(front + t * (back - front), wide / FINE / (8 if close else 1)))
    return np.concatenate(rows)


def cast(seen, place):
    """How high each surface is above a place in a view. Highest first."""
    q = seen - [*place, 0]
    q = q[(q[..., :2].min(1) <= 0).all(1) & (q[..., :2].max(1) >= 0).all(1)]
    x, y, z = q.transpose(2, 0, 1)
    weight = np.roll(x, -1, 1) * np.roll(y, -2, 1) - np.roll(y, -1, 1) * np.roll(x, -2, 1)
    area = weight.sum(1)
    hit = (weight * np.sign(area)[:, None] >= -1e-9 * np.abs(area)[:, None]).all(1) & (area != 0)
    high = np.unique((weight * z).sum(1)[hit] / area[hit])[::-1]
    # A place on the edge between two faces hits both, and rounding can set those a hair apart. Even the thinnest sheet is thicker.
    return high[np.append(True, -np.diff(high) > 1e-6 * np.ptp(seen[..., 2]))[:len(high)]]


def read_off(place, view):
    """The two numbers a ruler shows for a place."""
    return [place @ way for _, way in view.ruler()]


# What a stroke does

def fade(t):
    """1 at 0, half at a half, and 0 from 1 on, with no corner anywhere."""
    t = np.clip(t, 0, 1)
    return 1 - t * t * (3 - 2 * t)


def evened(far, half):
    """How much of a "smooth" each point gets: all in the middle, fading only near the edge."""
    return fade(2.5 * far / half - 1.5)


def apply(clay, s, kept, say):
    """The clay after one stroke, the path where it landed, the points it reached before they moved, and how far it moved every point.

    The points come once for the stroke and once for its mirrored copy. `kept` holds what must not move: places and how far around them.
    """
    first, clay, half, fine = clay, Clay(clay.points, clay.faces, clay.shading), s["wide"] / 2, s["wide"] / FINE
    path, back = land(clay, s, False, say)
    middle = s["mirror"] and np.abs(path[:, 0]).max() <= fine
    if middle:  # both copies are one stroke, right on the middle
        path, back = path * [0, 1, 1], back * [0, 1, 1]
    seeds = [seeded(path, back, s["through"], s["wide"])]
    if s["mirror"] and not middle:
        seeds.append(seeded(*land(clay, s, True, say), s["through"], s["wide"]))
    wide = 1.25 * half if s["does"] == "smooth" else half  # it also needs the clay just outside
    while True:
        far, near = zip(*(clay.reach(places, wide, s["through"]) for places in seeds))
        near = np.any(near, 0)
        clay.swap(near)
        side, edges = sides(clay.faces, len(clay.points))
        long = np.linalg.norm(np.subtract(*clay.points[edges].transpose(1, 0, 2)), axis=1)
        wanted = near & (long[side].max(1) > fine)
        if not wanted.any():
            spots = [clay.points[d < half] for d in far]
            if s["does"] == "keep":
                kept += [(places, half, s["through"]) for places in seeds]
                return first, path, spots, np.zeros((1, 3))
            by = moves(clay, s, seeds, far, clay.faces[near], kept)
            # A stroke stretches some triangles. Those are halved too.
            after = np.linalg.norm(np.subtract(*(clay.points + by)[edges].transpose(1, 0, 2)), axis=1)
            wanted = near & ((after * (long > fine / 16))[side].max(1) > fine)
            long = np.maximum(long, after)
        if not wanted.any():
            if not np.linalg.norm(by, axis=1).max() > 1e-6 * np.abs(clay.points).max():
                raise Unreadable(f'{s["where"]} moves nothing. Give it a larger amount, or place it where "keep" leaves it room.')
            moved = by[clay.faces].any(2)
            rows = moved.any(1)
            shading = turned(clay.points, clay.faces[rows], clay.shading[rows], by)
            clay.points = clay.points + by
            if s["does"] == "smooth":  # the old bumps are gone, so their shading goes too
                new = s["smooth"] * evened(np.min(far, 0), half)[clay.faces[rows]][:, :, None]
                shading = unit((1 - new) * shading + new * normals_to_write(clay.points, clay.faces)[rows])
            clay.shading = clay.shading.copy()
            clay.shading[moved] = shading[moved[rows]]
            return clay, path, spots, by
        clay.split(side, edges, long, wanted)
        if len(clay.faces) > MOST:
            raise Unreadable(f"{s['where']} needs more than {MOST:,} triangles. Move it less or make it wider.")


def moves(clay, s, seeds, far, faces, kept):
    """How far a stroke moves every point. `faces` are those it reaches."""
    half, fine = s["wide"] / 2, s["wide"] / FINE
    shares = np.array([fade(d / half) for d in far])
    loose = np.ones(len(clay.points))
    for places, room, through in kept:
        loose *= 1 - fade((clay.reach(places, room + half / 2, through)[0] - room) / (half / 2))
    # Where a stroke and its mirrored copy overlap they melt together, so the middle does not move twice as far.
    share = loose * (1 - (1 - shares).prod(0))
    if s["does"] == "move":
        ways = s["move"] * np.array([[1, 1, 1], [-1, 1, 1]])[:len(shares)]
        return (share / np.maximum(shares.sum(0), 1e-300))[:, None] * (shares.T @ ways)
    if s["does"] == "swell":
        return s["swell"] * share[:, None] * clay.outward(faces, max(2 * fine, abs(s["swell"])))
    by = np.zeros_like(clay.points)
    for d, places in zip(far, seeds):
        by += evened(d, half)[:, None] * (carried_on(clay, s, d, places[0], faces) - clay.points)
    return s["smooth"] * loose[:, None] * by


def carried_on(clay, s, far, middle, faces):
    """Where every point would be if the clay from just outside the stroke ran on smoothly across it: the least bent sheet through that rim."""
    points, half = clay.points, s["wide"] / 2
    rim = np.flatnonzero((far > 0.85 * half) & (far < 1.25 * half))
    way = clay.outward(faces, s["wide"] / 12)
    if (way[rim] @ way[far.argmin()] < 0).mean() > 0.05:
        raise Unreadable(f"{s['where']} wraps around to the far side of the clay, so it cannot smooth across. Make \"wide\" smaller.")
    # Lay the clay out flat around the middle, every point as far away as it is along the surface.
    flat = np.linalg.svd(points[rim] - points[rim].mean(0), full_matrices=False)[2][:2]
    spot = unit((points - middle) @ flat.T) * np.where(np.isfinite(far), far, 0)[:, None] / half
    rim = rim[np.argsort(np.arctan2(*spot[rim].T), kind="stable")][::len(rim) // 200 + 1]

    def bend(some):
        away = gap(some, spot[rim]) ** 2
        return np.c_[away * np.log(np.maximum(away, 1e-300)), np.ones(len(some)), some]
    count = len(rim)
    know = np.zeros((count + 3, count + 3))
    know[:count] = bend(spot[rim])
    know[count:, :count] = know[:count, count:].T
    know[np.arange(count), np.arange(count)] += 1e-3
    fit = np.linalg.solve(know, np.r_[points[rim], np.zeros((3, 3))])
    made, rows = points.copy(), np.flatnonzero(far < half)
    made[rows] = bend(spot[rows]) @ fit
    return made


def thinned(clay, by):
    """How thick the clay was and is now, where a stroke thinned it most. Measured straight in at about a hundred places.

    Both ends of a measure move with the clay, so a nose pulled out of a head does not count as thin.
    """
    faces, points = clay.faces, clay.points - by
    far = np.linalg.norm(by[faces].mean(1), axis=1)
    rows = np.flatnonzero(far > far.max() / 4)
    rows = rows[::len(rows) // 100 + 1]
    starts, ways, worst = points[faces[rows]].mean(1), -unit(facing(points, faces[rows])), (1, 1)
    # A stroke cannot halve clay that is more than four times as thick as it moves.
    corners, room = points[faces], 4 * far.max()
    close = np.flatnonzero(((corners.max(1) > starts.min(0) - room) & (corners.min(1) < starts.max(0) + room)).all(1))
    a, one, two = corners[close, 0], corners[close, 1] - corners[close, 0], corners[close, 2] - corners[close, 0]
    for row, start, way in zip(rows, starts, ways):
        # Where the line goes through every face: at a + u * one + v * two, `deep` from the start.
        across, down = np.cross(way, two), np.cross(start - a, one)
        size = (one * across).sum(1)
        size[size == 0] = np.nan
        u, v, deep = ((start - a) * across).sum(1) / size, down @ way / size, (two * down).sum(1) / size
        hit = np.flatnonzero((np.minimum(np.minimum(u, v), 1 - u - v) >= -1e-9) & (deep > 0) & (close != row))
        if len(hit):
            k = hit[deep[hit].argmin()]
            left = np.linalg.norm(by[faces[row]].mean(0) - deep[k] * way - [1 - u[k] - v[k], u[k], v[k]] @ by[faces[close[k]]])
            worst = min(worst, (deep[k], left), key=lambda pair: pair[1] / pair[0])
    return worst


def wrong(part, clay):
    """A place where the surface is broken once it is saved, if there is one."""
    points = held(part, clay.points).astype(float) @ part.matrix[:3, :3].T + part.matrix[:3, 3]
    return next((places[0].reshape(-1, 3).mean(0) for places in surface(Part(part.name, points, clay.faces))[0].values() if len(places)), None)


def brush(part, strokes, say):
    """The clay before the first stroke and after each one, and what each did: its path, the points it reached, how far it moved them and `thinned`."""
    states, landed, kept = [Clay(*part.welded, None if part.normals is None else part.shading[part.whole])], [], []
    if (place := wrong(part, states[0])) is not None:
        raise Unreadable(f"{part.name} already has a broken surface near {say(place)}. Repair it first. file_summary.py shows every spot.")
    for s in strokes:
        clay, path, spots, by = apply(states[-1], s, kept, say)
        if by.any() and (place := wrong(part, clay)) is not None:
            deep = np.linalg.norm(np.subtract(*land(states[-1], s, False, say)), axis=1).min()
            thin = not s["through"] and s["does"] != "smooth" and deep < 0.99 * s["wide"]
            fix = [f'The clay is only {say(deep)} thick there. "through": true moves both sides together.'] if thin else []
            for half in range(1, 7):
                amount = s[s["does"]] / 2 ** half
                clay, _, _, by = apply(states[-1], {**s, s["does"]: amount}, kept, say)
                was, left = thinned(clay, by)
                if left >= was / 2 and wrong(part, clay) is None:
                    fix.append(f'"{s["does"]}": {f"{amount:g}" if s["does"] == "smooth" else say(amount)} works and keeps at least half the thickness.')
                    break
            fix = " ".join(fix) or "Make it wider, or place it somewhere else."
            raise Unreadable(f"{s['where']} pushes the clay through itself near {say(place)}. {fix} Nothing was saved.")
        states.append(clay)
        landed.append((path, spots, np.linalg.norm(by, axis=1).max(), thinned(clay, by) if by.any() else (1, 1)))
    return states, landed


# Saving

def held(part, points):
    """The points in the numbers the file holds for this part."""
    return np.linalg.solve(part.matrix[:3, :3], (points - part.matrix[:3, 3]).T).T.astype("f4")


def pieces(file, part):
    """What the file calls primitives."""
    return file.json["meshes"][file.json["nodes"][part.node]["mesh"]]["primitives"]


def confirm_plain(file, part):
    """New points cannot carry anything but a place, so only plain clay can be brushed. Places on a texture that is not there are dropped."""
    old = pieces(file, part)
    found = [what for what, is_so in (
        ("a texture", any(material and textured(material) for material in part.materials)),
        ("painted color", part.painted),
        ("more than one material", len({piece.get("material") for piece in old}) > 1),
        ("bones or shape keys", any("targets" in piece or "JOINTS_0" in piece["attributes"] for piece in old))) if is_so]
    if found:
        raise Unreadable(f"{part.name} has {' and '.join(found)}. The brush only works on plain clay in one material.")


def put(file, part, clay):
    """Point the file at the new surface of one part. Everything else stays as it was."""
    doc, node = file.json, file.json["nodes"][part.node]
    turn = slice(None, None, -1 if np.linalg.det(part.matrix[:3, :3]) < 0 else 1)
    # A part without normals stays without, so all of it looks the same.
    normals = None if part.normals is None else unit(clay.shading @ part.matrix[:3, :3])[:, turn]
    made, data = primitive(doc, len(file.bytes), held(part, clay.points), clay.faces[:, turn], normals)
    file.bytes += data
    material = {k: v for k, v in pieces(file, part)[0].items() if k == "material"}
    doc["meshes"].append({**doc["meshes"][node["mesh"]], "primitives": [{**made, **material}]})
    node["mesh"] = len(doc["meshes"]) - 1


# Pictures

def hidden(part, camera, place):
    """How much clay and air is in front of a place in a view."""
    seen, place = part.points[part.faces] @ camera.axes(), place @ camera.axes()
    return max([*cast(seen, place[:2]), place[2]]) - place[2]


def show(part, strokes, states, landed, meters):
    """Every stroke in a row: before, with a ring around the clay it reaches, after, and after from the side."""
    rows, parts = [], [Part(part.name, clay.points, clay.faces, normals=None if part.normals is None else clay.shading) for clay in states]
    for s, before, after, (path, spots, *_) in zip(strokes, parts, parts[1:], landed):
        center, view = (path.min(0) + path.max(0)) / 2, s["from"]
        height = 1.3 * (np.linalg.norm(np.ptp(path, 0)) + s["wide"])
        front = Camera(view.yaw, view.elevation, tuple(center), height)
        # From the side where less clay is in front of the stroke.
        side = min((Camera(view.yaw + turn, 0, tuple(center), height) for turn in (90, -90)), key=lambda camera: hidden(before, camera, path[len(path) // 2]))
        row = []
        for shape, camera, when in [(before, front, "before"), (after, front, "after"), (after, side, "after")][:1 if s["does"] == "keep" else 3]:
            tile = on_paper(draw([shape], camera, (420, 420)))
            if when == "before":
                for reached in spots:
                    mark(tile, camera.project(reached, tile.size), SPOT)
            row.append((ruler(tile, camera, meters, lines=False), f"{s['where']}, {when}  {angle(camera.yaw % 360, camera.elevation)}"))
        rows.append(row)
    return rows


def brush_clay(model, source, out, picture=None):
    """Change the model, save it, and say where every stroke landed."""
    start = time.perf_counter()
    if out.suffix.lower() != ".glb":
        raise Unreadable("Name the new model something.glb.")
    if picture and picture.suffix.lower() != ".png":
        raise Unreadable("Name the picture something.png.")
    if model.exists() and out.exists() and model.samefile(out):
        raise Unreadable(f"--out would overwrite {model.name}, and the strokes would add up on the next run. Choose a different name.")
    file = File(model)
    meters, wanted = load(source, [p.name for p in file.parts])
    said, rows = [], []

    def say(place):
        """In the source's own numbers, ready to paste into it."""
        digits = 5 - int(np.ceil(np.log10(np.ptp(part.points, 0).max() / meters)))
        return json.dumps((np.round(np.asarray(place) / meters, digits) + 0.0).tolist())
    for part in file.parts:
        if part.name not in wanted:
            continue
        confirm_plain(file, part)
        strokes = wanted[part.name]
        states, landed = brush(part, strokes, say)
        put(file, part, states[-1])
        for s, (path, _, most, (was, left)) in zip(strokes, landed):
            line = f"{s['where']}: landed at {say(path[0])}" + (f" to {say(path[-1])}" if len(path) > 1 else "")
            line += f" and moved the clay up to {say(most)}." if most else "."
            said.append(line + (f" Warning: it thinned the wall from {say(was)} to {say(left)}." if left < was / 2 else ""))
        if picture:
            rows += show(part, strokes, states, landed, meters)
    save(out, glb(file.json, file.bytes))
    if picture:
        sheet = page("Strokes", ["Only the brushed part is shown. The green ring marks the clay each stroke reaches. When a stroke moves clay, the third frame shows the same spot from the side."], rows)
        try:
            picture.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(picture)
        except OSError as e:
            raise Unreadable(f"Could not save {picture.name}: {e.strerror or e}.") from None
    return "\n".join([f"{out}: {len(said)} {'stroke' if len(said) == 1 else 'strokes'}, made in {time.perf_counter() - start:.1f} s.", *said])


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):  # Windows cannot pipe every name otherwise
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, metavar="MODEL.glb")
    ap.add_argument("strokes", type=Path, metavar="STROKES.json")
    ap.add_argument("--out", type=Path, required=True, metavar="NEW.glb")
    ap.add_argument("--show", type=Path, metavar="PICTURE.png", help="draw every stroke before and after, with a ring around the clay it reaches")
    args = ap.parse_args()
    try:
        print(brush_clay(args.model, args.strokes, args.out, args.show))
    except Unreadable as e:
        raise SystemExit(str(e)) from None
