"""Push, pull, swell, sink, crease or smooth local areas on a clay model you already have.

python brush_clay.py MODEL.glb STROKES.json --out NEW.glb --show strokes.png

First look at the model: turnaround_sheet.py MODEL.glb --ruler --out turn.png. Find what is wrong and read its place off
the ruler in that picture. Write a stroke there, run this and look at strokes.png. Then change a number and run it again.
MODEL.glb is never changed, so strokes never add up, and the same strokes always give the same file.
For a finer ruler, add --around X Y Z HEIGHT to turnaround_sheet.py. file_summary.py prints the name of every part.

    {"parts": {
       "Head": [
         {"name": "eyes", "from": "front", "at": [0.036, 0.133], "wide": 0.03, "keep": true, "mirror": true},
         {"name": "dent in the crown", "from": [135, 30], "at": [0, 0.17], "wide": 0.09, "smooth": 1},
         {"name": "cheek", "from": [45, 0], "at": [-0.015, 0.095], "wide": 0.06, "swell": 0.007, "mirror": true},
         {"name": "brow", "from": "front", "at": [[0.014, 0.156], [0.034, 0.162], [0.052, 0.154]], "wide": 0.026,
          "move": [0, 0, 0.005], "mirror": true},
         {"name": "lid fold", "from": "front", "at": [[0.02, 0.139], [0.034, 0.146, 0.8], [0.05, 0.138]], "wide": 0.006,
          "crease": 0.0012, "mirror": true}]}}

Works on any closed GLB in plain clay and one material, from any program. Numbers are meters. Y is up, the front faces +Z and
the model's own left is +X. To write centimeters, add "unit": 0.01; it scales every length in the file. List strokes under the
name of their part, or GROUP/PART if several groups have a part of that name. Each one works on the clay the ones above it left.
Other parts do not change, and neither do points out of a stroke's reach. Clay within a stroke gets as many triangles as it
needs. A coarse model keeps its corners; "smooth" rounds them.

Each stroke has a name, "from", "at", "wide" and one of these:

  move      [x, y, z]. How far the clay in the middle goes. The rest follows less and less.
  swell     How far the clay rises out of its own surface. Below 0 it sinks. Use it to add or take away clay.
  crease    Presses a sharp groove into the clay along a path (for folds, eyelid lines, wrinkles and seams), or below 0
            pinches up a sharp ridge (also where two planes meet in an edge). This is real shape from every angle, not a
            shading trick, and the clay beside a groove rises a little so it looks sculpted, not scratched in. About a fifth
            of "wide" gives a clear crease, and half that a light one. Shape the forms on both sides first (swell a cheek
            before creasing beside it), and do not smooth over a crease later (smoothing wipes it out). Where an open gap
            already exists (like between separate lips), no crease is needed. A long, very narrow line needs many triangles;
            for straight seams on hard surfaces, cutting a thin hard shape out in build_clay.py is lighter.
  smooth    Above 0, up to 1 for all the way. The clay around the stroke flows smoothly across it, filling dents and evening
            bumps. One place only (no path or "through"). Make "wide" a third wider than the dent; on a form that should bulge
            there, swell it a little afterwards.
  keep      true. Nothing within this stroke moves in the strokes below it, and clay just beside it moves less.
            On thin clay add "through": true to hold both sides.

Where it lands:

  from      The view you read the place in: "front", "back", "left", "right", "top", "bottom", or [yaw, elevation] as written
            over the picture. The stroke lands on the clay you see there, even behind another part.
            Where several parts meet, each needs a stroke of its own.
  at        The two numbers on the ruler: along the bottom, then up the side. A list of places makes one smooth path. It fades
            out half its width past each end.
            A crease needs two or more places and fades out at both ends by default. Any place can take an optional third
            number (above 0, up to 1) for how full the crease is there; smaller numbers make it shallower and narrower so
            the line looks natural and uneven. Giving an end a third number keeps it full without fading out (use 1 to run a
            fold off a hem, stop a seam against another seam, or join two creases end to end).
  wide      How wide the stroke is, all the way across, measured along the surface. Halfway to its edge it moves half as far.
            A form that is only near stays put, like the other lip or a hand beside a hip.
  around    true, only with a crease. Presses it all the way around the form as one closed ring, for posts, wrists, necks and
            collars. Pick a view that shows the ring as a line. The cut goes straight through the form there and on past
            both ends of the path, and only the middle of the path has to land. Nothing fades out.
  through   true also moves the clay behind, as deep as the stroke is wide. Use it for cloth, ears, fingers and walls; without it
            they thicken or tear. With a crease, both sides of cloth fold together as one (a very deep fold still thins thin
            cloth). To bend a tip or hem, put "at" on its very end and make "wide" twice the length you want to bend.
  mirror    true repeats the stroke across x = 0. Where the two overlap they melt together, so nothing moves sideways on x = 0.

If a stroke misses, or would push the clay through itself, nothing is saved. The message names it and says what to change.
"""
import argparse
import json
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image

from build_clay import curve, glb, known, numbers, opened, primitive, save
from creases import normals_to_write
from file_summary import misfits, textured
from model import File, Part, Unreadable, facing, listed, named, unit
from picture import VIEWS, Camera, angle, draw, mark, on_paper, page, ruler, start
from reference_overlay import SPOT
from soft_clay import Clay, along, beside, between, blended, cast, gap, lifted, onto, sides, turned
from surface import surface

DOES = "move", "swell", "crease", "smooth", "keep"
FINE = 24          # triangles across a stroke
CREASE = 16        # the same for a crease, which needs fewer because it has edges right on its line
MOST = 3_000_000   # triangles in one part, to limit memory
LONG = 100         # how many times its width a crease may be long, with its mirrored copy and the far side of a sheet. Longer takes minutes
ROUNDS = 15        # once its line is cut in, a crease that asks for smaller triangles more often than this will never have enough
SPIKE = 5          # how many times its width a stroke may move the clay. Farther takes minutes and only makes a spike


# Reading the source

def load(path, parts):
    """The size of its numbers, and the strokes for each part of the model, by its number."""
    source = opened(path)
    if not isinstance(source, dict) or not isinstance(source.get("parts"), dict) or not source["parts"]:
        raise Unreadable('The source needs "parts", with at least one part of the model holding a list of strokes.')
    known("The source", source, ["unit", "parts"])
    unit, wanted = numbers('"unit"', source.get("unit", 1), above=0), {}
    for part, strokes in source["parts"].items():
        number, *more = named([part], parts)
        if more:
            raise Unreadable(f"{part} holds {len(more) + 1} parts: {listed(parts[n].title for n in (number, *more))}. Give strokes for one part at a time, and rename parts that share a name.")
        if not isinstance(strokes, list) or not strokes:
            raise Unreadable(f"{part} needs a list of one or more strokes. Add a stroke or remove the part.")
        wanted.setdefault(number, []).extend(read_stroke(part, i, s, unit) for i, s in enumerate(strokes, 1))
    return unit, wanted


def read_stroke(part, place, given, unit):
    if not isinstance(given, dict) or not isinstance(given.get("name"), str) or not given["name"].strip():
        raise Unreadable(f'{part}: stroke {place} needs a "name".')
    where = f"{part}, {given['name']}"
    does = [k for k in DOES if k in given]
    if len(does) != 1:
        raise Unreadable(f"{where} must have exactly one of {', '.join(DOES)}.")
    does = does[0]
    known(where, given, ["name", does, "from", "at", "wide", *(["through"] if does != "smooth" else []), *(["around"] if does == "crease" else []), "mirror"])
    s = {"through": False, "around": False, "mirror": False, **given, "where": where, "does": does}
    for key in ("through", "around", "mirror"):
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
    rows, counts = given["at"] if path else [given.get("at")], (2, 3) if does == "crease" else (2,)
    rows = [numbers(f"{where}: place {i}" if path else f'{where}: "at"', row, *counts) for i, row in enumerate(rows, 1)]
    s["at"] = np.array([row[:2] for row in rows]) * unit
    if any((a == b).all() for a, b in pairwise(s["at"])):
        raise Unreadable(f"{where}: two places in a row are the same. Move or remove one.")
    if does == "smooth" and len(rows) > 1:
        raise Unreadable(f'{where}: "smooth" works around one place. Write a stroke for each.')

    s["wide"] = numbers(f'{where}: "wide"', given.get("wide"), above=0) * unit
    if does == "move":
        s["move"] = numbers(f'{where}: "move"', s["move"], 3) * unit
    elif does == "swell":
        s["swell"] = numbers(f'{where}: "swell"', s["swell"]) * unit
    elif does == "crease":
        if len(rows) < 2:
            raise Unreadable(f'{where}: a crease needs a path of two or more places in "at".')
        s["crease"] = numbers(f'{where}: "crease"', s["crease"]) * unit
        s["full"] = [numbers(f"{where}: the third number (how full the crease is) of place {i}", float([*row, 1][2]), above=0, most=1) for i, row in enumerate(rows, 1)]
        s["fades"] = [len(row) < 3 and not s["around"] for row in (rows[0], rows[-1])]
    elif does == "smooth":
        s["smooth"] = numbers(f'{where}: "smooth"', s["smooth"], above=0, most=1)
    elif s["keep"] is not True:
        raise Unreadable(f'{where}: "keep" must be true.')
    if does in ("move", "swell", "crease") and (times := np.linalg.norm(s[does]) / s["wide"]) > SPIKE:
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
    path = curve(s["at"] @ [way * over for _, way in view.ruler()], s["wide"] / FINE) @ axes
    for i, place in enumerate(places := path[len(path) // 2:][:1] if s["around"] else path):
        if i % 32 == 0:  # only the clay beside the next few places, or a slanted path looks through nearly all of it
            some = places[i:i + 32, :2]
            near = seen[((seen[..., :2].min(1) <= some.max(0)) & (seen[..., :2].max(1) >= some.min(0))).all(1)]
        high = cast(near, place[:2], np.ptp(seen[..., 2]))[0]
        if len(high) < 2 and flip:
            raise Unreadable(f'{s["where"]} lands, but its mirrored copy misses. Move it, or remove "mirror" and add a stroke for the other side.')
        if len(high) < 2:
            # A little inside a triangle that is not edge-on, so a stroke at that place is sure to land.
            size = np.abs(facing(clay.points, clay.faces) @ axes[:, 2])
            flat = seen[size > 1e-6 * size.max()] * [1, 1, 0]
            spots, far = onto(0.99 * flat + 0.01 * flat.mean(1, keepdims=True), place * [1, 1, 0])
            here, there = (say([axes @ spot @ way for _, way in view.ruler()]) for spot in (place, spots[far.argmin()]))
            raise Unreadable(f"{s['where']} misses. In that view there is no clay at {here}. The nearest is at {there}.")
        found.append([[*place[:2], z] for z in (high[0], max(high[1], high[0] - s["wide"]))])
    if s["around"]:
        return ring(clay, path, axes, found[0][0], s["wide"], s["where"])
    front, back = (np.array(found) @ axes.T).transpose(1, 0, 2)
    for a, b in pairwise(front):
        if np.linalg.norm(b - a) > s["wide"] / 2:
            raise Unreadable(f"{s['where']} jumps from one form to another, from {say(a)} to {say(b)}. "
                             "End it before that and give the other form a stroke of its own."
                             + " If there is already an open gap between the forms (such as between separate lips), no crease is needed." * (s["does"] == "crease"))
    return front, back


def ring(clay, path, axes, start, wide, where):
    """The line all the way around the clay where a cut along the path, straight through in the view, comes out, and what is straight in from it.

    It is the one that goes through `start`. The path runs on past both its ends.
    """
    clay, flat = Clay(clay.points, clay.faces, clay.shading), path * [1, 1, 0]
    size = 2 * np.linalg.norm(np.ptp(clay.points, axis=0))
    flat = np.concatenate([flat[:1] + size * unit(flat[:1] - flat[1:2]), flat, flat[-1:] + size * unit(flat[-1:] - flat[-2:-1])])
    while True:
        aside = beside(clay.points @ axes * [1, 1, 0], flat, np.tile([0, 0, 1], (len(flat), 1)))[1]
        side, edges = sides(clay.faces, len(clay.points))
        long = np.linalg.norm(np.subtract(*clay.points[edges].transpose(1, 0, 2)), axis=1)
        wanted = (np.abs(aside)[clay.faces].min(1) < long[side].max(1)) & (long[side].max(1) > wide / 8)
        if not wanted.any():
            break
        clay.split(side, edges, long, wanted)
    left = aside > 0
    crossed = left[edges[:, 0]] != left[edges[:, 1]]
    if not crossed.any():
        raise Unreadable(f"{where} runs along the very end of the clay. Move it a little inward.")
    a, b = aside[edges].T
    share = (a / np.where(crossed, a - b, 1))[:, None]
    spots = (1 - share) * clay.points[edges[:, 0]] + share * clay.points[edges[:, 1]]
    # Every triangle the cut goes through has two such edges, and so has every such edge two triangles. Go from one to the next.
    faces = np.flatnonzero(crossed[side].any(1))
    ends = side[faces][crossed[side[faces]]]
    order, other = np.argsort(ends, kind="stable"), np.empty(len(ends), int)
    other[order[::2]], other[order[1::2]] = order[1::2], order[::2]
    first = here = np.linalg.norm(spots[ends] - axes @ start, axis=1).argmin()
    found = []
    while not found or here != first:
        found.append(here)
        here = other[here ^ 1]
    front, ways = spots[ends[found]], unit(facing(clay.points, clay.faces[faces[np.array(found) // 2]]))
    back = np.nan_to_num(clay.across(ways, front, wide)[0], nan=np.inf)
    thick = np.linalg.norm(back - front, axis=1)
    # Nothing is behind solid clay, or where the ring itself comes by on the other side.
    thick[thick > wide] = 0
    thick[((gap(front - thick[:, None] * ways, front) < wide / 2) & (ways @ ways.T < 0)).any(1)] = 0
    back = front - np.median(thick) * ways
    front, back = (np.concatenate([rows, rows[:1]]) for rows in (front, back))
    gone = distances(front)
    places = np.linspace(0, gone[-1], int(np.ceil(gone[-1] / wide * FINE)) + 1)
    return [np.stack([np.interp(places, gone, column) for column in rows.T], 1) for rows in (front, back)]


def measured(clay, front, back, through, wide, times):
    """What a stroke is measured from: places on the clay, close together so the sides of a path do not come out rippled.

    With `through` it is measured from the lines between front and back, and those places are the clay on both sides of them.
    """
    front, back = np.split(curve(np.c_[front, back], wide / FINE / times), 2, 1)
    if not through:
        return front, None
    inside = np.concatenate([front[::times] + t * (back[::times] - front[::times]) for t in np.linspace(0, 1, times + 1)])
    rows, spots = clay.under(inside)
    ways, groups = unit(facing(clay.points, clay.faces[rows])), len(rows) // 100 + 1 if times < 8 else 1
    # A few at a time, or each looks through all the clay beside a long crease.
    ends = np.concatenate([clay.across(*some, wide)[0] for some in zip(np.array_split(ways, groups), np.array_split(spots, groups))])
    return np.concatenate([spots, ends[np.isfinite(ends).all(1)]]), (front, back)


def lined(clay, s, front, deep, over, faces):
    """The line of a crease on the clay, in rows of x, y, z, how full and how open it is there, whether it is past the end of the clay, and which way is out."""
    wide, points, axes = s["wide"], np.unique(faces), s["from"].axes() * over[:, None]
    rows = curve(np.c_[s["at"], 0 * s["at"][:, 0], s["full"]], wide / FINE)
    if s["around"]:  # behind the clay it is as full as in front
        rows = between(rows, along(np.stack([*(front * over @ way for _, way in s["from"].ruler()), 0 * front[:, 0]], 1), rows[:, :3]))
    full, past = rows[:, 3], np.zeros(len(front))
    near = np.concatenate([gap(some, clay.points[points]).argmin(1) for some in np.array_split(front, len(front) // 100 + 1)])
    out = clay.outward(faces, wide / 2, points[near])[points[near]]
    gone, closes = distances(front) / distances(front)[-1], []
    for fades, t in zip(s["fades"], (gone, 1 - gone)):
        full = full * fade(1 - 3 * t) if fades else full
    if not full.any():
        raise Unreadable(f'{s["where"]} is too short to show, as a crease fades out at both ends. Make the path at least half as long as "wide".')
    for fades, end, before in zip(s["fades"], (0, -1), (1, -2)):
        if fades or s["around"] or s["mirror"] and abs(front[end, 0]) < wide / 8:  # its mirrored copy goes on from there
            continue
        # Any other end closes over a quarter of the width, half of it past the end, so two that meet make one line.
        # But where the clay ends right behind it, like at a hem, the line runs off.
        way = unit(front[end] - front[before]) * wide
        place = (front[end] + way / 4) @ axes
        closes.append((end, (np.abs(cast(clay.points[clay.faces] @ axes, place[:2])[0] - place[2]) < wide / 2).any()))
        if not closes[-1][1]:  # the last bit of clay already faces the other way
            back = np.abs(distances(front) - distances(front)[end])
            out[back < wide / 2] = out[np.flatnonzero(back >= min(wide / 2, back.max()))[end]]
            past[end] = 1
        front, full, past, out = (np.insert(rows, len(rows) if end else 0, row, 0) for rows, row in (
            (front, front[end] + way / (8 if closes[-1][1] else 2)), (full, full[end]), (past, past[end]), (out, out[end])))
    line = curve(np.c_[front, full, np.ones(len(front)), past, out], wide / FINE / 2)
    if s["around"]:
        line[-1] = line[0]
    if deep:  # so the lines straight in from it never cross inside the clay
        gone = distances(line)
        apart = np.abs(gone[:, None] - gone)
        apart = np.minimum(apart, gone[-1] - apart) if s["around"] else apart
        line[:, 6:] = unit(np.exp(-(apart / deep / 2) ** 2) @ line[:, 6:])
    for end, does in closes:
        gone = distances(line)
        line[:, 4] *= fade(1 - 4 * np.abs(gone - gone[end]) / wide) if does else 1
    return line


def distances(path):
    """How far along a path each of its places is."""
    return np.r_[0, np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1).cumsum()]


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

    The points come once for the stroke and once for its mirrored copy. `kept` lists for every "keep" what must not move: places and how far around them.
    """
    first, clay, half = clay, Clay(clay.points, clay.faces, clay.shading), s["wide"] / 2
    fine = s["wide"] / (CREASE if s["does"] == "crease" else FINE)
    lands = [land(clay, s, flip, say) for flip in (False, True)[:1 + s["mirror"]]]
    deep = [np.linalg.norm(np.subtract(*ends), axis=1).max() * s["through"] for ends in lands]
    if s["does"] == "crease" and (long := sum(distances(front)[-1] * (1 + (most > 0)) for (front, _), most in zip(lands, deep)) / s["wide"]) > LONG:
        raise Unreadable(f'{s["where"]} is too long for how narrow it is, and would take minutes and far too many triangles. Make "wide" at least '
                         f'{say(1.01 * long / LONG * s["wide"])}, or the path shorter. A straight seam is lighter as a thin hard shape cut out in build_clay.py.')
    times = 2 if s["does"] == "crease" else 8  # `pressed` evens out the ripples itself
    path, seeds = lands[0][0], [measured(clay, *ends, most > 0, s["wide"], times) for ends, most in zip(lands, deep)]
    wide = 1.25 * half if s["does"] == "smooth" else half  # it also needs the clay just outside
    lines, left, rounds = [], [], 0
    while True:
        rounds += len(lines) > 0
        if rounds > ROUNDS:
            raise Unreadable(f"{s['where']} does not come out clean, as the clay or the path bends too sharply for it. "
                             'Make "wide" or "crease" smaller, or keep the path away from the bend.')
        if len(clay.faces) > MOST:
            raise Unreadable(f"{s['where']} needs more than {MOST:,} triangles. Move it less or make it wider.")
        far, near = zip(*(clay.reach(places, wide, core) for places, core in seeds))
        near = np.any(near, 0)
        if not lines:  # else it could take away the edges on them
            clay.swap(near)
        side, edges = sides(clay.faces, len(clay.points))
        long = np.linalg.norm(np.subtract(*clay.points[edges].transpose(1, 0, 2)), axis=1)
        wanted = near & (long[side].max(1) > fine)
        if s["does"] == "crease" and not wanted.any():
            if not lines:
                lines = [lined(clay, s, front, most, np.array([way, 1, 1]), clay.faces[clay.reach(front, half)[1]])
                         for (front, _), most, way in zip(lands, deep, (1, -1))]
                left = [np.zeros(0)] * len(lines)
                # Straight in from the line, not along the view, so both sides of a sheet bend at the same place.
                seeds = [measured(clay, line[:, :3], line[:, :3] - most * line[:, 6:], most > 0, s["wide"], times)
                         for line, most in zip(lines, deep)]
                continue
            free = freedom(clay, s, kept) > 0
            for k, (line, away) in enumerate(zip(lines, far)):
                left[k] = clay.cut(line[:, :3], line[:, 6:], deep[k], np.where(free, away, np.nan), fine, left[k])
                if len(clay.points) > len(free):
                    break
            if len(clay.points) > len(free):
                continue
        if not wanted.any():
            spots = [clay.points[d < half] for d in far]
            if s["does"] == "keep":
                kept.append([(places, half, core) for places, core in seeds])
                return first, path, spots, np.zeros((1, 3))
            by = pressed(clay, s, lines, deep, left, far, kept) if lines else moves(clay, s, seeds, far, clay.faces[near], kept)
            # A stroke stretches some triangles. Those are halved too.
            after = np.linalg.norm(np.subtract(*(clay.points + by)[edges].transpose(1, 0, 2)), axis=1)
            wanted = near & ((after * (long > fine / 16))[side].max(1) > fine)
            long = np.maximum(long, after)
        if not wanted.any():
            if not np.linalg.norm(by, axis=1).max() > 1e-6 * np.abs(clay.points).max():
                raise Unreadable(f'{s["where"]} moves nothing. Give it a larger amount, place it farther from any "keep", or with "mirror" move it off x = 0.')
            moved = by[clay.faces].any(2)
            rows = moved.any(1)
            corners = [aside[clay.faces[rows]] for aside in left]
            apart = [np.where(aside == 0, np.sign(np.nansum(aside, 1, keepdims=True)), 0).ravel() for aside in corners]
            shading = turned(clay.points, clay.faces[rows], clay.shading[rows], by, apart)
            clay.points = clay.points + by
            if s["does"] == "smooth":  # the old bumps are gone, so their shading goes too
                new = s["smooth"] * evened(np.min(far, 0), half)[clay.faces[rows]][:, :, None]
                shading = unit((1 - new) * shading + new * normals_to_write(clay.points, clay.faces)[rows])
            clay.shading = clay.shading.copy()
            clay.shading[moved] = shading[moved[rows]]
            return clay, path, spots, by
        clay.split(side, edges, long, wanted)


def freedom(clay, s, kept):
    """How much of a stroke the "keep" strokes above it let through at every point, from 0 to 1."""
    room, loose = s["wide"] / 4, np.ones(len(clay.points))
    for places, held, core in sum(kept, []):
        loose *= 1 - fade((clay.reach(places, held + room, core)[0] - held) / room)
    return loose


def pressed(clay, s, lines, deep, left, far, kept):
    """How far a crease moves every point. All beside one place of its line goes the same way, so both sides of a sheet do too."""
    half, by, total = s["wide"] / 2, np.zeros((len(clay.points), 3)), np.zeros(len(clay.points))
    for line, most, aside, away in zip(lines, deep, left, far):
        rows, gone = np.flatnonzero(away < half), distances(line[:, :3])
        points, aside, away = lifted(clay.points[rows], line[:, :3], line[:, 6:], most), np.abs(aside[rows]), away[rows]
        # It was measured from the nearest place of the line. Take off how far that is along the line, and right beside it go by `left`.
        place, across = beside(points, line[:, :3], line[:, 6:])
        extra = np.interp(place, np.arange(len(line)), gone) - gone[place.round().astype(int)]
        away = np.sqrt(np.maximum(away ** 2 - extra ** 2, 0))
        away = np.where(np.isnan(aside), away, away + fade(4 * away / half) * (aside - away))
        full, open_, past, *out = blended(points, line[:, :3], line[:, 3:], half / 8).T
        # Where the line runs off the end of the clay, the side it comes out at goes down with it, less and less farther below.
        below = np.maximum(((between(line[:, :3], place) - points) * unit(np.stack(out, 1))).sum(1), 0)
        away += past * (np.abs(across) - away)
        sinks = 1 - past * (1 - fade(below / np.sqrt(np.maximum(half ** 2 - across ** 2, 1e-12 * half ** 2))))
        # Sharp on the line and flat at the edge. A ridge like that makes two planes meet. A groove also raises the clay beside it a
        # little, or it looks scratched in.
        t = np.minimum(away / half * 2 / (1 + full), 1)
        amount = s["crease"] * full * open_ * sinks * (1 - t) ** 2 * (1 - 3 * t * (s["crease"] > 0))
        # Where a line and its mirrored copy overlap, the nearer one counts more, and all right on it.
        share = 1 / np.maximum(1 - fade(away / half), 1e-6) - 1
        by[rows] -= (share * amount)[:, None] * unit(np.stack(out, 1))
        total[rows] += share
    return (freedom(clay, s, kept) / np.maximum(total, 1e-300))[:, None] * by


def moves(clay, s, seeds, far, faces, kept):
    """How far a stroke moves every point. `faces` are those it reaches."""
    half, fine = s["wide"] / 2, s["wide"] / FINE
    shares = np.array([evened(d, half) if s["does"] == "smooth" else fade(d / half) for d in far])
    loose = freedom(clay, s, kept)
    if s["does"] == "move":
        ways = s["move"] * np.array([[[1, 1, 1]], [[-1, 1, 1]]])[:len(far)]
    elif s["does"] == "swell":
        ways = s["swell"] * clay.outward(faces, max(2 * fine, abs(s["swell"])))[None]
    else:
        ways = s["smooth"] * np.array([carried_on(clay, s, d, places[0], faces) - clay.points for d, (places, _) in zip(far, seeds)])
    # A stroke and its mirrored copy melt together. The nearer one counts more, and all where it is full, so together they are no
    # wider and go no farther than each would alone, also right on the middle.
    weight = shares / np.maximum(1 - shares, 1e-6)
    share = loose * (weight * shares).sum(0) / np.maximum(weight.sum(0), 1e-300)
    return (share / np.maximum(shares.sum(0), 1e-300))[:, None] * (shares[:, :, None] * ways).sum(0)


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
    """How thick the clay was and is now, where a stroke thinned it most. Measured straight in at about a hundred of the points that moved most.

    Only what was on the far side before counts, so the two sides of a nose pulled out of a head are not a thin wall.
    """
    before, far = Clay(clay.points - by, clay.faces, clay.shading), np.linalg.norm(by, axis=1)
    rows = np.argsort(-far, kind="stable")[:(far > far.max() / 4).sum()]
    rows, thick, ways = rows[::len(rows) // 100 + 1], [], []
    for shape in (before, clay):
        push = np.repeat(facing(shape.points, shape.faces), 3, 0)
        way = unit(np.stack([np.bincount(shape.faces.ravel(), column) for column in push.T], 1)[rows])
        # A stroke cannot halve clay that is more than four times as thick as it moves.
        ends, other = shape.across(way, shape.points[rows], 4 * far.max())
        thick.append(np.linalg.norm(ends - shape.points[rows], axis=1))
        ways.append(way)
    wall = np.isfinite(np.sum(thick, 0)) & ((ways[0] * unit(facing(before.points, before.faces[other]))).sum(1) < -0.8)
    return min(zip(*np.array(thick)[:, wall]), key=lambda pair: pair[1] / pair[0], default=(1, 1))


def wrong(part, clay):
    """A place where the surface is broken once it is saved, if there is one."""
    points = held(part, clay.points).astype(float) @ part.matrix[:3, :3].T + part.matrix[:3, 3]
    return next((places[0].reshape(-1, 3).mean(0) for places in surface(Part(part.name, points, clay.faces))[0].values() if len(places)), None)


def brush(part, strokes, say):
    """The clay before the first stroke and after each one, what each did, and whether all of it is shaded anew.

    What a stroke did is its path, the points it reached, how far it moved them and `thinned`.
    """
    if (place := wrong(part, Clay(*part.welded))) is not None:
        raise Unreadable(f"{part.title} already has a broken surface near {say(place)}. Repair it first. file_summary.py shows every spot.")
    # Shading that rounds off a sharp edge only fits large triangles. If it does not fit in the end, the strokes start again from shading that does.
    for shading in [None] if part.normals is None else [part.shading[part.whole], None]:
        states, landed, kept = [Clay(*part.welded, shading)], [], []
        for s in strokes:
            clay, path, spots, by = apply(states[-1], s, kept, say)
            if by.any() and (place := wrong(part, clay)) is not None:
                def works(change, kept):
                    clay, _, _, by = apply(states[-1], {**s, **change}, kept, say)
                    was, left = thinned(clay, by) if wrong(part, clay) is None else (1, 0)
                    return left >= was / 2

                def freed(some):
                    """Whether the stroke works when these keeps above it hold the clay all the way through."""
                    try:
                        return works({}, [deeper[n] if n in some else keep for n, keep in enumerate(kept)])
                    except Unreadable:  # they hold all of it
                        return False
                keeps, deeper = [(before, k) for before, k in zip(states, strokes) if k["does"] == "keep"], []
                shallow = [n for n, (_, k) in enumerate(keeps) if s["through"] and not k["through"]]
                try:
                    for before, k in keeps if shallow else []:
                        apply(before, {**k, "through": True}, deeper, say)
                except Unreadable:  # that needs too many triangles
                    shallow = []
                if shallow and freed(shallow):
                    # Leave out what it can do without, one at a time, until it needs all that are left.
                    while fewer := next((some for n in shallow if len(shallow) > 1 and freed(some := [m for m in shallow if m != n])), None):
                        shallow = fewer
                    raise Unreadable(f"{s['where']} pushes the clay through itself near {say(place)}. "
                                     f'The "keep" in {" and ".join(keeps[n][1]["name"] for n in shallow)} holds only one side of the clay. Add "through": true there. Nothing was saved.')
                deep = np.linalg.norm(np.subtract(*land(states[-1], s, False, say)), axis=1).min()
                thin = not s["through"] and s["does"] in ("move", "crease") and 0 < deep < 0.99 * s["wide"]
                fix = [f'The clay is only {say(deep)} thick there. "through": true moves both sides together.'] if thin else []
                began = time.perf_counter()
                for half in range(1, 7):
                    if time.perf_counter() - began > 30:  # a long crease takes a while each time
                        break
                    amount = s[s["does"]] / 2 ** half
                    if works({s["does"]: amount}, kept):
                        fix.append(f'"{s["does"]}": {f"{amount:g}" if s["does"] == "smooth" else say(amount)} works and keeps at least half the thickness.')
                        break
                fix = " ".join(fix) or f'Make it wider or "{s["does"]}" smaller, or place it somewhere else.'
                raise Unreadable(f"{s['where']} pushes the clay through itself near {say(place)}. {fix} Nothing was saved.")
            states.append(clay)
            landed.append((path, spots, np.linalg.norm(by, axis=1).max(), thinned(clay, by) if by.any() else (1, 1)))
        if shading is None or not len(misfits(Part(part.name, clay.points, clay.faces, normals=clay.shading))):
            return states, landed, shading is None and part.normals is not None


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
        raise Unreadable(f"{part.title} has {' and '.join(found)}. The brush only works on plain clay in one material.")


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
    return max([*cast(seen, place[:2])[0], place[2]]) - place[2]


def show(part, strokes, states, landed, meters, others):
    """Every stroke in a row: before, with a ring around the clay it reaches, after, and after from the side. Other parts are faint."""
    rows, parts = [], [Part(part.name, clay.points, clay.faces, normals=None if part.normals is None else clay.shading) for clay in states]
    for s, before, after, (path, spots, *_) in zip(strokes, parts, parts[1:], landed):
        center, view = (path.min(0) + path.max(0)) / 2, s["from"]
        height = 1.3 * (np.linalg.norm(np.ptp(path, 0)) + s["wide"])
        front = Camera(view.yaw, view.elevation, tuple(center), height)
        # From the side where less clay is in front of the stroke.
        side = min((Camera(view.yaw + turn, 0, tuple(center), height) for turn in (90, -90)), key=lambda camera: hidden(before, camera, path[len(path) // 2]))
        row = []
        for shape, camera, when in [(before, front, "before"), (after, front, "after"), (after, side, "after")][:1 if s["does"] == "keep" else 3]:
            around = draw(others, camera, (420, 420))
            around.putalpha(around.getchannel("A").point(lambda full: full // 3))
            tile = on_paper(Image.alpha_composite(around, draw([shape], camera, (420, 420))))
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
    meters, wanted = load(source, file.parts)
    said, rows = [], []

    def say(place):
        """In the source's own numbers, ready to paste into it."""
        digits = 5 - int(np.ceil(np.log10(np.ptp(part.points, 0).max() / meters)))
        return json.dumps((np.round(np.asarray(place) / meters, digits) + 0.0).tolist())
    for number, part in enumerate(file.parts):
        if number not in wanted:
            continue
        confirm_plain(file, part)
        strokes = wanted[number]
        states, landed, anew = brush(part, strokes, say)
        put(file, part, states[-1])
        for s, (path, _, most, (was, left)) in zip(strokes, landed):
            line = f"{s['where']}: landed at {say(path[0])}" + (", all the way around" if s["around"] else f" to {say(path[-1])}" if len(path) > 1 else "")
            line += f" and moved the clay up to {say(most)}." if most else "."
            said.append(line + (f" Warning: it thinned the wall from {say(was)} to {say(left)}." if left < was / 2 else ""))
        if anew:
            said.append(f"{part.title}: its old shading no longer fit the new shape, so the whole part was reshaded.")
        if picture:
            rows += show(part, strokes, states, landed, meters, [p for p in file.parts if p is not part])
    save(out, glb(file.json, file.bytes))
    if picture:
        sheet = page("Strokes", ["Other parts are faint, even where they are in front. The green ring marks the clay each stroke reaches. When a stroke moves clay, the third frame shows the same spot from the side."], rows)
        try:
            picture.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(picture)
        except OSError as e:
            raise Unreadable(f"Could not save {picture.name}: {e.strerror or e}.") from None
    count = sum(map(len, wanted.values()))
    return "\n".join([f"{out}: {count} {'stroke' if count == 1 else 'strokes'}, made in {time.perf_counter() - start:.1f} s.", *said])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, metavar="MODEL.glb")
    ap.add_argument("strokes", type=Path, metavar="STROKES.json")
    ap.add_argument("--out", type=Path, required=True, metavar="NEW.glb")
    ap.add_argument("--show", type=Path, metavar="PICTURE.png", help="draw every stroke before and after, with a ring around the clay it reaches")
    start(lambda args: brush_clay(args.model, args.strokes, args.out, args.show), ap)
