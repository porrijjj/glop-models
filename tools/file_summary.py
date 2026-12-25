"""List what is in a model file, whether its surface is closed and whether its clay is plain.

python file_summary.py MODEL.glb --out summary.png

Ends with exit code 1 if anything is wrong.
"""
import numpy as np

from model import bounds, facing, joined, unit
from picture import TROUBLE, closeness, command, draw, frame, length, mark, on_paper, page, run
from surface import overlapping, surface

VIEWS = [(30, 20), (210, 20), (120, -20), (300, 60)]
NEUTRAL = 0.1    # how far apart red, green and blue can look, from 0 to 1
SAME = 1 / 255   # colors closer than this look the same
LOOKS_PLAIN = {"KHR_materials_unlit"}
CROSSING, MISFIT = "pair of crossing faces", "face with wrong normals"
LEAN = 25        # degrees. Every way to smooth or crease that we tried stays under 15


def looks(parts):
    """Why the clay is not plain, and the colors it uses."""
    found = [f"{p.name} has painted color" for p in parts if p.painted]
    colors = []
    for material in (m for p in parts for m in p.materials):
        base = (material or {}).get("pbrMetallicRoughness", {})
        color = on_screen(np.array(base.get("baseColorFactor", [1, 1, 1])[:3]))
        if not any(np.abs(color - c).max() < SAME for c in colors):
            colors.append(color)
        if material is None:
            continue
        name = material.get("name") or "Unnamed material"
        if textured(material):
            found.append(f"{name} uses a texture")
        if np.ptp(color) > NEUTRAL:
            found.append(f"{name} is not a neutral color")
        if material.get("alphaMode", "OPAQUE") != "OPAQUE":
            found.append(f"{name} is transparent")
        if base.get("metallicFactor", 1) > 0.5:
            found.append(f"{name} is metallic")
        if any(material.get("emissiveFactor", [])):
            found.append(f"{name} glows")
        found += [f"{name} uses {e}" for e in sorted(set(material.get("extensions", {})) - LOOKS_PLAIN)]
    return list(dict.fromkeys(found)), colors


def on_screen(color):
    """glTF stores light. This is how bright it looks, as in a color picker."""
    return np.where(color > 0.0031308, 1.055 * np.maximum(color, 0.0031308) ** (1 / 2.4) - 0.055, 12.92 * color)


def textured(material):
    return any(k.endswith("Texture") or isinstance(v, dict) and textured(v) for k, v in material.items())


def many(count, what):
    noun = next(n for n in ("edge", "shape", "pair", "face") if n in what)
    return f"{count:,} " + (what if count == 1 else what.replace(noun, noun + "s", 1))


def misfits(part):
    """The corners of every face whose normals cannot belong to this shape, or are no direction at all.

    However a shape is smoothed or creased, a normal leans about as far from the middle of the faces around it as they do, or less.
    Some programs go past that at one corner, but none turns a normal away from every face around it.
    """
    if part.normals is None:
        return np.empty((0, 3, 3))
    points, faces = part.welded
    normals, way, place = part.normals[part.whole], unit(facing(points, faces)), faces.ravel()
    middle = unit(np.stack([np.bincount(place, np.repeat(along, 3), len(points)) for along in way.T], 1))

    def lean(ways):
        return np.degrees(np.arccos(np.clip((ways.reshape(-1, 3) * middle[place]).sum(1), -1, 1)))
    most = np.zeros(len(points))
    np.maximum.at(most, place, lean(np.repeat(way, 3, 0)))
    past = (lean(normals) - most[place]).reshape(-1, 3)
    return points[faces[(past > LEAN).all(1) | (past > 90).any(1) | (normals == 0).all(2).any(1) & way.any(1)]]


def faults(found, near):
    """Both ends and the middle of every trouble spot, together for each fault, and the least share of it you can see when it is in front.

    Spots less than about `near` apart are one fault.
    """
    ends = np.concatenate([v.reshape(len(v), -1, 3)[:, [0, -1]] for v in found.values()])
    # Rounded to a third of that, so a crowd of points is only a few.
    places, place = np.unique(np.pad(np.round(ends.reshape(-1, 3) / near * 3), ((0, 0), (0, 1))), axis=0, return_inverse=True)
    close = [np.stack(pair, 1) for pair in overlapping(places - [1.5, 1.5, 1.5, 0], places + [1.5, 1.5, 1.5, 0])]
    fault = joined(len(places), np.concatenate([place.reshape(-1, 2), *close]))[place.reshape(-1, 2)[:, 0]]
    points = np.concatenate([ends, ends.mean(1, keepdims=True)], 1)
    # From behind a hole, half of its edge can still be on the outline. Where a surface passes through itself, much of the line is always around the back.
    least = np.repeat([0.1 if what == CROSSING else 0.6 for what in found], [len(v) for v in found.values()])
    return [(points[fault == n].reshape(-1, 3), least[fault == n].min()) for n in np.unique(fault)]


def file_summary(args, parts):
    cameras, size = frame(parts, VIEWS, 420)
    low, high = bounds(parts)
    wide, tall, deep = map(length, high - low)
    about, spots, faulty, crossed, odd = [], [], [], [], []
    groups = list(dict.fromkeys(p.group for p in parts))
    headed = {p.group for p in parts if p.name != p.group[1]}  # these list their solids under a heading
    first = {p.group: p for p in reversed(parts)}
    for p in sorted(parts, key=lambda p: groups.index(p.group)):
        if p.group in headed and p is first[p.group]:
            about.append(f"{p.group[1]}:")
        found, shape = surface(p)
        found = {k: v for k, v in {**found, MISFIT: misfits(p)}.items() if len(v)}
        spots += faults(found, np.ptp([low, high], 0).max() / 50) if found else []
        text = f"{'- ' * (p.group in headed)}{p.name}: {len(p.faces):,} triangles, {many(len(np.unique(shape)), 'shape')}. "
        digits = max(0, 3 - int(np.floor(np.log10(max(np.ptp(bounds([p]), 0).max(), 1e-9)))))  # to a thousandth of its size or finer
        wrong = [f"{many(len(v), k)} near {' '.join(f'{x:.{digits}f}' for x in v[0].reshape(-1, 3).mean(0))}" for k, v in found.items()]
        about.append((text + ", ".join(wrong) + ".", TROUBLE) if wrong else text + "Closed.")
        crossed += [p.name] if CROSSING in found else []
        odd += [p.name] if MISFIT in found else []
        faulty += [p.name] if found.keys() - {CROSSING, MISFIT} else []
    plain, colors = looks(parts)
    if len(colors) > 1:
        plain.append(f"{len(colors)} different colors")

    facts = [f"{wide} wide, {tall} tall, {deep} deep. {sum(len(p.faces) for p in parts):,} triangles."]
    if faulty:
        facts.append((f"Surface has faults: {', '.join(faulty)}.", TROUBLE))
    if crossed:
        facts.append((f"Surface passes through itself: {', '.join(crossed)}.", TROUBLE))
    if not (faulty or crossed):
        facts.append("Every surface is closed, with no flipped, folded or crossing faces.")
    if odd:
        facts.append((f"Stored normals do not fit the shape: {', '.join(odd)}.", TROUBLE))
    if bare := [p.name for p in parts if p.normals is None or np.isnan(p.normals).any()]:
        facts.append(f"No stored normals, shaded flat: {', '.join(bare)}.")
    facts += [(f"Clay is not plain: {', '.join(plain)}.", TROUBLE) if plain else "Clay is plain.", *about]

    tiles = []
    for camera in cameras:
        tile = on_paper(draw(parts, camera, size))
        near = spots and closeness(parts, camera, size, (0, 0, *size), size)
        for spot, least in spots:
            spot = camera.project(spot, size)
            across, down, close = (spot[2::3] * [1, 1, size[1] / camera.height]).T
            seen = close > near[down.astype(int), across.astype(int)] - 1
            mark(tile, spot, dashed=seen.mean() < least)
        tiles.append((tile, camera.label))
    words = "\n".join(f if isinstance(f, str) else f[0] for f in facts)
    if spots:
        facts.append("Red rings mark each fault. A dashed ring means it is partly or fully hidden.")
    return page("File summary", facts, [tiles]), words, not (spots or plain)


if __name__ == "__main__":
    run(file_summary, command(__doc__))
