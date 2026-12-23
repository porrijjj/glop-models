"""List what is in a model file, whether its surface is closed and whether its clay is plain.

python file_summary.py MODEL.glb --out summary.png

Ends with exit code 1 if anything is wrong.
"""
import numpy as np

from model import bounds, joined
from picture import TROUBLE, closeness, command, draw, frame, length, mark, on_paper, page, run
from surface import surface

VIEWS = [(30, 20), (210, 20), (120, -20), (300, 60)]
NEUTRAL = 0.1    # how far apart red, green and blue can look, from 0 to 1
SAME = 1 / 255   # colors closer than this look the same
LOOKS_PLAIN = {"KHR_materials_unlit"}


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
    noun = next(n for n in ("edge", "shape", "face") if n in what)
    return f"{count:,} " + (what if count == 1 else what.replace(noun, noun + "s", 1))


def faults(found, near):
    """The ends and middles of all trouble spots, together for each fault. Spots about `near` apart or less are one fault."""
    ends = np.concatenate([v.reshape(len(v), -1, 3)[:, [0, -1]] for v in found.values()])
    # Points in one box of a grid belong together. A second grid, half a box over, joins most of what the sides of the first keep apart.
    boxes = [np.insert(np.floor(ends.reshape(-1, 3) / near / 2 + half), 0, half, 1) for half in (0, 0.5)]
    one, two = np.unique(np.concatenate(boxes), axis=0, return_inverse=True)[1].reshape(2, -1)
    fault = joined(2 * len(one), np.concatenate([np.stack([one, two], 1), one.reshape(-1, 2)]))[one[::2]]
    points = np.concatenate([ends, ends.mean(1, keepdims=True)], 1)
    return [points[fault == n].reshape(-1, 3) for n in np.unique(fault)]


def file_summary(args, parts):
    low, high = bounds(parts)
    wide, tall, deep = map(length, high - low)
    about, spots, faulty, crossed = [], [], [], []
    for p in parts:
        found, shapes = surface(p)
        found = {k: v for k, v in found.items() if len(v)}
        spots += faults(found, np.ptp([low, high], 0).max() / 50) if found else []
        text = f"{p.name}: {len(p.faces):,} triangles, {many(shapes, 'shape')}. "
        digits = max(0, 3 - int(np.floor(np.log10(max(np.ptp(bounds([p]), 0).max(), 1e-9)))))  # to a thousandth of its size or finer
        wrong = [f"{many(len(v), k)} near {' '.join(f'{x:.{digits}f}' for x in v[0].reshape(-1, 3).mean(0))}" for k, v in found.items()]
        about.append((text + ", ".join(wrong) + ".", TROUBLE) if wrong else text + "Closed.")
        crossed += [p.name] if "crossing face" in found else []
        faulty += [p.name] if found.keys() - {"crossing face"} else []
    plain, colors = looks(parts)
    if len(colors) > 1:
        plain.append(f"{len(colors)} different colors")

    facts = [f"{wide} wide, {tall} tall, {deep} deep. {sum(len(p.faces) for p in parts):,} triangles."]
    if faulty:
        facts.append((f"Surface has faults: {', '.join(faulty)}.", TROUBLE))
    if crossed:
        facts.append((f"Surface passes through itself: {', '.join(crossed)}.", TROUBLE))
    if not spots:
        facts.append("Every surface is closed, with no flipped, folded or crossing faces.")
    facts += [(f"Clay is not plain: {', '.join(plain)}.", TROUBLE) if plain else "Clay is plain.", *about]

    cameras, size = frame(parts, VIEWS, 420)
    tiles = []
    for camera in cameras:
        tile = on_paper(draw(parts, camera, size))
        near = spots and closeness(parts, camera, size, (0, 0, *size), size)
        for spot in spots:
            spot = camera.project(spot, size)
            across, down = spot[:, :2].astype(int).T
            mark(tile, spot, dashed=not (spot[:, 2] * size[1] / camera.height > near[down, across] - 1).any())
        tiles.append((tile, camera.label))
    words = "\n".join(f if isinstance(f, str) else f[0] for f in facts)
    if spots:
        facts.append("Red rings mark each fault. A dashed ring is behind the surface you see.")
    return page("File summary", facts, [tiles]), words, not (spots or plain)


if __name__ == "__main__":
    run(file_summary, command(__doc__))
