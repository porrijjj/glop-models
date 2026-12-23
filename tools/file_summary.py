"""List what is in a model file, whether its surface is closed and whether its clay is plain.

python file_summary.py MODEL.glb --out facts.png

Ends with exit code 1 if anything is wrong. It does not notice a surface that passes through itself.
Cross sections show that.
"""
import numpy as np
from PIL import ImageDraw

from model import File, bounds, facing
from picture import TROUBLE, command, draw, frame, length, on_paper, page, run

VIEWS = [(30, 20), (210, 20), (120, -20), (300, 60)]
NEUTRAL = 0.08   # how far apart red, green and blue can be
FOLDED = -0.9998  # faces that meet within about one degree of flat against each other


def surface(part):
    """Trouble spots on one part: {what: points in space}."""
    points, same = np.unique(part.points, axis=0, return_inverse=True)
    faces = same.ravel()[part.faces]
    faces = faces[(faces != np.roll(faces, 1, 1)).all(1)]  # a face squeezed to a line, as at the tip of a sphere
    size = facing(points, faces)
    size /= np.maximum(np.linalg.norm(size, axis=1), 1e-300)[:, None]

    ends = np.stack([faces, np.roll(faces, -1, 1)], 2).reshape(-1, 2)
    owner = np.repeat(np.arange(len(faces)), 3)
    edges, which, count = np.unique(np.sort(ends, 1), axis=0, return_inverse=True, return_counts=True)
    which = which.ravel()
    middle = points[edges].mean(1)
    order = np.argsort(which, kind="stable")
    first = np.cumsum(count) - count
    pair = np.flatnonzero(count == 2)
    i, j = order[first[pair]], order[first[pair] + 1]
    against = (ends[i] == ends[j]).all(1)
    folded = ~against & ((size[owner[i]] * size[owner[j]]).sum(1) < FOLDED)

    # Faces joined by an edge make one shape. A shape whose volume is negative is inside out.
    shape = np.arange(len(points))
    while True:
        low = np.minimum(shape[edges[:, 0]], shape[edges[:, 1]])
        new = shape.copy()
        np.minimum.at(new, edges[:, 0], low)
        np.minimum.at(new, edges[:, 1], low)
        new = new[new]
        if (new == shape).all():
            break
        shape = new
    a, b, c = (points - points.mean(0))[faces].transpose(1, 0, 2)
    volume = np.bincount(shape[faces[:, 0]], (a * np.cross(b, c)).sum(1), len(points))
    broken = np.zeros(len(points), bool)
    broken[shape[edges[count != 2].ravel()]] = True
    broken[shape[ends[i[against]].ravel()]] = True
    inside_out = np.flatnonzero((volume < 0) & ~broken)
    return {"open edge": middle[count == 1], "edge shared by 3+ faces": middle[count > 2],
            "flipped-face edge": middle[pair[against]], "folded edge": middle[pair[folded]],
            "inside-out shape": np.array([points[shape == s].mean(0) for s in inside_out]).reshape(-1, 3)}, len(np.unique(shape[faces]))


def looks(file):
    """Why one file's clay is not plain, and the colors it uses."""
    names = {p.name for p in file.parts if p.painted}
    found = [f"{n} has painted color" for n in sorted(names)]
    colors = set()
    for number in {m for p in file.parts for m in p.materials}:
        if number is None:
            colors.add((1.0, 1.0, 1.0))
            continue
        material = file.json["materials"][number]
        name = material.get("name", f"material {number + 1}")
        base = material.get("pbrMetallicRoughness", {})
        color = base.get("baseColorFactor", [1, 1, 1, 1])
        colors.add(tuple(round(c, 3) for c in color[:3]))
        if textured(material):
            found.append(f"{name} uses a texture")
        if max(color[:3]) - min(color[:3]) > NEUTRAL:
            found.append(f"{name} is not a neutral color")
        if material.get("alphaMode", "OPAQUE") != "OPAQUE":
            found.append(f"{name} is transparent")
        if base.get("metallicFactor", 1) > 0.5:
            found.append(f"{name} is metallic")
        if any(material.get("emissiveFactor", [])):
            found.append(f"{name} glows")
    return found, colors


def textured(material):
    return any(k.endswith("Texture") or isinstance(v, dict) and textured(v) for k, v in material.items())


def many(count, what):
    return f"{count:,} " + (what if count == 1 else what.replace("edge", "edges").replace("shape", "shapes"))


def file_summary(args, parts):
    low, high = bounds(parts)
    wide, tall, deep = map(length, high - low)
    facts = [f"{wide} wide, {tall} tall, {deep} deep. {sum(len(p.faces) for p in parts):,} triangles."]
    spots, open_parts = [], []
    for p in parts:
        found, shapes = surface(p)
        wrong = [many(len(v), k) for k, v in found.items() if len(v)]
        spots += [v for v in found.values() if len(v)]
        text = f"{p.name}: {len(p.faces):,} triangles, {many(shapes, 'shape')}. "
        facts.append((text + ", ".join(wrong) + ".", TROUBLE) if wrong else text + "Closed.")
        open_parts += [p.name] if wrong else []

    plain, colors = [], set()
    for path in args.models:
        found, used = looks(File(path))
        plain += found
        colors |= used
    if len(colors) > 1:
        plain.append(f"{len(colors)} different colors")
    surface_line = f"Surface is not closed: {', '.join(open_parts)}." if open_parts else "Every surface is closed."
    clay_line = f"Clay is not plain: {', '.join(plain)}." if plain else "Clay is plain."
    facts[1:1] = [(surface_line, TROUBLE) if open_parts else surface_line, (clay_line, TROUBLE) if plain else clay_line]

    cameras, size = frame(parts, VIEWS, 420)
    tiles = []
    for camera in cameras:
        tile = on_paper(draw(parts, camera, size))
        pen = ImageDraw.Draw(tile)
        for x, y in {tuple(p) for s in spots for p in (camera.project(s, size)[:, :2] // 6 * 6 + 3)}:
            pen.ellipse([x - 5, y - 5, x + 5, y + 5], outline=TROUBLE, width=2)
        tiles.append((tile, camera.label))
    words = "\n".join(f if isinstance(f, str) else f[0] for f in facts)
    return page("File summary", facts, [tiles]), words, not (spots or plain)


if __name__ == "__main__":
    run(file_summary, command(__doc__))
