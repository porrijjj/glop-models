"""Read a GLB file: its named parts in place, and what its materials use.

Everything here follows glTF: meters, Y up, and the front of the model facing +Z.
"""
import json
import struct
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import cached_property
from os.path import commonprefix
from pathlib import Path

import numpy as np

KINDS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
FEW = 12    # names in one message
ALIKE = 0.7  # of 1, for two names to be near each other
CAN_IGNORE = {"KHR_materials_unlit", "KHR_mesh_quantization", "KHR_texture_transform"}


class Unreadable(ValueError):
    """The file cannot be used. The message says why."""


@dataclass
class Part:
    """One node's surface, in world space."""
    name: str
    points: np.ndarray                             # (n, 3)
    faces: np.ndarray                              # (m, 3) rows of points
    materials: list = field(default_factory=list)  # as written in the file, None for the default
    painted: bool = False                          # has vertex colors
    node: int = None                               # where the file keeps it
    matrix: np.ndarray = None                      # (4, 4), from the file's own numbers to these points
    normals: np.ndarray = None                     # (m, 3, 3), how the file shades every corner of every face. NaN where it does not say, 0 where that is no direction
    above: list = ()                               # (number, name) of its file and every node it hangs under, down to itself. The name is what tools print, see `titled`
    group: tuple = None                            # which of those is the part of the asset it belongs to, see `grouped`
    path: tuple = ()                               # their names in the file
    title: str = ""                                # what every tool calls it, which names it again
    among: int = 0                                 # how many parts the model has

    def __post_init__(self):
        self.path, self.title = self.path or ("", self.name), self.title or self.name

    @cached_property
    def places(self):
        """The points with every place listed once, and the faces on them."""
        order = np.lexsort(self.points.T)
        points = self.points[order]
        new = np.r_[True, (points[1:] != points[:-1]).any(1)]
        same = np.empty(len(points), int)
        same[order] = np.cumsum(new) - 1
        return points[new], same[self.faces]

    @cached_property
    def whole(self):
        """Which faces are not squeezed to a line, as at the tip of a ball."""
        faces = self.places[1]
        return (faces != np.roll(faces, 1, 1)).all(1)

    @cached_property
    def welded(self):
        """The same as `places`, with only whole faces."""
        return self.places[0], self.places[1][self.whole]

    @cached_property
    def shading(self):
        """The same, but flat where the file says nothing usable, as glTF asks."""
        flat = np.repeat(unit(facing(self.points, self.faces))[:, None], 3, 1)
        return flat if self.normals is None else np.where(np.abs(self.normals).max(2, keepdims=True) > 0, self.normals, flat)


def contents(path):
    """The description and the numbers in a GLB, just as they are stored."""
    try:
        data = path.read_bytes()
    except OSError as e:
        raise Unreadable(f"Could not read {path.name}: {e.strerror}.") from None
    try:
        magic, _, length = struct.unpack_from("<4sII", data)
        size, kind = struct.unpack_from("<I4s", data, 12)
        if magic != b"glTF" or kind != b"JSON" or length != len(data):
            raise ValueError
        doc = json.loads(data[20:20 + size])
    except (struct.error, ValueError):
        raise Unreadable(f"{path.name} is not a complete GLB file.") from None
    if any("uri" in b for b in doc.get("buffers", [])):
        raise Unreadable(f"{path.name} keeps its shape in another file. Export one GLB.")
    return doc, data[28 + size:]


class File:
    def __init__(self, path):
        self.path = Path(path)
        self.json, self.bytes = contents(self.path)
        needs = set(self.json.get("extensionsRequired", [])) - CAN_IGNORE
        if needs:
            raise Unreadable(f"{self.path.name} needs {', '.join(sorted(needs))}. Export it without compression.")
        try:
            self.parts = list(self._parts())
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise e if isinstance(e, Unreadable) else Unreadable(f"{self.path.name} is damaged: {e!r}.") from None
        if not self.parts:
            raise Unreadable(f"{self.path.name} has no surface in it.")
        for p in self.parts:
            p.above = [(0, self.path.stem), *p.above]
            p.path = tuple(name for _, name in p.above)
        holds = {p.path[:last] for p in self.parts for last in range(1, len(p.path))}
        for p in self.parts:
            if p.path in holds:  # other parts hang under it, so it is one of those in there
                p.above, p.path = [*p.above, p.above[-1]], (*p.path, p.name)
        titled(self.parts)

    def _values(self, number):
        a = self.json["accessors"][number]
        if "sparse" in a or "bufferView" not in a:
            raise Unreadable(f"{self.path.name} stores its shape sparsely. Export it plainly.")
        view, kind, width = self.json["bufferViews"][a["bufferView"]], np.dtype(KINDS[a["componentType"]]), WIDTH[a["type"]]
        rows = np.ndarray((a["count"], width), kind, self.bytes, view.get("byteOffset", 0) + a.get("byteOffset", 0),
                          (view.get("byteStride", width * kind.itemsize), kind.itemsize))
        if a.get("normalized"):
            return np.maximum(rows / np.iinfo(kind).max, -1.0)
        return rows.astype(np.int64 if a["type"] == "SCALAR" and kind.kind in "iu" else float)

    def _parts(self):
        nodes = self.json.get("nodes", [])
        scenes = self.json.get("scenes")
        below = {c for n in nodes for c in n.get("children", [])}
        roots = scenes[self.json.get("scene", 0)].get("nodes", []) if scenes else [n for n in range(len(nodes)) if n not in below]
        waiting, seen = [(n, np.eye(4), []) for n in roots], set()
        while waiting:
            number, outer, above = waiting.pop(0)
            if number in seen:
                raise Unreadable(f"{self.path.name} lists node {number} twice.")
            seen.add(number)
            node = nodes[number]
            place, name = outer @ placement(node), node.get("name") or "mesh" in node and self.json["meshes"][node["mesh"]].get("name") or self.path.stem
            above = [*above, (number, " ".join(name.encode("utf-8", "replace").decode().split()))]
            waiting += [(c, place, above) for c in node.get("children", [])]
            if "mesh" in node:
                yield self._part(above, self.json["meshes"][node["mesh"]], place)

    def _part(self, above, mesh, place):
        number, name = above[-1]
        part, points, faces, normals = Part(name, None, None, node=number, matrix=place, above=above), [], [], []
        if not np.linalg.det(place[:3, :3]):
            raise Unreadable(f"{name} is scaled to zero and has no volume.")
        for surface in mesh["primitives"]:
            if surface.get("mode", 4) != 4:
                raise Unreadable(f"{name} is not made of plain triangles.")
            has = surface["attributes"]
            p = self._values(has["POSITION"])
            f = (self._values(surface["indices"]).ravel() if "indices" in surface else np.arange(len(p))).reshape(-1, 3)
            if not np.isfinite(p).all() or (len(f) and f.max() >= len(p)):
                raise Unreadable(f"{name} has points that are not numbers or do not exist.")
            p = p @ place[:3, :3].T + place[:3, 3]
            if np.linalg.det(place[:3, :3]) < 0:  # glTF turns the faces of a mirrored part around
                f = f[:, ::-1]
            n = np.full_like(p, np.nan)
            if "NORMAL" in has:  # turned so they still stand off the surface, however the part is scaled
                n[:] = self._values(has["NORMAL"])
                n[~np.isfinite(n).all(1)] = 0
                n = unit(n @ np.linalg.inv(place[:3, :3]))
            normals.append(n[f])
            faces.append(f + sum(map(len, points)))
            points.append(p)
            part.materials.append(self.json["materials"][surface["material"]] if "material" in surface else None)
            part.painted |= any(a.startswith("COLOR_") for a in has)
        part.points, part.faces, normals = map(np.concatenate, (points, faces, normals))
        part.normals = None if np.isnan(normals).all() else normals
        return part


def placement(node):
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    m = np.eye(4)
    m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * node.get("scale", (1, 1, 1))
    m[:3, 3] = node.get("translation", (0, 0, 0))
    return m


def facing(points, faces):
    """The direction each face points. Its length is twice the area."""
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def joined(count, pairs):
    """One number for everything that is connected."""
    group = np.arange(count)
    while True:
        a, b = group[pairs].T
        if (a == b).all():
            return group
        np.minimum.at(group, np.maximum(a, b), np.minimum(a, b))
        while (group[group] != group).any():
            group = group[group]


def spread(counts):
    """Row i repeated counts[i] times, and which repeat each one is."""
    rows = np.repeat(np.arange(len(counts)), counts)
    return rows, np.arange(len(rows)) - np.repeat(np.cumsum(counts) - counts, counts)


def read(paths, only=()):
    """Every part in the files, in order. `only` keeps those that these words name, see `named`."""
    files = [File(path) for path in paths]
    parts = [p for file in files for p in file.parts]
    if len(files) > 1:
        for number, (file, name) in enumerate(zip(files, file_names([file.path for file in files]))):
            for p in file.parts:
                p.above[0], p.path = (number, name), (name, *p.path[1:])
        titled(parts)
    return grouped([parts[n] for n in named(only, parts)]) if only else parts


def file_names(paths):
    """What to call each file: its own name, and where two have the same one, what tells them apart."""
    own = [path.stem for path in paths]
    if len(set(own)) == len(own):
        return own
    apart = told_apart([[path] for path in paths])
    names = [longer if own.count(name) > 1 else name for name, longer in zip(own, apart)]
    return names if len(set(names)) == len(names) else apart


def told_apart(versions):
    """A short name for each version, which is one or more files: their folder if that is enough, or else also their own names, then the folders above."""
    ways = [zip(*([p.name or p.anchor for p in (f.with_suffix(""), *f.parents)] for f in map(Path.resolve, files))) for files in versions]
    levels, kept, names = list(zip(*([" + ".join(sorted(set(some))) for some in way] for way in ways))), [], []
    for depth in (1, 0, *range(2, len(levels))):
        if len(set(levels[depth])) > 1:
            kept = sorted([*kept, depth], reverse=True)
        names = ["/".join(levels[d][n] for d in kept) for n in range(len(versions))]
        if len(set(names)) == len(names):
            return names
    twice = next(files for files, name in zip(versions, names) if names.count(name) > 1)
    raise Unreadable(f"{' + '.join(f.name for f in twice)} is given twice. Give every file or version only once.")


def grouped(parts):
    """Find the part of the asset each belongs to: the topmost node above it, leaving out any that holds all of them. With several files, each file is one."""
    shared = len(commonprefix([p.above for p in parts]))
    for p in parts:
        p.group = p.above[min(shared, len(p.above) - 1)]
    return parts


def meanings(parts):
    """Every word that can be said, with each place it can mean and the numbers of the parts there. A place is the start of a path, and a word is the
    last name in it, or that with those right above it. A whole path from the file on means just its place. Also whether there are several files. The name
    of a single file alone says nothing."""
    ways, several = {}, len({p.path[0] for p in parts}) > 1
    for n, p in enumerate(parts):
        for last in range(not several, len(p.path)):
            for first in range(last + 1):
                ways.setdefault("/".join(p.path[first:last + 1]), {}).setdefault(p.path[:last + 1], []).append(n)
    return {word: {place: there for place, there in places.items() if "/".join(place) == word} or places for word, places in ways.items()}, several


def meant(places):
    """The parts a word means: everything in its place, also what has the same name again inside it. None if it fits several places."""
    most = max(places.values(), key=len)
    return most if set(most) == set().union(*places.values()) else None


def titled(parts):
    """Give every part, and everything that holds parts, the name that all tools print: the shortest one that means all of it and nothing else when it is
    pasted back. The file is only in it where it takes that to tell two places apart."""
    (ways, _), names = meanings(parts), {}
    for p in parts:
        for last in range(1, len(p.path) + 1):
            place = p.path[:last]
            if place not in names:
                words = ["/".join(place[first:]) for first in reversed(range(last))]
                names[place] = next((word for word in words if word in ways and meant(ways[word]) == ways[words[-1]].get(place)), words[-1])
        p.above = [(number, names[p.path[:last]]) for last, (number, _) in enumerate(p.above, 1)]
        p.title, p.among = p.above[-1][1], len(parts)
    grouped(parts)


def named(words, parts):
    """The numbers of the parts that these words name. A name means everything in it: a file, a group or a part. A name that is in several places is
    refused, and the names above it say which one is meant, as in GROUP/PART or FILE/GROUP/PART."""
    (ways, several), found = meanings(parts), set()
    names = {p.path[:last]: name for p in parts for last, (_, name) in enumerate(p.above, 1)}
    known_parts(words, ways, dict.fromkeys(p.title for p in parts), dict.fromkeys(p.group[1] for p in parts), [name for place, name in names.items() if several or place[1:]])
    for word in words:
        some = meant(ways[word])
        if some is None:
            some = {tuple(there): names[place] for place, there in ways[word].items()}
            raise Unreadable(f"{word} is in several places. Say which one: {listed(dict.fromkeys(some.values()))}.")
        found.update(some)
    return sorted(found)


def known_parts(only, names, parts=None, larger=None, every=None):
    """Refuse a name that is not there, and say all parts if they are few, or else the nearest names. If none is near, say the largest things that hold
    the parts, `larger`. `every` has the names of all that parts can be in, and their own."""
    if missing := sorted(set(only).difference(names)):
        parts = list(parts or names)
        near = nearest(missing, every or parts) if len(parts) > FEW else []
        some = near or (larger if larger and len(parts) > FEW else parts)
        raise Unreadable(f"No part named {listed(missing)}. {'Nearest names' if near else 'Parts'}: {listed(some)}.")


def nearest(words, names):
    """The names most like any of these words, the best first. The last name in a path counts alone too, and also when it only has the word in it."""
    def alike(*pair):
        (word, _), (_, name) = ends = [(some.lower(), some.lower().rpartition("/")[2]) for some in pair]
        return max(ALIKE * (word in name), *(SequenceMatcher(None, *some).ratio() for some in zip(*ends)))
    found = {name: max(alike(word, name) for word in words) for name in names}
    return sorted((name for name in found if found[name] >= ALIKE), key=lambda name: -found[name])[:FEW // 2]


def listed(names, most=FEW):
    """A list in a message, which stays short with hundreds of names."""
    names = list(names)
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def bounds(parts):
    used = np.concatenate([p.points[np.unique(p.faces)] for p in parts])
    return used.min(0), used.max(0)
