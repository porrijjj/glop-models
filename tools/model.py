"""Read a GLB file: its named parts in place, and what its materials use.

Everything here follows glTF: meters, Y up, and the front of the model facing +Z.
"""
import json
import struct
from dataclasses import dataclass, field
from functools import cached_property
from os.path import commonprefix
from pathlib import Path

import numpy as np

KINDS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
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
    above: list = ()                               # (number, name) of every node it hangs under, from the top down to itself
    group: tuple = None                            # which of those is the part of the asset it belongs to, see `grouped`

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
        grouped(self.parts)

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
    """Every part in the files, in order. `only` keeps those with these names, and everything in groups or files with these names."""
    files, parts = [File(path) for path in paths], []  # with the names each goes by
    for number, file in enumerate(files):
        for p in file.parts:
            parts.append((p, [*[file.path.stem] * (len(files) > 1), p.group[1], p.name]))
            p.above = [(number, file.path.stem), *p.above] if len(files) > 1 else p.above
    known_parts(only, list(dict.fromkeys(name for kind in zip(*(names for _, names in parts)) for name in kind)))
    return grouped([p for p, names in parts if not only or not set(only).isdisjoint(names)])


def grouped(parts):
    """Find the part of the asset each belongs to: the topmost node above it, leaving out any that holds all of them. With several files, each file is one."""
    shared = len(commonprefix([p.above for p in parts]))
    for p in parts:
        p.group = p.above[min(shared, len(p.above) - 1)]
    return parts


def known_parts(only, names):
    missing = set(only).difference(names)
    if missing:
        raise Unreadable(f"No part named {', '.join(sorted(missing))}. Parts: {', '.join(names)}.")


def bounds(parts):
    used = np.concatenate([p.points[np.unique(p.faces)] for p in parts])
    return used.min(0), used.max(0)
