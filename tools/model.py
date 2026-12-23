"""Read a GLB file: its named parts in place, and what its materials use.

Everything here follows glTF: meters, Y up, and the front of the model facing +Z.
"""
import json
import struct
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

KINDS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
CREASE = 25  # degrees. A round form with 16 sides turns 22.5 at each and looks smooth, while a shallow ridge stays crisp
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
    def welded(self):
        """The same, without faces squeezed to a line, as at the tip of a ball."""
        points, faces = self.places
        return points, faces[(faces != np.roll(faces, 1, 1)).all(1)]

    @cached_property
    def normals(self):
        """Which way the surface faces at every corner of every face, (m, 3, 3). The file's own normals may be left from an older shape, so they are never read."""
        points, faces = self.places
        normal = facing(points, faces)
        unit = normal / np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
        # Each corner takes the mean of the faces at its place that turn less than CREASE from its own. Larger ones count more, so flat areas stay flat.
        place, count = faces.ravel(), np.bincount(faces.ravel())
        around = np.argsort(place, kind="stable") // 3
        row, step = spread(count[place])
        other = around[(np.cumsum(count) - count)[place[row]] + step]
        alike = np.einsum("ij,ij->i", unit[row // 3], unit[other]) > np.cos(np.radians(CREASE))
        row, other = row[alike], other[alike]
        mean = np.stack([np.bincount(row, normal[other, k], len(place)) for k in range(3)], 1)
        return (mean / np.maximum(np.linalg.norm(mean, axis=1), 1e-300)[:, None]).reshape(-1, 3, 3)


class File:
    def __init__(self, path):
        self.path = Path(path)
        try:
            data = self.path.read_bytes()
        except OSError as e:
            raise Unreadable(f"Could not read {self.path.name}: {e.strerror}.") from None
        try:
            magic, _, length = struct.unpack_from("<4sII", data)
            size, kind = struct.unpack_from("<I4s", data, 12)
            if magic != b"glTF" or kind != b"JSON" or length != len(data):
                raise ValueError
            self.json = json.loads(data[20:20 + size])
            self.bytes = data[28 + size:]
        except (struct.error, ValueError):
            raise Unreadable(f"{self.path.name} is not a complete GLB file.") from None
        needs = set(self.json.get("extensionsRequired", [])) - CAN_IGNORE
        if needs:
            raise Unreadable(f"{self.path.name} needs {', '.join(sorted(needs))}. Export it without compression.")
        if any("uri" in b for b in self.json.get("buffers", [])):
            raise Unreadable(f"{self.path.name} keeps its shape in another file. Export one GLB.")
        try:
            self.parts = list(self._parts())
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise e if isinstance(e, Unreadable) else Unreadable(f"{self.path.name} is damaged: {e!r}.") from None
        if not self.parts:
            raise Unreadable(f"{self.path.name} has no surface in it.")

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
        waiting, seen = [(n, np.eye(4)) for n in roots], set()
        while waiting:
            number, above = waiting.pop(0)
            if number in seen:
                raise Unreadable(f"{self.path.name} lists node {number} twice.")
            seen.add(number)
            node = nodes[number]
            place = above @ placement(node)
            waiting += [(c, place) for c in node.get("children", [])]
            if "mesh" in node:
                yield self._part(node, self.json["meshes"][node["mesh"]], place)

    def _part(self, node, mesh, place):
        name = " ".join((node.get("name") or mesh.get("name") or self.path.stem).encode("utf-8", "replace").decode().split())
        part, points, faces = Part(name, None, None), [], []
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
            faces.append(f + sum(map(len, points)))
            points.append(p)
            part.materials.append(self.json["materials"][surface["material"]] if "material" in surface else None)
            part.painted |= any(a.startswith("COLOR_") for a in has)
        part.points, part.faces = np.concatenate(points), np.concatenate(faces)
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


def spread(counts):
    """Row i repeated counts[i] times, and which repeat each one is."""
    rows = np.repeat(np.arange(len(counts)), counts)
    return rows, np.arange(len(rows)) - np.repeat(np.cumsum(counts) - counts, counts)


def read(paths, only=()):
    """Every part in the files, in order. `only` keeps the parts with those names."""
    parts = [p for path in paths for p in File(path).parts]
    missing = set(only) - {p.name for p in parts}
    if missing:
        raise Unreadable(f"No part named {', '.join(sorted(missing))}. Parts: {', '.join(p.name for p in parts)}.")
    return [p for p in parts if not only or p.name in only]


def bounds(parts):
    used = np.concatenate([p.points[np.unique(p.faces)] for p in parts])
    return used.min(0), used.max(0)
