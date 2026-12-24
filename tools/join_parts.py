"""Join separate files into one GLB, with each file as one part.

python join_parts.py BODY.glb COAT.glb --out WHOLE.glb

Each part is named after its file and keeps everything inside it. Nothing moves or changes: places, shapes,
normals, names and materials stay as they are. Make every part in its final place before joining.
"""
import argparse
import re
from pathlib import Path

from build_clay import glb, save
from model import Unreadable, contents
from picture import start

# Which list in the file a number under each of these names is a place in.
PLACE_IN = {"bufferView": "bufferViews", "camera": "cameras", "children": "nodes", "index": "textures", "indices": "accessors",
            "material": "materials", "mesh": "meshes", "sampler": "samplers", "source": "images"}
LISTS = sorted(PLACE_IN.values())
KNOWN = re.compile("KHR_materials_(?!variants).+|KHR_mesh_quantization|KHR_texture_(transform|basisu)|EXT_texture_(webp|avif)")  # these add no other numbers


def moved(thing, to, key=None):
    """A piece of a file's description, with every number that is a place in a list changed to the new place."""
    if isinstance(thing, dict):
        return {k: v if k == "extras" else moved(v, to, "indices" if key in ("attributes", "targets") else k) for k, v in thing.items()}
    if isinstance(thing, list):
        return [moved(v, to, key) for v in thing]
    return to[PLACE_IN[key]][thing] if type(thing) is int and key in PLACE_IN else thing


def add(whole, start, path, doc, size):
    """Put one file's description into the whole. Its numbers go in from `start` on. Returns how many triangles it has."""
    extra = {*doc.get("extensionsUsed", []), *doc.get("extensionsRequired", []), *doc.get("extensions", {})}
    for found, what in ((doc.get("animations"), "an animation"), (doc.get("skins"), "a skeleton"), (len(doc.get("scenes", [])) > 1, "several scenes"),
                        (any(not i.get("uri", "data:").startswith("data:") for i in doc.get("images", [])), "a picture in another file"),
                        *((not KNOWN.fullmatch(e), e) for e in sorted(extra))):
        if found:
            raise Unreadable(f"{path.name} has {what}, which cannot be joined. Export it again without that.")
    if any(v["buffer"] or v.get("byteOffset", 0) + v["byteLength"] > size for v in doc.get("bufferViews", [])):
        raise Unreadable(f"{path.name} is not a complete GLB file.")
    nodes, triangles = doc.get("nodes", []), 0
    below = {c for n in nodes for c in n.get("children", [])}
    scene = doc["scenes"][0] if doc.get("scenes") else {"nodes": [n for n in range(len(nodes)) if n not in below]}
    shown = list(scene.get("nodes", []))
    for at, n in enumerate(shown):  # grows as it goes, until everything in the scene is in it
        if n in shown[:at]:
            raise Unreadable(f"{path.name} lists node {n} twice.")
        shown += nodes[n].get("children", [])
    for surface in (s for n in shown if "mesh" in nodes[n] for s in doc["meshes"][nodes[n]["mesh"]]["primitives"]):
        count = doc["accessors"][surface["indices"] if "indices" in surface else surface["attributes"]["POSITION"]]["count"]
        triangles += {4: count // 3, 5: count - 2, 6: count - 2}.get(surface.get("mode", 4), 0)
    if not triangles:
        raise Unreadable(f"{path.name} has no surface in it.")

    to = {k: range(len(whole[k]), len(whole[k]) + len(doc.get(k, []))) for k in LISTS}
    materials = moved(doc.get("materials", []), to)
    for material in materials:  # the same material in several files is listed once
        whole["materials"] += [material] if material not in whole["materials"] else []
    to["materials"] = [whole["materials"].index(m) for m in materials]
    doc["bufferViews"] = [{**v, "byteOffset": start + v.get("byteOffset", 0)} for v in doc["bufferViews"]]
    for k in set(LISTS) - {"materials"}:
        whole[k] += moved(doc.get(k, []), to)
    asset = doc.get("asset", {})
    extras = {k: v["extras"] for k, v in (("file", doc), ("asset", asset), ("scene", scene)) if "extras" in v}
    whole["scenes"][0]["nodes"].append(len(whole["nodes"]))
    whole["nodes"].append({"name": path.stem, "children": moved(scene["nodes"], to, "children"), **({"extras": extras} if extras else {})})
    rights = dict.fromkeys(line for a in (whole["asset"], asset) for line in a.get("copyright", "").splitlines())
    whole["asset"] |= {"copyright": "\n".join(rights)} if rights else {}
    for k in ("extensionsUsed", "extensionsRequired"):
        whole[k] = sorted({*whole[k], *doc.get(k, [])})
    return triangles


def join_parts(paths, out):
    """Join the files, save the whole, and say what was made."""
    if out.suffix.lower() != ".glb":
        raise Unreadable("Name the model something.glb.")
    whole, data, triangles = {k: [] for k in (*LISTS, "extensionsUsed", "extensionsRequired")} | {"asset": {"version": "2.0"}, "scenes": [{"nodes": []}]}, b"", 0
    for number, path in enumerate(paths):
        if path.exists() and out.exists() and path.samefile(out):
            raise Unreadable(f"--out would overwrite {path.name}. Choose a different output path.")
        if path.stem in [p.stem for p in paths[:number]]:
            raise Unreadable(f"Two files are named {path.stem}. Rename one, because each part is named after its file.")
        doc, numbers = contents(path)
        try:
            triangles += add(whole, len(data), path, doc, len(numbers))
        except (AttributeError, KeyError, IndexError, TypeError, ValueError) as e:
            raise e if isinstance(e, Unreadable) else Unreadable(f"{path.name} is damaged: {e!r}.") from None
        data += numbers + b"\0" * (-len(numbers) % 4)
    save(out, glb({"scene": 0, **{k: v for k, v in whole.items() if v}}, data))
    return f"{out}: {len(paths)} {'part' if len(paths) == 1 else 'parts'}, {triangles:,} triangles."


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", type=Path, nargs="+", metavar="PART.glb")
    ap.add_argument("--out", type=Path, required=True, metavar="WHOLE.glb")
    start(lambda args: join_parts(args.models, args.out), ap)
