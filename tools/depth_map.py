"""Show where the clay sticks out or sinks in too far inside its outline, compared with one reference picture.

python depth_map.py MODEL.glb --reference front.png --yaw 0 --depth front-depth.png --out depth-front.png
python depth_map.py MODEL.glb --reference front.png --yaw 0 --estimate depth-model.onnx --download --out depth-front.png

Line up the model with reference_overlay.py first, then use the same options here.

--depth takes a gray depth picture of the reference made by any program, with near things bright.
--estimate makes one on this computer with Depth Anything V2 Small. It needs: pip install onnxruntime

Depth read from a picture is a guess, so even a matching model shows false marks, and uniform flatness
will not show up. Gray means there is not enough clear surface to compare. Marks that move or fade after
an edit are more believable. Use the colors only to choose where to look, then inspect by eye from another angle.
"""
import hashlib
import http.client
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from model import Unreadable
from picture import PAPER, TROUBLE, command, fragments, in_rows, on_paper, page, run
from reference_overlay import MISSING, close_area, compare, edges, line_up, line_up_options, load, opened, view, window

UNSURE, ALIKE = "#9a9fa4", "#fbfaf8"
# How far away a point's neighbors are, and the least difference that gets full color, as shares of the subject's longer side.
SCALES = {"Large forms": (0.09, 0.006), "Small forms": (0.03, 0.003)}
STEEP = 0.12  # of the depth range, from one pixel to the next but one. More is an edge or a side seen at a slant
# Depth Anything V2 Small as one ONNX file, Apache-2.0. The larger sizes of this model may not be used commercially.
MODEL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx"
MODEL_SHA256 = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"


def read_depth(path, size, far_is_bright=False):
    """Closeness as numbers, and which pixels are known. The picture can be larger or smaller than the reference."""
    with opened(path) as picture:
        colored = False
        if picture.mode[0] in "IF":  # more than 8 bits of gray
            near = np.asarray(picture, float)
            known = np.isfinite(near)
        else:
            *colors, alpha = np.moveaxis(np.asarray(picture.convert("RGBA"), float), 2, 0)
            near, known, colored = colors[0], alpha > 127, np.ptp(colors, axis=0).max() > 16
    if colored:
        raise Unreadable(f"{path.name} is in color. Save the depth picture in gray.")
    high, wide = near.shape
    if abs(wide * size[1] / (high * size[0]) - 1) > 0.01:
        raise Unreadable(f"{path.name} is {wide} by {high} pixels and the reference is {size[0]} by {size[1]}. They must show the same area.")
    return np.where(known, -near if far_is_bright else near, 0), known


def get_model(path, download):
    """The depth model's file, fetched only when the user asked for it."""
    if not path.exists():
        if not download:
            raise Unreadable(f"{path.name} was not found. Add --download to save the depth model there (99 MB).")
        print("Downloading the depth model (99 MB).", file=sys.stderr, flush=True)
        try:
            with urllib.request.urlopen(MODEL, timeout=60) as answer:
                data = answer.read()
        except (OSError, http.client.HTTPException):
            raise Unreadable(f"Could not download the depth model. Save this file as {path.name} yourself: {MODEL}") from None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        except OSError as e:
            raise Unreadable(f"Could not save {path.name}: {e.strerror}.") from None
    try:
        data = path.read_bytes()
    except OSError as e:
        raise Unreadable(f"Could not read {path.name}: {e.strerror}.") from None
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise Unreadable(f"{path.name} is not the depth model this tool uses, or is incomplete. Use a new name with --download.")
    return data


def estimate(picture, path, download=False):
    """Closeness guessed from a picture by Depth Anything V2 Small, on the processor."""
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # it would send usage data to Microsoft. This only works before it is loaded
    try:
        import onnxruntime
    except ImportError:
        raise Unreadable("--estimate needs ONNX Runtime. Run pip install onnxruntime, or pass a depth picture with --depth.") from None
    onnxruntime.disable_telemetry_events()  # for versions that do not know the setting above
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 2))  # leaves the computer usable
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = onnxruntime.InferenceSession(get_model(path, download), options, providers=["CPUExecutionProvider"])
    # The model was trained on a shorter side of 518 pixels, and needs both sides to be a multiple of 14.
    zoom = min(518 / min(picture.size), 1554 / max(picture.size))
    size = [max(round(side * zoom / 14), 1) * 14 for side in picture.size]
    colors = np.asarray(picture.convert("RGB").resize(size, Image.Resampling.BICUBIC)) / 255
    colors = (colors - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    near, = session.run(None, {session.get_inputs()[0].name: colors.transpose(2, 0, 1)[None].astype("f4")})
    return near[0].astype(float)


def numbers(values, area, size):
    """An area of an image of numbers, at another size."""
    return np.asarray(window(Image.fromarray(values.astype("f4")), area, size), float)


def closeness(parts, camera, size, area, shape):
    """How near the model is at every pixel of an area, in pixels of that area. -inf where there is none."""
    zoom = shape[0] / (area[2] - area[0])
    unit = size[1] / camera.height * zoom * (camera.height / 2 / np.tan(np.radians(camera.fov) / 2) if camera.fov else 1)
    nearest = np.full(shape[0] * shape[1], -np.inf)
    for part in parts:
        xyz = camera.project(part.points, size)
        xyz[:, :2] = (xyz[:, :2] - area[:2]) * zoom
        for f, pixel, weight in fragments(xyz[:, :2], part.faces, shape):
            np.maximum.at(nearest, pixel, (weight * xyz[part.faces[f], 2]).sum(1) * unit)
    return nearest.reshape(shape[::-1])


def shifted(values, down, across):
    """What lies this many pixels down and across from every pixel. Zero or no outside the picture."""
    out, (h, w) = np.zeros_like(values), values.shape
    if abs(down) < h and abs(across) < w:
        out[max(-down, 0):h - max(down, 0), max(-across, 0):w - max(across, 0)] = \
            values[max(down, 0):h - max(-down, 0), max(across, 0):w - max(-across, 0)]
    return out


def smooth(near, common):
    """Where a surface runs on without a step or a steep slant."""
    low, high = np.percentile(near[common], (5, 95))
    picture = Image.fromarray(np.where(common, near, 0).astype("f4"))
    step = np.asarray(picture.filter(ImageFilter.MaxFilter(3))) - np.asarray(picture.filter(ImageFilter.MinFilter(3)))
    return step <= max(STEEP * (high - low), 1e-6 * np.abs(near[common]).max())


def relief(surfaces, clear, radius):
    """How far every point stands out from the points around it, for each surface.

    Each point is compared with the middle of two opposite neighbors, in 8 directions, so a slant or a bend of the
    whole picture drops out. NaN where fewer than half of the directions stay on clear surface all the way.
    """
    found = []
    for turn in np.arange(8) * np.pi / 8:
        way, open_way = np.array([np.sin(turn), np.cos(turn)]), clear.copy()
        for far in [*range(2, radius, 2), radius]:  # every other pixel is enough, as each one looked at its neighbors
            down, across = np.rint(way * far).astype(int)
            open_way &= shifted(clear, down, across) & shifted(clear, -down, -across)
        found.append([np.where(open_way, s - (shifted(s, down, across) + shifted(s, -down, -across)) / 2, np.nan) for s in surfaces])
    found = np.array(found)
    few = np.isfinite(found).sum(0) < 4
    found[:, few] = 0
    return np.where(few, np.nan, np.nanmedian(found, 0))


def look(guess, model, common):
    """The relief of both surfaces at each scale, and the size of what is compared."""
    clear = np.asarray(Image.fromarray(common).convert("L").filter(ImageFilter.MinFilter(3))) > 0
    clear &= smooth(guess, common) & smooth(model, common)
    rows, columns = np.nonzero(common)
    span = max(np.ptp(rows), np.ptp(columns)) + 1
    surfaces = [np.where(common, s, 0) for s in (guess, model)]
    return {name: relief(surfaces, clear, max(round(span * share), 2)) for name, (share, _) in SCALES.items()}, span


def match(looks):
    """How much to stretch the guessed relief to fit the model's, and whether the two have anything in common.

    A guess has no units, and can be far too flat or too deep. The stretch follows what most of the surface agrees on.
    """
    guess, model = np.concatenate([both[:, np.isfinite(both[0])] for both in looks.values()], 1)
    if not len(guess):
        raise Unreadable("There is too little smooth surface to compare from this angle.")
    stretch = 1.0
    if guess.any():
        for _ in range(30):  # the line through zero with the least total difference
            weight = 1 / np.maximum(np.abs(model - stretch * guess), 1e-3)
            stretch = max((weight * guess * model).sum() / (weight * guess ** 2).sum(), 0)
    # Square roots, as one deep dent would otherwise outweigh everything around it in a close-up.
    alike = np.sign(guess * model) @ np.sqrt(np.abs(guess * model))
    return stretch, not guess.any() or alike > 0.45 * np.sqrt(np.abs(guess).sum() * np.abs(model).sum())


def heat(both, stretch, least, clay):
    """Color where the model stands out more than the guess in red, and less in blue."""
    guess, model = both
    known = np.isfinite(model)
    off = np.where(known, model - stretch * guess, 0)
    # Full color is a difference as large as the model's own bolder forms, whatever the angle.
    full = max(np.percentile(np.abs(model[known]), 90), least) if known.any() else 1
    strength = ((np.abs(off) / full - 0.3) / 0.7).clip(0, 1)[..., None]
    red, blue, alike, unsure = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float) for c in (TROUBLE, MISSING, ALIKE, UNSURE))
    color = np.where(known[..., None], alike + (np.where(off[..., None] > 0, red, blue) - alike) * strength, unsure)
    color *= 0.75 + 0.25 * (np.asarray(clay.convert("L"), float)[..., None] / 185).clip(0, 1)  # a trace of the shading, to see where it is
    picture = Image.new("RGB", clay.size, PAPER)
    picture.paste(Image.fromarray(color.round().astype("u1")), mask=clay.getchannel("A"))
    return picture


def depth_map(args, parts):
    if args.far_is_bright and not args.depth:
        raise Unreadable("--far-is-bright only works with --depth.")
    if args.download and not args.estimate:
        raise Unreadable("--download only works with --estimate.")
    if args.depth and args.depth.exists() and args.out.exists() and args.depth.samefile(args.out):
        raise Unreadable(f"--out would overwrite {args.depth.name}. Choose a different output path.")
    reference = load(args.reference)
    found = line_up(args, parts, reference)
    area, notes = found.area, [found.fitted + (f" Subject is cut off at the {edges(found.cut)}." if found.cut.any() else "")]
    if args.around:
        area, close = close_area(args.around)
        notes.append(close)
    photo, clay, here, there = compare(parts, found.camera, reference, args.box, area, found.known)
    model = closeness(parts, found.camera, reference.size, area, photo.size)
    common = here & there & np.isfinite(model)
    if args.depth:
        guess, sure = read_depth(args.depth, reference.size, args.far_is_bright)
        covers = np.array(area) * np.tile(np.divide(guess.shape[::-1], reference.size), 2)
        guess, common = numbers(guess, covers, photo.size), common & (numbers(sure, covers, photo.size) > 0.99)
    else:
        guess = estimate(on_paper(photo), args.estimate, args.download)
        guess = numbers(guess, (0, 0, *guess.shape[::-1]), photo.size)
    if common.sum() < 64:
        raise Unreadable("The model, the reference and the depth picture do not overlap here.")
    if not np.ptp(guess[common]):
        raise Unreadable("The depth picture is the same gray all over the subject.")
    looks, span = look(guess, np.where(common, model, 0), common)
    stretch, alike = match(looks)
    if not alike:
        doubt = "The depth picture and the model have little in common, so do not trust these colors."
        notes.append((f"{doubt} Confirm the camera angle and that near things are bright in the depth picture.", TROUBLE))
    hint = "Depth is a guess, so even a matching model shows false marks. Use the colors only to choose where to look, then inspect by eye from another angle."
    tiles = [(on_paper(photo), "Reference"), (on_paper(clay), "Model"),
             *((heat(looks[name], stretch, least * span, clay), name) for name, (_, least) in SCALES.items())]
    legend = [(ImageOps.expand(Image.new("RGB", (150, 12), color), 1, UNSURE), name) for color, name in
              ((TROUBLE, "Model sticks out"), (MISSING, "Model sinks in"), (ALIKE, "Similar"), (UNSURE, "Cannot tell"))]
    sheet = page("Depth map", [*notes, hint, view(args)], [*in_rows(tiles, 2 if photo.width > 0.6 * photo.height else 4), legend])
    said = " ".join(note if isinstance(note, str) else note[0] for note in notes)
    return sheet, f"{args.out}: {said} {hint}", True


if __name__ == "__main__":
    ap = command(__doc__)
    line_up_options(ap, close=", and compare smaller forms")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--depth", type=Path, metavar="PICTURE", help="a gray depth picture that shows the same area as the reference, with near things bright")
    source.add_argument("--estimate", type=Path, metavar="MODEL.onnx", help="guess depth from the reference using this Depth Anything V2 Small model file")
    ap.add_argument("--far-is-bright", action="store_true", help="use when far things are bright in the --depth picture")
    ap.add_argument("--download", action="store_true", help="download the --estimate model file if it is missing (99 MB)")
    run(depth_map, ap)
