"""Compare a model with one reference picture, from the same camera.

python reference_overlay.py MODEL.glb --reference front.png --yaw 0 --out match-front.png
python reference_overlay.py MODEL.glb --reference photo.jpg --box 210 80 640 990 --yaw 35 --elevation 10 --fov 30 --out match.png

The model is moved and scaled evenly until its longer side fits the subject. It is never stretched.
A reference with a clear background needs no box. Otherwise give the subject's left, top, right and
bottom in pixels. The box can reach past the picture when the subject is cut off.
"""
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from model import Unreadable, bounds
from picture import PAPER, TROUBLE, Camera, command, draw, on_paper, page, run

OUTLINE, MISSING = "#ff1f6b", "#1677d2"
TALL = 720


def load(path):
    try:
        with Image.open(path) as picture:
            return ImageOps.exif_transpose(picture).convert("RGBA")
    except OSError:
        raise Unreadable(f"Could not read the picture {path.name}") from None


def fit(points, camera, box, size):
    """Move and scale the camera until the model's longer side fills the box."""
    want = np.array([box[2] - box[0], box[3] - box[1]], float)
    side = int(want[1] >= want[0])
    middle = np.array([box[0] + box[2], box[1] + box[3]]) / 2
    for _ in range(60):  # perspective changes a little each time it moves
        xy = camera.project(points, size)[:, :2]
        low, high = xy.min(0), xy.max(0)
        got = high - low
        if not got[side] > 0:
            raise Unreadable("The model is flat from this angle")
        grow, move = got[side] / want[side], ((low + high) / 2 - middle) * camera.height / size[1]
        if abs(grow - 1) < 1e-5 and np.abs(low + high - 2 * middle).max() < 0.02:
            return camera, got / want, side
        center = np.asarray(camera.center) + camera.axes()[:, :2] @ (move * [1, -1])
        camera = replace(camera, center=tuple(center), height=camera.height * grow)
    raise Unreadable("The model could not be fitted. Use a smaller field of view.")


def reference_overlay(args, parts):
    reference = load(args.reference)
    size, clear = reference.size, reference.getchannel("A").point(lambda a: 255 * (a > 127))
    cut_out = clear.getextrema()[0] == 0
    box = args.box or (clear.getbbox() if cut_out else None)
    if not box:
        raise Unreadable("This picture has no clear background, so say where the subject is with --box")
    if box[0] >= box[2] or box[1] >= box[3]:
        raise Unreadable("Write the box as left, top, right, bottom")

    low, high = bounds(parts)
    start = Camera(args.yaw, args.elevation, tuple((low + high) / 2), 4 * np.linalg.norm(high - low), args.roll, args.fov)
    points = np.concatenate([p.points[np.unique(p.faces)] for p in parts])
    camera, ratio, side = fit(points, start, box, size)

    # Draw only the area around the subject.
    edge = 0.08 * max(box[2] - box[0], box[3] - box[1])
    xy = camera.project(points, size)[:, :2]
    left, top = np.minimum(xy.min(0), box[:2]) - edge
    right, bottom = np.maximum(xy.max(0), box[2:]) + edge
    zoom = TALL / max(bottom - top, right - left)
    w, h = round((right - left) * zoom), round((bottom - top) * zoom)
    model = draw(parts, camera, size, (left, top, zoom, w, h))
    area = (left, top, left + w / zoom, top + h / zoom)
    photo = reference.transform((w, h), Image.Transform.EXTENT, area, Image.Resampling.BICUBIC)

    shape = model.getchannel("A").point(lambda a: 255 * (a > 127))
    over = on_paper(photo)
    rim = Image.fromarray(np.asarray(shape.filter(ImageFilter.MaxFilter(5))) - np.asarray(shape.filter(ImageFilter.MinFilter(3))))
    notes = []
    if cut_out:
        there = np.asarray(photo.getchannel("A")) > 127
        here = np.asarray(shape) > 127
        over = Image.blend(over, Image.new("RGB", over.size, PAPER), 0.45)
        over.paste(TROUBLE, mask=Image.fromarray((here & ~there) * np.uint8(190)))
        over.paste(MISSING, mask=Image.fromarray((there & ~here) * np.uint8(190)))
        off = (here ^ there).sum() / there.sum()
        notes = [f"Red extends past the reference; blue falls short. Total difference: {off:.1%} of the subject."]
    else:
        over.paste(OUTLINE, mask=rim)

    other = 1 - side
    amount, word = ratio[other] - 1, [("narrow", "wide"), ("short", "tall")][other]
    size_note = f"Fitted by {('width', 'height')[side]}. " + (
        f"The {('width', 'height')[other]} matches." if abs(amount) < 0.005 else f"Model is {abs(amount):.1%} too {word[int(amount > 0)]}.")
    view = f"Yaw {args.yaw:g}°, elevation {args.elevation:g}°, roll {args.roll:g}°, " + (f"field of view {args.fov:g}°" if args.fov else "no perspective")
    sheet = page("Reference overlay", [size_note, *notes, view],
                 [[(on_paper(photo), "Reference"), (on_paper(model), "Model"), (over, "Model over reference")]])
    return sheet, f"{args.out}: {' '.join([size_note, *notes])}", True


if __name__ == "__main__":
    ap = command(__doc__)
    ap.add_argument("--reference", type=Path, required=True, metavar="PICTURE")
    ap.add_argument("--box", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    ap.add_argument("--yaw", type=float, required=True, help="0 is the front, 90 the model's own left side")
    ap.add_argument("--elevation", type=float, default=0, help="how far the camera is raised")
    ap.add_argument("--roll", type=float, default=0, help="how far the camera is tipped to its right")
    ap.add_argument("--fov", type=float, default=0, help="the picture's field of view from top to bottom. Leave out for a flat drawing")
    run(reference_overlay, ap)
