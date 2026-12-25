"""Compare a model with one reference picture, from the same camera.

python reference_overlay.py MODEL.glb --reference front.png --yaw 0 --out match-front.png
python reference_overlay.py MODEL.glb --reference photo.jpg --box 210 80 640 990 --yaw 35 --elevation 10 --fov 30 --out match.png
python reference_overlay.py MODEL.glb --reference left.png --yaw 90 --spot 412 880 0 0 0.4 --spot 95 310 0 0.7 -0.5 --out match-left.png

The model is moved and scaled evenly until it is as tall as the subject, or as wide when the subject is
wider than tall. It is never stretched. When one part has the wrong size, that puts the others off too.
Then line up on two spots that are right: for each, its pixel in the reference and its place on the model.

With photos of different individuals, ignore the outline overlay and use the picture beside the matched
render to compare forms and close-ups by eye.

A reference on a transparent background needs no --box unless the subject is cut off. Otherwise give the
subject's left, top, right and bottom in pixels. The box can reach past the picture when the subject
is cut off. With two spots the box is only needed to compare width and height.

The outline says nothing about the forms inside it. Trace those on the reference (brow, lids, lips, nostril wings) and pass the file
with --lines. The same lines are drawn on the model, to compare by eye:

    {"brow": [[412, 300], [430, 292], [455, 296]], "upper lip": [[420, 380], [446, 374], [470, 381]]}
"""
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

import build_clay
from model import Unreadable, bounds
from picture import PAPER, SMOOTH, TROUBLE, Camera, command, draw, mark, on_paper, page, pen_over, run

OUTLINE, MISSING, SPOT, LINE = "#ff1f6b", "#1677d2", "#12a150", "#00b4d8"
TALL = 720


@contextmanager
def opened(path):
    """A picture turned the right way up. A problem with it ends in one plain sentence."""
    try:
        with warnings.catch_warnings(action="ignore"), Image.open(path) as picture:
            yield ImageOps.exif_transpose(picture)
    except Image.DecompressionBombError:
        raise Unreadable(f"{path.name} is too large. Make a smaller copy first.") from None
    except (OSError, SyntaxError, ValueError):
        raise Unreadable(f"Could not read the picture {path.name}.") from None


def load(path):
    with opened(path) as picture:
        if picture.mode[0] in "IF":  # more than 8 bits of gray, which Pillow would clip
            gray = np.asarray(picture, float)
            full = 65535 if picture.mode[0] == "I" else max(gray.max(), 1)
            picture = Image.fromarray((gray / full * 255).clip(0, 255).round().astype("u1"))
        return picture.convert("RGBA")


def window(picture, area, size):
    """An area of a picture at another size. Shrinking averages, so thin lines stay. Outside the picture everything is zero."""
    x, y = int(np.floor(area[0])), int(np.floor(area[1]))
    piece = area[0] - x, area[1] - y, area[2] - x, area[3] - y
    return picture.crop((x, y, x + int(np.ceil(piece[2])) + 1, y + int(np.ceil(piece[3])) + 1)).resize(size, Image.Resampling.BICUBIC, piece)


def subject(alpha):
    """The left, top, right and bottom of what is not clear. The soft pixels on an edge count for as much as they cover."""
    cover, sides = np.asarray(alpha) / 255, []
    for line in (cover.max(0), cover.max(1)):
        first, last = np.flatnonzero(line > 0.5)[[0, -1]]
        line = np.r_[0, line, 0]
        sides.append((first + 1 - line[first:first + 2].sum(), last + line[last + 1:last + 3].sum()))
    return np.transpose(sides).ravel().tolist()


def edges(cut):
    """Name the picture's edges, given one yes or no for each."""
    *most, last = [name for name, yes in zip(("left", "top", "right", "bottom"), np.ravel(cut)) if yes]
    return f"{', '.join(most)} and {last} edges" if most else f"{last} edge"


def settle(camera, size, error):
    """Move and scale the camera until nothing is off. `error` gives how many times too large the model is, and the pixels it is off by."""
    for _ in range(60):  # perspective changes a little each time it moves
        grow, move = error(camera)
        if abs(grow - 1) < 1e-5 and np.abs(move).max() < 0.01:
            return camera
        center = np.asarray(camera.center) + camera.axes()[:, :2] @ (move * [1, -1]) * camera.height / size[1]
        camera = replace(camera, center=tuple(center), height=camera.height * grow)
    raise Unreadable("The model could not be fitted. Use a smaller field of view.")


def fit(points, camera, box, size, seen=True):
    """Fill the longer side of the box. Also gives how much of its width and height the model takes up, and which side was fitted.

    `seen` says which ends of the subject are in the picture: left and top, then right and bottom.
    """
    box, seen = np.reshape(box, (2, 2)), np.broadcast_to(seen, (2, 2))
    want = box[1] - box[0]
    side = int(want[1] >= want[0])
    if not (seen[:, side].all() and seen.any(0).all()):
        raise Unreadable(f"Subject reaches the {edges(~seen)} of the image, so its {('width', 'height')[side]} is unknown. Pass --box or two spots.")

    def error(camera):
        ends = np.array(extent(points, camera, size))
        long = (ends[1] - ends[0])[side]
        if not long > 0:
            raise Unreadable("The model is flat from this angle.")
        return long / want[side], ((ends - box) * seen).sum(0) / seen.sum(0)
    camera = settle(camera, size, error)
    return camera, np.subtract(*extent(points, camera, size)[::-1]) / want, side


def fit_spots(spots, camera, size):
    """Put two places on the model as near to their pixels as an even scale and a move can. Also gives how far off they stay."""
    want, places = np.split(np.array(spots), [2], 1)
    apart = want[1] - want[0]
    if not apart.any():
        raise Unreadable("Both spots fall on the same pixel.")

    def error(camera):
        xy = camera.project(places, size)[:, :2]
        got = xy[1] - xy[0]
        if np.linalg.norm(got) < 1e-3:
            raise Unreadable("The two spots line up behind each other from this angle.")
        if got @ apart <= 0:
            raise Unreadable("The two spots appear reversed on the model. Confirm their order and the camera angle.")
        return got @ got / (got @ apart), xy.mean(0) - want.mean(0)
    camera = settle(camera, size, error)
    return camera, np.linalg.norm(camera.project(places, size)[:, :2] - want, axis=1).max()


def extent(points, camera, size):
    xy = camera.project(points, size)[:, :2]
    return xy.min(0), xy.max(0)


def sizes(ratio, sides):
    """How the model's width and height compare with the reference."""
    names, words = ("width", "height"), (("narrow", "wide"), ("short", "tall"))
    off = {side: ratio[side] - 1 for side in sides}
    wrong = [f"{abs(v):.1%} too {words[side][int(v > 0)]}" for side, v in off.items() if abs(v) >= 0.005]
    fine = [f"The {names[side]} matches." for side, v in off.items() if abs(v) < 0.005]
    return " ".join([f"Model is {' and '.join(wrong)}."] * bool(wrong) + fine)


def compare(parts, camera, reference, box, area, known=None):
    """The same area of the reference and the model, and which pixels each covers.

    Nothing outside the box counts as the subject, and nothing outside what is known counts as the model.
    """
    left, top, right, bottom = area
    zoom = TALL / max(bottom - top, right - left)
    w, h = max(round((right - left) * zoom), 1), max(round((bottom - top) * zoom), 1)
    model = draw(parts, camera, reference.size, (left, top, zoom, w, h))
    photo = window(reference, (left, top, left + w / zoom, top + h / zoom), (w, h))
    here, there = (np.asarray(p.getchannel("A")) > 127 for p in (model, photo))
    across, down = left + (np.arange(w) + 0.5) / zoom, top + (np.arange(h) + 0.5) / zoom
    for covered, limits in ((here, known), (there, box)):
        if limits:
            covered &= (across > limits[0]) & (across < limits[2]) & ((down > limits[1]) & (down < limits[3]))[:, None]
    return photo, model, here, there


@dataclass
class LinedUp:
    camera: Camera
    area: tuple      # around the subject and the model, in the reference's pixels
    known: list      # what the reference can show of the subject. None when its background is not transparent
    cut: np.ndarray  # whether the subject goes on past the left, top, right and bottom
    fitted: str      # what it was lined up on
    sizes: str       # how width and height compare


def line_up(args, parts, reference):
    """Find the camera that puts the model over the subject, from the options in `line_up_options`."""
    size, clear = reference.size, reference.getchannel("A").point(lambda a: 255 * (a > 127))
    cut_out = clear.getextrema()[0] == 0
    if cut_out and not clear.getbbox():
        raise Unreadable("Image is empty.")
    box = args.box or (subject(reference.getchannel("A")) if cut_out else None)
    if len(args.spot) not in (0, 2):
        raise Unreadable("Pass --spot twice, once for each spot.")
    if not box and not args.spot:
        raise Unreadable("This picture has no transparent background, so say where the subject is with --box.")
    if box and (box[0] >= box[2] or box[1] >= box[3]):
        raise Unreadable("Write the box as left, top, right, bottom.")
    if box and not clear.crop([int(np.floor(v)) for v in box[:2]] + [int(np.ceil(v)) for v in box[2:]]).getbbox():
        raise Unreadable(f"Selected box is empty. Image size is {size[0]} by {size[1]} pixels.")
    # A subject that touches the picture's edge goes on past it, as far as anyone can tell. A box from the user says how far.
    frame = 0, 0, *size
    cut = np.subtract(box, frame) * (1, 1, -1, -1) < (0 if args.box else 0.02) if box else np.zeros(4, bool)
    seen = ~cut.reshape(2, 2) | bool(args.box)
    known = np.where(cut, frame, (-np.inf, -np.inf, np.inf, np.inf)).tolist() if cut_out else None

    low, high = bounds(parts)
    camera = Camera(args.yaw, args.elevation, tuple((low + high) / 2), 4 * np.linalg.norm(high - low), args.roll, args.fov)
    points = np.concatenate([p.points[np.unique(p.faces)] for p in parts])
    if args.spot:
        camera, off = fit_spots(args.spot, camera, size)
        fitted = f"Aligned on two spots {'within a pixel' if off <= 1 else f'within {np.ceil(off):.0f} pixels'}."
    else:
        camera, _, side = fit(points, camera, box, size, seen)
        fitted = f"Fitted by {('width', 'height')[side]}."
    low, high = extent(points, camera, size)
    whole = [s for s in (0, 1) if box and seen[:, s].all() and (args.spot or s != side)]
    compared = sizes((high - low) / np.subtract(box[2:], box[:2]), whole) if whole else ""
    # Only the area around the subject.
    around = np.array([low, high] + ([box[:2], box[2:]] if box else []))
    edge = 0.08 * np.ptp(around, 0).max()
    return LinedUp(camera, (*(around.min(0) - edge), *(around.max(0) + edge)), known, cut, fitted, compared)


def line_up_options(ap, close=""):
    """The options that say where the subject is and which camera to use. `close` adds what else a close-up does."""
    ap.add_argument("--reference", type=Path, required=True, metavar="PICTURE")
    ap.add_argument("--box", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), help="where the subject is, in the reference's pixels")
    ap.add_argument("--spot", type=float, nargs=5, action="append", default=[], metavar=("ACROSS", "DOWN", "X", "Y", "Z"),
                    help="line up on this pixel of the reference and this place on the model. Give it twice")
    ap.add_argument("--around", type=float, nargs=3, metavar=("ACROSS", "DOWN", "HEIGHT"),
                    help=f"show only the area around this pixel of the reference, this many pixels tall{close}. The fit stays the same")
    ap.add_argument("--yaw", type=float, required=True, help="0 is the front, 90 the model's own left side")
    ap.add_argument("--elevation", type=float, default=0, help="how far the camera is raised")
    ap.add_argument("--roll", type=float, default=0, help="how far to turn the model clockwise in the picture")
    ap.add_argument("--fov", type=float, default=0, help="the picture's field of view from top to bottom. Leave out for a flat drawing")


def close_area(around):
    """The area of a close-up, and how to say it."""
    x, y, tall = around
    if not tall > 0:
        raise Unreadable("Height after --around must be greater than zero.")
    return (x - tall / 2, y - tall / 2, x + tall / 2, y + tall / 2), f"Close-up around pixel {x:g} {y:g}, {tall:g} pixels tall."


def read_lines(path):
    """The lines traced on the reference, by name, in its pixels."""
    lines = build_clay.opened(path)
    if not isinstance(lines, dict) or not lines:
        raise Unreadable(f'{path.name} needs named lines, like {{"brow": [[412, 300], [430, 292]]}}.')
    for name, line in lines.items():
        if not isinstance(line, list) or len(line) < 2:
            raise Unreadable(f'"{name}" needs two or more points.')
        lines[name] = np.array([build_clay.numbers(f'"{name}", point {i},', at, 2) for i, at in enumerate(line, 1)])
    return lines


def draw_lines(picture, lines):
    """Draw lines on a picture, in its own pixels. Gives the names of those that lie wholly outside it."""
    outside = []
    with pen_over(picture) as pen:
        for name, line in lines.items():
            pen.line([tuple(p) for p in line * SMOOTH], LINE, 2 * SMOOTH)
            seen = Image.new("1", picture.size)
            ImageDraw.Draw(seen).line([tuple(p) for p in line], 1, 2)
            if not seen.getbbox():
                outside.append(name)
    return outside


def view(args):
    lens = f"field of view {args.fov:g}°" if args.fov else "no perspective"
    return f"Yaw {args.yaw:g}°, elevation {args.elevation:g}°, roll {args.roll:g}°, {lens}"


def reference_overlay(args, parts):
    reference, lines = load(args.reference), read_lines(args.lines) if args.lines else {}
    found = line_up(args, parts, reference)
    camera, area, cut, cut_out = found.camera, found.area, found.cut, found.known is not None
    said = [found.fitted, found.sizes]
    if cut.any():
        lost = "" if args.box else " and ".join(np.array(["width", "height"])[cut.reshape(2, 2).any(0)])
        said.append(f"Subject is cut off at the {edges(cut)}" + (f", so its {lost} cannot be compared." if lost else "."))
    photo, model, here, there = compare(parts, camera, reference, args.box, area, found.known)
    notes = [" ".join(filter(None, said))]
    if cut_out:
        off = f"{(here ^ there).sum() / max(there.sum(), 1):.1%} of the {'visible subject' if cut.any() else 'subject'}"
        notes.append(f"Red extends past the reference; blue falls short. Total difference: {off}.")
    if args.around:
        area, close = close_area(args.around)
        photo, model, here, there = compare(parts, camera, reference, args.box, area, found.known)
        notes.append(f"{close} Fit and error apply to the whole model.")

    over = on_paper(photo)
    if cut_out:
        over = Image.blend(over, Image.new("RGB", over.size, PAPER), 0.45)
        over.paste(TROUBLE, mask=Image.fromarray((here & ~there) * np.uint8(190)))
        over.paste(MISSING, mask=Image.fromarray((there & ~here) * np.uint8(190)))
    else:
        shape = Image.fromarray(here * np.uint8(255))
        over.paste(OUTLINE, mask=Image.fromarray(np.asarray(shape.filter(ImageFilter.MaxFilter(5))) - np.asarray(shape.filter(ImageFilter.MinFilter(3)))))
    pictures, zoom = [on_paper(photo), on_paper(model), over], TALL / max(area[2] - area[0], area[3] - area[1])
    if lines:
        lines = {name: (line - area[:2]) * zoom for name, line in lines.items()}
        _, outside = (draw_lines(picture, lines) for picture in pictures[:2])
        notes.append("Lines traced on the reference are drawn at the same place on the model. A wrong camera, fit or pose shifts them all." + f" Outside this area: {', '.join(outside)}." * bool(outside))
    if args.spot:
        want, places = np.split(np.array(args.spot), [2], 1)
        for picture, spots in zip(pictures, (want, camera.project(places, reference.size)[:, :2], want)):
            for spot in (spots - area[:2]) * zoom:
                mark(picture, spot[None], SPOT)
    sheet = page("Reference overlay", [*notes, view(args)], [list(zip(pictures, ("Reference", "Model", "Model over reference")))])
    return sheet, f"{args.out}: {' '.join(notes)}", True


if __name__ == "__main__":
    ap = command(__doc__)
    line_up_options(ap)
    ap.add_argument("--lines", type=Path, metavar="LINES.json", help="lines traced on the reference, in its pixels, to draw on the model too")
    run(reference_overlay, ap)
