"""Compare a model with one or more reference pictures from the same camera.

python reference_overlay.py MODEL.glb --marks marks.json --out match.png
python reference_overlay.py --marks marks.json --out camera.png
python reference_overlay.py MODEL.glb --reference front.png --yaw 0 --out match-front.png

Find the camera with --marks (normal way):

  1. Render a clay sheet with turnaround_sheet.py (saved sheets remember their cameras and parts). Use the uncropped
     photo, as cropping bends the camera; zoom in with --around instead.
  2. Pick 8 or more firm points visible in both (such as eye corners, nose tip, ear lobe or corners of a
     machine), spread across width, height and depth. Avoid hair or fur.
  3. Put their pixels in marks.json (each model point is [across, down, "sheet.png"] measured from the sheet's
     top-left corner, or [x, y, z] in meters; read it on a view where that spot faces you, not at the edge of the
     outline; on a multi-version sheet, read from the current version; omit hidden points per picture). Pixels in a
     picture count in the file's own size, not in a scaled view of it. If a picture is a mirror image, add
     "mirror": true and keep its file and pixels as they are; every tool turns it back, and an "angle" is the side it
     shows then:

       {"points": {"nose tip": [412, 233, "turn.png"], "eye corner": [448, 190, "turn.png"], "ear lobe": [1010, 262, "side.png"]},
        "pictures": [{"file": "photo.jpg", "points": {"nose tip": [541, 148], "eye corner": [576, 97], "ear lobe": [432, 170]}}]}

     If you know the side a picture is seen from, add "angle": [yaw, elevation] to that picture, and two points are enough.
     In a photo of another animal or design, the marks only give place, size and angle. It always differs from the clay, so
     misses, red and blue are no faults there. Look at it beside the clay instead: turnaround_sheet.py --marks marks.json.

  4. Run with --marks marks.json --out match.png (omit --reference to match every picture in the file, which also works
     for one picture with several views, listed once for each).
  5. Refine marks directly off match.png ([across, down, "match.png"] works for both clay and picture), saving to a
     new output file. Add --around ACROSS DOWN HEIGHT to zoom in without refitting the camera.
     After larger changes to the clay, mark it again on a new sheet, above all if you use only two or three points.

Green rings show the marks; over the reference, each ring stretches from your mark to where that spot lands on the clay.

Direction lines (find the angle without relying on the clay):

  Under "directions" in a picture, list straight edges that run along the model's own directions, each given as two
  pixels in the order the name says ("right" is the model's own right). Before any clay exists, a file with only
  directions is enough (omit MODEL.glb):

    {"pictures": [{"file": "photo.png", "directions": {
      "right to left": [[[410, 805], [640, 865]], [[440, 414], [620, 446]], [[410, 560], [627, 602]]],
      "bottom to top": [[[366, 740], [361, 480]], [[915, 600], [916, 470]], [[652, 970], [651, 880]]],
      "back to front": [[[803, 841], [735, 863]], [[860, 421], [720, 452]], [[840, 1079], [760, 1116]]]}}]}

  Mark two or more long lines, far apart, along two or three directions ("bottom to top" with only one other is often
  not enough). Pairs on a face or animal, such as both eyes, run along one direction only: they cannot find a camera
  and add little to points.
  Marked lines appear in green and the camera's matching direction in blue. When points and lines disagree, the camera
  follows the lines. Always compare the "Seen from" words with the picture: without visible perspective, lines given
  the wrong way round fit just as well and bring no warning.

Roll and perspective stay off unless the marks clearly call for them. Pass --yaw, --elevation, --roll or --fov to
keep a value fixed. Red warnings flag an unreliable camera or marks that no single camera can explain. With --only,
the whole model still finds the camera, and just that part's outline is drawn over the picture, also where something
covers it there. On a transparent background, red and blue then compare that part with the whole subject.

depth_map.py finds the camera from the same marks file. shape_comparison.py reads it too, but needs "base" in it (two
of the points) and the camera's --yaw and --elevation, as printed here.

Trace inner lines (brow, lids, lips, nostril wings, jaw) on the reference and pass --lines LINES.json to draw them on
the clay from the same camera:

  {"brow": [[412, 300], [430, 292], [455, 296]], "upper lip": [[420, 380], [446, 374], [470, 381]]}

Manual camera (without --marks): pass --reference and --yaw (plus --elevation, --roll, --fov). The model scales
evenly to the subject's height or width (never stretched); pass --box LEFT TOP RIGHT BOTTOM when the background is
not transparent, or pass --spot twice to align two firm points when one mis-sized part skews the fit.
"""
import argparse
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

import build_clay
from camera import SURE, every_part, find_camera, marks_of, open_marks, picture_names, read_pair
from model import Unreadable, bounds
from picture import PAPER, SMOOTH, TROUBLE, Camera, command, draw, in_rows, labels, mark, on_paper, page, pen_over, run, shown

OUTLINE, MISSING, SPOT, LINE = "#ff1f6b", "#1677d2", "#12a150", "#00b4d8"
BEHIND = 0.2  # of how far apart places are: seen closer together than this, a few degrees more or less change the size too much
MISFIT = 0.2  # of the span across the points: more than photos of other animals miss by from the right side
TALL, WIDE = 1000, 2000  # pixels: one picture, and a row of them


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
        picture = picture.convert("RGBA")
        picture.info = {}  # only its pixels: a sheet of ours also carries its cameras, which would pass for those of the new sheet
        return picture


def load_marked(path, given):
    """A picture, turned back if its marks call it mirrored. Then it knows how wide it is."""
    picture = load(path)
    picture.info["mirrored"] = picture.width if given.get("mirror") else None
    return picture.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if given.get("mirror") else picture


def load_reference(args):
    """The reference and the options. The pixels in the options are turned back with a mirrored picture."""
    reference = load_marked(args.reference, marks_of(args)[1] if args.marks else {})
    if not (wide := reference.info["mirrored"]):
        return reference, args
    box, around = args.box and [wide - args.box[2], args.box[1], wide - args.box[0], args.box[3]], args.around and [wide - args.around[0], *args.around[1:]]
    return reference, argparse.Namespace(**{**vars(args), "box": box, "around": around})


def title(reference):
    return "Reference" + ", mirrored" * bool(reference.info["mirrored"])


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
        raise Unreadable(f"Subject reaches the {edges(~seen)} of the image, so its {('width', 'height')[side]} is unknown. Pass --box, or two points: under \"points\" in the marks file, or with --spot.")

    def error(camera):
        ends = np.array(extent(points, camera, size))
        long = (ends[1] - ends[0])[side]
        if not long > 0:
            raise Unreadable("The model is flat from this angle.")
        return long / want[side], ((ends - box) * seen).sum(0) / seen.sum(0)
    camera = settle(camera, size, error)
    return camera, np.subtract(*extent(points, camera, size)[::-1]) / want, side


def fit_spots(spots, camera, size):
    """Put two or more places on the model as near to their pixels as an even scale and a move can. Also gives how far off they stay."""
    want, places = np.split(np.array(spots), [2], 1)
    apart = want - want.mean(0)
    if not apart.any():
        raise Unreadable("The spots all fall on the same pixel.")

    def error(camera):
        xy = camera.project(places, size)[:, :2]
        got = xy - xy.mean(0)
        if np.linalg.norm(got) < BEHIND * np.linalg.norm(places - places.mean(0)) * size[1] / camera.height:
            raise Unreadable("From this angle the places marked lie almost behind each other, so they cannot say how large the subject is. Check the angle, or mark places that lie apart in the picture.")
        if (got * apart).sum() <= 0:
            raise Unreadable("The spots appear reversed on the model. Confirm their order and the camera angle.")
        return (got ** 2).sum() / (got * apart).sum(), xy.mean(0) - want.mean(0)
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
    photo.info["views"] = shown((w, h), (left, top, zoom), None, reference.info.get("mirrored"))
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
    wrong: list = field(default_factory=list)  # what may be wrong with the marks, for the page in red
    about: str = ""                            # how the camera was found from the marks
    more: list = field(default_factory=list)   # details to print
    marks: dict = field(default_factory=dict)  # by name, the pixel of each mark and of the same place on the model
    directions: dict = field(default_factory=dict)  # by name, the ends of each line along the model, as marked and as this camera sees them
    places: np.ndarray = None                  # where the marks are on the model
    around: list = None                        # the close-up to show when the marks cover only a part


def line_up(args, parts, reference):
    """Find the camera that puts the model over the subject, from the options in `line_up_options`."""
    size, clear = reference.size, reference.getchannel("A").point(lambda a: 255 * (a > 127))
    cut_out = clear.getextrema()[0] == 0
    if cut_out and not clear.getbbox():
        raise Unreadable("Image is empty.")
    box = args.box or (subject(reference.getchannel("A")) if cut_out else None)
    if args.marks and args.spot:
        raise Unreadable("Pass --marks or --spot, not both.")
    if args.yaw is None and not args.marks:
        raise Unreadable("Pass --marks to find the camera, or set it by hand with --yaw.")
    if len(args.spot) not in (0, 2):
        raise Unreadable("Pass --spot twice, once for each spot.")
    if not box and not args.spot and not args.marks:
        raise Unreadable("No transparent background; pass --marks to find the camera, or --box for a manual fit.")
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
    camera = Camera(args.yaw or 0, args.elevation or 0, tuple((low + high) / 2), 4 * np.linalg.norm(high - low), args.roll or 0, args.fov or 0)
    points = np.concatenate([p.points[np.unique(p.faces)] for p in parts])
    found, fitted = {}, ""
    if args.marks:
        found = match(args, parts, size)
        fitted, camera = found.pop("fitted"), found["camera"] if found["marks"] else replace(found["camera"], center=camera.center, height=camera.height)
    marks = found.get("marks", {})
    if args.spot:
        camera, off = fit_spots(args.spot, camera, size)
        fitted = f"Aligned on two spots {'within 1 pixel' if off <= 1 else f'within {np.ceil(off):.0f} pixels'}. Two spots can line up even from a wrong camera angle, so inspect the rest of the model by eye."
    elif not marks and not box:
        raise Unreadable("Direction lines give the camera angle, not where the model sits in the picture. Add two or more points to this picture, or pass --box.")
    elif not marks:
        camera, _, side = fit(points, camera, box, size, seen)
        fitted = f"{fitted} Fitted by {('width', 'height')[side]}.".strip()
    low, high = extent(points, camera, size)
    whole = [s for s in (0, 1) if box and seen[:, s].all() and (args.spot or marks or s != side)]
    compared = sizes((high - low) / np.subtract(box[2:], box[:2]), whole) if whole else ""
    # Only the area around the subject.
    around = np.array([low, high] + ([box[:2], box[2:]] if box else []) + [spot for both in marks.values() for spot in both])
    long = np.ptp(around, 0).max()
    around = np.array([around.min(0) - 0.08 * long, around.max(0) + 0.08 * long])
    if marks:  # the subject can reach past a clay that does not fit, so the picture is shown for half the clay's size around it
        far = np.clip([around[0] - 0.5 * long, around[1] + 0.5 * long], 0, size)
        around = np.array([np.minimum(around[0], far[0]), np.maximum(around[1], far[1])])
    return LinedUp(**{**found, "camera": camera}, area=tuple(around.ravel()), known=known, cut=cut, fitted=fitted, sizes=compared)


def match(args, parts, size):
    return place(args, every_part(args, parts), size, *marks_of(args), (args.yaw, args.elevation, args.roll, args.fov), args.around)


def place(args, parts, size, marks, given, held=(None,) * 4, around=None):
    """The camera of a picture from its marks. When they say its angle, the points only say where it sits and how large it is."""
    points, pixels, lines = read_pair(args.marks, marks, given, parts, args.out, size[0])
    if not parts and not lines:
        raise Unreadable('Pass a model too. Points only say something together with one, and before there is one only lines under "directions" find the camera.')
    angle, places = given.get("angle"), np.array(list(points.values()))
    if angle is None or not parts or any(v is not None for v in held):
        return {**find_camera(parts, points, pixels, lines, size, held, around), "places": places}
    if len(points) < 2:
        raise Unreadable(f"Mark two or more points in {Path(given['file']).name} that are also on the model. They say where it sits and how large it is.")
    camera, off = fit_spots(np.c_[pixels, places], Camera(*angle[:2], tuple(places.mean(0)), 4 * np.linalg.norm(np.ptp(places, 0)) or 1, *angle[2:]), size)
    there, wrong = camera.project(places, size)[:, :2], []
    seen, want = ((xy - xy.mean(0)) @ [1, 1j] for xy in (there, pixels))
    turned, span = np.vdot(seen, want) / np.vdot(seen, seen), np.linalg.norm(np.ptp(pixels, 0))
    turn, rest = np.degrees(np.angle(turned)), np.abs(seen * turned - want).max()  # what no tilt can explain
    if rest > MISFIT * span:
        wrong.append(f"The points do not fit this angle: one misses by {rest / span:.0%} of the span across them, however the clay is tilted. Inspect the angle first, then the marks. "
                     "An animal or design with very different proportions can cause it too.")
    elif abs(turn) > 2 * SURE:  # two animals differ by a few degrees, if the marks are firm and far apart
        wrong.append(f"The marks lie {abs(turn):.0f}° {'clockwise' if turn > 0 else 'counterclockwise'} of the same places on the clay. If the marks and the angle are right, the subject is "
                     "tilted in the picture, or its proportions differ, as those of another animal do. "
                     f"For a tilt, turn the clay to match: \"angle\": [{angle[0]:g}, {angle[1]:g}, {camera.roll + turn:.0f}].")
    share, unused = f" ({off / span:.0%} of the span across them)" * (len(points) > 2), " The direction lines are not used, as the file gives the angle." * bool(lines)
    return dict(camera=camera, places=places, marks=dict(zip(points, np.stack([pixels, there], 1))), wrong=wrong,
                fitted=f"Placed by {len(points)} points at the angle in the marks file, within {max(np.ceil(off), 1):.0f} px{share}.{unused}")


def line_up_options(ap, close="", several=False):
    """The options that say where the subject is and which camera to use. `close` adds what else a close-up does. `several` allows every picture of the marks."""
    ap.add_argument("--reference", type=Path, required=not several, metavar="PICTURE", help="reference picture (omit with --marks to match every picture in the file)" if several else "reference picture")
    ap.add_argument("--marks", type=Path, metavar="MARKS.json", help="find the camera from matching points or direction lines in a marks file (normal way)")
    ap.add_argument("--box", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), help="subject bounds in reference pixels (manual camera or lines-only fit when background is not transparent)")
    ap.add_argument("--spot", type=float, nargs=5, action="append", default=[], metavar=("ACROSS", "DOWN", "X", "Y", "Z"),
                    help="manual fit: align one reference pixel to one model point (pass twice)")
    ap.add_argument("--around", type=float, nargs=3, metavar=("ACROSS", "DOWN", "HEIGHT"),
                    help=f"zoom in around one reference pixel, this many pixels tall{close} (does not refit the camera)")
    ap.add_argument("--yaw", type=float, help="camera yaw in degrees (0 is front, 90 is the model's left side); with --marks, keeps yaw fixed")
    ap.add_argument("--elevation", type=float, help="camera elevation in degrees; with --marks, keeps elevation fixed")
    ap.add_argument("--roll", type=float, help="clockwise camera roll in degrees; with --marks, keeps roll fixed")
    ap.add_argument("--fov", type=float, help="vertical field of view in degrees (omit for flat views); with --marks, keeps field of view fixed")


def close_area(around, reference):
    """The area of a close-up, and how to say it in the pixels of the file."""
    x, y, tall = around
    own = wide - x if (wide := reference.info["mirrored"]) else x
    if not tall > 0:
        raise Unreadable("Height after --around must be greater than zero.")
    return (x - tall / 2, y - tall / 2, x + tall / 2, y + tall / 2), f"Close-up around pixel {own:g} {y:g}, {tall:g} pixels tall."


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


def name_all(picture, spots, lines):
    """Names beside the points, and beside the middle of what the picture shows of each line, clear of all of them."""
    dots, middles = [], {}
    for name, line in lines.items():
        long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        dots.append(np.transpose([np.interp(np.arange(0, long[-1] + 6, 6), long, x) for x in np.transpose(line)]))
        if len(inside := dots[-1][((dots[-1] > 0) & (dots[-1] < picture.size)).all(1)]):
            middles[name] = inside[len(inside) // 2]
    labels(picture, {**spots, **middles}, lines=dots)


def draw_directions(picture, directions, corner, zoom, marked=True):
    """The lines along the model: green as marked, and longer in blue the way this camera sees the same direction."""
    with pen_over(picture) as pen:
        for ends, seen in directions.values():
            ends, seen = ((np.asarray(line) - corner) * zoom * SMOOTH for line in (ends, seen))
            pen.line([tuple(p) for p in seen + (seen - seen[::-1]) * 0.3], MISSING, 2 * SMOOTH)
            if marked:
                pen.line([tuple(p) for p in ends], SPOT, 3 * SMOOTH)


def view(camera):
    lens = f"field of view {camera.fov:g}°" if camera.fov else "no perspective"
    return f"Yaw {camera.yaw:g}°, elevation {camera.elevation:g}°, roll {camera.roll:g}°, {lens}"


def every_picture(args, parts, tool):
    """What the tool draws of each picture in the marks, one below the other."""
    if not args.marks:
        raise Unreadable("Pass --reference, or --marks with the pictures to match.")
    files, rows, said = [args.marks.parent / given["file"] for given in open_marks(args.marks, twice=True)["pictures"]], [], []
    if len(files) > 1 and (one := next((name for name in ("around", "lines", "box") if getattr(args, name, None)), None)):
        raise Unreadable(f"--{one} works on one picture at a time. " + ("Pass --reference to choose which picture." if len({f.resolve() for f in files}) == len(files) else
                         "One picture is listed for several views, so put the marks of the view you want in a marks file of its own."))
    for number, (file, name) in enumerate(zip(files, picture_names(files))):
        try:
            sheet, words, _ = tool(argparse.Namespace(**{**vars(args), "reference": file, "number": number}), parts)
        except Unreadable as e:
            if len(files) == 1:
                raise
            sheet, words = Image.new("RGB", (1, 1), PAPER), str(e)
        rows.append([(sheet, name if sheet.width > 1 else (f"{name}: {words}", TROUBLE))])
        said.append(f"{name}: {words.removeprefix(f'{args.out}: ')}")
    return (sheet, words, True) if len(files) == 1 else (page("Every picture", [], rows), f"{args.out}:\n" + "\n\n".join(said), True)


def from_lines(args, reference):
    """The angles and lens of a picture before there is a model."""
    if not args.marks:
        raise Unreadable('Pass a model, or pass --marks with lines under "directions" to find the camera before a model exists.')
    found = match(args, [], reference.size)
    zoom = TALL / max(reference.size)
    picture = on_paper(reference.resize([max(round(v * zoom), 1) for v in reference.size]))
    picture.info["views"] = shown(picture.size, (0, 0, zoom), None, reference.info["mirrored"])
    draw_directions(picture, found["directions"], (0, 0), zoom)
    name_all(picture, {}, {name: ends * zoom for name, (ends, _) in found["directions"].items()})
    sheet = page("Camera from direction lines", [found["fitted"], *((text, TROUBLE) for text in found["wrong"]), found["about"], view(found["camera"])], [[(picture, title(reference))]])
    return sheet, f"{args.out}: " + "\n".join([found["fitted"], *found["wrong"], found["about"], *found["more"]]), True


def reference_overlay(args, parts):
    if not args.reference:
        return every_picture(args, parts, reference_overlay)
    (reference, args), lines = load_reference(args), read_lines(args.lines) if args.lines else {}
    if wide := reference.info["mirrored"]:
        lines = {name: (wide, 0) + line * (-1, 1) for name, line in lines.items()}
    if not parts:
        return from_lines(args, reference)
    found = line_up(args, parts, reference)
    camera, area, cut, cut_out = found.camera, found.area, found.cut, found.known is not None
    said = [found.fitted, found.sizes]
    if cut.any():
        lost = "" if args.box else " and ".join(np.array(["width", "height"])[cut.reshape(2, 2).any(0)])
        said.append(f"Subject is cut off at the {edges(cut)}" + (f", so its {lost} cannot be compared." if lost else "."))
    photo, model, here, there = compare(parts, camera, reference, args.box, area, found.known)
    notes = [" ".join(filter(None, said)), *((text, TROUBLE) for text in found.wrong), *filter(None, [found.about])]
    if cut_out:
        off = f"{(here ^ there).sum() / max(there.sum(), 1):.1%} of the {'visible subject' if cut.any() else 'subject'}"
        notes.append(f"Red extends past the reference; blue falls short. Total difference: {off}.")
    if around := args.around or found.around:
        area, close = close_area(around, reference)
        photo, model, here, there = compare(parts, camera, reference, args.box, area, found.known)
        notes.append(close if found.around else f"{close} Fit and error apply to the whole model.")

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
    marks = {name: (spots - area[:2]) * zoom for name, spots in found.marks.items()}
    marks = {name: spots for name, spots in marks.items() if (spots > 0).all() and (spots < pictures[0].size).all()}
    for i, picture in enumerate(pictures[:2]):
        draw_directions(picture, found.directions, area[:2], zoom, marked=i == 0)
    for i, picture in enumerate(pictures):
        for spots in marks.values():
            mark(picture, spots if i == 2 else spots[i:i + 1], SPOT)
        if i < 2:
            along = {name: (ends - area[:2]) * zoom for name, (ends, _) in found.directions.items() if i == 0}
            name_all(picture, {name: spots[i] for name, spots in marks.items()}, {**along, **lines})
    said = [note if isinstance(note, str) else note[0] for note in notes]
    sheet = page("Reference overlay", [*notes, view(camera)], in_rows(list(zip(pictures, (title(reference), "Model", "Model over reference"))), 3 if 3 * photo.width <= WIDE else 2))
    return sheet, f"{args.out}: " + ("\n".join([*said, *found.more]) if args.marks else " ".join(said)), True


if __name__ == "__main__":
    ap = command(__doc__, models="*")
    line_up_options(ap, several=True)
    ap.add_argument("--lines", type=Path, metavar="LINES.json", help="inner lines traced on the reference (pixels) to draw over the clay from the same camera")
    run(reference_overlay, ap)
