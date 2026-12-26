"""Draw a model from all around, above and below, at one scale, or beside earlier versions in the same frame.

python turnaround_sheet.py MODEL.glb --out turn.png [--angle YAW ELEVATION]
python turnaround_sheet.py MODEL.glb --around 0.1 0.45 0.2 0.25 --out elbow.png [--angle 40 10 --angle 130 15]
python turnaround_sheet.py ROUND-3.glb --earlier ROUND-1.glb --earlier ROUND-2.glb --out rounds.png [--angle 40 10]
python turnaround_sheet.py MODEL.glb --marks marks.json --out beside.png [--earlier BLOCKOUT.glb] [--around 0.1 0.45 0.2 0.25]

Yaw 0 is the front and 90 is the model's own left side. Elevation 90 looks straight down.
With --earlier, every view draws all versions side by side from the same camera at one scale, oldest first and the current
one last. Give --earlier once per version; several files after one --earlier are parts of that single version.
When --angle is combined with --around or --earlier, only the named angles are drawn, at double size; with --marks, the
sheet draws each picture's angle and any --angle views at double size. With --around or --marks, each angle is drawn twice,
first lit from the left and then lit from the right, because one light can hide a form or make it look the wrong way round;
a form that shows under only one light is still there.
If another part covers the one you want to see, name yours with --only.

Reference pictures beside the clay (--marks):

  Every picture in the marks file is shown once, beside clay seen from its own angle, at the same place and size. The file
  is the one reference_overlay.py uses, so marks you already have are enough. For a new picture, mark two or more places
  that show in it and on the clay, far apart, such as an eye corner and the nose tip, or two far corners of a machine
  (a chin has no firm point from the side). Give the pixels of both, and the side the picture is seen from as
  "angle": [yaw, elevation]:

    {"points": {"eye corner": [448, 190, "turn.png"], "nose tip": [412, 233, "turn.png"]},
     "pictures": [{"file": "front.jpg", "angle": [0, 10], "points": {"eye corner": [576, 97], "nose tip": [541, 148]}},
                  {"file": "side.jpg", "angle": [90, 0], "points": {"eye corner": [310, 180], "nose tip": [232, 240]}}]}

  Without "angle", 8 or more points find the camera, with its roll and perspective (such views have no --ruler). An
  "angle" that is far off often gets a red warning, most of all with three or more points, but not always. So compare
  how both are turned and adjust it. A third number in "angle" turns the clay clockwise, for a tilted head or picture.
  If one picture shows several views, list it once for each. The sheet shows the area the marks cover, so with marks
  near each other add --around to see more, and --angle adds clay from other sides. About four to six pictures in one
  marks file keep the sheet readable. If a place or size looks off, reference_overlay.py with the same file puts a ring
  on every mark. After larger changes to the clay, mark it again on a new sheet.
  Photos of other animals or designs work too: there the marks only give place, size and angle, and a difference from the
  clay is no fault by itself. Look for what all the photos share.
"""
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from camera import every_part, open_marks, picture_names, side
from cross_sections import colors
from model import Unreadable, read, told_apart
from picture import LIGHT, OTHER_LIGHT, PAPER, TROUBLE, Camera, angle, close, close_up, command, draw_all, frame, in_rows, legend, length, on_paper, page, ruler, run, solid
from picture import shown as views_of
from reference_overlay import load_marked, place, title, window

LEVEL = [(yaw, 0) for yaw in range(0, 360, 45)]
RAISED = [(yaw, 30) for yaw in range(45, 360, 90)]
LARGE = 694  # pixels
ENDS = [(0, 90), (0, -90), (45, -30), (225, -30)]
OUTLINES = LEVEL[:4] + RAISED  # opposite level views have the same outline, mirrored


def read_earlier(name, files, only):
    try:
        return read(files, only)
    except Unreadable as e:
        raise Unreadable(f"{name}: {e}") from None  # its files often have the same names as the current ones


def beside(args, parts):
    """The pictures in the marks that show the place, and for each the camera that its marks give, the size of the whole picture, the piece of it to
    draw and a caption. Then the place, height and words of this close-up, and what to say about the marks."""
    whole, marks, found, shown, shots, notes = every_part(args, parts), open_marks(args.marks, twice=True), [], [], [], []
    files = [args.marks.parent / given["file"] for given in marks["pictures"]]
    for file, name, given in zip(files, picture_names(files), marks["pictures"]):
        try:
            picture = load_marked(file, given)
            seen = place(args, whole, picture.size, marks, given)
            if not len(seen["places"]):
                raise Unreadable("Direction lines do not say where the model sits. Add two or more points.")
        except Unreadable as e:
            raise Unreadable(str(e) if file.name in str(e) else f"{file.name}: {e}") from None
        found.append((name, picture, seen))
    places = np.concatenate([seen["places"] for *_, seen in found])
    point, tall, words = close(parts, args.around or [*(places.min(0) + places.max(0)) / 2, 1.6 * np.ptp(places, 0).max()])
    for name, picture, seen in found:
        camera, size = seen["camera"], picture.size
        x, y, near = camera.project(np.array([point]), size)[0]
        high = tall / camera.height * size[1] * (near if camera.fov else 1)  # in the picture's pixels
        if not (0 <= x < size[0] and 0 <= y < size[1] and 1 <= high <= 4 * max(size)):
            notes.append((f"{name} does not show this place.", TROUBLE))
            continue
        notes += [f"{name}: {seen['fitted']}", *((f"{name}: {text}", TROUBLE) for text in seen["wrong"])]
        left, top, label = x - high / 2, y - high / 2, Camera(*side(camera, np.array(point))).label
        piece = window(picture, (left, top, left + high, top + high), (LARGE, LARGE))
        piece.info["views"] = views_of(piece.size, (left, top, LARGE / high), None, picture.info["mirrored"])
        shown.append((on_paper(piece), f"{name}{title(picture).removeprefix('Reference')}  {label}"))
        shots.append((camera, size, (left, top, LARGE / high, LARGE, LARGE), label) if camera.fov else (replace(camera, center=point, height=tall), (LARGE, LARGE), None, label))
    if not shown:
        raise Unreadable("No picture in the marks shows this place. Choose another with --around.")
    return shown, shots, point, tall, words, notes


def turnaround_sheet(args, parts):
    pictures, shots, point, tall, words, about = beside(args, parts) if args.marks else ([], [], None, None, "", [])
    names, versions = [""], [parts]
    if args.earlier:
        names = told_apart([*args.earlier, args.models])
        versions = [*(read_earlier(n, files, args.only) for n, files in zip(names, args.earlier)), parts]
        parts = sum(versions, [])
    more = [tuple(a) for a in args.angle]
    large = pictures or more and (args.around or args.earlier)
    views = more if large else [*more, *LEVEL, *RAISED, *ENDS]
    if args.around or pictures:
        point, tall, words = (point, tall, words) if pictures else close(parts, args.around)
        cameras, size = [Camera(*v, point, tall) for v in views], (LARGE, LARGE) if large else (340, 340)
    else:
        cameras, size = frame(parts, views, LARGE if large else 340)
        tall = cameras[0].height
    shots += [(c, size, None, c.label) for c in cameras]
    paint = [None] * len(versions)
    if args.colors:
        if args.earlier:  # a part keeps its color in every version, wherever each file has it
            for p in parts:
                p.group = 0, p.group[1]
        groups = list(dict.fromkeys(p.group for p in parts))
        shown = dict(zip(groups, colors(len(groups))))
        paint = [[shown[p.group] for p in version] for version in versions]
    looks = [(LIGHT, None), (OTHER_LIGHT, None)][:2 if large and point else 1]
    drawn = in_rows(draw_all([(version, c, whole, looks, crop, tint) for c, whole, crop, _ in shots for version, tint in zip(versions, paint)]), len(names))
    tiles = [(ruler(on_paper(seen[i]), c) if args.ruler and not c.fov else on_paper(seen[i]), f"{n}  {label}{', lit from the right' * i}".strip())
             for (c, *_, label), row in zip(shots, drawn) for i in range(len(looks)) for n, seen in zip(names, row)]
    if pictures:  # both lights in one row, or below each other where that keeps the sheet from getting too wide
        one = not args.earlier or max(1 + 2 * len(names), len(shots)) <= max(1 + len(names), 2 * len(shots))
        rows = in_rows(tiles, len(names) * (2 if one else 1))
    elif args.earlier:
        rows = in_rows(tiles, len(names) * (1 if large else max(1, 8 // len(names))))
    elif large:
        rows = in_rows(tiles, 2)
    else:
        half = size[0] // 2 - 7, round(size[1] * (size[0] // 2 - 7) / size[0])
        outlines = [(solid(drawn[views.index(v)][0][0]).resize(half), angle(*v)) for v in OUTLINES]
        rows = [*in_rows(tiles[:len(more)], 4), *in_rows(tiles[len(more):], 4), outlines]
    notes = [f"{words}One scale. Each frame is {length(tall)} tall. Red marks flipped faces.", *about]
    if pictures:  # each once, in the first of its rows
        each, blank = len(rows) // len(shots), (Image.new("RGB", (LARGE, LARGE), PAPER), "")
        places = {i * each: picture for i, picture in enumerate(pictures)}
        rows = [[places.get(i, blank), *row] for i, row in enumerate(rows)]
    if args.colors:
        rows.insert(0, [(legend([name for _, name in groups], shown.values()), "Colors")])
    sheet = page("Turnaround sheet", notes, rows)
    of = f" of {len(names)} versions" if args.earlier else ""
    of += f" beside {len(pictures)} {'picture' if len(pictures) == 1 else 'pictures'}" if pictures else ""
    said = [note if isinstance(note, str) else note[0] for note in about]
    return sheet, "\n".join([f"{args.out}: {len(shots)} {'view' if len(shots) == 1 else 'views'}{of}, each {length(tall)} tall", *said]), True


if __name__ == "__main__":
    ap = command(__doc__)
    ap.add_argument("--earlier", type=Path, nargs="+", action="append", default=[], metavar="MODEL.glb",
                    help="one earlier version, drawn beside the current one in the same frame (repeat --earlier once per version, oldest first; several files after one --earlier are parts of that one version, not separate versions)")
    ap.add_argument("--angle", type=float, nargs=2, action="append", default=[], metavar=("YAW", "ELEVATION"),
                    help="add a custom view at the top (repeat for several views); with --around or --earlier, draw only the named views at double size; with --marks, add extra clay angles beside the pictures' own (with --around or --marks, each view is drawn lit from the left and from the right)")
    ap.add_argument("--colors", action="store_true", help="give each part its own color, so you can see what pokes through what. With several files, each file is one part")
    close_up(ap)
    ap.add_argument("--marks", type=Path, metavar="MARKS.json", help="show every reference picture in this marks file beside clay seen from its angle, at the same place and size")
    run(turnaround_sheet, ap)
