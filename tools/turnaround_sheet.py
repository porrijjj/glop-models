"""Draw a model from all around, above and below, at one scale, or beside earlier versions in the same frame.

python turnaround_sheet.py MODEL.glb --out turn.png [--angle YAW ELEVATION]
python turnaround_sheet.py MODEL.glb --around 0.1 0.45 0.2 0.25 --out elbow.png [--angle 40 10 --angle 130 15]
python turnaround_sheet.py ROUND-3.glb --earlier ROUND-1.glb --earlier ROUND-2.glb --out rounds.png [--angle 40 10]
python turnaround_sheet.py NEW.glb --earlier BLOCKOUT.glb --around 0.1 0.45 0.2 0.25 --out beside.png
       --reference front.png --reference-around 412 233 180 --yaw 0 [--elevation 0]

Yaw 0 is the front and 90 is the model's own left side. Elevation 90 looks straight down.
With --earlier, every view draws all versions side by side from the same camera at one scale, oldest first and the current
one last. Give --earlier once per version; several files after one --earlier are parts of that single version.
When --angle is combined with --around or --earlier, only the named angles are drawn, at double size. With --around, each
angle is drawn twice, first lit from the left and then lit from the right, because one light can hide a form or make it look
the wrong way round; a form that shows under only one light is still there.

A reference picture beside a close-up (--reference, with --around; --earlier and --angle are optional):

  1. --around says which part of the model to show, and --reference-around the same part of the picture: its center pixel
     and height, in the picture's own pixels. Omit --reference-around if the picture already shows only that part.
  2. --yaw and --elevation say which angle the picture is seen from. For an angled picture, reference_overlay.py with
     --marks and --around finds that angle and prints all of these options to copy and paste. Without marks, go by eye
     and adjust.
  3. If the part looks larger or smaller in the picture than in the clay, adjust the height after --reference-around.

The clay is drawn from the picture's angle first, then from every --angle. A red caption warns when the picture is seen
from a different angle than the clay beside it. The picture is only there to look at: nothing is lined up or measured, and
a wrong angle or crop is not caught. The clay has no perspective or roll, so a picture with them never matches it exactly.
A mirrored picture is shown as it is.
"""
from pathlib import Path

from camera import between
from cross_sections import colors
from model import Unreadable, read
from picture import LIGHT, OTHER_LIGHT, TROUBLE, Camera, angle, close, close_up, command, draw_all, frame, in_rows, legend, length, on_paper, page, ruler, run, shown, solid
from reference_overlay import load, window

LEVEL = [(yaw, 0) for yaw in range(0, 360, 45)]
RAISED = [(yaw, 30) for yaw in range(45, 360, 90)]
LARGE = 694  # pixels
ENDS = [(0, 90), (0, -90), (45, -30), (225, -30)]
OUTLINES = LEVEL[:4] + RAISED  # opposite level views have the same outline, mirrored


def told_apart(versions):
    """A short name for each version: its folder if that is enough, or else also its files, then the folders above."""
    names = [""] * len(versions)
    ways = [zip(*([p.name or p.anchor for p in (f.parent, f.with_suffix(""), *f.parent.parents)] for f in map(Path.resolve, files))) for files in versions]
    for level in zip(*([" + ".join(sorted(set(some))) for some in way] for way in ways)):
        if len(set(level)) > 1:
            names = [f"{name}, {part}".strip(", ") for name, part in zip(names, level)]
        if len(set(names)) == len(names):
            return names
    raise Unreadable("The same version is given twice. Give a separate file (or set of part files) for each version.")


def read_earlier(name, files, only):
    try:
        return read(files, only)
    except Unreadable as e:
        raise Unreadable(f"{name}: {e}") from None  # its files often have the same names as the current ones


def read_reference(args):
    """The part of the reference to show, as large as the clay beside it."""
    if not args.around:
        raise Unreadable("--reference goes beside a close-up. Pass --around X Y Z HEIGHT to say which part of the model it shows.")
    if args.yaw is None:
        raise Unreadable("Pass --yaw to say which side the picture is seen from (0 is front, 90 is the model's left side), and --elevation if it is seen from above or below.")
    whole = load(args.reference)
    x, y, tall = args.reference_around or (whole.width / 2, whole.height / 2, max(whole.size))
    if not (1 <= tall <= 2 * max(whole.size) and 0 <= x <= whole.width and 0 <= y <= whole.height):
        raise Unreadable(f"--reference-around needs a pixel inside {args.reference.name}, which is {whole.width} by {whole.height} pixels, and a height from 1 to {2 * max(whole.size)}.")
    left, top = x - tall / 2, y - tall / 2
    piece = window(whole, (left, top, left + tall, top + tall), (LARGE, LARGE))
    piece.info["views"] = shown(piece.size, (left, top, LARGE / tall))
    return on_paper(piece)


def beside(own, camera):
    """The caption of the reference, which is seen from its own camera, beside clay seen from another."""
    turn = between(own, camera)
    return (f"Reference  {own.label}, {turn:.0f}° away from the angle of this clay", TROUBLE) if round(turn) else f"Reference  {own.label}"


def turnaround_sheet(args, parts):
    if not args.reference and (args.reference_around or args.yaw is not None or args.elevation is not None):
        raise Unreadable("--reference-around, --yaw and --elevation describe a picture. Pass it with --reference, or choose a view with --angle.")
    reference = read_reference(args) if args.reference else None
    names, versions = [""], [parts]
    if args.earlier:
        names = told_apart([*args.earlier, args.models])
        versions = [*(read_earlier(n, files, args.only) for n, files in zip(names, args.earlier)), parts]
        parts = sum(versions, [])
    more = [tuple(a) for a in args.angle]
    if reference:
        more = list(dict.fromkeys([(args.yaw, args.elevation or 0), *more]))
    large = more and (args.around or args.earlier)
    views = more if large else [*more, *LEVEL, *RAISED, *ENDS]
    words = ""
    if args.around:
        point, tall, words = close(parts, args.around)
        cameras, size = [Camera(*v, point, tall) for v in views], (LARGE, LARGE) if large else (340, 340)
    else:
        cameras, size = frame(parts, views, LARGE if large else 340)
    paint = [None] * len(versions)
    if args.colors:
        if args.earlier:  # a part keeps its color in every version, wherever each file has it
            for p in parts:
                p.group = 0, p.group[1]
        groups = list(dict.fromkeys(p.group for p in parts))
        shown = dict(zip(groups, colors(len(groups))))
        paint = [[shown[p.group] for p in version] for version in versions]
    looks = [(LIGHT, None), (OTHER_LIGHT, None)][:2 if large and args.around else 1]
    jobs = {(v, n): (version, c, size, looks, None, tint) for v, c in zip(views, cameras) for n, version, tint in zip(names, versions, paint)}
    drawn = dict(zip(jobs, draw_all(jobs.values())))
    tiles = [(ruler(on_paper(drawn[v, n][i]), c) if args.ruler else on_paper(drawn[v, n][i]), f"{n}  {c.label}{', lit from the right' * i}".strip())
             for v, c in zip(views, cameras) for i in range(len(looks)) for n in names]
    if args.earlier:
        rows = in_rows(tiles, len(names) * (1 if large else max(1, 8 // len(names))))
    elif large:
        rows = in_rows(tiles, 2)
    else:
        half = size[0] // 2 - 7, round(size[1] * (size[0] // 2 - 7) / size[0])
        outlines = [(solid(drawn[v, ""][0]).resize(half), angle(*v)) for v in OUTLINES]
        rows = [*in_rows(tiles[:len(more)], 4), *in_rows(tiles[len(more):], 4), outlines]
    tall = length(cameras[0].height)
    notes = [f"{words}One scale. Each frame is {tall} tall. Red marks flipped faces."]
    if reference:
        each = len(rows) // len(views)
        rows = [[(reference, beside(cameras[0], cameras[i // each])), *row] for i, row in enumerate(rows)]
        notes.append(f"{args.reference.name} is there to look at. Its place, size and angle are as given, not measured, and the clay has no perspective.")
    if args.colors:
        rows.insert(0, [(legend([name for _, name in groups], shown.values()), "Colors")])
    sheet = page("Turnaround sheet", notes, rows)
    of = f" of {len(names)} versions" if args.earlier else ""
    of += f" beside {args.reference.name}" if reference else ""
    return sheet, f"{args.out}: {len(views)} {'view' if len(views) == 1 else 'views'}{of}, each {tall} tall", True


if __name__ == "__main__":
    ap = command(__doc__)
    ap.add_argument("--earlier", type=Path, nargs="+", action="append", default=[], metavar="MODEL.glb",
                    help="one earlier version, drawn beside the current one in the same frame (repeat --earlier once per version, oldest first; several files after one --earlier are parts of that one version, not separate versions)")
    ap.add_argument("--angle", type=float, nargs=2, action="append", default=[], metavar=("YAW", "ELEVATION"),
                    help="add a custom view at the top (repeat for several views); with --around or --earlier, draw only the named views at double size (with --around, each view is drawn lit from the left and from the right)")
    ap.add_argument("--colors", action="store_true", help="give each part its own color, so you can see what pokes through what. With several files, each file is one part")
    close_up(ap)
    ap.add_argument("--reference", type=Path, metavar="PICTURE", help="reference picture to show beside every close-up (needs --around and --yaw)")
    ap.add_argument("--reference-around", type=float, nargs=3, metavar=("ACROSS", "DOWN", "HEIGHT"),
                    help="crop around this pixel of the reference, this many pixels tall (omit to show the whole picture)")
    ap.add_argument("--yaw", type=float, help="angle the reference is seen from, in degrees (0 is front, 90 is the model's left side)")
    ap.add_argument("--elevation", type=float, help="angle above or below the reference is seen from, in degrees (default 0)")
    run(turnaround_sheet, ap)
