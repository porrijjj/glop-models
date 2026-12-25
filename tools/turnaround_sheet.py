"""Draw a model from all around, above and below, at one scale, or beside earlier versions in the same frame.

python turnaround_sheet.py MODEL.glb --out turn.png [--angle YAW ELEVATION]
python turnaround_sheet.py MODEL.glb --around 0.1 0.45 0.2 0.25 --out elbow.png [--angle 40 10 --angle 130 15]
python turnaround_sheet.py ROUND-3.glb --earlier ROUND-1.glb --earlier ROUND-2.glb --out rounds.png [--angle 40 10]

Yaw 0 is the front and 90 is the model's own left side. Elevation 90 looks straight down.
With --earlier, every view draws all versions side by side from the same camera at one scale, oldest first and the current
one last. Give --earlier once per version; several files after one --earlier are parts of that single version.
When --angle is combined with --around or --earlier, only the named angles are drawn, at double size. With --around, each
angle is drawn twice, first lit from the left and then lit from the right, because one light can hide a form or make it look
the wrong way round; a form that shows under only one light is still there.
"""
from pathlib import Path

from cross_sections import colors
from model import Unreadable, read
from picture import LIGHT, OTHER_LIGHT, Camera, angle, close, close_up, command, draw_all, frame, in_rows, legend, length, on_paper, page, ruler, run, solid

LEVEL = [(yaw, 0) for yaw in range(0, 360, 45)]
RAISED = [(yaw, 30) for yaw in range(45, 360, 90)]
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


def turnaround_sheet(args, parts):
    names, versions = [""], [parts]
    if args.earlier:
        names = told_apart([*args.earlier, args.models])
        versions = [*(read_earlier(n, files, args.only) for n, files in zip(names, args.earlier)), parts]
        parts = sum(versions, [])
    more = [tuple(a) for a in args.angle]
    large = more and (args.around or args.earlier)
    views = more if large else [*more, *LEVEL, *RAISED, *ENDS]
    words = ""
    if args.around:
        point, tall, words = close(parts, args.around)
        cameras, size = [Camera(*v, point, tall) for v in views], (694, 694) if large else (340, 340)
    else:
        cameras, size = frame(parts, views, 694 if large else 340)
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
    if args.colors:
        rows.insert(0, [(legend([name for _, name in groups], shown.values()), "Colors")])
    tall = length(cameras[0].height)
    sheet = page("Turnaround sheet", [f"{words}One scale. Each frame is {tall} tall. Red marks flipped faces."], rows)
    of = f" of {len(names)} versions" if args.earlier else ""
    return sheet, f"{args.out}: {len(views)} {'view' if len(views) == 1 else 'views'}{of}, each {tall} tall", True


if __name__ == "__main__":
    ap = command(__doc__)
    ap.add_argument("--earlier", type=Path, nargs="+", action="append", default=[], metavar="MODEL.glb",
                    help="one earlier version, drawn beside the current one in the same frame (repeat --earlier once per version, oldest first; several files after one --earlier are parts of that one version, not separate versions)")
    ap.add_argument("--angle", type=float, nargs=2, action="append", default=[], metavar=("YAW", "ELEVATION"),
                    help="add a custom view at the top (repeat for several views); with --around or --earlier, draw only the named views at double size (with --around, each view is drawn lit from the left and from the right)")
    ap.add_argument("--colors", action="store_true", help="give each part its own color, so you can see what pokes through what. With several files, each file is one part")
    close_up(ap)
    run(turnaround_sheet, ap)
