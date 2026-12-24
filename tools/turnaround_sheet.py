"""Draw a model from all around, above and below, at one scale.

python turnaround_sheet.py MODEL.glb --out turn.png [--angle YAW ELEVATION]
python turnaround_sheet.py MODEL.glb --around 0.1 0.45 0.2 0.25 --out elbow.png [--angle 40 10 --angle 130 15]

Yaw 0 is the front and 90 is the model's own left side. Elevation 90 looks straight down.
With both --around and --angle, only the angles you name are drawn, twice as large.
"""
from cross_sections import colors
from picture import Camera, angle, close, close_up, command, draw, frame, in_rows, legend, length, on_paper, page, ruler, run, solid

LEVEL = [(yaw, 0) for yaw in range(0, 360, 45)]
RAISED = [(yaw, 30) for yaw in range(45, 360, 90)]
ENDS = [(0, 90), (0, -90), (45, -30), (225, -30)]
OUTLINES = LEVEL[:4] + RAISED  # opposite level views have the same outline, mirrored


def turnaround_sheet(args, parts):
    more = [tuple(a) for a in args.angle]
    large = args.around and more
    views = more if large else [*more, *LEVEL, *RAISED, *ENDS]
    words = ""
    if args.around:
        point, tall, words = close(parts, args.around)
        cameras, size = [Camera(*v, point, tall) for v in views], (694, 694) if large else (340, 340)
    else:
        cameras, size = frame(parts, views, 340)
    paint = None
    if args.colors:
        groups = list(dict.fromkeys(p.group for p in parts))
        shown = dict(zip(groups, colors(len(groups))))
        paint = [shown[p.group] for p in parts]
    drawn = {v: draw(parts, c, size, paint=paint) for v, c in zip(views, cameras)}
    tiles = [(ruler(on_paper(drawn[v]), c) if args.ruler else on_paper(drawn[v]), c.label) for v, c in zip(views, cameras)]
    if large:
        rows = in_rows(tiles, 2)
    else:
        half = size[0] // 2 - 7, round(size[1] * (size[0] // 2 - 7) / size[0])
        outlines = [(solid(drawn[v]).resize(half), angle(*v)) for v in OUTLINES]
        rows = [*in_rows(tiles[:len(more)], 4), *in_rows(tiles[len(more):], 4), outlines]
    if args.colors:
        rows.insert(0, [(legend([name for _, name in groups], shown.values(), 1402), "Colors")])
    tall = length(cameras[0].height)
    sheet = page("Turnaround sheet", [f"{words}One scale. Each frame is {tall} tall. Red marks flipped faces."], rows)
    return sheet, f"{args.out}: {len(views)} {'view' if len(views) == 1 else 'views'}, each {tall} tall", True


if __name__ == "__main__":
    ap = command(__doc__)
    ap.add_argument("--angle", type=float, nargs=2, action="append", default=[], metavar=("YAW", "ELEVATION"),
                    help="add this view at the top; with --around, draw only the named views at double size. Can be given several times")
    ap.add_argument("--colors", action="store_true", help="give each part its own color, so you can see what pokes through what. With several files, each file is one part")
    close_up(ap)
    run(turnaround_sheet, ap)
