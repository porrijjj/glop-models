"""Lay a reference picture onto the clay from the picture's own camera, then turn the clay to compare likeness with color.

python picture_on_clay.py MODEL.glb --marks marks.json --out picture-on-clay.png
python picture_on_clay.py MODEL.glb --reference front.png --yaw 0 --out picture-front.png

Every angle shows the bare clay beside the same clay with the picture on it: first from the picture's own camera,
then from both sides, above and below. Pass the same marks file used by reference_overlay.py (see its --help), or
set the camera by hand. Get a good camera match first, because poor marks put colors in the wrong place. Omit
--reference to run every picture in the marks file, and pass --angle to pick your own angles.

Only clay the picture can actually see gets color. Surfaces facing away, hidden behind other clay, or outside the
picture stay bare. On a picture with a background, background color on the clay means the clay reaches past the
subject there, or the camera is off. Painted eyes also appear to slide against the lids from other angles.

Inspect the bare clay first. A reference picture brings its own shadows and lines, so wrong clay can still look
right with the picture on it. Use this tool only to separate missing color from wrong shape, never to confirm that
a shape is right.
"""
from dataclasses import replace

import numpy as np

from camera import every_part, side
from model import Unreadable, bounds
from picture import LIGHT, TROUBLE, Camera, angle, closeness, command, draw_all, frame, in_rows, on_paper, page, pixels_deep, run, shown
from reference_overlay import close_area, every_picture, line_up, line_up_options, load_reference, title, window

SIZE, FINE = 480, 1400  # pixels: a view, and the longer side of what is laid on the clay
TURNS = [(-35, 0), (35, 0), (0, 25), (0, -25)]  # from the picture's camera, when no angles are given
WARNING = "Inspect the bare clay first. The picture brings its own shadows and lines, so wrong clay can still look right with the picture on it."


def laid(parts, camera, reference, area):
    """The picture as a color for every place on the clay, and how much of it shows there: nothing on what its camera does not see."""
    size, zoom = reference.size, FINE / max(area[2] - area[0], area[3] - area[1])
    shape = tuple(max(round((area[i + 2] - area[i]) * zoom), 1) for i in (0, 1))
    photo = np.asarray(window(reference, area, shape), float)
    near = closeness(parts, camera, size, area, shape)
    # Two pixels around the edge of a nearer form or of the subject are left out, as a camera is never matched exactly.
    around = [(slice(max(y, 0), shape[1] + min(y, 0)), slice(max(x, 0), shape[0] + min(x, 0))) for y in range(-2, 3) for x in range(-2, 3)]
    front, whole = near.copy(), photo[..., 3].copy()
    for there, here in zip(around, around[::-1]):
        np.maximum(front[here], near[there], out=front[here])
        np.minimum(whole[here], photo[..., 3][there], out=whole[here])

    def wear(places, facing):
        spots = camera.project(places, size)
        at = (spots[:, :2] - area[:2]) * zoom
        column, row = np.clip(at, 0, np.subtract(shape, 1)).astype(int).T
        turned = np.maximum((camera.toward(places) * facing).sum(1), 1e-3)
        # A slope rises on its own within the two pixels.
        hidden = front[row, column] - spots[:, 2] * pixels_deep(camera, size, zoom) > 2 + 3 * np.sqrt(1 / turned ** 2 - 1)
        shows = np.clip((turned - 0.2) / 0.2, 0, 1) * ~hidden * ((at >= 0) & (at < shape)).all(1) * whole[row, column] / 255
        return photo[row, column, :3], shows[:, None]
    return wear


def turned(camera, middle, tall, yaw, elevation, parts):
    """A camera as far from the middle as the picture's, but on another side. Without perspective where it would stand inside the clay."""
    away = np.linalg.norm(camera.axes()[:, 2] * camera.away + camera.center - middle)
    moved = Camera(yaw, elevation, tuple(middle), tall)
    deep = max(((p.points - middle) @ moved.axes()[:, 2]).max() for p in parts)
    return replace(moved, fov=np.degrees(2 * np.arctan(tall / 2 / away))) if camera.fov and deep < 0.9 * away else moved


def close_middle(camera, reference, around, parts):
    """The place in the middle of a close-up, as deep as most of the clay there, and how many meters tall the close-up is there."""
    size = reference.size
    near = closeness(parts, camera, size, close_area(around, reference)[0], (100, 100))
    if not np.isfinite(near).any():
        raise Unreadable("No clay found near that pixel.")
    near = np.median(near[np.isfinite(near)]) / pixels_deep(camera, size, 100 / around[2])
    return camera.place(around[:2], near, size), around[2] * camera.height / size[1] / (near if camera.fov else 1)


def picture_on_clay(args, parts):
    if not args.reference:
        return every_picture(args, parts, picture_on_clay)
    reference, args = load_reference(args)
    found = line_up(args, parts, reference)
    camera, area, around = found.camera, found.area, args.around or found.around
    if around:
        middle, tall = close_middle(camera, reference, around, parts)
        area, size = close_area((*around[:2], 2 * around[2]), reference)[0], (SIZE, SIZE)  # more than the close-up, as other angles show more
    else:
        middle = np.mean(bounds(parts), 0)
    own = side(camera, middle)
    views = [tuple(own), *([tuple(a) for a in args.angle] or [(own[0] + yaw, np.clip(own[1] + up, -90, 90)) for yaw, up in TURNS])]
    if not around:
        cameras, size = frame(parts, views, SIZE)
        tall = cameras[0].height
    wear = laid(every_part(args, parts), camera, reference, area)
    cameras = [turned(camera, middle, tall, *view, parts) for view in views]
    cameras[0] = replace(cameras[0], roll=camera.roll)
    names = [angle(*np.round(view, 1)) for view in views]
    names[0] = f"From the picture's camera, {names[0]}"
    drawn = draw_all([(parts, there, size, [(LIGHT, None), (LIGHT, wear)]) for there in cameras])
    tiles = [(on_paper(p), text) for name, both in zip(names, drawn) for p, text in zip(both, (name, "With the picture"))]
    left, top, right, bottom = close_area(around, reference)[0] if around else area
    zoom = SIZE / max(right - left, bottom - top)
    photo = window(reference, (left, top, right, bottom), (round((right - left) * zoom), round((bottom - top) * zoom)))
    photo.info["views"] = shown(photo.size, (left, top, zoom), None, reference.info["mirrored"])
    notes = [found.fitted, *((text, TROUBLE) for text in found.wrong), WARNING]
    sheet = page("Picture on clay", notes, [[(on_paper(photo), title(reference)), *tiles[:2]], *in_rows(tiles[2:], 4)])
    return sheet, f"{args.out}: " + "\n".join([found.fitted, *found.wrong, WARNING]), True


if __name__ == "__main__":
    ap = command(__doc__)
    line_up_options(ap, several=True)
    ap.add_argument("--angle", type=float, nargs=2, action="append", default=[], metavar=("YAW", "ELEVATION"),
                    help="choose a view to show beside the picture's own camera, replacing the four default angles (repeat for several)")
    run(picture_on_clay, ap)
