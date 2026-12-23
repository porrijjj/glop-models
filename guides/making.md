# Make a Blockout

A Blockout puts the right mass in the right place in plain clay, with accurate curves between front and side. Leave out ridges, eyelids, seams and small trim. Keep a form only if removing it changes how the asset reads or fits its neighbors.

Read `area.json` for Blockout validations. Any 3D modeling tool works if its exports meet them. One way to start is `tools/build_clay.py`: a short list of shapes in, closed clay out.

## Before shaping

1. **Plan parts in `asset.json`.** List each part that moves or is made separately. With multiple parts, add a parent part for the whole assembly (such as "Whole") with the others under it (`parent`). Each part exports its own file (`--only` in `build_clay.py`); the whole step lists all those files and waits (`after`) until the parts are approved so they are reviewed together. If the references belong to the whole, each part's Blockout waits for them too (`after`: `whole.reference`). A one-part asset needs no whole part.
2. **Start in a relaxed, even pose** ready for rigging.
3. **Shape bare volume first**, before clothes, hair or fur. Make rigid accessories like a sword separate parts.

## Shaping workflow

1. **Move large masses first.** Push, add and subtract clay until primary volumes hold all around. Refine medium forms only after that; small detail cannot fix a weak base.
2. **Cut real depth.** Shape armholes and handles as through-openings, and carve eye or joint sockets as real hollows, never shallow surface marks. After any cut, inspect surrounding thickness and silhouette.
3. **Keep gaps open.** Closed clay can still fuse, like merged fingers or a curled tip touching the body. Inspect every gap so separate forms stay apart.
4. **Fix the worst angle first.** Name where the shape drifts furthest from the reference, fix it there, then inspect that angle with its neighbors. Stop when the form holds all around.
5. **Reshape big faults, brush local ones.** Fix wrong proportions by changing the base shapes. For a local dent or flat spot (or clay you cannot reshape from shapes), use `tools/brush_clay.py` with `turnaround_sheet.py --ruler`, then inspect neighboring angles so a push does not shift the fault beside it.

## Before handoff

Save working exports under `live` while iterating so they appear on the dashboard. Before handoff, run `tools/` (`--help` for options) for turnarounds, overlays, cross sections and surface closure. When the outline matches, `tools/depth_map.py` can hint at interior volume faults, though even a matching model shows false marks; put more trust in marks that move or fade after an edit and inspect them from another angle. Numbers show where to look; fix what looks wrong to the eye, then hand in for independent review.
