# Make a Blockout

A Blockout puts the right mass in the right place in plain clay, with accurate curves between front and side. Leave out ridges, eyelids, seams and small trim. Keep a form only if removing it changes how the asset reads or fits its neighbors.

Read `area.json` for Blockout validations. Any 3D modeling tool works if its exports meet them. One way to start is `tools/build_clay.py`: a short list of shapes in, closed clay out.

## Before shaping

1. **Set type, tag and parts in `asset.json`.** Choose the asset's type, add the `multi-part` tag when it has parts, and list each part made or moved separately. Each part hands in its own file (`--only` in `build_clay.py`); join them with `tools/join_parts.py` into one file for the whole asset so their fit is reviewed together. A one-part asset lists no parts.
2. **Start in a relaxed, even pose** suited for rigging.
3. **Shape bare volume first**, before clothes, hair or fur. Make independent rigid accessories separate parts, and put rigid details that ride on a moving part (like a cuff on an arm) in the part they move with.

## Shaping workflow

1. **Move large masses first.** Push, add and subtract clay until primary volumes hold all around. Refine medium forms only after that; small detail cannot fix a weak base.
2. **Cut real depth.** Shape armholes and handles as through-openings, and carve eye or joint sockets as real hollows, never shallow surface marks. After any cut, inspect surrounding thickness and silhouette.
3. **Keep gaps and pivots clear.** Closed clay can still fuse, like merged fingers or a curled tip touching the body. Inspect every gap, and leave moving parts room to turn around their pivot.
4. **Fix the worst angle first.** Name where the shape drifts furthest from the reference, fix it there, then inspect that angle with its neighbors. Stop when the form holds all around.
5. **Reshape big faults, brush local ones.** Fix wrong proportions by changing the base shapes. For a local dent or flat spot (or clay you cannot reshape from shapes), use `tools/brush_clay.py` with `turnaround_sheet.py --ruler`, then inspect neighboring angles so a push does not shift the fault beside it.

## Before handoff

Save working exports under `live` so they appear on the dashboard. Run `tools/` (`--help` for options) for turnarounds, overlays, cross sections and surface closure; with several parts, also run part contacts and per-part turnaround colors. Shape glass and clear shells in opaque clay with their real thickness, hollow inside, and inspect what is inside using inner parts alone (`--only`) and cross sections (depth maps read the reference through glass and do not help there). When outlines match, `tools/depth_map.py` hints at interior volume faults, though matching clay still shows false marks; trust marks that shift or fade after an edit and inspect another angle. Numbers point where to look; fix what looks wrong to the eye, then hand in for independent review.
