# Make a Blockout

A Blockout puts the right mass in the right place in plain clay, with accurate curves between views. Leave out ridges, eyelids, seams and small trim. Keep a form only if removing it changes how the asset reads or fits its neighbors.

Read `area.json` for Blockout validations and `guides/references.md` for your **Reference set** rules. Any 3D modeling tool works if its exports meet them. One way to start is `tools/build_clay.py`: a short list of shapes in, closed clay out.

## Before shaping

1. **Set type, tags and parts in `asset.json`.** Choose the asset's type, set `tags` (one **Reference set** tag, optional **Techniques** tags such as `organic`, `hard-surface`, `cloth` or `cards`, and `multi-part` when it has parts), and list each part made or moved separately. Each part hands in its own file (`--only` in `build_clay.py`); join them with `tools/join_parts.py` into one file for the whole asset so their fit is reviewed together. A one-part asset lists no parts.
2. **Start in a relaxed, even pose** suited for rigging. **Pose is not shape:** when a reference photo has a different pose, compare part by part or on a posed copy; never bend the neutral model to match a photo.
3. **Shape bare volume first**, before clothes, hair, fur or leaves. Make independent rigid accessories separate parts, and put rigid details that ride on a moving part (like a cuff on an arm) in the part they move with.

## Techniques

Tag every technique that fits the asset in `asset.json` (optional, as many as fit):
- **Organic:** shape volume and continuous curves, trace named landmarks (points like nose tip, chin, eye corners; lines like jaw, brow, eye socket, cheek), and compare interior lines by eye (`tools/shape_comparison.py` follows only the outer outline and distances between points).
- **Hard surface:** hold exact sizes, flat planes, crisp edges, and clean fit and movement between parts.
- **Cloth:** shape thin closed sheets over the same body pose with and without the cloth, and inspect diagonal angles where cloth often flares.
- **Cards:** shape the bare form first, then the solid outer volume that flat cards will fill later; for trees, shape trunk and boughs first, then solid leaf clumps with gaps, also inspected from above.

## Shaping workflow

1. **Move large masses first.** Push, add and subtract clay until primary volumes hold all around. Refine medium forms only after that; small detail cannot fix a weak base.
2. **Cut real depth.** Shape armholes and handles as through-openings, and carve eye or joint sockets as real hollows, never shallow surface marks. After any cut, inspect surrounding thickness and silhouette.
3. **Keep gaps and pivots clear.** Closed clay can still fuse, like merged fingers or a curled tip touching the body. Inspect every gap, and leave moving parts room to turn around their pivot.
4. **Fix the worst angle first.** Name where the shape drifts furthest from the reference, fix it there, then inspect that angle with its neighbors. Stop when the form holds all around.
5. **Reshape big faults, brush local ones.** Fix wrong proportions by changing base shapes. For a local dent or flat spot (or clay you cannot reshape from shapes), use `tools/brush_clay.py` with `turnaround_sheet.py --ruler`, then inspect neighboring angles so a push does not shift the fault beside it.

## Changing an existing asset

Blockout is plain closed clay: if the model already has textures, a game mesh or a skeleton, tell the user this skill does not cover changing it yet and either stop or agree on working on a plain clay copy (never strip the user's file). Keep the original untouched; in the Reference stage, render straight views of it as **Construction** with `turnaround-views`, and write the wanted change in `notes.md` so it wins over those renders (add pictures of the change if you have any). Name the smallest change needed, compare before and after in the same fixed frame (`tools/turnaround_sheet.py` with the same `--around X Y Z HEIGHT` and `--angle YAW ELEVATION`, since auto-fitted sheets rescale as the shape grows) to confirm untouched areas did not move, and still compare likeness against the reference (both versions can be wrong).

## Before handoff

Save working exports under `live` so they appear on the dashboard. Use `tools/` (`--help` for options) as helpful for turnarounds, overlays, relative shape comparisons (`tools/shape_comparison.py`), cross sections and surface closure; with several parts, also inspect part contacts and per-part turnaround colors. Shape glass and clear shells in opaque clay with their real thickness, hollow inside, and inspect what is inside using inner parts alone (`--only`) and cross sections (depth maps read the reference through glass and do not help there). When outlines match, `tools/depth_map.py` hints at interior volume faults, though matching clay still shows false marks; trust marks that shift or fade after an edit and inspect another angle. Numbers point where to look; fix what looks wrong to the eye, then hand in for independent review.
