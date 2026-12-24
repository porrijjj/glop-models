# Make a Blockout

A Blockout puts the right mass in the right place in plain clay, with accurate curves between views. Leave out small ridges, eyelids, seams and trim; keep a form only if removing it changes how the asset reads or fits neighbors.

Read `area.json` for validations and `guides/references.md` for **Reference set** rules. Any 3D tool works if exports meet them; `tools/build_clay.py` turns a short list of shapes into closed clay.

## Before shaping

1. **Set type, tags and parts in `asset.json`.** Choose the asset's type, set `tags` (one **Reference set** tag, optional **Techniques** tags such as `organic`, `hard-surface`, `cloth` or `cards`, and `multi-part` when it has parts), and list each part made or moved separately. Hand in each part's file (`--only` in `build_clay.py`) and join them with `tools/join_parts.py` so fit is reviewed together. Omit parts for a one-part asset.
2. **Start in a relaxed, even pose** suited for rigging. **Pose is not shape:** when a reference photo has a different pose, compare part by part or on a posed copy; never bend the neutral model to match a photo.
3. **Shape bare volume first**, before clothes, hair, fur or leaves. Make independent rigid accessories separate parts; put rigid details riding on a moving part (like a cuff) in that part.

## Techniques

Tag every technique that fits the asset in `asset.json` (optional, as many as fit):
- **Organic:** shape volume and continuous curves, trace named landmarks (points like nose tip, chin, eye corners; lines like jaw, brow, eye socket, cheek), and compare interior lines by eye (`tools/shape_comparison.py` follows only the outer outline and distances between points).
- **Hard surface:** hold exact sizes, flat planes, crisp edges, and clean fit and movement between parts.
- **Cloth:** shape thin closed sheets over the same body pose with and without the cloth, and inspect diagonal angles where cloth often flares.
- **Cards:** shape the bare form first, then the solid outer volume that flat cards will fill later; for trees, shape trunk and boughs first, then solid leaf clumps with gaps, also inspected from above.

## Shaping workflow

1. **Shape flowing primary masses first.** Push, add and subtract clay until primary volumes hold all around before medium forms. Masses flow into each other: separate shapes leave steps and ledges where the real subject has one continuous surface (cheek into muzzle, shoulder into back, ear into head); inspect turned and raised views, since a side view hides them.
2. **Cut real depth.** Cut armholes and handles through, and carve eye or joint sockets as real hollows, never surface marks; inspect surrounding thickness and silhouette after every cut.
3. **Keep gaps and pivots clear.** Closed clay can still fuse, like merged fingers or a curled tip touching the body. Inspect every gap, and leave moving parts room to turn around their pivot.
4. **Fix the worst angle first**, then inspect its neighbors until the form holds all around.
5. **Reshape big faults, brush local ones.** Fix wrong proportions in base shapes; use `tools/brush_clay.py` with `turnaround_sheet.py --ruler` for local dents or flats, then inspect neighboring angles.

## Changing an existing asset

Blockout is plain closed clay: if the model already has textures, a game mesh or a skeleton, tell the user this skill does not cover changing it yet and either stop or agree on working on a plain clay copy (never strip the user's file). Keep the original untouched; in the Reference stage, render straight views of it as **Construction** with `turnaround-views`, and write the wanted change in `notes.md` so it wins over those renders (add pictures of the change if you have any). Name the smallest change needed, compare before and after in the same fixed frame (`tools/turnaround_sheet.py` with the same `--around X Y Z HEIGHT` and `--angle YAW ELEVATION`, since auto-fitted sheets rescale as the shape grows) to confirm untouched areas did not move, and still compare likeness against the reference (both versions can be wrong).

## Before handoff

While you work, list your latest exports under `live` in the step in `asset.json`, so they show on the dashboard. Before handoff, compare likeness-carrying parts (head or face first, then hands, paws and defining features) at their own size from front, side, turned and above beside the clearest reference picture; whole-asset views hide their faults. Under **Unrelated views**, trace those key parts too in `tools/shape_comparison.py`, not only the body's main outline. Use `tools/` (`--help`) for turnarounds, overlays, cross sections, surface closure, and (for several parts) contacts and per-part colors. Shape glass and clear shells in opaque clay with real thickness, hollow inside; inspect inside with `--only` and cross sections (depth maps read through glass). When outlines match, `tools/depth_map.py` hints at interior volume faults, though good clay shows false marks; trust marks that shift or fade after an edit and inspect another angle. Fix what looks wrong to the eye, then hand in for independent review.
