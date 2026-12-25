# Make a Blockout

A Blockout puts the right mass in the right place in plain clay, with accurate curves between views. What belongs depends on how close the camera comes (play or cutscenes): keep every likeness-carrying form at that distance, and leave out fine lines, pores, seams, trim and strands. For a close face, lids around the eyeball, both lips, nostril wings, ears and brow ridge are Blockout masses.

Read `area.json` for validations and `guides/references.md` for **Reference set** rules. Any 3D tool works if exports meet them; `tools/build_clay.py` turns a short list of shapes into closed clay.

## Before shaping

1. **Set type, tags and parts in `asset.json`.** Choose type, set `tags` (one **Reference set**, optional **Techniques**, `multi-part` if needed) and list separate parts. Hand in each part's file (`--only` in `build_clay.py`) and join with `tools/join_parts.py`; omit parts for a one-part asset.
2. **Start in a relaxed pose** suited for rigging. **Pose is not shape:** for a different photo pose, compare part by part or on a posed copy, never by bending the neutral model.
3. **Shape bare volume** before clothes, hair, fur or leaves. Keep independent rigid accessories separate; put riding details (like a cuff) in their moving part.

## Techniques

Tag every technique that fits the asset in `asset.json` (optional, as many as fit):
- **Organic:** shape volume, continuous curves and the forms between landmarks (landmarks can fit while the shape between them is wrong). Trace inner lines on the picture (jaw, brow, eye socket and slant, cheek, nose bridge, lips, nostril wings, ear, hairline) and overlay them on clay from the same camera with `tools/reference_overlay.py --lines FILE`, with `--around ACROSS DOWN HEIGHT` for a face or hand (`tools/shape_comparison.py` follows only outer outlines and point spans). Unless the style differs, heads need cheeks and a jaw with a back edge (not an oval with a nose), a neck flaring into skull and shoulders, believable eyeballs (~24 mm across in human adults) set in lids, and ears with a rim and bowl; hands need a palm, thumb pad and fanning fingers (not parallel tubes).
- **Hard surface:** hold exact sizes, flat planes, crisp edges, and clean fit and movement between parts.
- **Cloth:** shape thin closed sheets over the same body pose with and without the cloth, and inspect diagonal angles where cloth often flares.
- **Cards:** shape the bare form first, then the solid outer volume that flat cards will fill later; for trees, shape trunk and boughs first, then solid leaf clumps with gaps, also inspected from above.

## Shaping workflow

1. **Shape flowing primary masses first.** Push, add and subtract clay until primary volumes hold all around. Masses flow continuously: separate shapes leave steps or ledges (cheek into muzzle, shoulder into back, ear into head) and stacked sections leave horizontal bands or rings, all real shape faults; inspect turned and raised views, since straight profiles hide them.
2. **Cut real depth.** Cut armholes and handles through, and carve eye or joint sockets as real hollows, never surface marks; inspect surrounding thickness and silhouette after every cut.
3. **Keep gaps and pivots clear.** Closed clay can still fuse, like merged fingers or a curled tip touching the body; inspect every gap and leave moving parts room around pivots.
4. **Fix the worst angle first**, then inspect its neighbors until the form holds all around.
5. **Reshape big faults, brush local ones.** Fix wrong proportions in base shapes; use `tools/brush_clay.py` with `turnaround_sheet.py --ruler` for local dents or flats, then inspect neighboring angles.

## Changing an existing asset

Blockout is plain closed clay: if a model already has textures, a game mesh or a skeleton, tell the user this skill does not cover changing it yet and stop or agree on a plain clay copy (never strip the original). Keep the original untouched; in Reference, render straight views as **Construction** with `turnaround-views` and write the wanted change in `notes.md` so it wins (add change pictures if any). Name the smallest change, compare before and after in one fixed frame (`tools/turnaround_sheet.py` with matching `--around X Y Z HEIGHT` and `--angle YAW ELEVATION`, since auto-fit rescales) so untouched areas stay put, and still compare likeness against the reference (both versions can be wrong).

## Before handoff

While you work, list your latest exports under `live` in the step in `asset.json` so they show on the dashboard. Before handoff, compare likeness-carrying parts (head or face first, then hands, paws and defining features) at their own size from front, side, turned and above beside the clearest picture; whole-asset views hide faults. Under **Unrelated views**, trace key parts too in `tools/shape_comparison.py`, not only the body line. Use `tools/` (`--help`) for turnarounds, overlays, cross sections, closure, and (multi-part) contacts and per-part colors. Shape glass and clear shells hollow in opaque clay with real thickness; inspect inside with `--only` and cross sections (depth maps read through glass). When outlines match, `tools/depth_map.py` hints at interior volume faults, though good clay shows false marks; trust marks that shift or fade after an edit and confirm from another angle. Fix what looks wrong to the eye, then hand in for review.
