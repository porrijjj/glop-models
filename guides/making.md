# Make a Blockout

A Blockout puts the right mass in the right place in plain clay, with accurate curves between views. What belongs depends on how close the camera comes (play or cutscenes): keep every form that carries likeness at that distance or that a neighbor fits against, and leave out fine lines, skin pores, seams, small trim and individual strands. For a face seen up close, features like lids around the eyeball, both lips, nostril wings, ears and brow ridge are Blockout masses when the reference shows them.

Read `area.json` for validations and `guides/references.md` for **Reference set** rules. Any 3D tool works if exports meet them; `tools/build_clay.py` turns a short list of shapes into closed clay.

## Before shaping

1. **Set `about`, type, tags and parts in `asset.json`.** Write in `about` how close the camera comes to the asset (play and cutscenes; ask the user if unknown). Choose type, set `tags` (one **Reference set**, optional **Techniques**, `multi-part` if needed) and list separate parts. Hand in each part's file (`--only` in `build_clay.py`) and join with `tools/join_parts.py`; omit parts for a one-part asset.
2. **Start rigged assets in a relaxed pose** suited for rigging. **Pose is not shape:** for a different photo pose, compare part by part or on a posed copy, never by bending the neutral model.
3. **Shape bare volume first** whenever an asset has clothes, hair, fur or leaves. Keep independent rigid accessories separate; put riding details (like a cuff) in their moving part.
4. **Start from simple shapes or a sound base model.** You do not have to start from simple shapes. For forms that are hard to get right by feel (such as a realistic head, hand or animal), you may optionally start from a sound model of a similar subject (your own earlier work, or one whose license allows changing and shipping it; record source and license in `sources` in `asset.json`) and reshape its masses to this subject's pictures. A base model gives believable forms between landmarks, while likeness must still come from the pictures; never carry over features from the start model that the pictures do not show.

## Techniques

Tag every technique that fits the asset in `asset.json` (optional, as many as fit):
- **Organic:** shape volume, continuous curves and the forms between landmarks (landmarks can fit while the shape between them is wrong). To compare inner lines (such as jaw, brow, eye socket and slant, cheek, nose bridge, lips, nostril wings, ear, hairline, rib cage, paw pad or bark fork), line up the part first and overlay traced lines with `tools/reference_overlay.py --lines FILE` (see "Landmarks and matching" in `guides/references.md`; `tools/shape_comparison.py` follows only outer outlines and point spans).

  For realistic human heads, features must grow out of the masses beneath them (features set onto a smooth surface read as a mask): shape cheeks turning from a high point into a hollow, a jaw with a back edge (not an oval with a nose), a neck flaring into skull and shoulders, believable eyeballs (~24 mm across in adults) wrapped by lids, a mouth sitting on the curve of the teeth, nostril wings meeting the cheek in a crease, and ears with a rim and bowl. For realistic human hands, shape a palm with a thumb pad and fanning fingers (not parallel tubes). Any other subject (including stylized characters, animals or plants) takes its equivalent primary forms from its own references. Watch the expression on faces too: brow and eye slant can turn a calm face angry while every landmark fits.
- **Hard surface:** hold exact sizes, flat planes, crisp edges, and clean fit and movement between parts.
- **Cloth:** shape thin closed sheets over the same body pose with and without the cloth, and inspect diagonal angles where cloth often flares.
- **Cards:** shape the bare form first, then the solid outer volume that flat cards will fill later; for trees, shape trunk and boughs first, then solid leaf clumps with gaps, also inspected from above.

## Shaping workflow

1. **Shape primary masses first, then medium forms.** Push, add and subtract clay until primary volumes hold all around; refine smaller forms only once the big ones hold, since detail cannot fix a weak base. On organic forms, masses flow continuously so separate shapes do not leave unintended steps or ledges (cheek into muzzle, shoulder into back, ear into head); on any smooth curved form, stacked sections can leave horizontal bands or rings, which are real shape faults. Inspect turned and raised views, since straight profiles hide both.
2. **Cut real depth.** Cut through-openings (such as armholes or handles) cleanly through, and carve hollows (such as eye or joint sockets) as real depth, never surface marks; inspect surrounding thickness and silhouette after every cut.
3. **Keep gaps and pivots clear.** Closed clay can still fuse, like merged fingers or a curled tip touching the body; inspect every gap and leave moving parts room around pivots.
4. **Fix the worst angle first**, then inspect its neighbors until the form holds all around. When fixing several faults on a face, hand or other likeness-carrying part, rework the whole part as one connected form (not one feature at a time), and compare it beside every earlier round from the same views (`tools/turnaround_sheet.py --earlier`, adding `--around` and `--angle` for a close part): a fix that loses what worked before still needs work.
5. **Reshape big faults, brush local ones.** Fix wrong proportions in base shapes; use `tools/brush_clay.py` with `turnaround_sheet.py --ruler` for local dents or flats, then inspect neighboring angles.

## Changing an existing asset

Blockout is plain closed clay: if a model already has textures, a game mesh or a skeleton, tell the user this skill does not cover changing it yet and stop or agree on a plain clay copy (never strip the original). Keep the original untouched; in Reference, render straight views as **Construction** with `turnaround-views` and write the wanted change in reference `notes.md` so it wins (add change pictures if any). Name the smallest change, compare before and after side by side in one frame (`tools/turnaround_sheet.py --earlier ORIGINAL.glb`, adding `--around` and `--angle` for a close region) so untouched areas stay put, and still compare likeness against the reference (both versions can be wrong).

## Before handoff

While you work, list your latest exports under `live` in the step in `asset.json` so they show on the dashboard. Before handoff, compare likeness-carrying parts (such as head or face, hands, paws, fins, mechanical joints or canopy) at their own size from front, side, turned and above beside the clearest picture; whole-asset views hide their faults. Under **Unrelated views**, trace key parts too in `tools/shape_comparison.py`, not only the body line. Use `tools/` (`--help`) for turnarounds, overlays, cross sections, closure, and (multi-part) contacts and per-part colors. Shape glass and clear shells hollow in opaque clay with real thickness; inspect inside with `--only` and cross sections (depth maps read through glass). When outlines match, `tools/depth_map.py` hints at interior volume faults, though good clay shows false marks; trust marks that shift or fade after an edit and confirm from another angle. Fix what looks wrong to the eye, then hand in for review.
