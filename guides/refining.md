# Make a Refinement

Refinement comes after whole-asset Blockout approval. Over the approved big masses, sculpt medium and small forms in the same plain, closed clay with more triangles. Next come Game mesh and Materials.

Read `area.json` for validations, `guides/references.md` for **Reference set** rules, and `guides/making.md` for shared shaping and file rules.

## What belongs

Sculpt forms that catch light or change an edge at the closest camera distance written in `about` (play or cutscenes): lid folds, lip edges and corners, nostril rims, ear folds, knuckles, finger joints, nails and visible tendons; cloth folds, hems and collars; hair and fur shaped into locks and clumps; rounded edges, surface seams, steps and visible screws; bark ridges and leaf clumps.

Keep a detail only if it changes the outline, fit, bend or light at that distance; fine detail waits for Materials: skin pores, fine skin lines, fabric weave, stitching, scratches, wood grain and anything painted.

Work follows the asset: a background prop may need only rounded edges; say so plainly and skip needless detail.

## Refining workflow

1. **Start from approved files and review notes.** Keep approved Blockout files untouched. Fix notes passed forward from Blockout reviews first, heaviest first (in each Blockout step's approved `report` in `asset.json`, whole asset included; where two disagree, the whole asset's review counts, or the later one between two whole-asset reviews). Treat any suggested fix as one way: aim at the picture and inspect its neighbors. Save each round in its own folder (`refine-1/`, `refine-2/`) with the same file names, as in `guides/making.md`.
2. **Gather close references where needed.** If the pictures do not show a detail clearly, gather a close reference for it. Any picture showing this subject from a side the camera sees that no approved picture shows settles a chosen guess: put it in Reference and have it reviewed first, as with any added or changed Construction picture or guess in reference `notes.md` (`guides/references.md`). Only a general study photo that leaves the design unchanged (such as how leather folds) skips Reference review: keep it with working files and name it in the handoff note.
3. **Plan flow before sculpting.** Decide flow first: folds from where cloth hangs, pulls or gathers; hair from roots and parting; wrinkles across skin bend; bark along growth. Compare a close picture first, since turning flow later means redoing it.
4. **Sculpt medium forms all over before small ones.** Bring the whole part up together; never finish one spot while the rest stays bare.
5. **Shape both sides before cutting a line.** Shape both sides of a groove first (swell a cheek before creasing beside it) or it looks scratched in. Smooth before creasing, since smoothing wipes creases out.
6. **Vary natural detail; keep manufactured detail even.** On organic forms, vary size, spacing, depth and direction (folds, wrinkles, teeth, toes, bumps) and fade detail where the real form does; regular detail looks fake. Keep manufactured features (bevels, seams, screws) even.
7. **Do not sculpt shadows or color edges.** A dark mark, painted stripe or color edge (nose leather meeting fur, the border of lip color, painted trim) may be flat; confirm relief in another picture or light direction first.
8. **Protect approved volumes and thin walls.** Compare beside the approved Blockout in one frame from the same camera (`tools/turnaround_sheet.py --earlier`). Keep proportions, outline, gaps, contacts and expression; any Blockout-note change must land on the picture, never past it. When a fix needs room from a neighbor, the pictures win: clear unseen clay or move the fixed part before cutting an approved visible shape; if a moving part needs room in a visible spot, find the least it needs, change the approved edge only there, and keep the rest of the curve one clean sweep. Smoothing or pressing thin clay thins it and moves the back too, so inspect it (slice its corners and ends too, not only the middle).
9. **Return big faults to Blockout.** Never hide a wrong big form under detail: hand in a new Blockout revision for that part, get it approved, and redo its Refinement from it. Other parts keep their approvals, but the joined whole Blockout needs review again before whole Refinement approval.
10. **Inspect small as well as close.** At usual camera distance, detail must read as one clear form, not noise.

## Techniques

- **Organic:** on faces, watch lids wrap eyeballs through turns, keep lip volume and clean corners, and hold reference expression. Shape muscles attachment to attachment, not as separate bumps. For solid hair or fur, let the picture set lock size and tip shape: where it shows finer locks or clumps, replace big Blockout ones inside the approved outline with smaller overlapping ones that follow root flow, bend, split, vary in width and end as the picture shows (for soft hair, most tips lie on the mass, curling gently along their lock only where the picture shows it; only free tips may pass the outline as far as shown; grooves or thin cords on a big lock do not make it smaller). Hide every lock start under the lock or row above it, and where no row lies above (at the crown or along a parting) let the starts meet closed as the picture shows, with no gap and no cut, square start lying open; keep back and sides one continuous mass unless the picture shows a parting or separate groups, with no unintended meeting seam, bare ear gaps or scalp holes. Tip: laying rows from the nape up covers each row's starts naturally; try one corner beside the picture before covering the whole head. Inspect every join closely on small attachments such as claws, nails and leaves.
- **Hard surface:** edge widths follow size and use, and matching edges keep the same width everywhere. Give hidden pins, posts and supports real holding thickness: a paper-thin one shows as a loose blade up close, and no tool warns about it. Straight seams are lighter to cut with a thin hard shape in `tools/build_clay.py` than to brush.
- **Cloth:** find what holds the cloth, let it hang, follow pulls and gathers, letting folds fade as they leave, and keep wall thickness even. On straps, ribbons and other twisted bands, follow one face from end to end and confirm which side the picture shows at each turn, including from a diagonal.
- **Cards:** shape locks, clumps or leaf groups with their main flow and gaps. Single strands and individual leaves wait for the cards.

## Before handoff

Any 3D program works; `tools/` (`--help`) are optional aids: `brush_clay.py` (`move`, `swell`, `smooth`, `crease`, `keep`), `build_clay.py`, `turnaround_sheet.py` (two-sided close-ups, `--earlier` against Blockout), `picture_on_clay.py`, `part_contacts.py`, `turned_part.py`, `cross_sections.py`, `join_parts.py` and `file_summary.py`.

While you work, put one file under `live` in the step in `asset.json` (the newest export of the part, or of the whole). Before handoff, confirm every shape is closed plain clay that still fits neighboring parts, and inspect key parts and every edited spot at the closest camera distance beside the clearest pictures and approved Blockout in one frame (`tools/turnaround_sheet.py` with `--earlier`, `--around` and `--marks`). Hand in with `glop hand-in --stage refine` (`--part PART` for a part; see `SKILL.md`), passing working source files with `--attach` and what waits for Materials in `--note`. Hand in the joined whole (no `--part`) once parts are approved, and give the reviewer its revision.
