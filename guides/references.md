# Gather, match and review references

Read `area.json` for Reference validations. Any source works: photos, drawings, existing models or generated images.

## Choose the reference set

Put one **Reference set** tag in `tags` in `asset.json` (required before Blockout approval; see `area.json`) for the final **Construction** pictures that set the whole asset's proportions. One part with better pictures does not change it; if the set changes (loose photos turned into a generated turnaround, or a design picture made for an invented creature), update the tag.

| Reference set | Line up | Measure | Watch out for | Conflict winner |
| --- | --- | --- | --- | --- |
| **Turnaround views** (`turnaround-views`) | Direct overlay (`tools/reference_overlay.py`) | 2+ straight views; planes by eye | Exact pixel fit on generated sheets | `notes.md` per size |
| **Angled views** (`angled-views`) | Match camera on firm landmarks | Outlines, once the camera fits | Depth from two nearly equal angles; pose read as shape | Clearest firm-landmark views |
| **Unrelated views** (`unrelated-views`) | Group by individual (similar age, frame) | Relative spans and curves (`tools/shape_comparison.py`) | Averages, votes, single outline, camera limits | `notes.md` leads |
| **Single view** (`single-view`) | Overlay (match camera first if angled) | Visible outline, landmarks, curves | Unseen sides, guessed depth | That picture; chosen guesses |

- **Turnaround views:** straight pairs (front and side, front and back, or side and top) set matching sizes. Trust a fault on a generated sheet only when nearby angles agree.
- **Unrelated views:** keep only traits that still hold when any one individual is left out; this catches shared traits and gross faults, never exact likeness. Use `tools/reference_overlay.py` for side-by-side renders from a matched camera (ignore its outline overlay).
- **Camera perspective:** nearer parts look larger, a slightly turned body looks wider, and widths on a turned or angled form look narrower. Note such limits beside each lead, and allow for angle narrowing when sizing.

## Gather images

1. **Cover parts and joins.** Collect sharp views for each distinct part, showing joins, openings and fittings, plus a bare view without clothes, hair or fur when available. Prefer plain standing or resting side, front and back views over motion shots (moving or turned shots are fine when noted). Never refuse a supplied picture that is too small for how close the camera gets; tell the user and note what it settles and what is a guess.
2. **Label each image's use:**
   - **Vibe:** style and mood only; never sets proportions.
   - **Generation:** inputs passed to an image generator.
   - **Construction:** primary views the model is shaped from and validated against.
   Add a short line when a role is not obvious. Save **Construction** pictures as files; web links (`{"link": "https://...", "name": "..."}`) can change unseen, so use them only for **Vibe**, footage and further looking.
3. **Commit to one design, or group comparable individuals.**
   - *Designed subjects* (including invented creatures): commit to one design before Blockout and put different designs in **Vibe**. Leave only small conflicts to `notes.md` while remaining views cover every requested feature (crop or replace bad views).
   - *Natural subjects* (**Unrelated views**): group comparable individuals of similar age and frame (matching time, place or markings suggest one; when unsure, count them as one and say so; estimating age by eye is fine if noted). Name leads for big proportions first (animal: head size, body and leg length, chest and waist, widths, tail; same idea for a plant), then smaller features.
4. **User originals win.** A user-supplied picture outranks every picture made from it. Note any odd or impossible detail (like a flap crossing opposite ways above and below a belt, or a part ending in nothing) and say how to shape it.
5. **Existing 3D models and scans.** Render needed views: exact if this design (to change an existing model, see `guides/making.md`), anatomy or structure only if another subject.
6. **Track true sources.** Crops, mirrors, views cut from one sheet, and several shots of one individual each count as one source.
7. **Write chosen guesses.** For unseen sides, depths or joins needed for the asset's volumes and joins (tiny hidden details can wait), write one chosen shape a modeler can follow, sized against something visible (such as "nose sticks out half an eye width") and noting what mirrors the visible side. Chosen sizes must fit each other and the visible outline (never size an inner part thicker than what wraps it, or shift heights off the picture); the maker or user can revise any guess later.

   A single view easily leaves a face's brow, nose, lips, chin and back of the head with hair, a body's chest, back, belly, seat and backs of clothes, or the back of a machine or animal open; unrelated views without straight front, back or top shots leave widths open.
8. **Hand in `asset.json` and `notes.md`.** Record `tools` and `sources` per image in `asset.json`. Put roles, conflicts, leads, guesses and written lengths (naming both endpoints so someone else can measure the same span) in one `notes.md` beside the images.

## Generating images

Use your own image tools if your current plan includes them; otherwise gather photos, drawings or models, or draw views in code, unless the user picks another generator.

- Request all needed angles in the first prompt so views stay consistent.
- When editing an image, attach it directly and describe only the single change in one or two sentences; for retries, return to the original so errors do not compound.
- **Use the subject's own left and right, never the picture's.** From the front, their left is on our right; from behind, on our left; facing our left shows their left side, and facing our right shows their right side. Use this when prompting and tracing one-sided features across views.

## Review references

A review must be independent: the reviewer neither gathered nor edited the images. Open all listed pictures first, before reading `notes.md` or descriptions in `asset.json`, then confirm `references-agree` (in `area.json`):

- Does the **Reference set** tag fit the **Construction** pictures governing whole-asset proportions, are they saved files (never links), and do they meet that set's rules?
- Are guesses chosen, believable, concrete enough to model from, and consistent with each other and the visible outline?
- Inspect joins, openings and fittings up close: can a maker tell what connects to what, and how?
- Compare every crop, generated or edited view against user originals (crops match, user wins), trace one-sided features by the subject's own left and right, and compare generated real subjects with real photos.
- Do `asset.json` (`tools`, `sources`) and `notes.md` (roles, conflicts, leads, guesses) match the pictures? A wrong description is a fault, never a guess; setting a picture aside on purpose is fine unless too little remains.

Require changes when a fault would make a maker model the wrong shape or invent one; put minor slips in review text. For each fault, record picture, place, error, clay impact, whether `notes.md` covers it, and smallest fix. After a revision, inspect new pictures first, then read the earlier review and confirm every named fault is gone.

## Landmarks and matching

1. **Trace named landmarks.** Name firm points (nose tip, chin, eye corners) and inner lines (jaw, brow, eye socket and slant, cheek, nose bridge, lips, nostril wings, ear, hairline); landmarks can fit while forms and lines between them fail. Trace inner lines on the picture and overlay them on clay from the same camera with `tools/reference_overlay.py --lines FILE`; use `tools/shape_comparison.py` for relative spans and outer outline curves.
2. **Match angled cameras.** For **Angled views**, angled **Single views** or **Unrelated views** side-by-sides, adjust `--yaw`, `--elevation`, `--roll`, `--fov` and two `--spot` pairs in `tools/reference_overlay.py` until firm landmarks spread in width, height and depth meet (never ear tips, fur edges or eyelids), or use other camera matching. Leave doubtful features out of the fit, and hold one photo or a few points out to confirm it.
3. **Pose is not shape.** When a photo's pose differs from the model's, fit and compare part by part or on a posed copy. Never bend the neutral model to match a photo. Numbers show where to inspect; visual likeness governs.
