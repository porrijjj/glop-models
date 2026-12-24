# Gather, match and review references

Read `area.json` for Reference validations. Any source works: photos, drawings, existing models or generated images.

## Choose the reference set

Put exactly one **Reference set** tag in `tags` in `asset.json` (required before any Blockout can be approved; see `area.json` for the options) matching the final **Construction** pictures that govern the whole asset's proportions; one part with better pictures does not change it. If the set changes (such as loose photos turned into a generated turnaround, or a design picture made for an invented creature), update the tag.

| Reference set | Line up | Measure | Do not trust | Conflict winner |
| --- | --- | --- | --- | --- |
| **Turnaround views** (`turnaround-views`) | Outlines over each other (`tools/reference_overlay.py`). | Two or more straight views (such as front and side, front and back, or side and top) set matching sizes; weigh planes between views by eye. | Exact pixel fit on generated sheets; trust a fault only when nearby angles agree. | `notes.md` names which view wins each size; user originals win over derivatives. |
| **Angled views** (`angled-views`) | Match camera on firm landmarks spread in width, height and depth (never ear tips, fur edges or eyelids); leave any doubtful feature out of the fit. | Outlines and proportions after matching the camera; hold one photo or a few points out of the fit to confirm it. | Depth from two photos at almost the same angle; pose differences read as shape. | Clearest firm-landmark views; user originals win over derivatives. |
| **Unrelated views** (`unrelated-views`) | Group by individual of similar age and frame; several shots of one individual count as one source. | Distances relative to one steady length and curves between two points (`tools/shape_comparison.py`); keep shared traits that still hold when any one individual is left out. | Averaged shapes, majority votes across differing photos, or one individual's outline as target; finds shared traits and gross faults, never exact likeness. | `notes.md` names which picture leads each feature. |
| **Single view** (`single-view`) | Direct outline overlay (`tools/reference_overlay.py`); if taken at an angle, match the camera first. | Visible outline, landmarks and curves in that view. | Unseen sides or guessed depth without inspecting believability all around. | That one picture; hidden sides and depth are recorded guesses. |

## Gather images

1. **Cover every distinct part and join.** Collect sharp images at usable scale for parts that look or move differently, showing joins, openings and fittings clearly, plus a bare view without fur, hair or clothes when available.
2. **Label each image's use:**
   - **Vibe:** style and mood only. Never sets proportions.
   - **Generation:** inputs passed to an image generator.
   - **Construction:** primary views the model is shaped from and validated against.
   Add one short line explaining inclusion whenever a role is not obvious. **Construction** pictures must be saved files; web links (`{"link": "https://...", "name": "..."}` in `asset.json`) can change unseen, so use links only for **Vibe**, footage and further looking.
3. **Commit to one design, or group comparable individuals.** For designed subjects (including invented creatures borrowing features from different animals), commit to one design before Blockout and put clearly different designs in **Vibe**. Leave a conflict to `notes.md` only when it is small and settled clearly while the remaining views still cover every requested feature (crop or replace a bad view on a sheet). For natural subjects built from **Unrelated views**, gather comparable individuals of similar age and frame and note which picture leads each feature.
4. **User originals win.** A picture the user supplied outranks every picture made from it.
5. **Existing 3D models and scans.** Render the views you need. If the model is this design, its views are exact (to change an existing model, see "Changing an existing asset" in `guides/making.md`); if it is another subject, use it only to explain anatomy or structure.
6. **Track true sources and unknowns.** Crops, mirrors and separate views cut from one sheet count as one source, as do several photos of one individual. Record any surface or join hidden from every image as a guess.
7. **Hand in file info and `notes.md`.** Put the chosen **Reference set** tag in `tags` and record what made each image (`tools`) and any outside material (`sources`) in `asset.json`. Put each image's use, conflicts, leading features and guesses in one `notes.md` beside the images.

## Generating images

Confirm whether your own tools can make images under your current plan, and use them if they can. Otherwise gather photos, drawings or existing models, or draw views in code, unless the user picks another generator.

- Request all needed angles in the first prompt so views stay consistent.
- When editing an image, attach it directly and describe only the single change wanted in one or two sentences; for retries, return to the original so errors do not compound.
- **Use the subject's own left and right, never the picture's.** From the front, their left is on our right; from behind, on our left; facing our left shows their left side, and facing our right shows their right side. Use this when prompting and when tracing a one-sided feature across views.

## Review references

A review must be independent: the reviewer neither gathered nor edited the images. Look at the pictures before reading `notes.md`, then confirm `references-agree` (in `area.json`):

- Does the **Reference set** tag in `asset.json` fit the **Construction** pictures that govern the whole asset's proportions, and are all **Construction** pictures saved files (never web links)?
- Do the pictures meet that set's rule: agreeing on one design or subject across views in proportions and joins (setting aside noted minor overrides while enough views remain), grouping comparable individuals with leading features noted for **Unrelated views**, or recording hidden sides and depth as guesses for **Single view**?
- Inspect joins, openings and fittings up close: can a maker tell what connects to what, and how?
- Compare every generated or edited view against any user-supplied original (the user's picture wins), trace one-sided features by the subject's own left and right, and compare generated real subjects against real photos.
- Does `asset.json` list `tools` and `sources` for every picture, with use, conflicts, leading features and guesses in `notes.md`? A note that describes a picture wrongly is a fault, never a guess; setting a picture aside on purpose is fine unless too little remains.

Require changes whenever a fault would make a maker model the wrong shape or invent one; minor slips nobody would copy into clay go in the review text. For every fault, record which picture, where in it, what is wrong, what it would lead to in clay, whether `notes.md` covers it, and the smallest fix. After a new revision, inspect the new pictures first, then read the earlier review and confirm every named fault is gone.

## Landmarks and matching

1. **Trace named landmarks and match angled cameras.** Name firm points (nose tip, chin, eye corners) and lines (jaw, brow, eye socket, cheek), trace the same ones on the reference and the model, and compare how the lines curve, not only where points land. To match an angled camera (including an angled **Single view**), adjust `--yaw`, `--elevation`, `--roll`, `--fov` and two `--spot` pairs in `tools/reference_overlay.py` until firm landmarks meet, or use any other camera matching; use `tools/shape_comparison.py` for relative distances and outer outline curves between two points.
2. **Pose is not shape.** When a photo's pose differs from the model's, fit and compare part by part or on a posed copy. Never bend the neutral model to match a photo. Numbers show where to inspect; visual likeness governs.
