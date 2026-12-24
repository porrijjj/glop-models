# Gather, match and review references

Read `area.json` for Reference validations. Any source works: photos, drawings, existing models or generated images.

## Gather images

1. **Cover every distinct part and join.** Collect sharp images at usable scale for each part that looks or moves differently, showing every join, opening and fitting clearly, plus a bare view without fur, hair or clothes.
2. **Label each image's use:**
   - **Vibe:** style and mood only. Never sets proportions.
   - **Generation:** inputs passed to an image generator.
   - **Construction:** primary views the model is shaped from and validated against.
   Add one short line explaining inclusion whenever a role is not obvious.
3. **Commit to one design.** Leave a conflict to a note only when it is small and the note settles it without doubt. After setting aside everything overridden in `notes.md`, the remaining pictures must still show the whole form from well-separated sides (usually front, side and an angle between) with every requested feature right; otherwise remake the picture. On a multi-view sheet, crop out or replace a bad view while keeping the good ones. Front views usually set width, side views set depth, and angles between them show how planes meet.
4. **Track true sources.** Crops, mirrors and separate views cut from one turnaround sheet count as one source.
5. **Mark unknowns.** Record any surface or join hidden from every image as a guess so the reviewer knows it is inferred.
6. **Hand in file info and `notes.md`.** Record what made each image (`tools`) and any outside material in it (`sources`) in `asset.json`. Put each image's use, conflicts and guesses in one `notes.md` beside the images.

## Generating images

Check whether your own tools can make images under the plan you already run on, and use them if they can. Otherwise gather photos, drawings or existing models, or draw the views in code, unless the user picks another generator.

- Request all needed angles in the first prompt so views stay consistent.
- When editing an image, attach it directly and describe only the single change wanted in one or two sentences.
- For retries, return to the original image so errors do not compound.
- **Use the subject's own left and right, never the picture's.** From the front, their left is on our right; from behind, it is on our left; facing our left shows their left side, and facing our right shows their right side. Use this when prompting and when tracing a one-sided feature like a satchel or scar across views.

## Review references

A review must be independent: the reviewer neither gathered nor edited the images. Look at the pictures before reading `notes.md`, then confirm `references-agree` (described in `area.json`; record results in the asset's own file):

- Do the pictures make sense for the subject and agree across views? Compare proportions at one scale (such as matching body height side by side) so stretched limbs or shifted sizes stand out.
- Set aside what `notes.md` overrides, only that part and not the whole picture: do the remaining pictures still show the whole form from well-separated sides with every requested feature right, and show every distinct part clearly enough to model from?
- Inspect every join, opening and fitting up close: can a maker tell what connects to what, and how?
- Does `asset.json` list `tools` and `sources` for every picture, with each picture's use, conflicts and guesses written down in `notes.md`?
- A note that describes a picture wrongly is a fault, never a guess; a guess covers only what no picture shows. A note that sets a picture aside on purpose is not a fault unless too little remains.
- For generated or edited pictures, trace one-sided features across views by the subject's own left and right (see Generating images), and compare real subjects against real photos.

Require changes whenever a fault would make a maker model the wrong shape or invent one; minor slips nobody would copy into clay go in the review text. For every fault, record which picture, where in it, what is wrong, what it would lead to in clay, whether the notes cover it, and the smallest change that fixes it.

After a new revision, form your own view of the new pictures first, then read the earlier review and confirm every fault it named is gone.

## Match a model to a reference

1. **Start with plain views.** Compare front and side views first, then angles between them.
2. **Align on fixed landmarks.** Line up on solid points that do not shift, then inspect proportions elsewhere. In `tools/reference_overlay.py`, pass `--spot` twice when one mis-sized part skews an automatic fit.
3. **Compare points and curves.** Read specific points (nose tip, chin) alongside connecting lines (jaw, eye socket, cheek) to spot shifted volume. Numbers show where to inspect; visual likeness governs.
