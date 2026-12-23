# Gather, match and review references

Read `area.json` for Reference validations. Any source works: photos, drawings, existing models or generated images.

## Gather images

1. **Cover every distinct part.** Collect sharp images at usable scale for each part that looks or moves differently, including a bare view without fur, hair or clothes.
2. **Label each image's use:**
   - **Vibe:** style and mood only. Never sets proportions.
   - **Generation:** inputs passed to an image generator.
   - **Construction:** primary views the model is shaped from and validated against.
   Add one short line explaining inclusion whenever a role is not obvious.
3. **Commit to one design.** When images conflict, record which to follow. Front views usually set width, side views set depth, and angles between them show how planes meet.
4. **Track true sources.** Crops, mirrors and panels cut from one turnaround sheet count as one source.
5. **Mark unknowns.** Record any surface or join hidden from every image as a guess so the reviewer knows it is inferred.
6. **Hand in `notes.md`.** Put each image's use, source and whether it was generated, plus conflicts and guesses, in one `notes.md` beside the images.

## Using generated turns

- Request all needed angles in the first prompt so views stay consistent.
- When editing an image, attach it directly and describe only the single change wanted in one or two sentences.
- For retries, return to the original image so errors do not compound.
- Trace off-center or one-sided features across views to confirm they stay on the correct side.

## Review references

A review must be independent: the reviewer neither gathered nor edited the images. Look at the pictures before reading `notes.md`, then confirm `references-agree` in `area.json`:

- Do the pictures make sense for the subject and agree across views?
- Is every distinct part shown clearly enough to model from?
- Does every picture list its source and say whether it was generated, with conflicts and guesses written down?
- For generated or edited pictures, trace off-center or one-sided features across views, and compare real subjects against real photos.

## Match a model to a reference

1. **Start with plain views.** Compare front and side views first, then angles between them.
2. **Align on fixed landmarks.** Line up on solid points that do not shift, then inspect proportions elsewhere. In `tools/reference_overlay.py`, pass `--spot` twice when one mis-sized part skews an automatic fit.
3. **Compare points and curves.** Read specific points (nose tip, chin) alongside connecting lines (jaw, eye socket, cheek) to spot shifted volume. Numbers show where to inspect; visual likeness governs.
