# Gather and match references

Read `area.json` for the Reference stage validations. Any source works, including photos, drawings, existing models or generated images.

## Gather images

1. **Cover every distinct part.** Collect sharp images at usable scale for each part that looks or moves differently. Include a bare view without fur, hair or clothes so underlying body volumes are visible.
2. **Label each image's use.** Group references by role:
   - **Vibe:** style and mood only. It never sets proportions.
   - **Generation:** inputs passed to an image generator.
   - **Construction:** primary views the model is shaped from and validated against.
   Add one short sentence explaining why an image is included whenever its role is not obvious.
3. **Commit to one design.** When two images conflict, record which one to follow. Front views usually set width, side views set depth, and angles between them show how those planes meet.
4. **Track true sources.** Crops, mirrored copies and separate panels cut from one turnaround sheet count as a single source.
5. **Mark unknowns.** Write down any surface or join hidden from every image as a guess so the reviewer knows it is inferred.
6. **Hand in the notes.** Keep each image's use, source and whether it was generated, plus any conflicts and guesses, in one `notes.md` beside the images. Hand it in with them.

## Using generated turns

- Request all needed angles in the first prompt so the subject stays consistent across views.
- When editing an image, attach it directly and describe only the single change wanted in one or two sentences.
- For retries, always return to the original image so errors do not compound across edits.
- Trace any off-center or one-sided feature from view to view to confirm it stays on the correct side.

## Match a model to a reference

1. **Start with plain views.** Compare straight front and side views first, then move to the angles between them.
2. **Align on fixed landmarks.** Line up the model and reference on solid points that do not shift, then inspect proportions elsewhere. In `tools/reference_overlay.py`, use `--spot` twice when one mis-sized part would throw off an automatic fit.
3. **Compare points and curves.** Read specific points (nose tip, chin) alongside connecting lines (jaw, eye socket, cheek) to see where volume shifts. Numbers show where to inspect; visual likeness governs whether it matches.
