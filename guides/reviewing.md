# Review a Blockout

A review must be independent: the reviewer neither made the files nor helped shape them. Read `area.json` for required validations and inspect the model before reading anything the maker wrote.

## How to inspect

1. **Inspect the clay alone first.** Orbit plain clay all around before opening references; confirm it feels solid, balanced and believable on its own.
2. **Compare pictures beside clay, then read `notes.md`.** Follow the **Reference set** tag in `asset.json` (see `guides/references.md`) and compare clay against references first, so target sizes in `notes.md` do not pull your eye; then read `notes.md` for conflicts, camera limits, leads and guesses. With no fixed view list, pick angles that expose the form, including a fresh post-handoff angle (straight, turned, top, bottom, raised and close-ups of joins and openings). Compare likeness-carrying parts (head or face first, then hands, paws and defining features) at their own size from front, side, turned and above beside the clearest picture; whole-asset views hide their faults. Trace named landmarks (points and lines like jaw, brow, eye socket, cheek) and compare curves, not only point positions. For differing poses, compare part by part or on a posed copy and name pose and shape faults separately. Under **Unrelated views**, trace key parts too in `tools/shape_comparison.py`, and fail where clay differs from every picture showing that place clearly (with only one or two such pictures, say how sure you are). For **Single view**, review depth and hidden sides on whether they are believable.
3. **Go part by part and join by join.** Name every part and join and answer whether each holds up; while a part is in review, fail the part that must change and name its neighbor.
4. **Read the maker's explanation last.** After forming your own view, read what the maker wrote and confirm recorded guesses. Clay that follows an approved guess can still fail when it looks wrong; say the guess must change.
5. **Review the whole asset.** Even if a part fails, still inspect the whole and put those notes in your reply (not as a saved review, which requires a verdict) so the maker can fix everything in one round; record the whole's review once every part is approved. Weigh proportions, silhouette, posture, balance and character as one whole first, then inspect contacts (`fits-neighbors`) with `tools/part_contacts.py`. For a fault in an already approved part, fail the whole and name that part so its revision returns to review alone; if you disagree with an earlier small note on an approved part, name the part and note in the whole's finding.

## What to watch for

- **Organic:** inspect volume through the turn, continuous curves, named landmarks, and steps or ledges where separate shapes should flow cleanly together (clean straight profiles hide flat turns and cheek-to-muzzle or shoulder steps).
- **Hard surface:** inspect exact sizes, flat planes, crisp edges, and fit and movement between solid parts.
- **Cloth:** confirm thin closed wall thickness, compare the same body pose with and without the cloth (`tools/turnaround_sheet.py --colors` reveals poke-throughs), and inspect diagonal angles where cloth often flares.
- **Cards:** confirm bare form underneath and solid outer volume that flat cards will fill later; for trees, inspect trunk and boughs under solid leaf clumps with gaps, including from above.
- **Hidden edges and room to move:** confirm which surface an outline belongs to (hair, fur and sleeves conceal body edges), and inspect pivots and space around moving parts; under `fits-neighbors` on the whole asset, fail anything that would clearly jam or cut through a neighbor, while exact clearance waits for later stages.
- **Flat facets:** in Blockout, visible flat facets on a smooth form count only if they change the shape you see, never as surface finish.
- **Tools are hints:** `tools/` (`--help`) makes turnarounds, overlays, shape comparisons (`tools/shape_comparison.py`), cross sections (`--around` enlarges one join), contacts, depth maps and file summaries. Numbers and depth-map marks are hints only (depth maps miss uniform flatness and flag good clay); inspect flagged spots from another angle.

## Writing findings, re-reviewing and changing an existing asset

For every fault, record where it starts and ends, which camera angle reveals it, and what works nearby. Fail visible differences that change how the shape reads at normal viewing size, or that later stages cannot fix without reshaping clay; otherwise approve with a small note.

After a new revision, inspect the failing view and its neighbors: compare matching views before and after to confirm untouched areas did not shift, while still comparing likeness directly against the reference (never treat an earlier revision as a likeness target, since both versions can be wrong). When changing an existing asset, confirm the original was kept, the smallest change was made, untouched areas stayed put in matching views, and likeness still matches the reference (an outside asset can serve as its own reference for everything that must stay unchanged).
