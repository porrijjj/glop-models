# Review a Blockout

A review must be independent: the reviewer neither made the files nor helped shape them. Read `area.json` for required validations and inspect the model before reading anything the maker wrote.

## How to inspect

1. **Inspect the clay alone first.** Orbit plain clay all around before opening references; confirm it feels solid, balanced and believable on its own.
2. **Compare against references by judgment.** Read `notes.md` alongside references and follow the **Reference set** tag in `asset.json` (see `guides/references.md` for lining up, conflicts, generated views and user-supplied originals). With no fixed list or order of views, pick angles that best expose the form, including a fresh angle chosen after handoff; faults often hide in straight views, turns between them, top, bottom, raised views and close-ups of joins, openings and small parts. Trace named landmarks (points like nose tip, chin, eye corners; lines like jaw, brow, eye socket, cheek) and compare how lines curve, not only where points land. When a photo's pose differs from the model's, compare part by part or on a posed copy and name pose and shape faults separately. For **Single view**, review depth and hidden sides on whether they are believable.
3. **Go part by part and join by join.** Name every part and join and answer whether each holds up; a broad glance misses faults. While a part is in review, fail the part that must change to match the reference and name the other.
4. **Read the maker's explanation last.** After forming your own view, read what the maker wrote so it does not color your comparison, and confirm recorded guesses.
5. **Review the whole asset.** Even if a part fails, still inspect the whole and include what you see in your reply to whoever asked for the review (not as a saved review, since saving the whole requires a verdict) so the maker can fix everything in one round; record the whole's review once every part is approved. Weigh it as one whole first (proportions, silhouette, posture, balance, character), then inspect contacts (`fits-neighbors`) with `tools/part_contacts.py`. For a fault in an already approved part, fail the whole and name that part so its revised file returns to review on its own; if you disagree with an earlier small note on an approved part, say so in the whole's finding, naming the part and which note no longer counts.

## What to watch for

- **Organic:** inspect volume through the turn, continuous curves and named landmarks; clean straight profiles can hide a flat or pinched turn, so trace edges like a jaw line and watch where neighbors like the neck emerge.
- **Hard surface:** inspect exact sizes, flat planes, crisp edges, and fit and movement between solid parts.
- **Cloth:** confirm thin closed wall thickness, compare the same body pose with and without the cloth (`tools/turnaround_sheet.py --colors` reveals poke-throughs), and inspect diagonal angles where cloth often flares.
- **Cards:** confirm bare form underneath and solid outer volume that flat cards will fill later; for trees, inspect trunk and boughs under solid leaf clumps with gaps, including from above.
- **Hidden edges and room to move:** confirm which surface an outline belongs to (hair, fur and sleeves conceal body edges), and for moving parts inspect the pivot and space around it; under `fits-neighbors` on the whole asset, fail anything that would clearly jam or cut through a neighbor, while exact clearance waits for later stages.
- **Flat facets:** in Blockout, visible flat facets on a smooth form count only if they change the shape you see, never as surface finish.
- **Tools are hints:** `tools/` (`--help` for options) makes turnarounds, overlays, relative shape comparisons (`tools/shape_comparison.py`), cross sections (`--around` on a whole asset enlarges one join), contacts, depth maps and file summaries. Numbers and depth-map marks only point where to look (depth maps miss uniform flatness and flag good clay too); inspect flagged spots by eye from another angle.

## Writing findings, re-reviewing and changing an existing asset

For every fault, record where it starts and ends on the part, which camera angle reveals it, and what works nearby and should stay unchanged. Fail a visible difference when it changes how the shape reads next to the reference at normal viewing size, or when a later stage could not fix it without reshaping the clay; otherwise approve and leave a small note in the finding for the next stage.

After a new revision, inspect the failing view with its neighboring angles: compare matching views before and after to confirm untouched areas did not shift, while still comparing likeness directly against the reference (never treat an earlier revision as a likeness target, since both versions can be wrong). When changing an existing asset, confirm the original file was kept, the smallest change was made, untouched areas stayed put in matching views, and likeness still matches the reference (an outside asset can serve as its own reference for everything that must stay unchanged).
