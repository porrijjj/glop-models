# Review a Blockout

A review must be independent: the reviewer neither made the files nor helped shape them. Read `area.json` for required validations and inspect the model before reading anything the maker wrote.

## How to inspect

1. **Inspect the clay alone first.** Orbit plain clay all around before opening references; confirm it feels solid, balanced and believable on its own.
2. **Compare against references by judgment.** Read reference notes (camera angles, conflicts, hidden joins) alongside references. With no fixed list or order of views, pick angles that best expose the form, including a fresh angle chosen after handoff; faults often hide in straight front and side views, turns between them, top, bottom, raised views and close-ups of joins, openings and small parts. Match each feature to the clearest reference. If a generated angled picture fits no single camera, first confirm whether it agrees with the front and side views and follow the reference notes on which view decides before hunting for a camera.
3. **Go part by part and join by join.** Name every part and join and answer whether each holds up; a broad glance misses faults. While a part is in review, fail the part that must change to match the reference and name the other.
4. **Read the maker's explanation last.** After forming your own view, read what the maker wrote so it does not color your comparison, and confirm recorded guesses.
5. **Review the whole asset.** Even if a part fails, still inspect the whole and include what you see in your reply to whoever asked for the review (not as a saved review, since saving the whole requires a verdict) so the maker can fix everything in one round; record the whole's review once every part is approved. Weigh it as one whole first (proportions, silhouette, posture, balance, character), then inspect contacts (`fits-neighbors`) with `tools/part_contacts.py`. For a fault in an already approved part, fail the whole and name that part so its revised file returns to review on its own; if you disagree with an earlier small note on an approved part, say so in the whole's finding, naming the part and which note no longer counts.

## What to watch for

- **Hidden edges:** confirm which surface an outline belongs to; hair, fur and sleeves often conceal the body edge underneath.
- **Poke-throughs:** inner layers poking through outer ones (like an arm through a sleeve) hide in plain clay; `tools/turnaround_sheet.py --colors` reveals them at once.
- **Room to move:** for moving parts, inspect the pivot and space around it and picture the motion; under `fits-neighbors` on the whole asset, fail anything that would clearly jam or cut through a neighbor, while exact clearance waits for later stages.
- **Volume through the turn:** clean front and side profiles can hide a flat or pinched turn. Trace one continuous edge like a jaw line, and watch where neighboring forms like the neck emerge.
- **Flat facets:** in Blockout, visible flat facets on a smooth form count only if they change the shape you see, never as surface finish.
- **Tool numbers are hints:** `tools/` (`--help` for options) makes turnarounds, overlays, cross sections (use `--around` on a whole asset so one join is large enough to inspect), contacts and file summaries. Numbers point where to look; your eye governs whether the model matches the reference.
- **Depth maps are hints:** `tools/depth_map.py` points to interior volume faults an outline misses, though it misses uniform flatness and shows false marks even on matching clay, so inspect flagged spots by eye from another angle.

## Writing findings and re-reviewing

For every fault, record:
- Where the fault starts and ends on the part
- Which camera angle reveals it
- What works nearby and should stay unchanged

Fail a visible difference when it changes how the shape reads next to the reference at normal viewing size, or when a later stage could not fix it without reshaping the clay; otherwise approve and leave a small note in the finding for the next stage. After a new revision, inspect the failing view with its neighboring angles, comparing directly against the reference and never using an earlier revision as a baseline.
