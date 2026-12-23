# Review a Blockout

A review must be independent: the reviewer neither made the files nor helped shape them. Read `area.json` for required validations and inspect the model before reading anything the maker wrote.

## How to inspect

1. **Inspect the clay alone first.** Orbit the plain clay all around before opening references. Confirm the form feels solid, balanced and believable on its own, then inspect likeness.
2. **Read the maker's notes next.** Confirm recorded guesses and see which conflicts were resolved.
3. **Compare against references by judgment.** There is no fixed list or order of views. Pick angles that best expose the form, including at least one fresh angle chosen after handoff. Faults often hide in straight front and side views, turns between them, top, bottom and raised views, and close-ups of joins, openings and small parts. Match each feature to the reference showing it most clearly.
4. **Go part by part and join by join.** Name every part and join and answer whether each holds up; a broad glance misses faults. On the whole-asset step of a multi-part asset, confirm contacts and gaps match the reference (`fits-neighbors`).

## What to watch for

- **Hidden edges:** confirm which surface an outline belongs to. Hair, fur and sleeves often conceal the true body edge underneath.
- **Volume through the turn:** accurate front and side profiles can still hide a flat or pinched turn. Trace one continuous edge around the form, like a jaw line, and watch where neighboring forms like the neck emerge.
- **Tool numbers are hints:** tools in `tools/` (`--help` for options) make turnaround sheets, overlays, cross sections and geometry summaries. Numbers point where to inspect; your eye governs whether the model looks right and matches the reference.
- **Depth maps are hints:** `tools/depth_map.py` can point to interior volume faults an outline misses, though it misses uniform flatness and shows false marks even on a matching model, so always inspect flagged spots by eye from another angle.

## Writing findings and re-reviewing

For every fault, record:
- Where the fault starts and ends on the part
- Which camera angle reveals it
- What works nearby and should stay unchanged

After a new revision, inspect the failing view with its neighboring angles. Compare the new clay directly against the reference every time, never using an earlier revision as a baseline.
