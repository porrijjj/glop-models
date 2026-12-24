# Review a Blockout

A review must be independent: the reviewer neither made the files nor helped shape them. Read `area.json` for required validations and inspect the model before reading anything the maker wrote.

## How to inspect

1. **Inspect the clay alone first.** Orbit plain clay all around before opening references, confirming it feels solid, balanced and believable on its own.
2. **Compare against references by judgment.** Read reference notes (camera angles, conflicts, hidden joins) alongside the references. With no fixed list or order of views, pick angles that best expose the form, including at least one fresh angle chosen after handoff. Faults often hide in straight front and side views, turns between them, top, bottom and raised views, and close-ups of joins, openings and small parts. Match each feature to the clearest reference.
3. **Go part by part and join by join.** Name every part and join and answer whether each holds up; a broad glance misses faults. When two parts do not fit, fail the one that must change to match the reference and name the other.
4. **Read the maker's explanation last.** Only after forming your own view, read what the maker wrote so it does not color your comparison, and confirm any recorded guesses.
5. **Review the whole asset after its parts are approved.** Weigh it as one whole first (proportions, silhouette, posture, balance, character), then inspect every contact between parts (`fits-neighbors`), using `tools/part_contacts.py` to point to them. Record any fault found in an already approved part on the whole asset, naming that part.

## What to watch for

- **Hidden edges:** confirm which surface an outline belongs to; hair, fur and sleeves often conceal the true body edge underneath.
- **Poke-throughs:** inner layers poking through outer ones, like an arm through a sleeve, are hard to see in plain clay; `tools/turnaround_sheet.py --colors` reveals them at once.
- **Volume through the turn:** accurate front and side profiles can still hide a flat or pinched turn. Trace one continuous edge around the form, like a jaw line, and watch where neighboring forms like the neck emerge.
- **Flat facets:** in Blockout, visible flat facets on a smooth form count only if they change the shape you see, never as a surface finish.
- **Tool numbers are hints:** tools in `tools/` (`--help` for options) make turnaround sheets, overlays, cross sections, contacts and file summaries. Numbers point where to inspect; your eye governs whether the model looks right and matches the reference.
- **Depth maps are hints:** `tools/depth_map.py` can point to interior volume faults an outline misses, though it misses uniform flatness and shows false marks even on a matching model, so always inspect flagged spots by eye from another angle.

## Writing findings and re-reviewing

For every fault, record:
- Where the fault starts and ends on the part
- Which camera angle reveals it
- What works nearby and should stay unchanged

Include small notes that do not hold up approval in the written finding so the next stage can pick them up. After a new revision, inspect the failing view with its neighboring angles, comparing the new clay directly against the reference every time and never using an earlier revision as a baseline.
