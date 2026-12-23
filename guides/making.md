# Make a Blockout

A Blockout is plain clay shaped to put the right mass in the right place, with accurate curves through every angle between front and side. Leave out ridges, eyelids, seams and small trim. Keep a form if removing it changes how the asset reads or fits its neighbors; anything else waits for a later stage.

Read `area.json` for the Blockout validations. Any 3D modeling tool or clay script works, as long as the exported files meet those validations.

## Before shaping

1. List every part that moves independently and every part made separately, and record them in `asset.json`.
2. Start in a relaxed, even pose ready for rigging.
3. Shape the bare body before clothes, hair or fur that cover it. Make rigid accessories such as a sword as separate parts. A simple prop can start as one whole part.

## Shaping workflow

1. **Move large masses first.** Push, add and subtract clay until primary volumes hold all the way around. Only then refine medium forms; smaller detail cannot fix an inaccurate base shape.
2. **Cut real openings.** Shape armholes, handles and sockets as true through-openings. After cutting or adjusting an opening, inspect the surrounding thickness and silhouette beside it.
3. **Keep gaps open.** A closed surface can still be fused, such as merged fingers or a curled tip stuck to the body. Inspect every gap directly so separate forms stay separated.
4. **Fix the worst angle first.** Name the angle where the shape drifts furthest from the reference, correct the clay there, then inspect that angle and its neighboring angles together. Stop when the form holds all the way around.

## Before handoff

Save working exports under `live` while iterating so changes show on the dashboard. Before handing a step in for review, run the review tools in `tools/` (pass `--help` for options) to inspect turnaround views, reference overlays, cross sections and surface closure. Numbers show where to look; fix what looks wrong to the eye, then hand in the files and request an independent review.
