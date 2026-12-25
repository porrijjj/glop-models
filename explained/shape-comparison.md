Sometimes your reference pictures do not show one exact design. You might be shaping a real animal from photos of several different individuals, where no two silhouettes match. Stacking a direct overlay over any one of them lights up almost the whole edge in red and blue, drowning out real faults.

![A slimmer penguin with the other flipper raised sits under a fuller clay penguin. Red and blue cover almost the whole edge, hiding what actually needs to change.](shape-overlay-noise.png)

## Compare relative proportions and curves across pictures

Shape comparison marks the same steady points on the model and in every reference picture, then turns, mirrors and scales them until two chosen points match. From there it compares two things:

- **Outline curves:** red circles mark spots where the model bends differently from every picture. **Sharper curve** means a corner or bend turns more tightly than in the pictures, **Softer curve** means a corner is too round or a curve is too shallow, and **Opposite** means the clay curves at least 4° one way where every picture curves at least 4° the other way (a hollow where they bulge, or the reverse).
- **Relative distances:** each row below compares the span between two points as a share of the aligned pair. The horizontal bar through each dot shows how far it could shift if a mark is slightly off, plus a small camera tilt on the model. When the model lies outside the pictures' range yet the margin bars still overlap, the row reads **Longer, but not clearly** or **Shorter, but not clearly**, because slightly off marks or the 5° camera tilt could still explain it.

In the sheet below, three different penguins (one mirrored to face the same way) are aligned on crown and tail. Natural differences in their scarves and backs stay unflagged, while the two real faults stand out: the squared-off back of the head is circled as a **Sharper curve** (51° against 26° to 28°), and **tail to toe** turns red as **Longer than every picture** because the feet stick out too far. Meanwhile **crown to toe** reads **Longer, but not clearly** because the model sits past every picture yet the margin bars still overlap.

![Aligned on crown and tail across three penguins, only the squared-off back of the head and the overlong tail-to-toe distance stand out.](shape-penguin-catch.png)

**Choose a base about as long as the longest distance you compare.** That helps most; next comes giving a smaller `"off"` for both the picture (in pixels) and the model (in meters, beside its `"points"`) when your marks are that exact. The 5° camera tilt always stays in the margin. With a base a third as long as the distance you compare, the smallest clear difference is 46% of the base by default (or 25% with exact marks on one side only), compared with 12% for a base as long as that distance and 6% with a small `"off"` on both sides.

## Catching a subtle curve on one design

The tool also helps on a single exact design when one corner or curve looks slightly off, yet sits so close to the reference that a full overlay barely shows it. Below, the stand's upper right corner is just a little too round: the overlay shows only a tiny blue sliver that is easy to miss, while Shape comparison circles the corner right away as a **Softer curve** (52° against 63°).

![A slightly too-round stand corner barely appears as a blue sliver in the overlay, while Shape comparison circles it clearly as a softer curve.](shape-curve-on-same-design.png)

## What this tool cannot tell you

Treat every circle and red distance row as a hint for where to look with your own eyes, never as a pass or fail.

- **One angle at a time:** matching one side does not guarantee the shape holds up from another angle.
- **Pose, lens, fur and tracing:** a different pose, camera lens or fluffy fur can hide a real fault or create a false mark. An outline also needs enough pixels to read cleanly and careful tracing (about 20 points or more) so small bends are not lost.
- **Small differences, close neighbors and ends:** curve differences under 8° are not circled, a difference right next to a circle may not get its own, and the very ends of an outline are not compared.
- **Dashed circles:** a dashed circle means a slightly tilted camera could explain what you see, the pictures differ just as much from each other, or not every picture shows that place so the hint rests on fewer pictures.
- **Inside the range is not likeness:** a model sitting between two very different pictures can get no circle at all. Staying quiet or sitting inside the pictures' range never guarantees the model looks right; compare the finished form by eye against the pictures.
