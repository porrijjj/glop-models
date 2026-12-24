This tool gives the clay file a quick health summary before handoff. Whenever something is wrong, the trouble lines turn red and a red ring marks each surface fault on the clay: solid when you can see it clearly, and dashed when it is partly or fully hidden.

![A clean summary confirms closed surfaces and plain clay across four angled views.](summary-clean.png)

## Everything the summary inspects

- **Size and complexity:** overall width, height and depth, plus triangle and shape counts for each part.
- **Closed surfaces:** catches holes, flipped faces, faces folded flat onto themselves, inside-out shapes and surfaces passing through themselves.
- **Shading normals:** flags stored normals (directions saved in the file that tell a game how light falls on the surface) in red when they do not fit the shape, and lists parts with no saved normals in neutral gray so you know they are shaded flat.
- **Plain clay:** flags painted color, photo textures, metallic finish, glow, transparency or multiple shades of gray.

![A faulty summary lists surface leaks and the painted beak in red words, and rings each broken surface spot on the gray clay.](summary-faulty.png)

## Catches invisible technical faults in seconds

Many file problems are nearly impossible to spot on a normal render, such as a single face folded flat onto its neighbor, a pinhole hidden behind a flipper, or two parts saved in slightly different grays. The summary catches them automatically, ringing surface faults on the clay and listing material problems in red.

## What a clean summary cannot promise

A clean summary only confirms that the surface is closed, any saved shading normals fit the shape, and the clay uses one neutral, opaque, non-metallic color with no paint, texture, glow or mixed shades. It cannot tell you whether the clay is glossy, looks like the reference, holds volume through the turn, keeps walls thick enough to read well, or fits neighboring parts cleanly.
