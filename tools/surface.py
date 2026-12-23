"""Find what is wrong with a part's surface: holes, flipped or folded faces, and places where it passes through itself."""
import numpy as np

from model import facing

EXACT = 5e-7    # a few steps of the 32-bit numbers in the file, next to the model's own size
AT_ONCE = 500_000  # pairs worked on together, to limit memory
SKEW = np.linalg.qr([[0.71, 0.33, 0.19], [-0.24, 0.83, 0.41], [0.13, -0.47, 0.92]])[0]  # so rays never run along an edge


def surface(part):
    """Trouble spots on one part as {what: points in space}, and how many shapes it has."""
    points, faces = part.welded
    unit = facing(points, faces)
    size = np.linalg.norm(unit, axis=1)
    if not size.any():
        return {"zero-area face": part.points[part.faces].mean(1)}, 0
    unit /= np.maximum(size, 1e-300)[:, None]
    exact = EXACT * np.abs(points).max()

    # Every face has three sides, and sides with the same two ends are one edge.
    ends = np.stack([faces, np.roll(faces, -1, 1)], 2).reshape(-1, 2)
    forward = ends[:, 0] < ends[:, 1]
    edges, edge, count = np.unique(ends.min(1) * len(points) + ends.max(1), return_inverse=True, return_counts=True)
    edges = np.stack(np.divmod(edges, len(points)), 1)
    # Where a surface is closed, as many faces run along an edge one way as the other.
    uneven = np.bincount(edge, np.where(forward, 1, -1)) != 0
    order = np.argsort(edge, kind="stable")
    loose, plain = order[uneven[edge[order]]], order[(~uneven & (count == 2))[edge[order]]]
    crowded = order[(~uneven & (count > 2))[edge[order]]]
    pairs = np.concatenate([plain.reshape(-1, 2), around(crowded, points[edges[edge[crowded]]], edge[crowded], unit[crowded // 3], forward[crowded])])

    # Two faces that meet are folded when they lie on each other. A thin sharp sheet is not folded.
    i, j = pairs.T // 3
    long = np.linalg.norm(np.subtract(*points[edges[edge[pairs[:, 0]]]].transpose(1, 0, 2)), axis=1)
    deep = np.minimum(size[i], size[j]) / long
    folded = ((unit[i] * unit[j]).sum(1) < 0) & (deep > exact) & (np.linalg.norm(np.cross(unit[i], unit[j]), axis=1) * deep < exact)

    # Faces that meet along an edge make one shape. A shape whose volume is negative is inside out, unless it hollows out another.
    beside = np.stack([loose[:-1], loose[1:]], 1)[edge[loose[:-1]] == edge[loose[1:]]]
    shape = joined(len(faces), np.concatenate([pairs, beside]) // 3)
    a, b, c = (points - points.mean(0))[faces].transpose(1, 0, 2)
    volume = np.bincount(shape, (a * np.cross(b, c)).sum(1), len(faces))
    volume[np.abs(volume) <= exact * np.bincount(shape, size, len(faces))] = 0
    volume[shape[loose // 3]] = 0

    # Different shapes may cross, but a hollow must still have clay around it just past every face it goes through.
    negative = volume[shape] < 0
    i, j, places = crossings(points[faces], unit, (np.where(negative, 0, shape), np.where(negative, len(faces), shape)), exact)
    own = shape[i] == shape[j]
    crossed = np.unique(i[own], return_index=True)[1]
    past = places + 10 * exact * unit[j]
    inside_out = [s for s in np.flatnonzero(volume < 0) if not hollows(s, points[faces], shape, past[(shape[i] == s) & ~own])]

    middle = points[edges].mean(1)
    return {"open edge": middle[count == 1], "edge shared by 3+ faces": middle[uneven & (count > 2)],
            "flipped-face edge": middle[uneven & (count == 2)], "folded edge": middle[edge[pairs[folded, 0]]],
            "crossing face": places[own][crossed],
            "inside-out shape": np.array([points[faces[shape == s]].mean((0, 1)) for s in inside_out]).reshape(-1, 3)}, len(np.unique(shape))


def around(sides, ends, edge, unit, forward):
    """Pair the faces around edges that more than two share, so each pair has the solid between it. Shapes that only touch stay apart."""
    if not len(sides):
        return np.empty((0, 2), int)
    along = ends[:, 1] - ends[:, 0]
    along /= np.linalg.norm(along, axis=1)[:, None]
    inward = np.cross(unit, along) * np.where(forward, 1, -1)[:, None]
    zero = inward[np.unique(edge, return_index=True)[1]][np.unique(edge, return_inverse=True)[1]]
    angle = np.arctan2((np.cross(along, zero) * inward).sum(1), (zero * inward).sum(1)) % (2 * np.pi)
    same = 1e-4
    angle[angle > 2 * np.pi - same] = 0
    order = np.lexsort((angle, edge))
    step = np.empty(len(order), int)
    step[order] = np.cumsum(np.r_[0, (np.diff(edge[order]) > 0) | (np.diff(angle[order]) > same)])

    # Going around, some faces enter the solid and the others leave it. Pair them like brackets.
    enters = ~forward
    order = np.lexsort((np.where(enters, -sides, sides), enters, step))
    sides, edge, enters = sides[order], edge[order], enters[order]
    level = np.cumsum(np.where(enters, 1, -1)) + ~enters
    place = np.arange(len(sides))
    order = np.lexsort((place, level, edge))
    first = order[np.r_[True, (np.diff(edge[order]) != 0) | (np.diff(level[order]) != 0)]]
    place[first[~enters[first]]] += len(sides)  # its partner is before it, around the start
    return sides[np.lexsort((place, level, edge))].reshape(-1, 2)


def joined(count, pairs):
    """One number for everything that is connected."""
    group = np.arange(count)
    while True:
        a, b = group[pairs].T
        if (a == b).all():
            return group
        np.minimum.at(group, np.maximum(a, b), np.minimum(a, b))
        while (group[group] != group).any():
            group = group[group]


def hollows(number, corners, shape, past):
    """Whether a shape lies inside solid parts of the others: its outermost corners, and the places just past what it goes through."""
    own = corners[shape == number].reshape(-1, 3)
    others = corners[shape != number] @ SKEW
    low, high = others[..., :2].min(1), others[..., :2].max(1)
    for point in np.r_[own[np.r_[own.argmin(0), own.argmax(0)]], past] @ SKEW:
        # Count the ways out and in along a ray.
        near = others[((low <= point[:2]) & (high >= point[:2])).all(1)] - point
        x, y, z = near.transpose(2, 0, 1)
        turn = np.roll(x, -1, 1) * np.roll(y, -2, 1) - np.roll(y, -1, 1) * np.roll(x, -2, 1)
        hit = ((turn > 0).all(1) | (turn < 0).all(1)) & ((turn * z).sum(1) * turn.sum(1) > 0)
        if np.sign(turn[hit, 0]).sum() < 1:
            return False
    return True


def crossings(corners, unit, reach, exact):
    """Every two faces that pass through each other, both ways around, and the middle of the line they share.

    `reach` is the first and last shape each face is compared with.
    """
    def heights(a, b):
        """How far the corners of faces a are above faces b."""
        return np.einsum("ijk,ik->ij", corners[a] - corners[b, :1], unit[b])

    def through(a, b):
        h = heights(a, b)
        return (h.max(1) > exact) & (h.min(1) < -exact)

    def ends(a, b):
        """The two points where the sides of faces a go through the planes of faces b."""
        h = heights(a, b)
        row, side = np.nonzero((h > 0) != (np.roll(h, -1, 1) > 0))
        start, end, h, after = corners[a[row], side], corners[a[row], side - 2], h[row, side], h[row, side - 2]
        return (start + (end - start) * (h / (h - after))[:, None]).reshape(-1, 2, 3)
    found = []
    for i, j in overlapping(*(np.column_stack(box) for box in zip((corners.min(1), corners.max(1)), reach))):
        keep = through(i, j)
        i, j = i[keep], j[keep]
        keep = through(j, i)
        found.append((i[keep], j[keep]))
    i, j = np.concatenate(found, 1)

    # Each face covers a stretch of the line where both planes meet. The faces cross where the stretches overlap. Touching is not crossing.
    line = np.cross(unit[i], unit[j])
    line /= np.linalg.norm(line, axis=1)[:, None]
    a = ends(i, j)
    first, second = (np.sort(((e - a[:, :1]) * line[:, None]).sum(2)) for e in (a, ends(j, i)))
    low, high = np.maximum(first[:, 0], second[:, 0]), np.minimum(first[:, 1], second[:, 1])
    places = a[:, 0] + line * ((low + high) / 2)[:, None]
    keep = high - low > 4 * exact
    return np.r_[i[keep], j[keep]], np.r_[j[keep], i[keep]], np.r_[places[keep], places[keep]]


def overlapping(low, high):
    """Yield every pair of boxes that overlap, in batches. Boxes near each other are grouped two by two, so far groups are ruled out at once."""
    middle = low + high
    cell = ((middle - middle.min(0)) / max(np.ptp(middle[:, :3]), 1e-300) * 65535).astype(int)
    code = sum((cell[:, axis] >> bit & 1) << (3 * bit + axis) for bit in range(16) for axis in range(3))
    order = np.lexsort((code, low[:, 3]))
    empty = np.full((4, 2 ** int(np.ceil(np.log2(len(low)))) - len(low)), np.inf)
    levels = [(np.c_[low[order].T, empty], np.c_[high[order].T, -empty])]
    while levels[-1][0].shape[1] > 1:
        low, high = levels[-1]
        levels.append((np.minimum(low[:, ::2], low[:, 1::2]), np.maximum(high[:, ::2], high[:, 1::2])))
    waiting = [(len(levels) - 1, np.zeros(1, int), np.zeros(1, int))]
    while waiting:
        level, i, j = waiting.pop()
        if not level:
            yield order[i[i < j]], order[j[i < j]]
            continue
        if len(i) > AT_ONCE:
            waiting += [(level, i[::2], j[::2]), (level, i[1::2], j[1::2])]
            continue
        i, j = np.concatenate([2 * i, 2 * i, 2 * i + 1, 2 * i + 1]), np.concatenate([2 * j, 2 * j + 1, 2 * j, 2 * j + 1])
        keep = i <= j
        for low, high in zip(*levels[level - 1]):
            i, j = i[keep], j[keep]
            keep = (low[i] <= high[j]) & (low[j] <= high[i])
        waiting.append((level - 1, i[keep], j[keep]))
