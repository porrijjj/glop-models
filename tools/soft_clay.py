"""One part's surface as soft clay: how far apart two places are along it, more triangles where they are needed, and which way is out."""
import numpy as np

from creases import normals_to_write
from model import facing, unit


class Clay:
    """A closed surface while strokes change it. `shading` is for every corner of every face."""

    def __init__(self, points, faces, shading=None):
        self.points, self.faces = points, faces
        self.shading = normals_to_write(points, faces) if shading is None else shading

    def split(self, side, edges, long, wanted):
        """Halve the longest edge of these triangles, and whatever that asks of their neighbors, so no gap opens and none get thin."""
        order = ranked(long)
        longest = side[np.arange(len(side)), order[side].argmax(1)]
        marked = np.zeros(len(edges), bool)
        marked[longest[wanted]] = True
        while not marked[more := longest[marked[side].any(1)]].all():
            marked[more] = True
        self.divide(side, edges, order, np.where(marked, 0.5, 0))

    def divide(self, side, edges, order, at):
        """Put a point on every edge where `at` is above 0, that share of the way from its first end to its second. `order` ranks them by length."""
        marked, count, new = at > 0, len(self.points), np.full(len(edges), -1)
        new[marked], at = count + np.arange(marked.sum()), at[marked, None]
        self.points = np.concatenate([self.points, (1 - at) * self.points[edges[marked, 0]] + at * self.points[edges[marked, 1]]])

        rows = marked[side].any(1)
        done, faces, shading, cuts, rank = [(self.faces[~rows], self.shading[~rows])], self.faces[rows], self.shading[rows], new[side[rows]], order[side[rows]]
        while len(faces):
            # Turn each so the longest edge to halve is its first.
            turn = (np.where(cuts >= 0, rank, -1).argmax(1)[:, None] + np.arange(3)) % 3
            (a, b, c), (middle, second, third), rank = (np.take_along_axis(x, turn, 1).T for x in (faces, cuts, rank))
            one, two, three = np.take_along_axis(shading, turn[:, :, None], 1).transpose(1, 0, 2)
            share = np.where((a < b)[:, None], at[middle - count], 1 - at[middle - count])
            none, half = np.full(len(middle), -1), unit((1 - share) * one + share * two)
            faces = np.concatenate([np.stack([a, middle, c], 1), np.stack([middle, b, c], 1)])
            shading = np.concatenate([np.stack([one, half, three], 1), np.stack([half, two, three], 1)])
            cuts = np.concatenate([np.stack([none, none, third], 1), np.stack([none, second, none], 1)])
            rank = np.concatenate([rank.T, rank.T])
            ready = (cuts < 0).all(1)
            done.append((faces[ready], shading[ready]))
            faces, shading, cuts, rank = faces[~ready], shading[~ready], cuts[~ready], rank[~ready]
        self.faces, self.shading = map(np.concatenate, zip(*done))

    def cut(self, line, out, deep, far, fine, before):
        """Give the clay edges along a line on it, so it can bend sharply there. Returns how far to the left of the line every point near it is, 0 on it.

        `far` is how far every point is from the line, or from anywhere up to `deep` straight in from it. It is NaN where the clay has to stay
        as it is. Triangles near it are no larger than `fine`. `before` is what this returned last time.
        """
        rows, left = np.flatnonzero(far < 2 * fine), np.full(len(self.points), np.nan)
        place, aside = beside(lifted(self.points[rows], line, out, deep), line, out)
        left[rows] = np.where(closed(line) | (place > 0) & (place < len(line) - 1), aside, np.nan)
        left[np.abs(left) < 0.02 * fine] = 0
        left[np.flatnonzero(before == 0)] = 0  # or a point put on the line could count as beside it, and cutting would never end
        side, edges = sides(self.faces, len(self.points))
        long = np.linalg.norm(np.subtract(*self.points[edges].transpose(1, 0, 2)), axis=1)

        def crossed():
            """How far along each edge the line goes through it, 0 where it does not."""
            a, b = left[edges].T
            return np.where(a * b < 0, a / np.where(a == b, 1, a - b), 0)
        # A point right beside the line slides onto it, as cutting there would leave thin triangles.
        at = crossed()
        ends, share = np.concatenate([edges, edges[:, ::-1]]), np.concatenate([at, 1 - at])
        close = np.flatnonzero((share > 0) & (share < 0.25))
        close = close[np.lexsort([share[close], ends[close, 0]])]
        close = close[np.unique(ends[close, 0], return_index=True)[1]]
        slid, points = ends[close, 0], self.points.copy()
        points[slid] += share[close, None] * (points[ends[close, 1]] - points[slid])
        around = self.faces[np.isin(self.faces, slid).any(1)]
        before, after = facing(self.points, around), facing(points, around)
        slid = slid[~np.isin(slid, around[(before * after).sum(1) < 0.2 * (before ** 2).sum(1)])]
        self.points = self.points.copy()
        self.points[slid], left[slid] = points[slid], 0

        self.divide(side, edges, ranked(long), crossed())
        return np.append(left, np.zeros(len(self.points) - len(left)))

    def swap(self, near):
        """Where two of these triangles lie flat together, swap the edge they share if that makes them less thin. Thin ones cannot follow a curve."""
        points, near = self.points, np.flatnonzero(near)
        flat = 2e-6 * np.abs(points).max()
        self.faces, self.shading = self.faces.copy(), self.shading.copy()
        for _ in range(50):
            faces = self.faces[near]
            side, edges = sides(faces, len(points))
            order = np.argsort(side.ravel(), kind="stable")
            two, corner = np.divmod(order[np.bincount(side.ravel())[side.ravel()[order]] == 2].reshape(-1, 2), 3)
            # One triangle is a, b, c and the other b, a, d.
            a, c = faces[two[:, 0], corner[:, 0]], faces[two[:, 0], corner[:, 0] - 1]
            b, d = faces[two[:, 1], corner[:, 1]], faces[two[:, 1], corner[:, 1] - 1]
            (at_a, at_b, at_c), (on_b, on_a, at_d) = (self.shading[near[two[:, k]][:, None], (corner[:, k, None] + [0, 1, 2]) % 3].transpose(1, 0, 2) for k in (0, 1))
            now, then = (np.stack([facing(points, np.stack(t, 1)) for t in pair]) for pair in (((a, b, c), (b, a, d)), ((a, d, c), (d, b, c))))
            level = unit(now.sum(0))
            # They are thin when the corners across from the edge, c and d, come to more than half a turn. This adds up their cotangents.
            tips = points[[c, d]]
            wide = ((points[a] - tips) * (points[b] - tips)).sum(2) / np.maximum(np.linalg.norm(now, axis=2), 1e-300)
            better = wide.sum(0) < -1e-6
            better &= (np.abs(((tips - points[a]) * level).sum(2)) < flat).all(0)
            better &= ((np.concatenate([now, then]) * level).sum(2) > 0).all(0)
            better &= ((at_a * on_a).sum(1) > 0.99) & ((at_b * on_b).sum(1) > 0.99)  # no crease between them
            across = np.minimum(c, d) * len(points) + np.maximum(c, d)
            better &= ~np.isin(across, edges @ [len(points), 1])
            # No triangle or new edge can take part in two swaps at once.
            rows = np.flatnonzero(better)
            rows = rows[np.unique(across[rows], return_index=True)[1]]
            first = np.full(len(faces), len(better))
            np.minimum.at(first, two[rows], rows[:, None])
            rows = rows[(first[two[rows]] == rows[:, None]).all(1)]
            if not len(rows):
                return
            a, b, c, d = (x[rows] for x in (a, b, c, d))
            self.faces[near[two[rows, 0]]], self.faces[near[two[rows, 1]]] = np.stack([a, d, c], 1), np.stack([d, b, c], 1)
            at_a, at_b, at_c, at_d = (x[rows] for x in (at_a, at_b, at_c, at_d))
            self.shading[near[two[rows, 0]]], self.shading[near[two[rows, 1]]] = np.stack([at_a, at_d, at_c], 1), np.stack([at_d, at_b, at_c], 1)

    def reach(self, seeds, half, core=None):
        """How far every point is from the nearest seed, going along the surface, and which faces come within `half`.

        Seen from any triangle, the seed lies behind the side the way comes in through, as if everything were unfolded flat. The distances
        of that side's two ends say where. On flat clay this is exact, however large the triangles are.
        With a `core`, lines through the clay from one list of places to another, the straight way from those counts, so all of a sheet or
        a finger moves as one, up to where the way along the surface gets much longer.
        """
        points, faces, most = self.points, self.faces, half * (2 if core else 1)
        rows, spots = self.under(seeds)
        middle = core or [spots]
        far = np.full(len(points), np.inf)
        np.minimum.at(far, faces[rows], np.linalg.norm(points[faces[rows]] - spots[:, None], axis=2))
        near = np.zeros(len(faces), bool)
        near[rows] = True
        fresh, straight = np.flatnonzero(np.isfinite(far)), np.full(len(points), np.nan)
        straight[fresh] = gap(points[fresh], *middle).min(1)
        # The faces around every point, so each round only looks beside the points that just got nearer.
        around = np.argsort(faces.ravel(), kind="stable") // 3
        first = np.append(0, np.bincount(faces.ravel(), minlength=len(points)).cumsum())
        while len(fresh):
            # The nearest go first, or a way over large triangles runs ahead and most of it is done again.
            ready = far[fresh] <= np.median(far[fresh])
            now, fresh = fresh[ready], fresh[~ready]
            count = first[now + 1] - first[now]
            some = np.unique(around[np.repeat(first[now + 1] - count.cumsum(), count) + np.arange(count.sum())])
            turned, some = np.concatenate([np.roll(faces[some], -k, 1) for k in range(3)]), np.tile(some, 3)
            a, b, c = turned.T
            wide = np.linalg.norm(points[b] - points[a], axis=1)
            inside = far[a] + far[b] - wide < 2 * most
            near[some[inside]] = True
            a, b, c, wide = a[inside], b[inside], c[inside], np.maximum(wide[inside], 1e-300)

            # Lay side a to b along x, with c above it at (x, y) and the seed below it at (seed_x, -seed_y).
            along, over = points[b] - points[a], points[c] - points[a]
            x = (over * along).sum(1) / wide
            y = np.sqrt(np.maximum((over ** 2).sum(1) - x ** 2, 0))
            seed_x = (far[a] ** 2 - far[b] ** 2 + wide ** 2) / (2 * wide)
            seed_y = np.sqrt(np.maximum(far[a] ** 2 - seed_x ** 2, 0))
            cross = seed_x + (x - seed_x) * seed_y / np.maximum(seed_y + y, 1e-300)
            inner = np.where((cross >= 0) & (cross <= wide), np.hypot(x - seed_x, y + seed_y), np.inf)
            edge = np.minimum(far[a] + np.linalg.norm(over, axis=1), far[b] + np.linalg.norm(points[c] - points[b], axis=1))

            new = np.unique(c[np.isnan(straight[c])])
            straight[new] = gap(points[new], *middle).min(1)
            before = far[c]
            np.minimum.at(far, c, np.maximum(np.minimum(inner, edge), straight[c]))
            fresh = np.unique(np.append(fresh, c[far[c] < before * (1 - 1e-6)]))
        if core:
            far = np.where(np.isfinite(far), straight + np.maximum(far - 1.2 * half, 0), np.inf)
            near &= far[faces].min(1) < half + np.linalg.norm(np.ptp(points[faces], axis=1), axis=1)
        return far, near

    def under(self, seeds, close=None):
        """The triangle nearest to each seed and the place on it, in no special order. `close` holds the triangles still worth a look, their corners and how far they reach."""
        if close is None:
            corners = self.points[self.faces]
            close = np.arange(len(corners)), corners, corners.min(1), corners.max(1)
        (rows, corners, lowest, highest), low, high = close, seeds.min(0), seeds.max(0)
        # Some clay is at least this near to every seed, so triangles farther away can be left out.
        most = np.linalg.norm(high - low) / 2 + np.linalg.norm(corners[:, 0] - (low + high) / 2, axis=1).min()
        some = np.flatnonzero((np.maximum(lowest - high, low - highest) <= most).all(1))
        rows, corners, *_ = close = [x[some] for x in close]
        if len(seeds) > 100:
            along = np.argsort(seeds[:, (high - low).argmax()])
            rows, spots = zip(*(self.under(some, close) for some in np.array_split(seeds[along], 4)))
            return np.concatenate(rows), np.concatenate(spots)
        middle = corners.mean(1)
        far, size = gap(seeds, middle), np.linalg.norm(corners - middle[:, None], axis=2).max(1)
        seed, face = np.nonzero(far - 1.001 * size <= 1.001 * far.min(1)[:, None])
        places, far = onto(corners[face], seeds[seed])
        order = np.lexsort([far, seed])
        best = order[np.unique(seed[order], return_index=True)[1]]
        return rows[face[best]], places[best]

    def across(self, ways, spots, most):
        """Straight in from these places, against the way out there, where the clay ends and in which face. NaN where that is farther than about `most`."""
        corners, ends, other = self.points[self.faces], np.full((len(ways), 3), np.nan), np.zeros(len(ways), int)
        close = np.flatnonzero(((corners.max(1) > spots.min(0) - most) & (corners.min(1) < spots.max(0) + most)).all(1))
        middle = corners[close].mean(1)
        size = 1.01 * ((corners[close] - middle[:, None]) ** 2).sum(2).max(1)
        for i, (way, spot) in enumerate(zip(ways, spots)):
            axes = np.column_stack([*np.linalg.svd(way[None])[2][1:], way])
            off = middle - spot
            by = close[(off ** 2).sum(1) - (off @ way) ** 2 <= size]  # the line can only go through these
            high, face = cast(corners[by] @ axes, (spot @ axes)[:2])
            for k in np.flatnonzero(high < spot @ way - 1e-6 * most)[:1]:
                ends[i], other[i] = spot + (high[k] - spot @ way) * way, by[face[k]]
        return ends, other

    def outward(self, faces, wide, rows=None):
        """Which way is out at the points of these faces, or only at some, evened out over about this far. Else fine bumps and crisp edges would tear a swell."""
        push, middle = facing(self.points, faces), self.points[faces].mean(1)
        # Faces in one small cell count as one.
        cell = np.unique(np.floor(3 * middle / wide), axis=0, return_inverse=True)[1].ravel()
        push, middle = (np.stack([np.bincount(cell, column) for column in x.T], 1) for x in (push, middle))
        middle /= np.bincount(cell)[:, None]
        out, rows = np.zeros((len(self.points), 3)), np.unique(faces if rows is None else rows)
        block = np.unique(np.floor(self.points[rows] / wide / 3), axis=0, return_inverse=True)[1].ravel()
        for some in np.split(rows[np.argsort(block)], np.bincount(block).cumsum()[:-1]):
            spots = self.points[some]
            # Cells farther than this add nothing that shows.
            close = ((middle > spots.min(0) - 3 * wide) & (middle < spots.max(0) + 3 * wide)).all(1)
            out[some] = np.exp(-(gap(spots, middle[close]) / wide) ** 2) @ push[close]
        return unit(out)


def onto(corners, points):
    """The place on each triangle nearest to a point, and how far that is. One point for all triangles, or one for each."""
    points = np.atleast_2d(points)
    along = np.roll(corners, -1, 1) - corners
    normal = np.cross(along[:, 0], along[:, 1])
    spots = np.empty((len(corners), 4, 3))
    t = ((points[:, None] - corners) * along).sum(2) / np.maximum((along ** 2).sum(2), 1e-300)
    spots[:, :3] = corners + np.clip(t, 0, 1)[:, :, None] * along
    spots[:, 3] = points - (((points - corners[:, 0]) * normal).sum(1) / np.maximum((normal ** 2).sum(1), 1e-300))[:, None] * normal
    within = (np.einsum("ijk,ik->ij", np.cross(along, spots[:, 3:] - corners), normal) >= 0).all(1) & (normal != 0).any(1)
    far = np.linalg.norm(spots - points[:, None], axis=2)
    far[~within, 3] = np.inf
    best = np.arange(len(far)), far.argmin(1)
    return spots[best], far[best]


def cast(seen, place, deep=None):
    """How high each surface is above a place in a view, highest first, and its triangle. `deep` is the depth of all the clay, if this is only some of it."""
    q = seen - [*place, 0]
    rows = np.flatnonzero((q[..., :2].min(1) <= 0).all(1) & (q[..., :2].max(1) >= 0).all(1))
    x, y, z = q[rows].transpose(2, 0, 1)
    weight = np.roll(x, -1, 1) * np.roll(y, -2, 1) - np.roll(y, -1, 1) * np.roll(x, -2, 1)
    area = weight.sum(1)
    hit = (weight * np.sign(area)[:, None] >= -1e-9 * np.abs(area)[:, None]).all(1) & (area != 0)
    rows, high = rows[hit], (weight * z).sum(1)[hit] / area[hit]
    order = np.argsort(-high, kind="stable")
    # A place on the edge between two faces hits both, and rounding can set those a hair apart. Even the thinnest sheet is thicker.
    order = order[np.append(True, -np.diff(high[order]) > 1e-6 * (np.ptp(seen[..., 2]) if deep is None else deep))[:len(order)]]
    return high[order], rows[order]


def along(points, line):
    """Where on a line every point is nearest, counted in places of the line."""
    ways, found = np.diff(line, axis=0), np.empty(len(points))
    long = np.maximum((ways ** 2).sum(1), 1e-300)
    order = np.argsort(gap(points, line[::16]).argmin(1), kind="stable")
    for rows in np.array_split(order, len(points) // 2000 + 1):
        # Leave out the pieces of the line that are farther from all these points than another one.
        some, middle = points[rows], points[rows].mean(0)
        away = np.linalg.norm(line - middle, axis=1)
        close = np.flatnonzero(away[:-1] - np.sqrt(long) <= away.min() + 2 * np.linalg.norm(some - middle, axis=1).max())
        some, start, way, size = some - middle, line[close] - middle, ways[close], long[close]
        ahead = some @ way.T - (start * way).sum(1)
        t = np.clip(ahead / size, 0, 1)
        best = np.arange(len(some)), ((start ** 2).sum(1) - 2 * some @ start.T + t * (t * size - 2 * ahead)).argmin(1)
        found[rows] = close[best[1]] + t[best]
    return found


def blended(points, line, values, soft):
    """What the values of a line's places come to at points beside it. Nearer places count more, so nothing jumps where the line bends."""
    found, order = np.empty((len(points), values.shape[1])), np.argsort(gap(points, line[::16]).argmin(1), kind="stable")
    for rows in np.array_split(order, len(points) // 500 + 1):
        some, middle = points[rows], points[rows].mean(0)
        # Places farther away add nothing that shows.
        close = np.linalg.norm(line - middle, axis=1) < np.linalg.norm(some - middle, axis=1).max() + 32 * soft
        weight = (gap(some, line[close]) ** 2 + soft ** 2) ** -2.0
        found[rows] = weight @ values[close] / weight.sum(1, keepdims=True)
    return found


def closed(line):
    """Whether a line ends where it starts."""
    return (line[0] == line[-1]).all()


def between(rows, place):
    """What the rows of a line come to at places between them."""
    row = np.minimum(place.astype(int), len(rows) - 2)
    return rows[row] + (place - row)[:, None] * (rows[row + 1] - rows[row])


def lifted(points, line, out, deep):
    """Points up to `deep` straight in from a line and what is beside it, moved out to where the line is, so all of a sheet counts like its front."""
    if not deep:
        return points
    place = np.concatenate([gap(some, line, line - deep * out).argmin(1) for some in np.array_split(points, len(points) // 2000 + 1)]).astype(float)
    for again in (True, False):  # first from the nearest of the line's places, then from between them
        way = deep * between(out, place)
        share = np.clip(((between(line, place) - points) * way).sum(1) / (way ** 2).sum(1), 0, 1)
        up = points + share[:, None] * way
        place = along(up, line) if again else None
    return up


def beside(points, line, out):
    """Where on a line every point is nearest, and how far to the left of it when `out` is up."""
    place, ways = along(points, line), unit(np.diff(line, axis=0))
    if closed(line):
        place[place == len(line) - 1] = 0
    row = np.minimum(place.astype(int), len(line) - 2)
    # At a bend both pieces count, or the side would flip behind a sharp one.
    way = ways[row] + np.where(place == row, 1, 0)[:, None] * ways[np.maximum(row - 1, -1 if closed(line) else 0)]
    return place, ((points - line[row]) * unit(np.cross(between(out, place), way))).sum(1)


def turned(points, faces, shading, by, apart):
    """The shading after every point moved `by`: as the file has it, turned as far as the clay below it turned.

    `apart` has numbers for every corner of every face. Where they differ at a point, the clay bends sharply and each side turns its own way.
    """
    # Faces the file shades as one at a point turn as one there, so a coarse round form stays smooth and a crease stays a crease.
    one = np.unique(np.c_[faces.ravel(), shading.reshape(-1, 3).round(3) + 0.0, *apart], axis=0, return_inverse=True)[1].ravel()

    def ways(points):
        out = np.repeat(facing(points, faces), 3, 0)
        if len(apart):  # beside a sharp bend the clay curves fast. There a large triangle must not count more than a small one
            long = ((np.roll(points[faces], -1, 1) - points[faces]) ** 2).sum(2)
            out /= np.maximum(long * np.roll(long, 1, 1), 1e-300).reshape(-1, 1)
        return unit(np.stack([np.bincount(one, column) for column in out.T], 1))[one].reshape(-1, 3, 3)
    before, after = ways(points), ways(points + by)
    middle, along = before + after, (before * after).sum(2, keepdims=True)
    lean = (shading * middle).sum(2, keepdims=True) / np.maximum(1 + along, 1e-9)
    return unit(shading - lean * middle + 2 * (shading * before).sum(2, keepdims=True) * after)


def ranked(long):
    """The place of each edge when they are sorted by length."""
    order = np.empty(len(long), int)
    order[np.argsort(long, kind="stable")] = np.arange(len(long))
    return order


def sides(faces, count):
    """The number of the edge on every side of every face, and both ends of each edge."""
    ends = np.stack([faces, np.roll(faces, -1, 1)], 2)
    edges, side = np.unique(ends.min(2) * count + ends.max(2), return_inverse=True)
    return side.reshape(-1, 3), np.stack(np.divmod(edges, count), 1)


def gap(a, b, ends=None):
    """How far every place in one list is from every place in the other, or from the lines between those and their `ends`."""
    middle = b.mean(0)
    a, b = a - middle, b - middle
    far = (a ** 2).sum(1)[:, None] - 2 * a @ b.T + (b ** 2).sum(1)
    if ends is not None:
        along = ends - middle - b
        long, ahead = (along ** 2).sum(1), a @ along.T - (b * along).sum(1)
        t = np.clip(ahead / np.maximum(long, 1e-300), 0, 1)
        far += t * (t * long - 2 * ahead)
    return np.sqrt(np.maximum(far, 0))
