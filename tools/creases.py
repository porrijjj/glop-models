"""Choose where clay we make is smooth and where it has a crease. Only for files we write: a file that is already there says so itself, in `Part.normals`."""
import numpy as np

from model import Part, facing, joined, spread, unit

CREASE = 25  # degrees. A round form with 16 sides turns 22.5 at each and still looks smooth


def normals_to_write(points, faces):
    """Which way to shade every corner of every face, (m, 3, 3)."""
    points, faces = Part("", points, faces).places
    normal = facing(points, faces)
    way = unit(normal)
    # Each corner takes the mean of the faces at its place that turn less than CREASE from its own and do not meet it in a ridge.
    # Larger ones count more, so flat areas stay flat.
    place, count = faces.ravel(), np.bincount(faces.ravel())
    around = np.argsort(place, kind="stable") // 3
    row, step = spread(count[place])
    face, other = row // 3, around[(np.cumsum(count) - count)[place[row]] + step]
    level = np.einsum("ij,ij->i", way.take(face, 0), way.take(other, 0))
    alike = level > np.cos(np.radians(CREASE))
    row, face, other, level = row[alike], face[alike], other[alike], level[alike]
    smooth = ~ridges(normal, face, other, level, 0.01 * np.linalg.norm(np.ptp(points, 0)))
    row, other = row[smooth], other[smooth]
    mean = np.stack([np.bincount(row, normal[other, k], len(place)) for k in range(3)], 1)
    return unit(mean).reshape(-1, 3, 3)


def ridges(normal, face, other, level, small):
    """Which of these pairs of faces meet in a ridge. `level` is 1 where they face the same way.

    Two flat panels are sides of one curve when the turn between them carries on past either one: other neighbors, together at least
    two thirds as large as that panel, turn the opposite way from it. All other flat panels meet in a ridge.
    Panels less than about `small` across never do, so fine clay stays soft.
    A hood of three equal panels looks the same as a coarse curve to this rule, so it is saved smooth.
    """
    count = len(normal)
    flat = np.flatnonzero((level > np.cos(np.radians(1))) & (face < other))
    panel = joined(count, np.stack([face[flat], other[flat]], 1))
    area = np.bincount(panel, np.linalg.norm(normal, axis=1), count) / 2
    one, two = panel[face], panel[other]
    rows = np.flatnonzero((one != two) & (np.minimum(area[one], area[two]) > small ** 2))
    # Every two panels that meet, once from each side, and which way the second one turns from the first.
    pairs, back = np.unique(one[rows] * count + two[rows], return_inverse=True)
    a, b = np.divmod(pairs, count)
    mean = unit(np.stack([np.bincount(panel, normal[:, k], count) for k in range(3)], 1))
    turn = unit(mean[b] - mean[a])
    # Beside each pair, every pair with the same first panel. Straight on is -1. The sides of a six-sided pyramid come to -0.5.
    many = np.bincount(a, minlength=count)
    i, step = spread(many[a])
    j = (np.cumsum(many) - many)[a[i]] + step
    on = 1.5 * np.bincount(i, area[b[j]] * (np.einsum("ij,ij->i", turn[i], turn[j]) < -0.6), len(a)) > area[a]
    ridge = np.zeros(len(face), bool)
    ridge[rows] = ~(on | on[np.searchsorted(pairs, b * count + a)])[back]
    return ridge
