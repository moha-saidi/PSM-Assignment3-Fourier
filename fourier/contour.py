"""Contour extraction from a black-on-white image, and reconstruction tolerance."""
from .epicycles import tip_positions


def binarize(gray, threshold=128):
    """Gray image (lists of 0..255) -> 1 where the pixel is dark (the drawing), else 0."""
    if not isinstance(gray, list) or not gray or not all(isinstance(r, list) and r for r in gray):
        raise ValueError("image must be a non-empty list of rows")
    return [[1 if v < threshold else 0 for v in row] for row in gray]


_DIRS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]  # clockwise


def trace_contour(mask):
    """Moore-neighbour tracing: follows the outer border of the first dark shape found
    (scanning rows top to bottom). Returns the border pixels as complex (col + i*row)."""
    h, w = len(mask), len(mask[0])
    start = next(((i, j) for i in range(h) for j in range(w) if mask[i][j]), None)
    if start is None:
        raise ValueError("no dark pixel found: the image must contain a black contour")

    def dark(i, j):
        return 0 <= i < h and 0 <= j < w and mask[i][j] == 1

    out, cur, back = [start], start, 6          # we arrived from the west
    for _ in range(4 * h * w):
        for s in range(8):
            d = (back + 1 + s) % 8
            ni, nj = cur[0] + _DIRS[d][0], cur[1] + _DIRS[d][1]
            if dark(ni, nj):
                back = (d + 4) % 8
                cur = (ni, nj)
                break
        else:
            break                               # isolated pixel
        if cur == start:
            break
        out.append(cur)
    return [complex(j, i) for i, j in out]


def tolerance(vectors, points, count):
    """Max and mean distance between the original points and their reconstruction
    with the `count` largest vectors (same units as the points, e.g. mm)."""
    n = len(points)
    if n == 0:
        raise ValueError("no points")
    errs = [abs(tip_positions(vectors, k / n, count)[-1] - points[k]) for k in range(n)]
    return max(errs), sum(errs) / n
