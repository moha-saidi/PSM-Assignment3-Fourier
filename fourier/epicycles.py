"""Fourier epicycles: turn a closed contour into rotating vectors (circles)."""
import cmath
import math
from .fft import fft, _validate


def resample(points, n):
    """Resample a closed contour (list of complex) into n points evenly spaced along its length."""
    pts = _validate(points)
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError("n must be an integer >= 2")
    if len(pts) < 2:
        raise ValueError("contour needs at least 2 points")
    loop = pts + [pts[0]]
    seg = [abs(loop[i + 1] - loop[i]) for i in range(len(pts))]
    total = sum(seg)
    if total == 0:
        raise ValueError("contour has zero length")
    out, i, acc = [], 0, 0.0
    for k in range(n):
        target = total * k / n
        while acc + seg[i] < target:
            acc += seg[i]
            i += 1
        t = 0.0 if seg[i] == 0 else (target - acc) / seg[i]
        out.append(loop[i] + t * (loop[i + 1] - loop[i]))
    return out


def compute_vectors(points):
    """Return the rotating vectors [(frequency, coefficient)], sorted by decreasing radius.

    points must have a power-of-two length (use resample first).
    """
    pts = _validate(points)
    n = len(pts)
    if n & (n - 1):
        raise ValueError("number of points must be a power of two")
    spectrum = fft(pts)
    vectors = []
    for k, c in enumerate(spectrum):
        freq = k if k <= n // 2 else k - n
        vectors.append((freq, c / n))
    vectors.sort(key=lambda v: -abs(v[1]))
    return vectors


def tip_positions(vectors, t, count=None):
    """Positions of the chained vector tips at time t in [0, 1). Last one is the drawn point."""
    if not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t):
        raise ValueError("t must be a finite number")
    use = vectors if count is None else vectors[:max(1, int(count))]
    pos, out = 0j, []
    for freq, coef in use:
        pos += coef * cmath.exp(2j * math.pi * freq * t)
        out.append(pos)
    return out
