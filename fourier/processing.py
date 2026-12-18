"""Practical signal tasks using the FFT framework: denoising, source separation, image compression."""
import math
from .fft import fft, ifft, next_power_of_two, _validate
from .fft2d import fft2, ifft2, _check_matrix


def _check_ratio(r, name):
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not 0 <= r <= 1:
        raise ValueError(f"{name} must be a number between 0 and 1")


def magnitude_spectrum(signal):
    """|FFT| of the first half (positive frequencies)."""
    spec = fft(signal)
    return [abs(c) for c in spec[:len(spec) // 2]]


def denoise(signal, threshold=0.1):
    """Spectral thresholding: remove every frequency whose amplitude is below
    `threshold` x (largest amplitude). White noise is spread thin over all
    frequencies, the useful sound is concentrated in a few strong peaks."""
    x = [v.real for v in _validate(signal)]
    _check_ratio(threshold, "threshold")
    spec = fft(x)
    peak = max(abs(c) for c in spec)
    clean = [c if abs(c) >= threshold * peak else 0j for c in spec]
    return [v.real for v in ifft(clean)[:len(x)]]


def find_sources(signal, rate, count=3, min_gap_hz=40):
    """Find the `count` dominant frequencies (Hz) of a mixture: one per sound source."""
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate <= 0:
        raise ValueError("rate must be a positive number")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    mag = magnitude_spectrum(signal)
    n = 2 * len(mag)
    order = sorted(range(1, len(mag)), key=lambda k: -mag[k])
    found = []
    for k in order:
        f = k * rate / n
        if all(abs(f - g) >= min_gap_hz for g in found):
            found.append(f)
        if len(found) == count:
            break
    return sorted(found)


def isolate_band(signal, rate, center_hz, width_hz=30):
    """Keep only the frequencies within center ± width (band-pass in the Fourier domain)."""
    x = [v.real for v in _validate(signal)]
    if width_hz <= 0:
        raise ValueError("width_hz must be positive")
    spec = fft(x)
    n = len(spec)
    out = []
    for k, c in enumerate(spec):
        f = (k if k <= n // 2 else n - k) * rate / n
        out.append(c if abs(f - center_hz) <= width_hz else 0j)
    return [v.real for v in ifft(out)[:len(x)]]


def separate_sources(signal, rate, count=3):
    """Cocktail party (frequency version): find each source's frequency and isolate it."""
    return [(f, isolate_band(signal, rate, f)) for f in find_sources(signal, rate, count)]


def compress_image(img, keep=0.1):
    """Keep only the `keep` fraction of strongest 2D-FFT coefficients, drop the rest.
    Returns (reconstructed image, number of kept coefficients)."""
    h, w = _check_matrix(img)
    _check_ratio(keep, "keep")
    spec = fft2(img)
    mags = sorted((abs(c) for row in spec for c in row), reverse=True)
    n_keep = max(1, int(keep * len(mags)))
    cut = mags[n_keep - 1]
    kept = [[c if abs(c) >= cut else 0j for c in row] for row in spec]
    rec = ifft2(kept)
    return [[min(255.0, max(0.0, rec[i][j].real)) for j in range(w)] for i in range(h)], n_keep


def mse(a, b):
    """Mean squared error between two equal-size images."""
    h, w = _check_matrix(a)
    if _check_matrix(b) != (h, w):
        raise ValueError("images must have the same size")
    return sum((a[i][j] - b[i][j]) ** 2 for i in range(h) for j in range(w)) / (h * w)


def tone(freq, rate, n, amp=1.0):
    """A pure sine wave (helper for demos and tests)."""
    return [amp * math.sin(2 * math.pi * freq * i / rate) for i in range(n)]


def demo_image(size=64):
    """Synthetic test image: gradient, a bright square, a dark disc, some stripes."""
    img = []
    for i in range(size):
        row = []
        for j in range(size):
            v = 40 + 2 * j
            if 10 <= i < 30 and 10 <= j < 30:
                v = 230
            if (i - 44) ** 2 + (j - 40) ** 2 < 120:
                v = 20
            if 50 <= i < 60 and (j // 3) % 2:
                v = 200
            row.append(min(255, v))
        img.append(row)
    return img
