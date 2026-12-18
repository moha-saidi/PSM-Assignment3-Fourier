"""Synthetic thermal camera image of the motor, colour map and hot-spot finder."""
import math
import random


def thermal_image(size=64, hotspot=(20, 40), seed=None):
    """Gray-level 'temperature' image (0..255): warm motor body + a hot spot + sensor noise."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 8:
        raise ValueError("size must be an integer >= 8")
    rng = random.Random(seed)
    hi, hj = hotspot
    img = []
    for i in range(size):
        row = []
        for j in range(size):
            v = 40.0
            if size * 0.2 < i < size * 0.8 and size * 0.15 < j < size * 0.85:
                v = 110.0                                            # motor housing
            v += 140 * math.exp(-((i - hi) ** 2 + (j - hj) ** 2) / (2 * (size / 16) ** 2))
            v += rng.gauss(0, 12)                                    # sensor noise
            row.append(min(255.0, max(0.0, v)))
        img.append(row)
    return img


def iron_color(v):
    """Thermal 'iron' palette: 0 -> black/blue, 128 -> red, 255 -> yellow/white. Returns '#rrggbb'."""
    v = min(255.0, max(0.0, float(v))) / 255
    r = min(1.0, 2 * v)
    g = max(0.0, min(1.0, 2 * v - 0.7))
    b = max(0.0, 0.6 - 2 * v) + max(0.0, 4 * v - 3.2)
    return "#%02x%02x%02x" % (int(255 * r), int(255 * g), int(255 * min(1.0, b)))


def hottest_point(img):
    """(row, col, value) of the maximum of the image."""
    if not img or not img[0]:
        raise ValueError("empty image")
    return max(((i, j, v) for i, row in enumerate(img) for j, v in enumerate(row)), key=lambda t: t[2])
