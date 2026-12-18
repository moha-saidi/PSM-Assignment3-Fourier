"""Library of mechanical part outlines (closed contours, in millimetres, centred on 0).

Each function returns a list of complex numbers x + iy, ordered along the outline.
"""
import cmath
import math


def _check_int(v, name, lo):
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise ValueError(f"{name} must be an integer >= {lo}")


def gear(teeth=12, radius=40.0, depth=6.0, n=720):
    """Spur gear profile: trapezoidal teeth around a circle."""
    _check_int(teeth, "teeth", 3)
    _check_int(n, "n", 16)
    pts = []
    for k in range(n):
        a = 2 * math.pi * k / n
        phase = (a * teeth / (2 * math.pi)) % 1.0          # position inside one tooth period
        if phase < 0.15:
            h = phase / 0.15                                 # rising flank
        elif phase < 0.45:
            h = 1.0                                          # tooth top
        elif phase < 0.60:
            h = 1 - (phase - 0.45) / 0.15                    # falling flank
        else:
            h = 0.0                                          # root
        pts.append(cmath.rect(radius - depth + depth * h, a))
    return pts


def hex_nut(across_flats=30.0):
    """Hexagonal nut seen from above (outer outline)."""
    if not isinstance(across_flats, (int, float)) or across_flats <= 0:
        raise ValueError("across_flats must be positive")
    r = across_flats / math.sqrt(3)
    return [cmath.rect(r, math.pi / 6 + k * math.pi / 3) for k in range(6)]


def naca_airfoil(code="2412", chord=100.0, n=200):
    """NACA 4-digit airfoil (e.g. '2412'): upper surface from trailing edge to
    leading edge, then lower surface back to the trailing edge."""
    if not (isinstance(code, str) and len(code) == 4 and code.isdigit()):
        raise ValueError("code must be 4 digits, e.g. '2412'")
    _check_int(n, "n", 10)
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    upper, lower = [], []
    for k in range(n + 1):
        x = (1 - math.cos(math.pi * k / n)) / 2               # cosine spacing
        yt = 5 * t * (0.2969 * math.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                      + 0.2843 * x ** 3 - 0.1036 * x ** 4)
        if m == 0 or p == 0:
            yc, dy = 0.0, 0.0
        elif x < p:
            yc, dy = m / p ** 2 * (2 * p * x - x * x), 2 * m / p ** 2 * (p - x)
        else:
            yc = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x * x)
            dy = 2 * m / (1 - p) ** 2 * (p - x)
        th = math.atan(dy)
        upper.append(complex(x - yt * math.sin(th), yc + yt * math.cos(th)))
        lower.append(complex(x + yt * math.sin(th), yc - yt * math.cos(th)))
    pts = upper[::-1] + lower[1:-1]
    return [(z - 0.5) * chord for z in pts]


def bolt(length=60.0, diameter=12.0, thread_pitch=2.0):
    """Side view of a hex-head bolt with a threaded shank (saw-tooth thread)."""
    if not all(isinstance(v, (int, float)) and v > 0 for v in (length, diameter, thread_pitch)):
        raise ValueError("dimensions must be positive")
    r, head_w, head_h = diameter / 2, diameter * 0.9, diameter * 0.7
    pts = [complex(-head_h, -head_w), complex(0, -head_w), complex(0, -r)]
    x = 0.0
    while x + thread_pitch <= length:                      # lower thread
        pts += [complex(x + thread_pitch / 2, -r * 0.85), complex(x + thread_pitch, -r)]
        x += thread_pitch
    pts += [complex(length, -r), complex(length, r)]
    while x > 0:                                            # upper thread, back
        pts += [complex(x - thread_pitch / 2, r * 0.85), complex(x - thread_pitch, r)]
        x -= thread_pitch
    pts += [complex(0, r), complex(0, head_w), complex(-head_h, head_w)]
    centre = complex((length - head_h) / 2, 0)
    return [z - centre for z in pts]


PARTS = {
    "Spur gear (12 teeth)": lambda: gear(12),
    "Hex nut M20": lambda: hex_nut(30),
    "NACA 2412 airfoil": lambda: naca_airfoil("2412"),
    "Hex bolt M12": lambda: bolt(),
}
