"""Discrete Fourier Transform: naive DFT, Cooley-Tukey FFT, inverse FFT.

All functions validate their input and raise ValueError/TypeError
instead of crashing on bad data.
"""
import cmath
import math
from numbers import Number


def _validate(signal):
    """Check that `signal` is a non-empty sequence of numbers; return it as a list of complex."""
    if isinstance(signal, (str, bytes)) or not hasattr(signal, "__iter__"):
        raise TypeError("signal must be a sequence of numbers")
    values = list(signal)
    if not values:
        raise ValueError("signal must not be empty")
    for v in values:
        if isinstance(v, bool) or not isinstance(v, Number):
            raise TypeError(f"invalid value in signal: {v!r}")
        if isinstance(v, complex):
            if not (math.isfinite(v.real) and math.isfinite(v.imag)):
                raise ValueError("signal values must be finite")
        elif not math.isfinite(v):
            raise ValueError("signal values must be finite")
    return [complex(v) for v in values]


def next_power_of_two(n):
    """Return the smallest power of two >= n (n must be a positive int)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    p = 1
    while p < n:
        p <<= 1
    return p


def dft(signal):
    """Naive O(n^2) DFT, used as a reference to test the FFT."""
    x = _validate(signal)
    n = len(x)
    return [sum(x[k] * cmath.exp(-2j * math.pi * k * f / n) for k in range(n))
            for f in range(n)]


def _fft_rec(x, sign):
    """Recursive radix-2 Cooley-Tukey. len(x) must be a power of two."""
    n = len(x)
    if n == 1:
        return x[:]
    even = _fft_rec(x[0::2], sign)
    odd = _fft_rec(x[1::2], sign)
    out = [0j] * n
    for k in range(n // 2):
        t = cmath.exp(sign * 2j * math.pi * k / n) * odd[k]
        out[k] = even[k] + t
        out[k + n // 2] = even[k] - t
    return out


def fft(signal):
    """FFT in O(n log n). Zero-pads the signal to the next power of two."""
    x = _validate(signal)
    x += [0j] * (next_power_of_two(len(x)) - len(x))
    return _fft_rec(x, -1)


def ifft(spectrum):
    """Inverse FFT. Zero-pads to the next power of two, divides by n."""
    x = _validate(spectrum)
    x += [0j] * (next_power_of_two(len(x)) - len(x))
    n = len(x)
    return [v / n for v in _fft_rec(x, +1)]


def multiply_polynomials(a, b):
    """Multiply two polynomials given by coefficients (lowest degree first) in O(n log n)."""
    pa, pb = _validate(a), _validate(b)
    size = next_power_of_two(len(pa) + len(pb) - 1)
    fa = fft(pa + [0j] * (size - len(pa)))
    fb = fft(pb + [0j] * (size - len(pb)))
    prod = ifft([u * v for u, v in zip(fa, fb)])
    result = prod[:len(pa) + len(pb) - 1]
    real = all(isinstance(v, (int, float)) for v in list(a) + list(b))
    if real:
        return [round(v.real, 9) for v in result]
    return result
