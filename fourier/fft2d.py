"""2D FFT and FFT-based 2D convolution (built on the 1D FFT of fft.py)."""
from .fft import fft, ifft, next_power_of_two


def _check_matrix(m):
    """Validate a non-empty rectangular matrix (list of lists of numbers)."""
    if not isinstance(m, list) or not m or not all(isinstance(r, list) and r for r in m):
        raise ValueError("matrix must be a non-empty list of non-empty lists")
    w = len(m[0])
    if any(len(r) != w for r in m):
        raise ValueError("matrix rows must all have the same length")
    return len(m), w


def _pad(m, h, w):
    return [list(r) + [0] * (w - len(r)) for r in m] + [[0] * w for _ in range(h - len(m))]


def fft2(m):
    """2D FFT: FFT of every row, then of every column. Pads to powers of two."""
    h, w = _check_matrix(m)
    H, W = next_power_of_two(h), next_power_of_two(w)
    rows = [fft(r) for r in _pad(m, H, W)]
    cols = [fft([rows[i][j] for i in range(H)]) for j in range(W)]
    return [[cols[j][i] for j in range(W)] for i in range(H)]


def ifft2(m):
    """Inverse 2D FFT (size must already be powers of two, as returned by fft2)."""
    h, w = _check_matrix(m)
    rows = [ifft(r) for r in m]
    cols = [ifft([rows[i][j] for i in range(h)]) for j in range(w)]
    return [[cols[j][i] for j in range(w)] for i in range(h)]


def convolve2d_direct(a, k):
    """Reference 'full' 2D convolution in O(N^2 * K^2)."""
    ha, wa = _check_matrix(a)
    hk, wk = _check_matrix(k)
    out = [[0.0] * (wa + wk - 1) for _ in range(ha + hk - 1)]
    for i in range(ha):
        for j in range(wa):
            for u in range(hk):
                for v in range(wk):
                    out[i + u][j + v] += a[i][j] * k[u][v]
    return out


def convolve2d_fft(a, k):
    """'Full' 2D convolution through the convolution theorem: conv = IFFT(FFT(a) * FFT(k)).

    Cost O(N^2 log N) instead of O(N^2 K^2): this is where the speed-up comes from.
    """
    ha, wa = _check_matrix(a)
    hk, wk = _check_matrix(k)
    H, W = next_power_of_two(ha + hk - 1), next_power_of_two(wa + wk - 1)
    fa, fk = fft2(_pad(a, H, W)), fft2(_pad(k, H, W))
    prod = ifft2([[x * y for x, y in zip(ra, rk)] for ra, rk in zip(fa, fk)])
    return [[prod[i][j].real for j in range(wa + wk - 1)] for i in range(ha + hk - 1)]
