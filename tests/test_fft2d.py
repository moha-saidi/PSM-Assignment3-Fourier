import random, pytest
from fourier.fft2d import fft2, ifft2, convolve2d_direct, convolve2d_fft


def test_fft2_roundtrip():
    random.seed(3)
    m = [[random.random() for _ in range(8)] for _ in range(4)]
    back = ifft2(fft2(m))
    assert all(abs(back[i][j] - m[i][j]) < 1e-9 for i in range(4) for j in range(8))


def test_fft2_pads():
    assert len(fft2([[1, 2, 3]])[0]) == 4


def test_convolution_matches_direct():
    random.seed(4)
    a = [[random.randint(0, 9) for _ in range(7)] for _ in range(5)]
    k = [[random.randint(-2, 2) for _ in range(3)] for _ in range(3)]
    d, f = convolve2d_direct(a, k), convolve2d_fft(a, k)
    assert len(d) == len(f) == 7 and len(f[0]) == 9
    assert all(abs(d[i][j] - f[i][j]) < 1e-6 for i in range(7) for j in range(9))


@pytest.mark.parametrize("bad", [[], [[]], "x", [[1, 2], [3]]])
def test_invalid_matrix(bad):
    with pytest.raises(ValueError):
        fft2(bad)
