import cmath, math, random
import pytest
from fourier import fft, ifft, dft, multiply_polynomials, next_power_of_two


def close(a, b, eps=1e-9):
    return len(a) == len(b) and all(abs(x - y) < eps for x, y in zip(a, b))


def naive_mul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r


@pytest.mark.parametrize("n,expected", [(1, 1), (2, 2), (3, 4), (8, 8), (9, 16)])
def test_next_power_of_two(n, expected):
    assert next_power_of_two(n) == expected


@pytest.mark.parametrize("bad", [0, -3, 2.5, True, "4"])
def test_next_power_of_two_invalid(bad):
    with pytest.raises(ValueError):
        next_power_of_two(bad)


def test_fft_matches_dft():
    random.seed(0)
    for n in (1, 2, 4, 16, 64):
        x = [complex(random.random(), random.random()) for _ in range(n)]
        assert close(fft(x), dft(x))


def test_fft_impulse_and_constant():
    assert close(fft([1, 0, 0, 0]), [1, 1, 1, 1])
    assert close(fft([1, 1, 1, 1]), [4, 0, 0, 0])


def test_fft_pads_to_power_of_two():
    assert len(fft([1, 2, 3])) == 4


def test_ifft_inverts_fft():
    random.seed(1)
    x = [random.uniform(-5, 5) for _ in range(32)]
    assert close(ifft(fft(x)), x)


def test_polynomial_multiplication():
    assert multiply_polynomials([1, 1], [1, 1]) == [1, 2, 1]
    random.seed(2)
    for _ in range(20):
        a = [random.randint(-9, 9) for _ in range(random.randint(1, 30))]
        b = [random.randint(-9, 9) for _ in range(random.randint(1, 30))]
        assert multiply_polynomials(a, b) == naive_mul(a, b)


def test_polynomial_multiplication_complex():
    assert close(multiply_polynomials([1j], [1j]), [-1])


@pytest.mark.parametrize("bad,err", [
    ([], ValueError), ("abc", TypeError), (5, TypeError),
    ([1, "x"], TypeError), ([True], TypeError),
    ([float("nan")], ValueError), ([complex(float("inf"), 0)], ValueError),
])
def test_invalid_input(bad, err):
    for f in (fft, ifft, dft):
        with pytest.raises(err):
            f(bad)
