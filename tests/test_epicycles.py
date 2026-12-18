import cmath, math, pytest
from fourier.epicycles import resample, compute_vectors, tip_positions

SQUARE = [0, 1, 1 + 1j, 1j]


def test_resample_length_and_start():
    r = resample(SQUARE, 8)
    assert len(r) == 8 and r[0] == 0 and abs(r[2] - 1) < 1e-12


def test_resample_handles_duplicate_points():
    assert len(resample([0, 0, 1, 1j], 4)) == 4


@pytest.mark.parametrize("pts,n", [([0, 1], 1), ([0, 1], True), ([0], 4), ([1, 1], 4)])
def test_resample_invalid(pts, n):
    with pytest.raises(ValueError):
        resample(pts, n)


def test_reconstruction_with_all_vectors():
    pts = resample(SQUARE, 64)
    vec = compute_vectors(pts)
    for k in (0, 5, 17, 40):
        assert abs(tip_positions(vec, k / 64)[-1] - pts[k]) < 1e-9


def test_circle_has_one_main_vector():
    pts = [cmath.exp(2j * math.pi * k / 32) for k in range(32)]
    vec = compute_vectors(pts)
    assert vec[0][0] == 1 and abs(abs(vec[0][1]) - 1) < 1e-9


def test_vectors_need_power_of_two():
    with pytest.raises(ValueError):
        compute_vectors([0, 1, 2])


def test_count_limits_vectors():
    vec = compute_vectors(resample(SQUARE, 16))
    assert len(tip_positions(vec, 0.3, count=3)) == 3
    assert len(tip_positions(vec, 0.3, count=0)) == 1


@pytest.mark.parametrize("t", [float("nan"), "a", True])
def test_bad_time(t):
    with pytest.raises(ValueError):
        tip_positions([(0, 1)], t)
