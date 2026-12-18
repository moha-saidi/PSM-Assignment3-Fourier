import math, pytest
from fourier.parts import gear, hex_nut, naca_airfoil, bolt, PARTS
from fourier.contour import binarize, trace_contour, tolerance
from fourier.epicycles import resample, compute_vectors
from fourier.machine import machine_sound, amplitude_at, diagnose, COMPONENTS
from fourier.thermal import thermal_image, iron_color, hottest_point


def test_parts_shapes():
    for make in PARTS.values():
        pts = make()
        assert len(pts) >= 6
    g = gear(8, 40, 6, 64)
    assert max(abs(z) for z in g) == pytest.approx(40) and min(abs(z) for z in g) == pytest.approx(34)
    assert len(hex_nut(30)) == 6
    sym = naca_airfoil("0012", 100, 20)
    assert max(z.imag for z in sym) == pytest.approx(-min(z.imag for z in sym))
    assert abs(sum(bolt()) / len(bolt())) < 30


@pytest.mark.parametrize("call", [lambda: gear(2), lambda: gear(8, n=4), lambda: hex_nut(0),
                                  lambda: naca_airfoil("24"), lambda: naca_airfoil("2412", n=2),
                                  lambda: bolt(-1)])
def test_parts_invalid(call):
    with pytest.raises(ValueError):
        call()


def test_trace_square_border():
    img = [[255] * 8 for _ in range(8)]
    for i in range(2, 6):
        for j in range(2, 6):
            img[i][j] = 0
    border = trace_contour(binarize(img))
    assert len(border) == 12 and border[0] == complex(2, 2)
    assert all(z.real in (2, 5) or z.imag in (2, 5) for z in border)


def test_trace_single_pixel_and_errors():
    assert trace_contour([[0, 0], [0, 1]]) == [complex(1, 1)]
    with pytest.raises(ValueError):
        trace_contour([[0, 0]])
    with pytest.raises(ValueError):
        binarize([])


def test_tolerance_decreases_with_more_vectors():
    pts = resample(gear(12), 256)
    vec = compute_vectors(pts)
    few, _ = tolerance(vec, pts, 5)
    many, mean = tolerance(vec, pts, 256)
    assert many < 1e-6 < few and mean <= many
    with pytest.raises(ValueError):
        tolerance(vec, [], 3)


def test_machine_diagnosis():
    rate = 8000
    assert diagnose(machine_sound("Healthy", 0.3, seed=1), rate)[0].startswith("OK")
    assert "bearing" in diagnose(machine_sound("Bearing defect", 0.3, seed=1), rate)[0]
    assert "unbalance" in diagnose(machine_sound("Unbalance", 0.3, seed=1), rate)[0]
    a = amplitude_at(machine_sound("Healthy", 0, seed=1), rate, COMPONENTS["Fan blade pass (3 blades)"])
    assert a == pytest.approx(0.3, rel=0.3)
    with pytest.raises(ValueError):
        machine_sound("Broken")
    with pytest.raises(ValueError):
        machine_sound("Healthy", -1)


def test_thermal():
    img = thermal_image(32, (10, 20), seed=2)
    i, j, v = hottest_point(img)
    assert abs(i - 10) <= 3 and abs(j - 20) <= 3 and v > 150
    assert iron_color(0) != iron_color(255) and iron_color(300) == iron_color(255)
    with pytest.raises(ValueError):
        thermal_image(4)
    with pytest.raises(ValueError):
        hottest_point([])
