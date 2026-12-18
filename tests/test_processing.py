import random, pytest
from fourier.processing import (denoise, find_sources, isolate_band, separate_sources,
                                compress_image, mse, tone, magnitude_spectrum, demo_image)

RATE, N = 2048, 2048


def err(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)


def test_denoise_reduces_error():
    random.seed(5)
    clean = tone(50, RATE, N)
    noisy = [c + random.gauss(0, 0.5) for c in clean]
    assert err(denoise(noisy, 0.2), clean) < err(noisy, clean) / 5


def test_denoise_zero_threshold_keeps_signal():
    s = tone(10, RATE, 64)
    assert err(denoise(s, 0), s) < 1e-12


def test_find_and_separate_sources():
    mix = [a + b + c for a, b, c in zip(tone(200, RATE, N), tone(440, RATE, N, 0.7),
                                         tone(800, RATE, N, 0.5))]
    assert [round(f) for f in find_sources(mix, RATE, 3)] == [200, 440, 800]
    parts = separate_sources(mix, RATE, 3)
    assert err(parts[1][1], tone(440, RATE, N, 0.7)) < 1e-6


def test_find_sources_respects_gap():
    s = [a + b for a, b in zip(tone(100, RATE, N), tone(110, RATE, N, 0.9))]
    found = find_sources(s, RATE, 2, min_gap_hz=50)
    assert round(found[0]) == 100 and abs(found[1] - 100) >= 50


def test_isolate_band_removes_other_tone():
    mix = [a + b for a, b in zip(tone(100, RATE, N), tone(600, RATE, N))]
    assert err(isolate_band(mix, RATE, 100), tone(100, RATE, N)) < 1e-6


def test_compression_quality_increases_with_keep():
    img = [[(i * 7 + j * 3) % 64 + (100 if 4 < i < 10 else 0) for j in range(16)] for i in range(16)]
    low, n1 = compress_image(img, 0.02)
    high, n2 = compress_image(img, 0.5)
    assert n1 < n2 and mse(img, high) < mse(img, low)
    full, _ = compress_image(img, 1)
    assert mse(img, full) < 1e-9


def test_magnitude_spectrum_peak():
    mag = magnitude_spectrum(tone(5, 64, 64))
    assert max(range(len(mag)), key=lambda k: mag[k]) == 5


@pytest.mark.parametrize("call", [
    lambda: denoise([1, 2], 2), lambda: denoise([1, 2], True),
    lambda: find_sources([1, 2], 0), lambda: find_sources([1, 2], 10, 0),
    lambda: isolate_band([1, 2], 10, 5, 0), lambda: compress_image([[1]], -1),
    lambda: mse([[1]], [[1, 2]]),
])
def test_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()


def test_demo_image():
    img = demo_image(64)
    assert len(img) == 64 and all(0 <= v <= 255 for r in img for v in r)
