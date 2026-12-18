import wave, pytest
from fourier.audio_io import write_wav, read_wav


def test_roundtrip(tmp_path):
    p = tmp_path / "a.wav"
    write_wav(p, [0.0, 0.5, -0.5, 2.0], 8000)
    s, r = read_wav(p)
    assert r == 8000 and len(s) == 4 and abs(s[1] - 0.5) < 1e-3 and s[3] > 0.99


def test_stereo_takes_first_channel(tmp_path):
    p = tmp_path / "s.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(100)
        w.writeframes(b"\x00\x40\x00\x00" * 3)
    s, _ = read_wav(p)
    assert len(s) == 3 and abs(s[0] - 0.5) < 1e-3


def test_errors(tmp_path):
    with pytest.raises(ValueError):
        write_wav(tmp_path / "x.wav", [], 8000)
    with pytest.raises(ValueError):
        write_wav(tmp_path / "x.wav", [0.1], 0)
    bad = tmp_path / "bad.wav"
    bad.write_text("not a wav")
    with pytest.raises(ValueError):
        read_wav(bad)
    p8 = tmp_path / "8.wav"
    with wave.open(str(p8), "wb") as w:
        w.setnchannels(1); w.setsampwidth(1); w.setframerate(100); w.writeframes(b"\x80")
    with pytest.raises(ValueError):
        read_wav(p8)
    empty = tmp_path / "e.wav"
    with wave.open(str(empty), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(100)
    with pytest.raises(ValueError):
        read_wav(empty)
