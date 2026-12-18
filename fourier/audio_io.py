"""Read/write mono 16-bit WAV files (standard library only)."""
import struct
import wave


def write_wav(path, samples, rate):
    """Write samples (floats, roughly in [-1, 1]) as a 16-bit mono WAV. Values are clipped."""
    if not samples:
        raise ValueError("no samples to write")
    if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
        raise ValueError("rate must be a positive integer")
    data = b"".join(struct.pack("<h", int(max(-1.0, min(1.0, s)) * 32767)) for s in samples)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data)


def read_wav(path, max_samples=1 << 15):
    """Read a 16-bit WAV (mono, or first channel of stereo). Returns (samples in [-1,1], rate)."""
    try:
        w = wave.open(str(path), "rb")
    except (wave.Error, EOFError, OSError) as err:
        raise ValueError(f"cannot read WAV file: {err}") from err
    with w:
        if w.getsampwidth() != 2:
            raise ValueError("only 16-bit WAV files are supported")
        ch, rate = w.getnchannels(), w.getframerate()
        raw = w.readframes(min(w.getnframes(), max_samples))
    vals = struct.unpack("<" + "h" * (len(raw) // 2), raw)
    samples = [v / 32768 for v in vals[::ch]]
    if not samples:
        raise ValueError("WAV file is empty")
    return samples, rate
