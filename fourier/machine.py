"""Machine 'stethoscope': synthetic machine sounds and an FFT-based diagnosis.

Component frequencies of the demo machine (an electric motor driving a 3-blade fan
through a ball bearing). Frequencies are scaled up so they are audible.
"""
import math
import random
from .fft import fft, _validate

COMPONENTS = {
    "Motor shaft (1x)": 120.0,
    "Motor 2nd harmonic (2x)": 240.0,
    "Fan blade pass (3 blades)": 360.0,
    "Bearing outer-race defect": 437.0,
}
CONDITIONS = ("Healthy", "Bearing defect", "Unbalance")


def machine_sound(condition="Healthy", noise=0.3, rate=8000, n=8192, seed=None):
    """Sound of the demo machine in a noisy workshop."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    if not isinstance(noise, (int, float)) or noise < 0:
        raise ValueError("noise must be >= 0")
    rng = random.Random(seed)
    amps = {"Motor shaft (1x)": 0.5, "Motor 2nd harmonic (2x)": 0.15,
            "Fan blade pass (3 blades)": 0.3, "Bearing outer-race defect": 0.0}
    if condition == "Bearing defect":
        amps["Bearing outer-race defect"] = 0.35
    if condition == "Unbalance":
        amps["Motor shaft (1x)"] = 1.6
    out = []
    for i in range(n):
        t = i / rate
        s = sum(a * math.sin(2 * math.pi * COMPONENTS[c] * t) for c, a in amps.items())
        out.append(s + rng.gauss(0, noise))
    return out


def amplitude_at(signal, rate, freq, width=4.0):
    """Amplitude of the sine at `freq` (Hz): 2|X_k|/N, max over bins within ±width Hz."""
    x = _validate(signal)
    spec = fft(x)
    n = len(spec)
    best = 0.0
    for k in range(n // 2):
        if abs(k * rate / n - freq) <= width:
            best = max(best, 2 * abs(spec[k]) / len(x))
    return best


def diagnose(signal, rate):
    """Return (status, details) where details maps each component to its amplitude."""
    amps = {c: amplitude_at(signal, rate, f) for c, f in COMPONENTS.items()}
    if amps["Bearing outer-race defect"] > 0.1:
        return "ALERT: bearing defect detected", amps
    if amps["Motor shaft (1x)"] > 3 * max(amps["Fan blade pass (3 blades)"], 1e-9):
        return "ALERT: shaft unbalance detected", amps
    return "OK: machine healthy", amps
