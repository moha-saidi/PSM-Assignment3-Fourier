"""Signal-processing app (Tkinter): 4 tabs using the home-made FFT framework.

1. Noise removal   2. Cocktail party   3. Image compression   4. 2D convolution
The UI only calls functions of the `fourier` package (business logic).
"""
import os
import random
import tempfile
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from fourier.audio_io import read_wav, write_wav
from fourier.fft2d import convolve2d_direct, convolve2d_fft
from fourier.processing import (compress_image, denoise, magnitude_spectrum, mse,
                                separate_sources, tone, demo_image)

RATE = 8000
N = 8192  # about 1 second of sound


# ---------- small drawing helpers ----------
def plot(canvas, values, color="#1a4", title=""):
    """Draw a list of numbers as a line plot on a canvas."""
    canvas.delete("all")
    w, h = int(canvas["width"]), int(canvas["height"])
    canvas.create_text(6, 4, anchor="nw", text=title, fill="#333")
    if not values:
        return
    step = max(1, len(values) // w)
    pts = values[::step]
    lo, hi = min(pts), max(pts)
    span = (hi - lo) or 1
    coords = []
    for i, v in enumerate(pts):
        coords += [i * w / len(pts), h - 5 - (v - lo) / span * (h - 25)]
    if len(coords) >= 4:
        canvas.create_line(*coords, fill=color)


def show_gray(label, img, scale=3):
    """Display a gray image (list of lists 0..255) in a Label."""
    h, w = len(img), len(img[0])
    photo = tk.PhotoImage(width=w * scale, height=h * scale)
    rows = []
    for row in img:
        line = "{" + " ".join("#%02x%02x%02x" % ((int(v),) * 3) for v in row for _ in range(scale)) + "}"
        rows += [line] * scale
    photo.put(" ".join(rows))
    label.configure(image=photo)
    label.image = photo


def play(samples):
    """Play a sound on Windows (winsound); silently does nothing elsewhere."""
    try:
        import winsound
    except ImportError:
        return
    path = os.path.join(tempfile.gettempdir(), "psm_play.wav")
    peak = max(1e-9, max(abs(s) for s in samples))
    write_wav(path, [s / peak * 0.9 for s in samples], RATE)
    winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)


# ---------- tabs ----------
class NoiseTab(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, padding=8)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Generate noisy sound", command=self.generate).pack(side="left")
        ttk.Button(bar, text="Load WAV…", command=self.load).pack(side="left", padx=4)
        ttk.Label(bar, text="Noise level").pack(side="left", padx=(12, 2))
        self.noise = tk.Scale(bar, from_=0, to=100, orient="horizontal", length=120)
        self.noise.set(50)
        self.noise.pack(side="left")
        ttk.Label(bar, text="Threshold %").pack(side="left", padx=(12, 2))
        self.th = tk.Scale(bar, from_=0, to=100, orient="horizontal", length=120)
        self.th.set(15)
        self.th.pack(side="left")
        ttk.Button(bar, text="Remove noise", command=self.clean).pack(side="left", padx=8)
        ttk.Button(bar, text="▶ noisy", command=lambda: play(self.noisy)).pack(side="left")
        ttk.Button(bar, text="▶ cleaned", command=lambda: play(self.cleaned)).pack(side="left", padx=4)
        self.c1 = tk.Canvas(self, width=900, height=150, bg="white")
        self.c2 = tk.Canvas(self, width=900, height=150, bg="white")
        self.c3 = tk.Canvas(self, width=900, height=150, bg="white")
        for c in (self.c1, self.c2, self.c3):
            c.pack(pady=3)
        self.noisy, self.cleaned = [], []
        self.generate()

    def generate(self):
        lvl = self.noise.get() / 100
        melody = [a + b for a, b in zip(tone(440, RATE, N, 0.6), tone(660, RATE, N, 0.3))]
        self.noisy = [m + random.gauss(0, lvl) for m in melody]
        self.cleaned = []
        self.redraw()

    def load(self):
        path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
        if not path:
            return
        try:
            self.noisy, _ = read_wav(path, N)
        except ValueError as err:
            messagebox.showerror("Error", str(err))
            return
        self.cleaned = []
        self.redraw()

    def clean(self):
        self.cleaned = denoise(self.noisy, self.th.get() / 100)
        self.redraw()

    def redraw(self):
        plot(self.c1, self.noisy[:800], "#a22", "Noisy signal (zoom)")
        plot(self.c2, magnitude_spectrum(self.noisy)[:len(self.noisy) // 4], "#22a",
             "Spectrum |FFT| — strong peaks = sound, flat floor = noise")
        plot(self.c3, self.cleaned[:800], "#1a4", "Cleaned signal (zoom)")


class CocktailTab(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, padding=8)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Number of sources").pack(side="left")
        self.count = tk.Scale(bar, from_=1, to=5, orient="horizontal", length=100)
        self.count.set(3)
        self.count.pack(side="left")
        ttk.Button(bar, text="Generate party", command=self.generate).pack(side="left", padx=6)
        ttk.Button(bar, text="Separate", command=self.separate).pack(side="left")
        ttk.Button(bar, text="▶ mixture", command=lambda: play(self.mix)).pack(side="left", padx=6)
        self.btns = ttk.Frame(bar)
        self.btns.pack(side="left")
        self.canvases = [tk.Canvas(self, width=900, height=95, bg="white") for _ in range(6)]
        for c in self.canvases:
            c.pack(pady=2)
        self.mix = []
        self.generate()

    def generate(self):
        freqs = random.sample([220, 330, 440, 587, 784, 988, 1175], self.count.get())
        self.mix = [0.0] * N
        for f in freqs:
            amp = random.uniform(0.3, 1)
            self.mix = [m + t for m, t in zip(self.mix, tone(f, RATE, N, amp))]
        self.mix = [m + random.gauss(0, 0.2) for m in self.mix]
        for c in self.canvases:
            c.delete("all")
        for b in self.btns.winfo_children():
            b.destroy()
        plot(self.canvases[0], self.mix[:600], "#a22", "Mixture of all voices + noise")

    def separate(self):
        parts = separate_sources(self.mix, RATE, self.count.get())
        for b in self.btns.winfo_children():
            b.destroy()
        for i, (f, sig) in enumerate(parts):
            plot(self.canvases[i + 1], sig[:600], "#1a4", f"Source {i + 1}: {f:.0f} Hz")
            ttk.Button(self.btns, text=f"▶ {i + 1}", command=lambda s=sig: play(s)).pack(side="left")


class CompressionTab(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, padding=8)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Coefficients kept %").pack(side="left")
        self.keep = tk.Scale(bar, from_=1, to=100, orient="horizontal", length=200)
        self.keep.set(10)
        self.keep.pack(side="left")
        ttk.Button(bar, text="Compress", command=self.compress).pack(side="left", padx=6)
        self.info = ttk.Label(bar, text="")
        self.info.pack(side="left", padx=10)
        row = ttk.Frame(self)
        row.pack(pady=10)
        self.orig, self.comp = ttk.Label(row), ttk.Label(row)
        self.orig.pack(side="left", padx=10)
        self.comp.pack(side="left", padx=10)
        self.img = demo_image()
        show_gray(self.orig, self.img, 5)
        self.compress()

    def compress(self):
        rec, kept = compress_image(self.img, self.keep.get() / 100)
        show_gray(self.comp, rec, 5)
        total = len(self.img) * len(self.img[0])
        self.info.configure(text=f"Kept {kept}/{total} coefficients — error (MSE) = {mse(self.img, rec):.1f}")


class ConvolutionTab(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, padding=8)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Blur kernel size").pack(side="left")
        self.k = tk.Scale(bar, from_=1, to=31, orient="horizontal", length=150)
        self.k.set(31)
        self.k.pack(side="left")
        self.compare = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Also time direct method", variable=self.compare).pack(side="left", padx=6)
        ttk.Button(bar, text="Convolve", command=self.run).pack(side="left", padx=6)
        self.info = ttk.Label(self, text="", justify="left")
        self.info.pack(anchor="w", pady=4)
        row = ttk.Frame(self)
        row.pack()
        self.orig, self.out = ttk.Label(row), ttk.Label(row)
        self.orig.pack(side="left", padx=10)
        self.out.pack(side="left", padx=10)
        self.img = demo_image(128)
        show_gray(self.orig, self.img, 3)
        ttk.Label(self, wraplength=880, text=(
            "Why it is faster: convolving directly costs N²·K² multiplications. "
            "With the FFT, convolution becomes a simple product of spectra "
            "(convolution theorem): FFT both images (N² log N), multiply point by point (N²), "
            "inverse FFT (N² log N). The FFT cost does not depend on K: for small kernels the direct "
            "method can still win, for big kernels the FFT wins by far.")).pack(pady=8)

    def run(self):
        k = self.k.get()
        kernel = [[1 / (k * k)] * k for _ in range(k)]
        t0 = time.perf_counter()
        res = convolve2d_fft(self.img, kernel)
        t_fft = time.perf_counter() - t0
        text = f"FFT method: {t_fft * 1000:.0f} ms"
        if self.compare.get():
            t0 = time.perf_counter()
            convolve2d_direct(self.img, kernel)
            text += f"   |   Direct method: {(time.perf_counter() - t0) * 1000:.0f} ms"
        off = k // 2
        crop = [r[off:off + len(self.img[0])] for r in res[off:off + len(self.img)]]
        show_gray(self.out, [[min(255, max(0, v)) for v in r] for r in crop], 3)
        self.info.configure(text=text)


def main():
    root = tk.Tk()
    root.title("Fourier signal lab")
    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True)
    nb.add(NoiseTab(nb), text="1. Noise removal")
    nb.add(CocktailTab(nb), text="2. Cocktail party")
    nb.add(CompressionTab(nb), text="3. Image compression")
    nb.add(ConvolutionTab(nb), text="4. 2D convolution")
    root.mainloop()


if __name__ == "__main__":
    main()
