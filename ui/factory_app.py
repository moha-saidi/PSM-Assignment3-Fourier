"""Fourier Factory — one app, five tabs, all built on the home-made FFT (package `fourier`).

Story: in a factory, Fourier analysis is used both to describe the SHAPE of parts
and to LISTEN to machines.
  1. Part profile      – a part outline redrawn by rotating vectors + machining tolerance
  2. Machine stethoscope – clean the machine sound recorded in a noisy workshop
  3. Diagnosis         – split the sound into components, detect bearing defect / unbalance
  4. Thermal compression – compress the thermal-camera image of the motor
  5. Thermal filtering – FFT convolution removes sensor noise and finds the real hot spot
This file is only the interface: every computation is a call to `fourier`.
"""
import os
import tempfile
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from fourier.audio_io import write_wav
from fourier.contour import binarize, tolerance, trace_contour
from fourier.epicycles import compute_vectors, resample, tip_positions
from fourier.fft2d import convolve2d_direct, convolve2d_fft
from fourier.machine import COMPONENTS, CONDITIONS, diagnose, machine_sound
from fourier.parts import PARTS
from fourier.processing import compress_image, denoise, isolate_band, magnitude_spectrum, mse
from fourier.thermal import hottest_point, iron_color, thermal_image

RATE, N = 8000, 8192
N_POINTS = 256
BG = "#f4f4f4"


# ---------------- helpers (display only) ----------------
def plot(canvas, values, color, title, markers=()):
    """Line plot of `values` on a canvas; `markers` = [(index, label)] drawn as dashed lines."""
    canvas.delete("all")
    w, h = int(canvas["width"]), int(canvas["height"])
    canvas.create_text(6, 4, anchor="nw", text=title, fill="#333", font=("Segoe UI", 9, "bold"))
    if not values:
        return
    step = max(1, len(values) // w)
    pts = values[::step]
    lo, hi = min(pts), max(pts)
    span = (hi - lo) or 1
    for idx, label in markers:
        x = idx / step * w / len(pts)
        canvas.create_line(x, 20, x, h, fill="#c80", dash=(3, 3))
        canvas.create_text(x + 3, 22, anchor="nw", text=label, fill="#c80", font=("Segoe UI", 8))
    coords = []
    for i, v in enumerate(pts):
        coords += [i * w / len(pts), h - 5 - (v - lo) / span * (h - 30)]
    if len(coords) >= 4:
        canvas.create_line(*coords, fill=color)


def show_image(label, img, scale, colormap):
    """Show a matrix of 0..255 values in a Label, using colormap(v) -> '#rrggbb'."""
    w = len(img[0])
    photo = tk.PhotoImage(width=w * scale, height=len(img) * scale)
    rows = []
    for row in img:
        line = "{" + " ".join(colormap(v) for v in row for _ in range(scale)) + "}"
        rows += [line] * scale
    photo.put(" ".join(rows))
    label.configure(image=photo)
    label.image = photo


def play(samples):
    """Play a sound (Windows only, via winsound)."""
    if not samples:
        return
    try:
        import winsound
    except ImportError:
        return
    path = os.path.join(tempfile.gettempdir(), "fourier_factory.wav")
    peak = max(1e-9, max(abs(s) for s in samples))
    write_wav(path, [s / peak * 0.9 for s in samples], RATE)
    winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)


# ---------------- 1. Part profile ----------------
class PartTab(ttk.Frame):
    W, H = 760, 560

    def __init__(self, master):
        super().__init__(master, padding=6)
        self.canvas = tk.Canvas(self, width=self.W, height=self.H, bg="white")
        self.canvas.pack(side="left")
        p = ttk.Frame(self, padding=8)
        p.pack(side="right", fill="y")
        ttk.Label(p, text="Part library").pack(anchor="w")
        self.part = ttk.Combobox(p, values=list(PARTS), state="readonly", width=24)
        self.part.current(0)
        self.part.pack()
        ttk.Button(p, text="Load part", command=self.load_part).pack(fill="x", pady=2)
        ttk.Button(p, text="Load drawing (PNG/GIF)…", command=self.load_image).pack(fill="x", pady=2)
        ttk.Label(p, text="…or draw with the mouse", foreground="gray").pack(pady=(0, 8))
        ttk.Label(p, text="Number of vectors").pack(anchor="w")
        self.count = tk.Scale(p, from_=1, to=N_POINTS, orient="horizontal", length=200,
                              command=lambda _v: self.restart_trace())
        self.count.set(20)
        self.count.pack()
        ttk.Label(p, text="Speed").pack(anchor="w")
        self.speed = tk.Scale(p, from_=1, to=10, orient="horizontal", length=200)
        self.speed.set(3)
        self.speed.pack()
        self.circles = tk.BooleanVar(value=True)
        ttk.Checkbutton(p, text="Show circles", variable=self.circles).pack(anchor="w")
        ttk.Button(p, text="▶ Animate", command=self.start).pack(fill="x", pady=6)
        ttk.Label(p, text="Machining tolerance", font=("Segoe UI", 10, "bold")).pack(pady=(10, 0))
        self.tol = ttk.Label(p, text="–", justify="left", wraplength=210)
        self.tol.pack()
        self.status = ttk.Label(p, text="", foreground="red", wraplength=210)
        self.status.pack(pady=6)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.points, self.vectors, self.trace, self.t, self.job = [], [], [], 0.0, None
        self.mm_per_px = 0.25
        self.load_part()

    # -- inputs --
    def _fit(self, pts_mm):
        """Place a contour given in mm (y up) in the middle of the canvas."""
        xs, ys = [z.real for z in pts_mm], [z.imag for z in pts_mm]
        size = max(max(xs) - min(xs), max(ys) - min(ys)) or 1
        k = 0.75 * min(self.W, self.H) / size
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        self.mm_per_px = 1 / k
        return [complex(self.W / 2 + (z.real - cx) * k, self.H / 2 - (z.imag - cy) * k) for z in pts_mm]

    def _set_points(self, pts):
        self.stop()
        self.canvas.delete("all")
        self.points = pts
        flat = [v for z in pts + pts[:1] for v in (z.real, z.imag)]
        self.canvas.create_line(*flat, fill="black", width=2)
        self.start()

    def load_part(self):
        self._set_points(self._fit(PARTS[self.part.get()]()))

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.gif")])
        if not path:
            return
        try:
            photo = tk.PhotoImage(file=path)
            f = max(1, max(photo.width(), photo.height()) // 200)
            if f > 1:
                photo = photo.subsample(f)
            gray = [[sum(photo.get(x, y)) / 3 for x in range(photo.width())] for y in range(photo.height())]
            border = trace_contour(binarize(gray))
            if len(border) < 8:
                raise ValueError("contour too small")
        except (tk.TclError, ValueError) as err:
            messagebox.showerror("Cannot use this image", str(err))
            return
        # image is taken as 100 mm wide
        mm = 100 / len(gray[0])
        self._set_points(self._fit([complex(z.real * mm, -z.imag * mm) for z in border]))

    def on_press(self, e):
        self.stop()
        self.canvas.delete("all")
        self.points = [complex(e.x, e.y)]
        self.mm_per_px = 0.25

    def on_drag(self, e):
        self.points.append(complex(e.x, e.y))
        a, b = self.points[-2], self.points[-1]
        self.canvas.create_line(a.real, a.imag, b.real, b.imag, width=2)

    # -- animation --
    def stop(self):
        if self.job:
            self.after_cancel(self.job)
            self.job = None

    def restart_trace(self):
        self.trace, self.t = [], 0.0
        self.update_tolerance()

    def start(self):
        try:
            self.samples = resample(self.points, N_POINTS)
            self.vectors = compute_vectors(self.samples)
        except ValueError as err:
            self.status.configure(text=f"Cannot animate: {err}")
            return
        self.status.configure(text="")
        self.stop()
        self.restart_trace()
        self.step()

    def update_tolerance(self):
        if not self.vectors:
            return
        worst, mean = tolerance(self.vectors, self.samples, self.count.get())
        worst, mean = worst * self.mm_per_px, mean * self.mm_per_px
        grade = "fine (< 0.1 mm)" if worst < 0.1 else "medium (< 0.5 mm)" if worst < 0.5 else "rough"
        self.tol.configure(text=f"max error: {worst:.2f} mm\nmean error: {mean:.2f} mm\nclass: {grade}")

    def step(self):
        c = self.canvas
        c.delete("anim")
        tips = tip_positions(self.vectors, self.t, self.count.get())
        prev = tips[0]
        for p in tips[1:]:
            r = abs(p - prev)
            if self.circles.get() and r > 1:
                c.create_oval(prev.real - r, prev.imag - r, prev.real + r, prev.imag + r,
                              outline="#c8cce8", tags="anim")
            c.create_line(prev.real, prev.imag, p.real, p.imag, fill="#335", tags="anim")
            prev = p
        self.trace.append(tips[-1])
        if len(self.trace) > 1:
            c.create_line(*[v for z in self.trace for v in (z.real, z.imag)], fill="red",
                          width=2, tags="anim")
        self.t += self.speed.get() / 1000
        if self.t >= 1:
            self.t, self.trace = 0.0, []
        self.job = self.after(16, self.step)


# ---------------- 2. Machine stethoscope ----------------
class StethoscopeTab(ttk.Frame):
    def __init__(self, master, shared):
        super().__init__(master, padding=6)
        self.shared = shared
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Machine state").pack(side="left")
        self.cond = ttk.Combobox(bar, values=CONDITIONS, state="readonly", width=15)
        self.cond.current(1)
        self.cond.pack(side="left", padx=4)
        ttk.Label(bar, text="Workshop noise").pack(side="left", padx=(10, 2))
        self.noise = tk.Scale(bar, from_=0, to=100, orient="horizontal", length=110)
        self.noise.set(60)
        self.noise.pack(side="left")
        ttk.Button(bar, text="Record machine", command=self.record).pack(side="left", padx=6)
        ttk.Label(bar, text="Threshold %").pack(side="left", padx=(10, 2))
        self.th = tk.Scale(bar, from_=0, to=100, orient="horizontal", length=110)
        self.th.set(12)
        self.th.pack(side="left")
        ttk.Button(bar, text="Clean", command=self.clean).pack(side="left", padx=6)
        ttk.Button(bar, text="▶ raw", command=lambda: play(self.shared["raw"])).pack(side="left")
        ttk.Button(bar, text="▶ clean", command=lambda: play(self.shared["clean"])).pack(side="left", padx=4)
        self.c = [tk.Canvas(self, width=980, height=165, bg="white") for _ in range(3)]
        for cv in self.c:
            cv.pack(pady=3)
        self.record()

    def record(self):
        self.shared["raw"] = machine_sound(self.cond.get(), self.noise.get() / 100)
        self.shared["clean"] = []
        self.redraw()

    def clean(self):
        self.shared["clean"] = denoise(self.shared["raw"], self.th.get() / 100)
        self.redraw()

    def redraw(self):
        raw = self.shared["raw"]
        spec = magnitude_spectrum(raw)[:len(raw) // 12]
        marks = [(f * len(raw) / RATE, name.split(" (")[0]) for name, f in COMPONENTS.items()]
        plot(self.c[0], raw[:700], "#a22", "Recorded sound in the workshop (zoom)")
        plot(self.c[1], spec, "#22a", "Spectrum |FFT| — peaks = machine parts, flat floor = workshop noise", marks)
        plot(self.c[2], self.shared["clean"][:700], "#1a4", "After noise removal (zoom)")


# ---------------- 3. Diagnosis ----------------
class DiagnosisTab(ttk.Frame):
    def __init__(self, master, shared):
        super().__init__(master, padding=10)
        self.shared = shared
        ttk.Button(self, text="Run diagnosis on the recorded sound", command=self.run).pack(anchor="w")
        self.status = tk.Label(self, text="", font=("Segoe UI", 18, "bold"), bg=BG)
        self.status.pack(pady=10)
        self.bars = tk.Canvas(self, width=980, height=230, bg="white")
        self.bars.pack()
        self.players = ttk.Frame(self)
        self.players.pack(pady=8)
        ttk.Label(self, wraplength=950, foreground="#444", text=(
            "How it works: each rotating part of the machine vibrates at its own frequency "
            "(motor shaft, fan blades, bearing balls). The FFT measures the amplitude at each of these "
            "frequencies. A peak at the bearing defect frequency, or a shaft peak much bigger than "
            "the fan peak (unbalance), triggers an alert. Each component can be isolated "
            "(band-pass filter in the Fourier domain) and listened to.")).pack()

    def run(self):
        sig = self.shared.get("clean") or self.shared["raw"]
        status, amps = diagnose(sig, RATE)
        self.status.configure(text=status, fg="#b00" if status.startswith("ALERT") else "#080")
        c = self.bars
        c.delete("all")
        top = max(max(amps.values()), 0.5)
        for k, (name, a) in enumerate(amps.items()):
            x = 40 + k * 235
            hgt = a / top * 160
            col = "#c33" if "defect" in name and a > 0.1 else "#48c"
            c.create_rectangle(x, 190 - hgt, x + 120, 190, fill=col, outline="")
            c.create_text(x + 60, 182 - hgt, text=f"{a:.2f}", anchor="s")
            c.create_text(x + 60, 205, text=f"{name}\n{COMPONENTS[name]:.0f} Hz", anchor="n",
                          justify="center", font=("Segoe UI", 8))
        for b in self.players.winfo_children():
            b.destroy()
        for name, f in COMPONENTS.items():
            ttk.Button(self.players, text=f"▶ {name.split(' (')[0]}",
                       command=lambda f=f: play(isolate_band(sig, RATE, f, 6))).pack(side="left", padx=4)


# ---------------- 4. Thermal compression ----------------
class ThermalCompressionTab(ttk.Frame):
    def __init__(self, master, shared):
        super().__init__(master, padding=8)
        self.shared = shared
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Coefficients kept %").pack(side="left")
        self.keep = tk.Scale(bar, from_=1, to=100, orient="horizontal", length=220)
        self.keep.set(5)
        self.keep.pack(side="left")
        ttk.Button(bar, text="Compress", command=self.run).pack(side="left", padx=6)
        self.info = ttk.Label(bar, text="")
        self.info.pack(side="left", padx=10)
        row = ttk.Frame(self)
        row.pack(pady=10)
        self.a, self.b = ttk.Label(row), ttk.Label(row)
        self.a.pack(side="left", padx=10)
        self.b.pack(side="left", padx=10)
        ttk.Label(self, wraplength=950, foreground="#444", text=(
            "A thermal camera sends many images per minute from every motor. Most 2D-FFT "
            "coefficients of a temperature map are tiny: keeping only the strongest ones divides "
            "the data to store/transmit while the hot zones stay visible (same idea as JPEG).")).pack()
        show_image(self.a, shared["thermal"], 6, iron_color)
        self.run()

    def run(self):
        img = self.shared["thermal"]
        rec, kept = compress_image(img, self.keep.get() / 100)
        show_image(self.b, rec, 6, iron_color)
        total = len(img) * len(img[0])
        self.info.configure(text=f"kept {kept}/{total} coefficients (÷{total / kept:.0f})  —  MSE = {mse(img, rec):.0f}")


# ---------------- 5. Thermal filtering (2D convolution) ----------------
class ThermalFilterTab(ttk.Frame):
    def __init__(self, master, shared):
        super().__init__(master, padding=8)
        self.shared = shared
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Smoothing kernel size").pack(side="left")
        self.k = tk.Scale(bar, from_=1, to=31, orient="horizontal", length=180)
        self.k.set(9)
        self.k.pack(side="left")
        self.cmp = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Also time the direct method", variable=self.cmp).pack(side="left", padx=6)
        ttk.Button(bar, text="Filter", command=self.run).pack(side="left", padx=6)
        self.info = ttk.Label(self, text="", font=("Segoe UI", 10, "bold"))
        self.info.pack(anchor="w", pady=4)
        row = ttk.Frame(self)
        row.pack()
        self.a, self.b = ttk.Label(row), ttk.Label(row)
        self.a.pack(side="left", padx=10)
        self.b.pack(side="left", padx=10)
        ttk.Label(self, wraplength=950, foreground="#444", text=(
            "The raw thermal image is noisy: its single hottest pixel may be a noise spike. "
            "Smoothing = 2D convolution with a mean kernel. Direct convolution costs N²·K² "
            "multiplications; with the convolution theorem it becomes FFT → point-wise product → "
            "inverse FFT, about N² log N whatever the kernel size. Small kernels: direct can win. "
            "Big kernels: the FFT wins by far.")).pack(pady=6)
        self.run()

    def run(self):
        img = self.shared["thermal"]
        k = self.k.get()
        kernel = [[1 / (k * k)] * k for _ in range(k)]
        t0 = time.perf_counter()
        full = convolve2d_fft(img, kernel)
        t_fft = time.perf_counter() - t0
        off = k // 2
        out = [r[off:off + len(img[0])] for r in full[off:off + len(img)]]
        txt = f"FFT method: {t_fft * 1000:.0f} ms"
        if self.cmp.get():
            t0 = time.perf_counter()
            convolve2d_direct(img, kernel)
            txt += f"   |   direct method: {(time.perf_counter() - t0) * 1000:.0f} ms"
        i0, j0, _ = hottest_point(img)
        i1, j1, v1 = hottest_point(out)
        txt += f"   |   hot spot: raw ({i0},{j0}) → filtered ({i1},{j1})"
        self.info.configure(text=txt)
        self._show(self.a, img, (i0, j0))
        self._show(self.b, out, (i1, j1))

    @staticmethod
    def _show(label, img, spot):
        marked = [row[:] for row in img]
        i, j = spot
        for d in range(-3, 4):
            for (a, b) in ((i + d, j), (i, j + d)):
                if 0 <= a < len(img) and 0 <= b < len(img[0]):
                    marked[a][b] = -1                       # cross marker
        show_image(label, marked, 6, lambda v: "#00ff66" if v < 0 else iron_color(v))


def main():
    root = tk.Tk()
    root.title("Fourier Factory — shapes and sounds of a factory, analysed with a home-made FFT")
    root.configure(bg=BG)
    shared = {"raw": [], "clean": [], "thermal": thermal_image(64, (22, 42), seed=7)}
    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True)
    nb.add(PartTab(nb), text="1. Part profile")
    nb.add(StethoscopeTab(nb, shared), text="2. Machine stethoscope")
    nb.add(DiagnosisTab(nb, shared), text="3. Diagnosis")
    nb.add(ThermalCompressionTab(nb, shared), text="4. Thermal compression")
    nb.add(ThermalFilterTab(nb, shared), text="5. Thermal filtering")
    root.mainloop()


if __name__ == "__main__":
    main()
