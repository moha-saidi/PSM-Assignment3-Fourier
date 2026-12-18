"""Fourier drawing app (Tkinter, no install needed).

Draw a closed shape with the mouse, press "Animate": rotating vectors redraw it.
Business logic lives in fourier/; this file only handles the interface.
"""
import tkinter as tk
from fourier.epicycles import resample, compute_vectors, tip_positions

N_POINTS = 256


class DrawingApp:
    def __init__(self, root):
        self.root = root
        root.title("Fourier epicycles")
        self.canvas = tk.Canvas(root, width=800, height=600, bg="white")
        self.canvas.pack(side=tk.LEFT)
        panel = tk.Frame(root, padx=10)
        panel.pack(side=tk.RIGHT, fill=tk.Y)
        tk.Label(panel, text="Number of vectors").pack()
        self.count = tk.Scale(panel, from_=1, to=N_POINTS, orient=tk.HORIZONTAL, length=180,
                              command=self.on_count_change)
        self.count.set(50)
        self.count.pack()
        tk.Label(panel, text="Speed").pack()
        self.speed = tk.Scale(panel, from_=1, to=10, orient=tk.HORIZONTAL, length=180)
        self.speed.set(3)
        self.speed.pack()
        self.show_circles = tk.BooleanVar(value=True)
        tk.Checkbutton(panel, text="Show circles", variable=self.show_circles).pack(pady=5)
        tk.Button(panel, text="Animate", command=self.start).pack(fill=tk.X, pady=5)
        tk.Button(panel, text="Clear", command=self.clear).pack(fill=tk.X)
        self.status = tk.Label(panel, text="Draw a shape with the mouse", fg="gray", wraplength=180)
        self.status.pack(pady=10)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.points, self.vectors, self.trace, self.t, self.job = [], [], [], 0.0, None

    def on_count_change(self, _value):
        """Restart the trace so the new number of vectors is visible at once."""
        self.trace, self.t = [], 0.0

    def on_press(self, e):
        self.clear()

    def on_drag(self, e):
        self.points.append(complex(e.x, e.y))
        if len(self.points) > 1:
            a, b = self.points[-2], self.points[-1]
            self.canvas.create_line(a.real, a.imag, b.real, b.imag, fill="black", tags="user")

    def clear(self):
        if self.job:
            self.root.after_cancel(self.job)
            self.job = None
        self.canvas.delete("all")
        self.points, self.vectors, self.trace, self.t = [], [], [], 0.0

    def start(self):
        try:
            self.vectors = compute_vectors(resample(self.points, N_POINTS))
        except ValueError as err:
            self.status.config(text=f"Cannot animate: {err}", fg="red")
            return
        self.status.config(text="Animating…", fg="green")
        self.trace, self.t = [], 0.0
        if self.job:
            self.root.after_cancel(self.job)
        self.step()

    def step(self):
        c = self.canvas
        c.delete("anim")
        tips = tip_positions(self.vectors, self.t, self.count.get())
        prev = tips[0]  # first vector = constant term (centre of the drawing)
        for p in tips[1:]:
            r = abs(p - prev)
            if self.show_circles.get() and r > 1:
                c.create_oval(prev.real - r, prev.imag - r, prev.real + r, prev.imag + r,
                              outline="#cce", tags="anim")
            c.create_line(prev.real, prev.imag, p.real, p.imag, fill="#448", tags="anim")
            prev = p
        self.trace.append(tips[-1])
        if len(self.trace) > 1:
            flat = [v for z in self.trace for v in (z.real, z.imag)]
            c.create_line(*flat, fill="red", width=2, tags="anim")
        self.t += self.speed.get() / 1000
        if self.t >= 1:
            self.t, self.trace = 0.0, []
        self.job = self.root.after(16, self.step)


def main():
    root = tk.Tk()
    DrawingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
