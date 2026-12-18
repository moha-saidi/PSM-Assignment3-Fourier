# Assignment 3 – Fourier

## Run the drawing app
```
python run_drawing.py
```
Draw a closed shape with the mouse, then click **Animate**: rotating vectors redraw it.
Sliders: number of vectors, speed. Checkbox: show circles.

## Run the tests
```
pip install pytest pytest-cov
python -m pytest --cov=fourier
```

## Structure
- `fourier/fft.py` – DFT, FFT (Cooley-Tukey), IFFT, polynomial multiplication
- `fourier/epicycles.py` – contour → rotating vectors
- `ui/` – interface only (Tkinter)
- `tests/` – unit tests (100 % coverage)
