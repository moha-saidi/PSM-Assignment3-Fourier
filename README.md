# Assignment 3 – Fourier

Everything is built on a home-made FFT (`fourier/`), no numpy.

## Apps
- `python run_drawing.py` – draw a closed shape, rotating vectors (epicycles) redraw it.
- `python run_signals.py` – 4 tabs:
  1. **Noise removal** – spectral thresholding of a noisy sound (or your own WAV).
  2. **Cocktail party** – finds each voice's frequency in the mixture and isolates it.
  3. **Image compression** – keeps only the strongest 2D-FFT coefficients.
  4. **2D convolution** – blur via the convolution theorem, timed against the direct method.

On Windows: double-click `LANCER_DESSIN.bat` or `LANCER_SIGNAUX.bat`.

## Tests
```
pip install pytest pytest-cov
python -m pytest --cov=fourier
```

## Structure (layered)
- `fourier/fft.py` – DFT, FFT (Cooley-Tukey), IFFT, fast polynomial multiplication
- `fourier/fft2d.py` – 2D FFT, FFT convolution
- `fourier/epicycles.py` – contour → rotating vectors
- `fourier/processing.py` – denoising, source separation, image compression
- `fourier/audio_io.py` – WAV read/write
- `ui/` – interface only (Tkinter)
- `tests/` – unit tests (100 % coverage of `fourier/`)
