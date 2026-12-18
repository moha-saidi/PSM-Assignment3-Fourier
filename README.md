# Fourier Factory — Assignment 3 (Problem Solving Methods)

**Idea:** in a factory, Fourier analysis describes the **shape of the parts** and lets us **listen to the machines**.
Everything runs on a home-made FFT (Cooley-Tukey, `fourier/fft.py`) — no numpy.

## Run
```
python run_factory.py
```
(Windows: double-click `LANCER_FACTORY.bat`.) Only the Python standard library is needed (Tkinter).

| Tab | What it shows | Assignment requirement |
|---|---|---|
| 1. Part profile | gear / nut / NACA airfoil / bolt, or any black-on-white PNG, or a mouse drawing, redrawn by rotating vectors; shows the **machining tolerance** (max error in mm) vs number of vectors | draw any contour with rotating vectors |
| 2. Machine stethoscope | sound of a motor + fan + bearing in a noisy workshop, spectrum with each part's frequency, noise removal, listen before/after | FFT noise removal |
| 3. Diagnosis | amplitude of each component, automatic **bearing-defect / unbalance alert**, listen to each isolated component | cocktail party (source separation) |
| 4. Thermal compression | thermal-camera image of the motor compressed by keeping the strongest 2D-FFT coefficients | FFT image compression |
| 5. Thermal filtering | noise removal on the thermal image by 2D convolution through FFT, timed against direct convolution, hot spot detection | 2D convolution with FFT + speed-up explanation |

## Tests and documentation
```
pip install pytest pytest-cov pdoc
python -m pytest --cov=fourier          # 100 % coverage of the logic layer
pdoc fourier fourier.fft2d fourier.epicycles fourier.processing fourier.audio_io fourier.parts fourier.contour fourier.machine fourier.thermal -o docs
```
Open `docs/index.html` for the generated documentation.

## Layered structure
- `fourier/` — logic (no interface code)
  - `fft.py` DFT, FFT, IFFT, fast polynomial multiplication · `fft2d.py` 2D FFT, FFT convolution
  - `epicycles.py` contour → rotating vectors · `contour.py` contour tracing in an image, tolerance
  - `parts.py` parametric part outlines · `machine.py` machine sounds & diagnosis
  - `thermal.py` thermal images · `processing.py` denoising, band isolation, compression · `audio_io.py` WAV files
- `ui/factory_app.py` — Tkinter interface only (older prototypes: `drawing_app.py`, `signal_app.py`)
- `tests/` — unit tests
