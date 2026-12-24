"""Write synthetic_spectrum.csv, a made-up spectrum with two known dips for trying the fit.

The lines have round numbers and do not describe the metasurface of the project.
"""

import numpy as np
import pandas as pd

from eit_lorentz_fitting import double_lorentzian_eit

CSV_FILE = "synthetic_spectrum.csv"
HFSS_COLUMNS = ["Freq [THz]", "mag(St(FloquetPort2:1,FloquetPort1:1)) []"]

# Centers f and half widths g in THz, depths d, background and height of the midpoint peak.
LINES = {"f1": 0.80, "g1": 0.03, "d1": 0.6,
         "f2": 1.10, "g2": 0.05, "d2": 0.8,
         "T_bg": 0.9, "peak": 0.1}
NOISE = 0.01    # rms


def synthetic_spectrum(lines=LINES, noise=NOISE, seed=1):
    """Table with the two columns of the HFSS export."""
    freq = np.linspace(0.5, 1.3, 201)
    s21 = double_lorentzian_eit(freq, **lines)
    s21 = s21 + np.random.default_rng(seed).normal(0, noise, freq.size)
    return pd.DataFrame({HFSS_COLUMNS[0]: freq.round(3), HFSS_COLUMNS[1]: s21.round(5)})


if __name__ == "__main__":
    synthetic_spectrum().to_csv(CSV_FILE, index=False)
    print(f"Wrote {CSV_FILE}")
