"""Line-shape fit for the transmission of an EIT-like terahertz metasurface.

|S21| has two dips with a transparency window between them. The script fits it with two
Lorentzian dips and a Lorentzian peak halfway between them, and reports the position,
width and depth of each dip.

ECE 6310 course project, Shadi Mirmohammadi, University of Utah. The metasurface design is
from Zhang et al., Opt. Express 30, 24703 (2022).

Usage:
    python eit_lorentz_fitting.py synthetic_spectrum.csv
    python eit_lorentz_fitting.py export.csv --freq_min 0.5 --freq_max 1.3 --output fit.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import find_peaks


def double_lorentzian_eit(f, f1, g1, d1, f2, g2, d2, T_bg, peak):
    """Flat background minus two Lorentzian dips plus a peak at their midpoint.

    f1, f2  centers of the dips (THz)
    g1, g2  half widths at half maximum of the dips (THz)
    d1, d2  depths of the dips
    T_bg    background level
    peak    height of the peak; its half width is sqrt(g1 g2)
    """
    dip1 = d1 * g1**2 / ((f - f1)**2 + g1**2)
    dip2 = d2 * g2**2 / ((f - f2)**2 + g2**2)
    f_mid = (f1 + f2) / 2
    g_mid = np.sqrt(g1 * g2)
    window = peak * g_mid**2 / ((f - f_mid)**2 + g_mid**2)
    return np.clip(T_bg - dip1 - dip2 + window, 0, 1)


def load_hfss_data(filepath, freq_min=0.5, freq_max=1.3):
    """Read frequency (THz) and |S21| from the first two columns of an HFSS export."""
    df = pd.read_csv(filepath).iloc[:, :2].dropna()
    df = df.sort_values(df.columns[0])
    freq, T_data = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()
    if T_data.min() < 0 or T_data.max() > 1.01:
        raise ValueError("|S21| must lie between 0 and 1: export mag(S) from HFSS, not dB(S)")
    in_range = (freq >= freq_min) & (freq <= freq_max)
    if not in_range.any():
        raise ValueError(f"no data between {freq_min} and {freq_max} THz, "
                         f"the file covers {freq.min():g} to {freq.max():g}")
    return freq[in_range], T_data[in_range]


def detect_eit_features(freq, T_data):
    """Frequencies of the two most prominent dips and of the highest point between them."""
    dips, info = find_peaks(-T_data, prominence=0.05)    # ignore ripples below 0.05
    if len(dips) < 2:
        raise ValueError("the spectrum has fewer than two dips, the model needs two")
    i1, i2 = np.sort(dips[np.argsort(info["prominences"])[-2:]])
    i_window = i1 + np.argmax(T_data[i1:i2])
    return freq[i1], freq[i_window], freq[i2]


def fit_eit_spectrum(freq, T_data):
    """Fit the model by least squares. Returns the parameters, the fit quality and the curve."""
    f1, f_window, f2 = detect_eit_features(freq, T_data)
    step = freq[1] - freq[0]
    half_range = (freq[-1] - freq[0]) / 2

    # Search limits: one dip on each side of the window, widths between one frequency step
    # and the full range, depths and levels between 0 and 1 (a passive structure has |S21| <= 1).
    limits = {
        "f1": (freq[0], f_window), "g1": (step, half_range), "d1": (0, 1),
        "f2": (f_window, freq[-1]), "g2": (step, half_range), "d2": (0, 1),
        "T_bg": (0, 1), "peak": (0, 1),
    }

    # Start at the dips found in the data. A random search sometimes ended in a wrong
    # solution when the dips were close together.
    low, high = np.transpose(list(limits.values()))
    top = T_data.max()
    start = [f1, (f_window - f1) / 2, top - T_data[freq == f1][0],
             f2, (f2 - f_window) / 2, top - T_data[freq == f2][0], top, 0.1]
    result = least_squares(lambda p: T_data - double_lorentzian_eit(freq, *p),
                           np.clip(start, low, high), bounds=(low, high), x_scale=high - low)
    T_fit = double_lorentzian_eit(freq, *result.x)
    params = dict(zip(limits, result.x))

    residuals = T_data - T_fit
    fit_quality = {
        "R2": 1 - np.sum(residuals**2) / np.sum((T_data - T_data.mean())**2),
        "RMSE": np.sqrt(np.mean(residuals**2)),
        "at_limit": [name for name, (low, high) in limits.items()
                     if min(params[name] - low, high - params[name]) < 1e-3 * (high - low)],
    }
    return params, fit_quality, T_fit


def print_results(params, fit_quality):
    """Print both dips, the peak, the background and the fit quality."""
    for n in (1, 2):
        print(f"Dip {n}: center {params[f'f{n}']:.3f} THz, "
              f"width {2 * params[f'g{n}']:.3f} THz (FWHM), depth {params[f'd{n}']:.2f}")
    print(f"Peak at the midpoint: height {params['peak']:.2f}")
    print(f"Background: {params['T_bg']:.2f}")
    print(f"R2 = {fit_quality['R2']:.3f}, RMSE = {fit_quality['RMSE']:.3f}")
    if fit_quality["at_limit"]:
        print("Stopped at a search limit, the best value may lie beyond it: "
              + ", ".join(fit_quality["at_limit"]))


def plot_fit(freq, T_data, T_fit, params, title):
    """Spectrum with the fit above, difference between them below."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, height_ratios=[3, 1])

    ax1.plot(freq, T_data, color="#257de0", linewidth=2, label="spectrum")
    ax1.plot(freq, T_fit, "--", color="#f47230", linewidth=2, label="fit")
    for n in (1, 2):
        center, width = params[f"f{n}"], 2 * params[f"g{n}"]
        ax1.axvline(center, color="gray", linestyle=":", linewidth=1)
        ax1.text(center, 0.98, f"fitted dip {n}\ncenter {center:.2f} THz\nwidth {width:.2f} THz",
                 ha="right" if n == 1 else "left", va="top", backgroundcolor="white")
    ax1.set_ylabel("Transmission |S₂₁|")
    ax1.set_ylim(0, 1)
    ax1.set_xlim(freq[0], freq[-1])
    ax1.set_title(title)
    ax1.legend(loc="lower left")

    ax2.plot(freq, T_data - T_fit, color="black", linewidth=1)
    ax2.axhline(0, color="gray", linewidth=1)
    ax2.set_xlabel("Frequency (THz)")
    ax2.set_ylabel("Spectrum − fit")

    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description="Line-shape fit of an EIT-like |S21| spectrum")
    parser.add_argument("csv_file", help="HFSS export: frequency (THz), |S21|")
    parser.add_argument("--freq_min", type=float, default=0.5, help="lower end of the fit (THz)")
    parser.add_argument("--freq_max", type=float, default=1.3, help="upper end of the fit (THz)")
    parser.add_argument("--output", help="figure file (default: <csv name>_fit.png)")
    args = parser.parse_args()

    try:
        freq, T_data = load_hfss_data(args.csv_file, args.freq_min, args.freq_max)
        f1, f_window, f2 = detect_eit_features(freq, T_data)
    except (OSError, ValueError) as error:       # OSError: the file is missing or cannot be read
        parser.error(str(error))
    print(f"{args.csv_file}: {len(freq)} points from {freq[0]:.2f} to {freq[-1]:.2f} THz")
    print(f"Lowest points in the data: {f1:.3f} and {f2:.3f} THz, window at {f_window:.3f} THz")

    params, fit_quality, T_fit = fit_eit_spectrum(freq, T_data)
    print_results(params, fit_quality)

    name = Path(args.csv_file).stem
    output = args.output or f"{name}_fit.png"
    plot_fit(freq, T_data, T_fit, params, title=name.replace("_", " ")).savefig(output, dpi=150)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
