"""Checks of the fit on synthetic spectra with known lines."""

import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from eit_lorentz_fitting import (detect_eit_features, double_lorentzian_eit, fit_eit_spectrum,
                                 load_hfss_data)
from synthetic_spectrum import CSV_FILE, HFSS_COLUMNS, LINES, NOISE, synthetic_spectrum


def fit_synthetic(lines, seed=1):
    freq, s21 = synthetic_spectrum(lines, seed=seed).to_numpy().T
    params, fit_quality, _ = fit_eit_spectrum(freq, s21)
    return params, fit_quality


def test_width_is_the_full_width_at_half_maximum():
    # One dip alone: read the width off the curve at half depth and compare with 2 g1.
    f = np.linspace(0.5, 1.5, 100001)
    s21 = double_lorentzian_eit(f, f1=1.0, g1=0.05, d1=0.6, f2=1.2, g2=0.05, d2=0, T_bg=0.9, peak=0)
    below_half_depth = f[s21 < 0.9 - 0.6 / 2]
    assert below_half_depth[-1] - below_half_depth[0] == pytest.approx(2 * 0.05, abs=1e-4)


def test_peak_is_fixed_at_the_midpoint():
    # Dips switched off: full height at (f1 + f2) / 2, half height sqrt(g1 g2) away from it.
    f = np.array([1.0, 1.0 + 0.04])
    s21 = double_lorentzian_eit(f, f1=0.8, g1=0.02, d1=0, f2=1.2, g2=0.08, d2=0, T_bg=0.5, peak=0.4)
    assert s21 == pytest.approx([0.5 + 0.4, 0.5 + 0.2])


def test_separated_dips_are_recovered():
    # 1% noise: centers to 0.002 THz, widths to 5%, depths to 0.02.
    params, fit_quality, _ = fit_eit_spectrum(*load_hfss_data(CSV_FILE))
    for n in ("1", "2"):
        assert params["f" + n] == pytest.approx(LINES["f" + n], abs=0.002)
        assert params["g" + n] == pytest.approx(LINES["g" + n], rel=0.05)
        assert params["d" + n] == pytest.approx(LINES["d" + n], abs=0.02)
    s21 = load_hfss_data(CSV_FILE)[1]
    assert fit_quality["RMSE"] == pytest.approx(NOISE, rel=0.15)
    assert fit_quality["R2"] == pytest.approx(1 - fit_quality["RMSE"]**2 / s21.var())
    assert fit_quality["at_limit"] == []


@pytest.mark.parametrize("seed", range(1, 51))
def test_overlapping_dips(seed):
    # Dips 0.10 THz apart with widths of 0.12 and 0.16 THz. Centers and widths are still found,
    # but the depths and the peak between the dips trade off against each other.
    lines = {"f1": 0.85, "g1": 0.06, "d1": 0.5, "f2": 0.95, "g2": 0.08, "d2": 0.6,
             "T_bg": 0.9, "peak": 0.2}
    params, fit_quality = fit_synthetic(lines, seed)
    assert fit_quality["R2"] > 0.99
    for n in ("1", "2"):
        assert params["f" + n] == pytest.approx(lines["f" + n], abs=0.01)
        assert params["g" + n] == pytest.approx(lines["g" + n], rel=0.10)
        assert params["d" + n] == pytest.approx(lines["d" + n], abs=0.15)
    assert params["peak"] == pytest.approx(lines["peak"], abs=0.30)


def test_merged_dips_are_refused():
    # Closer still, the two dips have a single minimum and the model has no window to fit.
    f = np.linspace(0.5, 1.3, 201)
    s21 = double_lorentzian_eit(f, 0.90, 0.06, 0.5, 0.95, 0.08, 0.5, 1.0, 0.1)
    with pytest.raises(ValueError, match="fewer than two dips"):
        detect_eit_features(f, s21)


def test_parameter_on_its_limit_is_reported():
    # No peak between the dips: the fitted height ends on its lower limit, zero.
    _, fit_quality = fit_synthetic({**LINES, "peak": 0})
    assert fit_quality["at_limit"] == ["peak"]


@pytest.mark.parametrize("unit", [lambda s21: 20 * np.log10(s21), lambda s21: 100 * s21])
def test_export_in_db_or_percent_is_refused(tmp_path, unit):
    spectrum = synthetic_spectrum()
    spectrum[HFSS_COLUMNS[1]] = unit(spectrum[HFSS_COLUMNS[1]])
    spectrum.to_csv(tmp_path / "wrong_unit.csv", index=False)
    with pytest.raises(ValueError, match="between 0 and 1"):
        load_hfss_data(tmp_path / "wrong_unit.csv")


def test_depth_that_stops_at_one_is_reported():
    # As in the HFSS spectrum: the second dip needs a depth above 1, the upper limit.
    _, fit_quality = fit_synthetic({**LINES, "T_bg": 0.98, "d2": 1.2, "peak": 0.3})
    assert "d2" in fit_quality["at_limit"]


def test_export_in_ghz_is_refused(tmp_path):
    spectrum = synthetic_spectrum()
    spectrum[HFSS_COLUMNS[0]] *= 1000
    spectrum.to_csv(tmp_path / "ghz.csv", index=False)
    with pytest.raises(ValueError, match="no data between"):
        load_hfss_data(tmp_path / "ghz.csv")


def test_synthetic_file_matches_the_script():
    pd.testing.assert_frame_equal(pd.read_csv(CSV_FILE), synthetic_spectrum())


def test_command_line(tmp_path):
    figure = tmp_path / "eit_lorentz_fit.png"
    run = subprocess.run([sys.executable, "eit_lorentz_fitting.py", CSV_FILE, "--freq_min", "0.5",
                          "--freq_max", "1.3", "--output", str(figure)],
                         check=True, capture_output=True, text=True)
    printed_widths = [float(w) for w in re.findall(r"width ([\d.]+) THz \(FWHM\)", run.stdout)]
    assert printed_widths == pytest.approx([2 * LINES["g1"], 2 * LINES["g2"]], rel=0.05)
    assert figure.stat().st_size > 0


def test_missing_file_gives_a_short_message():
    run = subprocess.run([sys.executable, "eit_lorentz_fitting.py", "missing.csv"],
                         capture_output=True, text=True)
    assert run.returncode == 2
    assert "No such file" in run.stderr and "Traceback" not in run.stderr
