# EIT Metasurface Line-Shape Fit

[![tests](https://github.com/Shadi-Mirmohammadi/eit-metasurface-fit/actions/workflows/tests.yml/badge.svg)](https://github.com/Shadi-Mirmohammadi/eit-metasurface-fit/actions/workflows/tests.yml)

Python fit of a terahertz transmission spectrum that has two dips with a transparency window between them. The model is two Lorentzian dips and a Lorentzian peak at their midpoint, and the fit gives the position, width and depth of each dip.

![HFSS transmission spectrum with the fit, and the difference between them](hfss_spectrum_fit.png)

The spectrum is |S21| of an EIT-like metasurface (electromagnetically induced transparency) that I rebuilt in Ansys HFSS from a published design (Zhang et al., *Optics Express* 30, 24703, 2022). The fit reaches R² = 0.97. The fitted Lorentzian of the first dip is 0.12 THz wide, and that of the second about 0.5 THz (full width at half maximum).

Course project for ECE 6310, Advanced Electromagnetic Fields (Prof. Berardi Sensale-Rodriguez), University of Utah. Write-up: [Slow-light terahertz metasurface](https://shadi-mirmohammadi.github.io/projects/eit-metasurface/).

## Run it

```
git clone https://github.com/Shadi-Mirmohammadi/eit-metasurface-fit
cd eit-metasurface-fit
pip install -r requirements.txt
python eit_lorentz_fitting.py synthetic_spectrum.csv
```

The HFSS export is not included. `synthetic_spectrum.csv` is a synthetic spectrum in the same format, written by `synthetic_spectrum.py`, with dips at 0.80 and 1.10 THz that are 0.06 and 0.10 THz wide, and noise of 0.01 rms. The command prints the fitted lines and saves a figure:

```
Dip 1: center 0.800 THz, width 0.060 THz (FWHM), depth 0.60
Dip 2: center 1.100 THz, width 0.100 THz (FWHM), depth 0.80
Peak at the midpoint: height 0.10
Background: 0.90
R2 = 0.998, RMSE = 0.009
```

With an HFSS export (frequency in THz, |S21| as a magnitude):

```
python eit_lorentz_fitting.py export.csv --freq_min 0.5 --freq_max 1.3 --output fit.png
```

## How it works

1. Find the two most prominent dips and the highest point between them, the window.
2. Fit the model by least squares, starting at these two dips. Each dip stays on its side of the window, the widths can go up to the full frequency range, and the depths, the peak and the background stay between 0 and 1.
3. Print the lines, and name every parameter that stopped at one of these limits, because its best value may lie beyond it.

## Limits of the fit

- It describes the shape of |S21|. It is not a coupled-resonator model, so it gives no coupling strength or detuning between the two resonators.
- The peak is fixed halfway between the dips, and the curve is clipped to the range 0 to 1. In the HFSS spectrum the window is at 0.795 THz, to the left of the midpoint at 0.84 THz, and the largest misfit (0.09) is next to it.
- A fitted center is not always the frequency of lowest transmission. The peak moves the minimum of the second dip: its center is at 1.00 THz and the spectrum is lowest at 1.05 THz.
- The limits of the fit set the width of the second dip, because its depth stopped at 1. The width is 0.49 to 0.52 THz when the fit range is extended in steps from 0.5-1.3 THz to 0.2-2.0 THz. Without the limit on the depth it is 0.57 THz, and the background stops at 1 instead. With no limits it grows to 1.2 THz. The first dip stays between 0.11 and 0.13 THz.
- In the spectrum itself the second dip is 0.29 THz wide, halfway between its lowest point and the top of the window. The peak fills in its left side.
- An earlier version of this fit limited the half width of the second dip to 0.20 THz, and the fit stopped at that limit. Its widths, 0.110 and 0.400 THz, are replaced by the values on this page.

## Tests

`pytest` fits synthetic spectra with known lines. For the separated dips above, the centers come back within 0.002 THz and the widths within 5%. For dips 0.10 THz apart that are 0.12 and 0.16 THz wide, the centers come back within 0.01 THz and the widths within 10%, but the depths only within about 0.15. This is repeated for 50 different noise patterns. Dips that merge into a single minimum are refused with an error message.
