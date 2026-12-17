# EIT Metasurface Line-Shape Fit

Course project for ECE 6310, Advanced Electromagnetic Fields (Prof. Berardi Sensale-Rodriguez), University of Utah. I rebuilt a published EIT-like terahertz metasurface in Ansys HFSS and fit its transmission spectrum with two Lorentzian dips and a Lorentzian peak at their midpoint.

On the HFSS spectrum of the project, the fit reaches R² = 0.96 on |S21| and gives full widths at half maximum of γ₁ = 0.110 and γ₂ = 0.400 THz for the two dips. Write-up: [EIT-like terahertz metasurface](https://shadi-mirmohammadi.github.io/projects/eit-metasurface/).

## Usage

Python 3 with numpy, pandas, scipy and matplotlib.

```
python eit_lorentz_fitting.py Terminal_S_Parameter_Plotboth.csv --freq_min 0.5 --freq_max 1.3 --output eit_lorentz_fit.png
```

The input is the HFSS S-parameter export (CSV). The script fits with differential evolution followed by a local refinement, prints the parameters and fit quality, and saves a figure of the data with the fit.

The HFSS export is not included.
