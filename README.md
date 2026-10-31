# EIT Metasurface Coupled-Resonator Fit

Course project for ECE 6310, Advanced Electromagnetic Fields (Prof. Berardi Sensale-Rodriguez), University of Utah. I rebuilt a published EIT-like terahertz metasurface in Ansys HFSS and fit its transmission spectrum with a coupled-resonator (two-Lorentzian interference) model to extract the damping rates γ₁ and γ₂, the coupling κ and the detuning δ.

On the HFSS spectrum of the project, the fit gives γ₁ = 0.110, γ₂ = 0.400, κ = 0.338 and δ = 0.283 THz. Write-up: [EIT-like terahertz metasurface](https://shadi-mirmohammadi.github.io/projects/eit-metasurface/).

## Usage

Python 3 with numpy, pandas, scipy and matplotlib.

```
python eit_lorentz_fitting.py Terminal_S_Parameter_Plotboth.csv --freq_min 0.5 --freq_max 1.3 --output eit_lorentz_fit.png
```

The input is the HFSS S-parameter export (CSV). The script fits with differential evolution followed by a local refinement, prints the parameters and fit quality, and saves a figure of the data with the fit.

The HFSS export is not included.
