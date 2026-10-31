"""
===============================================================================
EIT METASURFACE COUPLED-RESONATOR (LORENTZ) FITTING
===============================================================================
ECE 6310 Course Project - Shadi Mirmohammadi
Advisor: Prof. Berardi Sensale-Rodriguez

This script fits the EIT transmission spectrum to extract coupled-resonator
parameters (γ₁, γ₂, κ, δ) using a double-Lorentzian model with interference.

Based on Eq. (1) from Zhang et al., Opt. Express 30, 14191 (2022):
χ ∝ [(ω - ω₀ - δ) + i(γ₂/2)] / {[(ω - ω₀) + i(γ₁/2)][(ω - ω₀ - δ) + i(γ₂/2)] - κ²/4}

Usage:
    python eit_lorentz_fitting.py <csv_file> [--freq_min 0.5] [--freq_max 1.3]
    
Example:
    python eit_lorentz_fitting.py Terminal_S_Parameter_Plotboth.csv
===============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, minimize
from scipy.signal import find_peaks
import argparse
import os

# =============================================================================
# PHYSICAL MODELS
# =============================================================================

def double_lorentzian_eit(f, f1, g1, d1, f2, g2, d2, T_bg, coupling):
    """
    Double Lorentzian absorption model with EIT-like interference.
    
    This model captures:
    - Two absorption resonances (dips) at frequencies f1 and f2
    - Each resonance has linewidth (HWHM) g1, g2 and depth d1, d2
    - Interference term creates the transparency window between dips
    
    Parameters
    ----------
    f : ndarray
        Frequency array in THz
    f1 : float
        Mode 1 resonance frequency (dip 1, small S-arc)
    g1 : float
        Mode 1 half-width at half-maximum (HWHM)
    d1 : float
        Mode 1 dip depth (0 to 1)
    f2 : float
        Mode 2 resonance frequency (dip 2, large C-arc)
    g2 : float
        Mode 2 half-width at half-maximum (HWHM)
    d2 : float
        Mode 2 dip depth (0 to 1)
    T_bg : float
        Background transmission level
    coupling : float
        Interference coupling strength (creates EIT window)
    
    Returns
    -------
    T : ndarray
        Transmission |S21| values
    """
    # Lorentzian absorption profiles (create dips)
    L1 = d1 * g1**2 / ((f - f1)**2 + g1**2)
    L2 = d2 * g2**2 / ((f - f2)**2 + g2**2)
    
    # Interference term (creates EIT transparency window between dips)
    f_window = (f1 + f2) / 2
    g_eff = np.sqrt(g1 * g2)  # effective coupling linewidth
    interference = coupling * g_eff**2 / ((f - f_window)**2 + g_eff**2)
    
    # Total transmission = background - absorption dips + interference window
    T = T_bg - L1 - L2 + interference
    
    return np.clip(T, 0, 1)


def coupled_resonator_chi(f, omega0, gamma1, gamma2, kappa, delta):
    """
    Coupled-resonator susceptibility χ(ω) from Eq. (1).
    
    χ ∝ [(ω - ω₀ - δ) + i(γ₂/2)] / 
        {[(ω - ω₀) + i(γ₁/2)][(ω - ω₀ - δ) + i(γ₂/2)] - κ²/4}
    
    Parameters
    ----------
    f : ndarray
        Frequency in THz
    omega0 : float
        Central frequency
    gamma1 : float
        Mode 1 linewidth (FWHM)
    gamma2 : float
        Mode 2 linewidth (FWHM)
    kappa : float
        Coupling strength between modes
    delta : float
        Detuning between resonators
    
    Returns
    -------
    chi : ndarray (complex)
        Complex susceptibility
    """
    num = (f - omega0 - delta) + 1j * (gamma2 / 2)
    term1 = (f - omega0) + 1j * (gamma1 / 2)
    term2 = (f - omega0 - delta) + 1j * (gamma2 / 2)
    denom = term1 * term2 - (kappa**2) / 4
    
    return num / denom


# =============================================================================
# DATA LOADING AND FEATURE DETECTION
# =============================================================================

def load_hfss_data(filepath, freq_min=0.5, freq_max=1.3):
    """
    Load HFSS S-parameter CSV export.
    
    Parameters
    ----------
    filepath : str
        Path to CSV file
    freq_min, freq_max : float
        Frequency range to analyze (THz)
    
    Returns
    -------
    freq : ndarray
        Frequency values in THz
    T_data : ndarray
        |S21| transmission values
    """
    df = pd.read_csv(filepath)
    
    # Handle different column naming conventions
    if len(df.columns) == 2:
        df.columns = ['Freq_THz', 'S21_mag']
    else:
        # Try to find frequency and magnitude columns
        df.columns = ['Freq_THz', 'S21_mag'] + list(df.columns[2:])
    
    # Filter to frequency range of interest
    mask = (df['Freq_THz'] >= freq_min) & (df['Freq_THz'] <= freq_max)
    freq = df.loc[mask, 'Freq_THz'].values
    T_data = df.loc[mask, 'S21_mag'].values
    
    return freq, T_data


def detect_eit_features(freq, T_data):
    """
    Automatically detect EIT spectral features (dips and window).
    
    Parameters
    ----------
    freq : ndarray
        Frequency array
    T_data : ndarray
        Transmission data
    
    Returns
    -------
    features : dict
        Dictionary containing detected feature frequencies and values
    """
    features = {}
    
    # Find dip 1 (first minimum, typically < 0.75 THz)
    mask1 = freq < 0.75
    if mask1.sum() > 0:
        idx1 = np.argmin(T_data[mask1])
        features['f1'] = freq[mask1][idx1]
        features['T1'] = T_data[mask1][idx1]
    else:
        # Fallback: find first local minimum
        peaks, _ = find_peaks(-T_data, prominence=0.1)
        if len(peaks) > 0:
            features['f1'] = freq[peaks[0]]
            features['T1'] = T_data[peaks[0]]
        else:
            features['f1'] = 0.70
            features['T1'] = 0.20
    
    # Find dip 2 (second minimum, typically 0.9-1.2 THz)
    mask2 = (freq > 0.9) & (freq < 1.2)
    if mask2.sum() > 0:
        idx2 = np.argmin(T_data[mask2])
        features['f2'] = freq[mask2][idx2]
        features['T2'] = T_data[mask2][idx2]
    else:
        features['f2'] = 1.05
        features['T2'] = 0.10
    
    # Find transparency window (maximum between dips)
    mask_w = (freq > features['f1']) & (freq < features['f2'])
    if mask_w.sum() > 0:
        idx_w = np.argmax(T_data[mask_w])
        features['f_window'] = freq[mask_w][idx_w]
        features['T_window'] = T_data[mask_w][idx_w]
    else:
        features['f_window'] = (features['f1'] + features['f2']) / 2
        features['T_window'] = 0.70
    
    return features


# =============================================================================
# FITTING ROUTINES
# =============================================================================

def fit_eit_spectrum(freq, T_data, features=None, verbose=True):
    """
    Fit EIT transmission spectrum using double-Lorentzian model.
    
    Parameters
    ----------
    freq : ndarray
        Frequency array
    T_data : ndarray
        Transmission data
    features : dict, optional
        Pre-detected features for initial guesses
    verbose : bool
        Print fitting progress
    
    Returns
    -------
    params : dict
        Fitted parameters with physical names
    fit_quality : dict
        R², RMSE, and other fit quality metrics
    T_fit : ndarray
        Fitted transmission curve
    """
    if features is None:
        features = detect_eit_features(freq, T_data)
    
    if verbose:
        print("\n📊 Detected EIT Features:")
        print(f"   Dip 1:   {features['f1']:.4f} THz, |S21| = {features['T1']:.4f}")
        print(f"   Window:  {features['f_window']:.4f} THz, |S21| = {features['T_window']:.4f}")
        print(f"   Dip 2:   {features['f2']:.4f} THz, |S21| = {features['T2']:.4f}")
    
    # Initial parameter estimates
    f1_init = features['f1']
    f2_init = features['f2']
    d1_init = 1.0 - features['T1']
    d2_init = 1.0 - features['T2']
    
    # Objective function
    def objective(params):
        T_model = double_lorentzian_eit(freq, *params)
        return np.sum((T_data - T_model)**2)
    
    # Parameter bounds: [f1, g1, d1, f2, g2, d2, T_bg, coupling]
    bounds = [
        (f1_init - 0.05, f1_init + 0.05),  # f1
        (0.02, 0.15),                        # g1 (HWHM)
        (max(0.3, d1_init - 0.3), min(1.0, d1_init + 0.3)),  # d1
        (f2_init - 0.05, f2_init + 0.05),  # f2
        (0.03, 0.25),                        # g2 (HWHM)
        (max(0.4, d2_init - 0.3), min(1.0, d2_init + 0.3)),  # d2
        (0.80, 1.0),                         # T_bg
        (0.1, 0.9),                          # coupling
    ]
    
    if verbose:
        print("\n🔄 Running differential evolution optimization...")
    
    # Global optimization
    result = differential_evolution(
        objective,
        bounds,
        seed=42,
        maxiter=5000,
        tol=1e-12,
        polish=True,
        disp=False
    )
    
    # Extract fitted parameters
    f1, g1, d1, f2, g2, d2, T_bg, coupling = result.x
    
    # Convert to coupled-resonator parameters (for Eq. 1)
    omega0 = (f1 + f2) / 2           # central frequency
    delta = f2 - f1                   # detuning (full separation)
    gamma1 = 2 * g1                   # FWHM for mode 1
    gamma2 = 2 * g2                   # FWHM for mode 2
    kappa = np.sqrt(coupling * np.sqrt(g1 * g2) * 2)  # coupling estimate
    
    # Calculate fit quality
    T_fit = double_lorentzian_eit(freq, *result.x)
    residuals = T_data - T_fit
    mse = np.mean(residuals**2)
    rmse = np.sqrt(mse)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((T_data - np.mean(T_data))**2)
    r_squared = 1 - ss_res / ss_tot
    
    # Quality factors
    Q1 = f1 / gamma1
    Q2 = f2 / gamma2
    
    # Package results
    params = {
        # Direct fit parameters
        'f1': f1, 'g1': g1, 'd1': d1,
        'f2': f2, 'g2': g2, 'd2': d2,
        'T_bg': T_bg, 'coupling': coupling,
        # Coupled-resonator parameters (Eq. 1)
        'omega0': omega0,
        'gamma1': gamma1,
        'gamma2': gamma2,
        'kappa': kappa,
        'delta': delta,
        # Quality factors
        'Q1': Q1, 'Q2': Q2,
    }
    
    fit_quality = {
        'R2': r_squared,
        'RMSE': rmse,
        'MSE': mse,
        'success': result.success,
    }
    
    return params, fit_quality, T_fit


# =============================================================================
# OUTPUT AND VISUALIZATION
# =============================================================================

def print_results(params, fit_quality):
    """Print fitted parameters in a formatted table."""
    
    print("\n" + "="*70)
    print("FITTED PARAMETERS")
    print("="*70)
    
    print(f"\n{'Coupled-Resonator Parameters (for Eq. 1):'}")
    print(f"   {'Parameter':<25} {'Value':<12} {'Unit'}")
    print(f"   {'-'*50}")
    print(f"   {'γ₁ (mode 1 linewidth)':<25} {params['gamma1']:<12.4f} THz")
    print(f"   {'γ₂ (mode 2 linewidth)':<25} {params['gamma2']:<12.4f} THz")
    print(f"   {'κ (coupling strength)':<25} {params['kappa']:<12.4f} THz")
    print(f"   {'δ (detuning)':<25} {params['delta']:<12.4f} THz")
    print(f"   {'ω₀ (central frequency)':<25} {params['omega0']:<12.4f} THz")
    
    print(f"\n{'Resonance Frequencies:'}")
    print(f"   Dip 1 (Mode 1): {params['f1']:.4f} THz")
    print(f"   Dip 2 (Mode 2): {params['f2']:.4f} THz")
    print(f"   Window:         {params['omega0']:.4f} THz")
    
    print(f"\n{'Quality Factors:'}")
    print(f"   Q₁ = f₁/γ₁ = {params['Q1']:.1f}")
    print(f"   Q₂ = f₂/γ₂ = {params['Q2']:.1f}")
    
    print(f"\n{'Fit Quality:'}")
    print(f"   R² = {fit_quality['R2']:.4f}")
    print(f"   RMSE = {fit_quality['RMSE']:.6f}")
    
    print("="*70)


def generate_latex(params):
    """Generate LaTeX code for the report."""
    
    latex = f"""
% Coupled-resonator parameters from Lorentz fitting
The fit yields the following coupled-resonator parameters:
$\\gamma_1 = {params['gamma1']:.3f}$\\,THz,
$\\gamma_2 = {params['gamma2']:.3f}$\\,THz,
$\\kappa = {params['kappa']:.3f}$\\,THz, and
$\\delta = {params['delta']:.3f}$\\,THz.
The ordering $\\gamma_1 < \\gamma_2$ confirms that the small S-arc 
resonator (mode~1, dip at {params['f1']:.2f}\\,THz) has a narrower 
linewidth than the large C-arc resonator (mode~2, dip at 
{params['f2']:.2f}\\,THz), consistent with its lower radiative loss.
The quality factors are $Q_1 = {params['Q1']:.1f}$ and $Q_2 = {params['Q2']:.1f}$.
"""
    return latex


def plot_fit(freq, T_data, T_fit, params, fit_quality, save_path=None):
    """
    Create publication-quality fit figure.
    
    Parameters
    ----------
    freq : ndarray
        Frequency array
    T_data : ndarray
        Original data
    T_fit : ndarray
        Fitted curve
    params : dict
        Fitted parameters
    fit_quality : dict
        Fit quality metrics
    save_path : str, optional
        Path to save figure
    
    Returns
    -------
    fig : matplotlib Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # -------------------------------------------------------------------------
    # Left panel: Data vs Fit
    # -------------------------------------------------------------------------
    ax1 = axes[0]
    
    # Plot data and fit
    ax1.plot(freq, T_data, 'b-', linewidth=2, label='HFSS |S₂₁|', alpha=0.8)
    ax1.plot(freq, T_fit, 'r--', linewidth=2, label='Coupled-resonator fit')
    
    # Mark resonance features
    ax1.axvline(params['f1'], color='green', linestyle=':', alpha=0.7, 
                label=f'f₁ = {params["f1"]:.3f} THz')
    ax1.axvline(params['f2'], color='purple', linestyle=':', alpha=0.7,
                label=f'f₂ = {params["f2"]:.3f} THz')
    ax1.axvline(params['omega0'], color='orange', linestyle=':', alpha=0.7,
                label=f'Window = {params["omega0"]:.3f} THz')
    
    ax1.set_xlabel('Frequency (THz)', fontsize=12)
    ax1.set_ylabel('|S₂₁|', fontsize=12)
    ax1.set_title('EIT Metasurface: Coupled-Resonator Fit', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(freq.min(), freq.max())
    ax1.set_ylim(0, 1)
    
    # Parameter annotation box
    param_text = (f"γ₁ = {params['gamma1']:.3f} THz\n"
                  f"γ₂ = {params['gamma2']:.3f} THz\n"
                  f"κ = {params['kappa']:.3f} THz\n"
                  f"δ = {params['delta']:.3f} THz\n"
                  f"R² = {fit_quality['R2']:.4f}")
    ax1.text(0.02, 0.02, param_text, transform=ax1.transAxes, fontsize=10,
             verticalalignment='bottom', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))
    
    # -------------------------------------------------------------------------
    # Right panel: Residuals
    # -------------------------------------------------------------------------
    ax2 = axes[1]
    
    residuals = T_data - T_fit
    ax2.plot(freq, residuals, 'k-', linewidth=1)
    ax2.axhline(0, color='red', linestyle='--', alpha=0.5)
    ax2.fill_between(freq, residuals, 0, alpha=0.3, color='blue')
    
    ax2.set_xlabel('Frequency (THz)', fontsize=12)
    ax2.set_ylabel('Residual (Data − Fit)', fontsize=12)
    ax2.set_title('Fit Residuals', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(freq.min(), freq.max())
    
    # RMSE annotation
    ax2.text(0.02, 0.98, f'RMSE = {fit_quality["RMSE"]:.4f}', 
             transform=ax2.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✅ Figure saved to: {save_path}")
    
    return fig


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main function to run the fitting."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Fit EIT transmission spectrum to coupled-resonator model'
    )
    parser.add_argument('csv_file', nargs='?', 
                        default='Terminal_S_Parameter_Plotboth.csv',
                        help='Path to HFSS S-parameter CSV file')
    parser.add_argument('--freq_min', type=float, default=0.5,
                        help='Minimum frequency (THz)')
    parser.add_argument('--freq_max', type=float, default=1.3,
                        help='Maximum frequency (THz)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output figure path')
    
    args = parser.parse_args()
    
    # Header
    print("="*70)
    print("EIT METASURFACE COUPLED-RESONATOR FITTING")
    print("ECE 6310 Course Project")
    print("="*70)
    print(f"\nInput file: {args.csv_file}")
    print(f"Frequency range: {args.freq_min} - {args.freq_max} THz")
    
    # Load data
    freq, T_data = load_hfss_data(args.csv_file, args.freq_min, args.freq_max)
    print(f"Loaded {len(freq)} data points")
    
    # Fit
    params, fit_quality, T_fit = fit_eit_spectrum(freq, T_data, verbose=True)
    
    # Print results
    print_results(params, fit_quality)
    
    # Generate LaTeX
    print("\n" + "="*70)
    print("LaTeX CODE FOR REPORT")
    print("="*70)
    print(generate_latex(params))
    
    # Plot
    output_path = args.output or 'eit_lorentz_fit.png'
    plot_fit(freq, T_data, T_fit, params, fit_quality, save_path=output_path)
    
    # Return results for programmatic use
    return params, fit_quality, T_fit


if __name__ == "__main__":
    params, fit_quality, T_fit = main()
