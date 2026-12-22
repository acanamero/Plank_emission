"""
Planck function, Wien's displacement law and the Stefan-Boltzmann law.

To use it with other values, change only the SETTINGS section and run again:
    python planck.py
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import h, c, k, sigma, Wien as b_wien   # CODATA constants (SI)
from scipy.integrate import trapezoid

# ─────────────── SETTINGS ───────────────
temperatures = [3000, 4000, 5000, 5772, 7000]    # K
lam = np.linspace(10e-9, 3000e-9, 5000)          # wavelengths to plot [m]
nu = np.linspace(1e12, 1.2e15, 5000)             # frequencies to plot [Hz]


# ─────────────── PLANCK FUNCTION ───────────────
def B_lam(lam, T):
    """Spectral radiance per unit wavelength [W m⁻² sr⁻¹ m⁻¹]."""
    with np.errstate(over="ignore"):
        return 2 * h * c**2 / lam**5 / np.expm1(h * c / (lam * k * T))


def B_nu(nu, T):
    """Spectral radiance per unit frequency [W m⁻² sr⁻¹ Hz⁻¹]."""
    with np.errstate(over="ignore"):
        return 2 * h * nu**3 / c**2 / np.expm1(h * nu / (k * T))


# ─────────────── PLOT ───────────────
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
for T in temperatures:
    a1.plot(lam * 1e9, B_lam(lam, T), label=f"{T} K")
    a2.plot(nu * 1e-12, B_nu(nu, T), label=f"{T} K")
a1.set(xlabel="λ [nm]", ylabel="B_λ [W m⁻² sr⁻¹ m⁻¹]", title="Planck in wavelength")
a2.set(xlabel="ν [THz]", ylabel="B_ν [W m⁻² sr⁻¹ Hz⁻¹]", title="Planck in frequency")
for a in (a1, a2):
    a.legend()
fig.tight_layout()


# ─────────────── WIEN'S LAW ───────────────
# Find the peak of the computed curve and compare it with λ_max = b / T.
print("WIEN'S LAW")
print(f"{'T [K]':>7} {'λ_max calc [nm]':>16} {'b/T [nm]':>10} {'λ_max·T [m K]':>15}")
for T in temperatures:
    grid = np.linspace(0.9, 1.1, 200_001) * b_wien / T   # fine grid around the peak
    lam_max = grid[np.argmax(B_lam(grid, T))]
    a1.plot(lam_max * 1e9, B_lam(lam_max, T), "k.")       # mark the peak on the plot
    print(f"{T:7.0f} {lam_max*1e9:16.2f} {b_wien/T*1e9:10.2f} {lam_max*T:15.6e}")
print(f"Theoretical Wien constant b = {b_wien:.6e} m K\n")

# Note: the frequency peak is NOT at c/λ_max. It satisfies ν_max = 2.821 k T / h.


# ─────────────── STEFAN-BOLTZMANN LAW ───────────────
# Integrate the Planck curve numerically, F = π ∫ B_λ dλ, and compare with σ T⁴.
print("STEFAN-BOLTZMANN LAW")
print(f"{'T [K]':>7} {'π∫B_λ dλ':>12} {'π∫B_ν dν':>12} {'σT⁴':>12} {'error':>9}")
for T in temperatures:
    x = np.logspace(-3, 3, 20_000)              # x = λ / λ_max, covers the whole curve
    l = x * b_wien / T
    n = c / l[::-1]                              # same frequencies, in increasing order
    F_lam = np.pi * trapezoid(B_lam(l, T), l)
    F_nu = np.pi * trapezoid(B_nu(n, T), n)
    F_sb = sigma * T**4
    print(f"{T:7.0f} {F_lam:12.5e} {F_nu:12.5e} {F_sb:12.5e} {abs(F_lam/F_sb-1):9.1e}")
print(f"(flux in W m⁻²; σ = {sigma:.6e} W m⁻² K⁻⁴)")

plt.show()
