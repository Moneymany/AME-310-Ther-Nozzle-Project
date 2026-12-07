"""
shocks.py
---------
Normal shocks, oblique shocks and Prandtl-Meyer expansions for a calorically
perfect ideal gas.

A normal shock is a thin, adiabatic, irreversible SSSF control volume. Applying
conservation of mass, momentum and energy (Rankine-Hugoniot relations) across it
gives the jump conditions below. Because it is adiabatic, T0 is unchanged; because
it is irreversible, entropy rises and the stagnation pressure falls:

    s2 - s1 = -R ln(P02/P01) > 0
"""

import numpy as np
from scipy.optimize import brentq


# ---------------------------------------------------------------- normal shock
def normal_shock(M1, g):
    """
    Jump conditions across a normal shock with upstream Mach M1 (>= 1).

    Returns dict with M2, P2/P1, rho2/rho1, T2/T1, P02/P01 and ds/R.
    """
    M1 = float(M1)
    if M1 < 1.0:
        raise ValueError(f"A normal shock needs supersonic upstream flow (M1 = {M1:.4f}).")
    M1s = M1 * M1
    M2 = np.sqrt((1.0 + 0.5 * (g - 1.0) * M1s) / (g * M1s - 0.5 * (g - 1.0)))
    p_ratio = 1.0 + 2.0 * g / (g + 1.0) * (M1s - 1.0)
    rho_ratio = (g + 1.0) * M1s / ((g - 1.0) * M1s + 2.0)
    T_ratio = p_ratio / rho_ratio
    p0_ratio = rho_ratio ** (g / (g - 1.0)) * (1.0 / p_ratio) ** (1.0 / (g - 1.0))
    return {
        "M2": M2,
        "P2_P1": p_ratio,
        "rho2_rho1": rho_ratio,
        "T2_T1": T_ratio,
        "P02_P01": p0_ratio,
        "ds_R": -np.log(p0_ratio),  # (s2 - s1)/R
    }


def M1_from_stagnation_ratio(p0_ratio, g):
    """Upstream Mach number that produces a given P02/P01 (inverse problem, Brent's method)."""
    if not (0.0 < p0_ratio <= 1.0):
        raise ValueError("P02/P01 must lie in (0, 1].")
    if p0_ratio >= 1.0 - 1e-14:
        return 1.0
    f = lambda M: normal_shock(M, g)["P02_P01"] - p0_ratio
    return brentq(f, 1.0 + 1e-12, 50.0, xtol=1e-13, rtol=1e-13)


# --------------------------------------------------------------- oblique shock
def theta_from_beta(M1, beta, g):
    """Flow deflection angle theta [rad] from the theta-beta-M relation."""
    sb = np.sin(beta)
    num = M1 ** 2 * sb ** 2 - 1.0
    den = M1 ** 2 * (g + np.cos(2.0 * beta)) + 2.0
    return np.arctan(2.0 / np.tan(beta) * num / den)


def oblique_shock_from_pressure_ratio(M1, p_ratio, g):
    """
    Oblique shock that raises the pressure by p_ratio = P2/P1 (used for the
    over-expanded nozzle exit, where the jet must be compressed up to P_back).

    Returns dict with beta, theta (deg), Mn1, M2, P02/P01, and a 'detached' flag
    that is True if the required compression exceeds what an attached oblique
    shock can deliver (then a Mach disk / normal shock forms instead).
    """
    if p_ratio < 1.0:
        raise ValueError("Oblique shocks only compress (P2/P1 >= 1).")
    Mn1 = np.sqrt((p_ratio - 1.0) * (g + 1.0) / (2.0 * g) + 1.0)
    if Mn1 > M1:
        return {"detached": True, "Mn1": Mn1}
    beta = np.arcsin(Mn1 / M1)
    theta = theta_from_beta(M1, beta, g)
    ns = normal_shock(Mn1, g)
    M2 = ns["M2"] / np.sin(beta - theta)
    _, beta_at_max = max_deflection(M1, g)
    return {
        "detached": bool(beta > beta_at_max),  # past theta_max -> strong/detached branch
        "beta_deg": np.degrees(beta),
        "theta_deg": np.degrees(theta),
        "Mn1": Mn1,
        "M2": M2,
        "P2_P1": ns["P2_P1"],
        "T2_T1": ns["T2_T1"],
        "P02_P01": ns["P02_P01"],
        "ds_R": ns["ds_R"],
    }


def max_deflection(M1, g):
    """Maximum attached-shock deflection theta_max [rad] and the beta where it occurs."""
    betas = np.linspace(np.arcsin(1.0 / M1) + 1e-6, np.pi / 2 - 1e-6, 4000)
    thetas = theta_from_beta(M1, betas, g)
    i = int(np.argmax(thetas))
    return thetas[i], betas[i]


# ----------------------------------------------------- Prandtl-Meyer expansion
def prandtl_meyer_nu(M, g):
    """Prandtl-Meyer function nu(M) [rad], M >= 1."""
    M = np.asarray(M, dtype=float)
    a = np.sqrt((g + 1.0) / (g - 1.0))
    b = np.sqrt(M ** 2 - 1.0)
    return a * np.arctan(b / a) - np.arctan(b)


def mach_from_nu(nu, g):
    """Inverse Prandtl-Meyer function (Brent's method)."""
    if nu <= 0.0:
        return 1.0
    nu_max = 0.5 * np.pi * (np.sqrt((g + 1.0) / (g - 1.0)) - 1.0)
    if nu >= nu_max:
        raise ValueError("Turning angle exceeds the maximum Prandtl-Meyer angle.")
    return brentq(lambda M: prandtl_meyer_nu(M, g) - nu, 1.0, 1e4, xtol=1e-12)
