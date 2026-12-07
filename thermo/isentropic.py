"""
isentropic.py
-------------
One-dimensional isentropic flow relations for a calorically perfect ideal gas.

These follow from the SSSF energy equation (h0 = h + V^2/2 = const, adiabatic,
no work) combined with the isentropic relation P/rho^gamma = const:

    T0/T     = 1 + (g-1)/2 * M^2
    P0/P     = (T0/T)^(g/(g-1))
    rho0/rho = (T0/T)^(1/(g-1))
    A/A*     = (1/M) * [ (2/(g+1)) * (1 + (g-1)/2 M^2) ]^((g+1)/(2(g-1)))

Functions accept scalars or NumPy arrays unless noted.
"""

import numpy as np
from scipy.optimize import brentq


def T0_over_T(M, g):
    """Stagnation-to-static temperature ratio."""
    return 1.0 + 0.5 * (g - 1.0) * np.asarray(M, dtype=float) ** 2


def P0_over_P(M, g):
    """Stagnation-to-static pressure ratio."""
    return T0_over_T(M, g) ** (g / (g - 1.0))


def rho0_over_rho(M, g):
    """Stagnation-to-static density ratio."""
    return T0_over_T(M, g) ** (1.0 / (g - 1.0))


def area_ratio(M, g):
    """A/A* for a given Mach number (A* = sonic throat area)."""
    M = np.asarray(M, dtype=float)
    return (1.0 / M) * ((2.0 / (g + 1.0)) * T0_over_T(M, g)) ** ((g + 1.0) / (2.0 * (g - 1.0)))


def critical_pressure_ratio(g):
    """P*/P0: static/stagnation pressure ratio at M = 1 (0.5283 for g = 1.4)."""
    return (2.0 / (g + 1.0)) ** (g / (g - 1.0))


def mach_from_area_ratio(AR, g, supersonic: bool):
    """
    Invert A/A* = f(M) for one branch (scalar).

    Numerical method: Brent's bracketed root finder (scipy.optimize.brentq).
    The subsonic root lies in (0, 1) and the supersonic root in (1, 100);
    f(M) - AR changes sign exactly once on each interval, so the bracket is
    guaranteed to converge.
    """
    AR = float(AR)
    if AR < 1.0 - 1e-9:
        raise ValueError(f"A/A* = {AR:.6f} < 1 is not physically possible.")
    if AR <= 1.0 + 1e-12:
        return 1.0
    f = lambda M: area_ratio(M, g) - AR
    if supersonic:
        return brentq(f, 1.0 + 1e-12, 100.0, xtol=1e-14, rtol=1e-14, maxiter=500)
    return brentq(f, 1e-10, 1.0 - 1e-12, xtol=1e-14, rtol=1e-14, maxiter=500)


def mach_from_area_ratio_array(AR, g, supersonic):
    """Vectorized wrapper; `supersonic` may be a bool or a bool array."""
    AR = np.atleast_1d(np.asarray(AR, dtype=float))
    sup = np.broadcast_to(np.asarray(supersonic, dtype=bool), AR.shape)
    return np.array([mach_from_area_ratio(a, g, s) for a, s in zip(AR, sup)])


def mach_from_pressure_ratio(P_over_P0, g):
    """Mach number from P/P0 (closed-form inverse of P0/P)."""
    r = np.asarray(P_over_P0, dtype=float)
    return np.sqrt(2.0 / (g - 1.0) * (r ** (-(g - 1.0) / g) - 1.0))


def choked_mass_flux(P0, T0, gas):
    """
    Maximum mass flow per unit throat area, mdot/A* [kg/(s*m^2)]:

        mdot/A* = P0/sqrt(R T0) * sqrt(g) * (2/(g+1))^((g+1)/(2(g-1)))
    """
    g, R = gas.gamma, gas.R
    return P0 / np.sqrt(R * T0) * np.sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))


def mass_flow(P0, T0, A, M, gas):
    """Mass flow through area A at Mach M with stagnation state (P0, T0)."""
    g, R = gas.gamma, gas.R
    return P0 * A / np.sqrt(R * T0) * np.sqrt(g) * M * T0_over_T(M, g) ** (-(g + 1.0) / (2.0 * (g - 1.0)))
