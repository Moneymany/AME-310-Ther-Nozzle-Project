"""
phase_limits.py
---------------
Operating limits used for warning indicators.

1) Condensation limit. A nozzle expansion can cool the gas so much that it would
   condense (or, for CO2, freeze). Below that temperature the ideal-gas model is no
   longer valid. The saturation temperature at local pressure P is estimated with
   the Clausius-Clapeyron equation anchored at the normal boiling point Tb (1 atm):

        1/Tsat = 1/Tb - (R/h_fg) * ln(P / 101325)

   This is an approximation (constant h_fg); it is used only as a warning, never in
   the energy or entropy balances. For air the nitrogen-like dew point is used.

2) Equipment ratings of the virtual test stand (reservoir pressure and temperature).
"""

import numpy as np

P_ATM = 101325.0

# (normal boiling / sublimation temperature [K], latent heat [J/kg])
_SAT_DATA = {
    "Air": (78.8, 205e3),
    "Nitrogen": (77.4, 199e3),
    "Oxygen": (90.2, 213e3),
    "Helium": (4.22, 20.7e3),
    "Argon": (87.3, 161e3),
    "Carbon dioxide": (194.7, 571e3),   # sublimation (dry ice) at 1 atm
    "Hydrogen": (20.3, 446e3),
    "Methane": (111.7, 510e3),
    "Steam (ideal gas)": (373.15, 2257e3),
}

# Rated limits of the virtual equipment
EQUIPMENT_LIMITS = {
    "P0_max": 10.0e6,   # Pa, reservoir / pressure-vessel rating
    "T0_max": 2500.0,   # K, nozzle wall material limit (stagnation temperature)
}


def saturation_temperature(gas, P):
    """Approximate condensation (or sublimation) temperature [K] at pressure P [Pa]."""
    Tb, hfg = _SAT_DATA[gas.name]
    P = np.maximum(np.asarray(P, dtype=float), 1.0)
    return 1.0 / (1.0 / Tb - gas.R / hfg * np.log(P / P_ATM))


def condensation_margin(gas, T, P):
    """Minimum of T - Tsat(P) over the given states [K]. Negative means condensation."""
    return float(np.min(np.asarray(T) - saturation_temperature(gas, P)))


def equipment_warnings(P0, T0):
    """Warnings for operating beyond the rated limits of the virtual equipment."""
    w = []
    if P0 > EQUIPMENT_LIMITS["P0_max"]:
        w.append(f"Reservoir pressure {P0/1e6:.2f} MPa exceeds the vessel rating of "
                 f"{EQUIPMENT_LIMITS['P0_max']/1e6:.0f} MPa.")
    if T0 > EQUIPMENT_LIMITS["T0_max"]:
        w.append(f"Stagnation temperature {T0:.0f} K exceeds the nozzle material limit of "
                 f"{EQUIPMENT_LIMITS['T0_max']:.0f} K.")
    return w
