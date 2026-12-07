"""
exit_waves.py
-------------
How a supersonic jet adjusts to the back pressure outside the nozzle exit, for any
gas model (shared by the closed-form and the numerical solvers).

  Pe < Pb  over-expanded:  oblique shocks compress the jet to Pb (Mach disk if too strong)
  Pe = Pb  perfectly expanded
  Pe > Pb  under-expanded: Prandtl-Meyer expansion fans expand the jet to Pb

Jet states always satisfy the energy equation h + V^2/2 = h0 with the chosen gas
model. Wave angles use the ratio of specific heats evaluated at the exit
temperature (exact for constant cp; a frozen-gamma approximation for cp(T)).
"""

import numpy as np

from . import shocks


def _jet(model, T, P, h0):
    V = float(np.sqrt(max(2.0 * (h0 - float(model.h(T))), 0.0)))
    return {"T": float(T), "P": float(P), "V": V, "M": V / float(model.a(T))}


def exit_waves(model, Me, Pe, Te, P0_exit, T0, Pb, design_tol=2e-3):
    """Return (regime, exit_flow dict or None) for a supersonic (or sonic) exit."""
    g_e = float(model.gamma(Te))
    h0 = float(model.h(T0))
    if abs(Pb - Pe) <= design_tol * Pe and Me > 1.0 + 1e-9:
        return "DESIGN", None
    if Pb > Pe:
        ef = {"type": "oblique_shock", "Pb_Pe": Pb / Pe, "gamma_exit": g_e,
              **shocks.oblique_shock_from_pressure_ratio(Me, Pb / Pe, g_e)}
        if ef.get("detached"):
            ns = shocks.normal_shock(Me, g_e)          # Mach disk approximated as a normal shock
            ef["jet"] = _jet(model, Te * ns["T2_T1"], Pe * ns["P2_P1"], h0)
        else:
            ef["jet"] = _jet(model, Te * ef["T2_T1"], Pb, h0)
        return "OVEREXPANDED", ef
    # Under-expanded: isentropic expansion of the exit flow down to Pb
    Tj = float(model.T_isentropic(Pb, P0_exit, T0))
    jet = _jet(model, Tj, Pb, h0)
    Mj = jet["M"]
    nu_e = float(shocks.prandtl_meyer_nu(max(Me, 1.0), g_e))
    nu_j = float(shocks.prandtl_meyer_nu(max(Mj, 1.0), g_e))
    ef = {"type": "expansion_fan", "M_jet": Mj, "turning_deg": float(np.degrees(nu_j - nu_e)),
          "mu_e_deg": float(np.degrees(np.arcsin(1.0 / max(Me, 1.0)))),
          "mu_j_deg": float(np.degrees(np.arcsin(1.0 / max(Mj, 1.0)))), "gamma_exit": g_e, "jet": jet}
    return "UNDEREXPANDED", ef
