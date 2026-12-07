"""
performance.py
--------------
Engineering performance indicators computed from a solved nozzle. These are what
the feedback panels, missions and comparison mode report, so every score in the
game traces back to a thermodynamic quantity.

CD nozzle (Module 2)
  Thrust            F    = mdot*Ve + (Pe - Pb)*Ae
  Specific impulse  Isp  = F / (mdot*g0)                       [s]
  Jet power         KE   = mdot*Ve^2/2                         [W]
  KE efficiency     eta  = Ve^2 / Ve,s^2, where Ve,s is the isentropic exit
                           velocity for expansion from P0 to the same Pe.
                           (eta = 1 without a shock; a shock lowers it.)
  P0 recovery           = P0,exit / P0
  Entropy generation    S_gen = mdot*(s_exit - s_0)           [W/K]
  Exergy destroyed      X_dest = T_surr * S_gen  (Gouy-Stodola) [W]
  Regime margin         relative distance of Pb from the nearest regime boundary:
                        a small margin means the flow pattern is not robust.
  Characteristic vel.   c*  = P0 At / mdot   (ASTE 475: chamber / propellant quality)
  Thrust coefficient    C_F = F / (P0 At)    (ASTE 475: nozzle quality); Isp = c* C_F / g0
"""

import numpy as np

from . import isentropic as isen
from .phase_limits import saturation_temperature, condensation_margin, equipment_warnings

G0 = 9.80665
T_SURR = 298.15


def jet_state(sol):
    """Flow state in the jet after the exit adjustment (oblique shock / fan), if any."""
    ef = sol.exit_flow
    if ef is None or "jet" not in ef:
        return dict(sol.exit)
    return dict(ef["jet"])


def _model(sol):
    if getattr(sol, "model", None) is not None:
        return sol.model
    from .gas_models import make_model
    return make_model(sol.gas, False)


def cd_performance(sol, T_surr=T_SURR):
    """Dictionary of performance indicators and warning messages for a CD-nozzle solution."""
    gas = sol.gas
    model = _model(sol)
    info = getattr(sol, "info", {}) or {}
    out = {"warnings": list(equipment_warnings(info.get("P_inj", sol.P0), sol.T0))}
    if sol.regime == "NO_FLOW" or sol.mdot <= 0:
        out.update(thrust=0.0, Isp=0.0, jet_power=0.0, eta_KE=np.nan, P0_recovery=1.0,
                   S_gen=0.0, X_dest=0.0, regime_margin=np.nan, margin_boundary="-",
                   condensation_margin=np.nan, jet=None, c_star=np.nan, C_F=np.nan)
        return out

    e = sol.exit
    T_es = float(model.T_isentropic(e["P"], sol.P0, sol.T0))       # isentropic exit at the same Pe
    Ve_s_sq = 2.0 * (float(model.h(sol.T0)) - float(model.h(T_es)))
    eta_KE = e["V"] ** 2 / Ve_s_sq if Ve_s_sq > 0 else np.nan
    S_gen = sol.mdot * float(sol.s[-1]) + 0.0  # (+0.0 avoids printing -0.0)
    jet = jet_state(sol)

    # Distance to the nearest regime boundary
    c = sol.crit
    bounds = {"choking (P_choke)": c.P_choke}
    if not sol.geom.converging_only:
        bounds.update({"shock-at-exit (P_exit-shock)": c.P_exit_shock, "design (P_design)": c.P_design})
    name, Pbd = min(bounds.items(), key=lambda kv: abs(sol.Pb - kv[1]) / kv[1])
    margin = abs(sol.Pb - Pbd) / Pbd

    T_all = np.append(sol.T, jet["T"])
    P_all = np.append(sol.P, jet["P"])
    cmargin = condensation_margin(gas, T_all, P_all)

    At = info.get("At_geom", sol.geom.A_throat)
    c_star = sol.P0 * At / sol.mdot
    C_F = sol.thrust / (sol.P0 * At)
    out.update(c_star=c_star, C_F=C_F)
    out.update(thrust=sol.thrust, Isp=sol.thrust / (sol.mdot * G0), jet_power=0.5 * sol.mdot * e["V"] ** 2,
               eta_KE=eta_KE, P0_recovery=float(sol.P0_local[-1] / sol.P0), S_gen=S_gen,
               X_dest=T_surr * S_gen, regime_margin=margin, margin_boundary=name,
               condensation_margin=cmargin, jet=jet)

    if sol.regime != "DESIGN" and margin < 0.03:
        out["warnings"].append(f"Operating within {margin*100:.1f}% of the {name} boundary: a small change "
                               "in back pressure would change the flow pattern (unstable operating point).")
    if cmargin < 0:
        out["warnings"].append(f"The gas cools to {-cmargin:.0f} K below its approximate saturation temperature: "
                               "condensation would occur and the ideal-gas model is no longer valid.")
    return out


def energy_stations(sol):
    """
    Property table at the key stations: reservoir, inlet, throat, both sides of a
    shock, exit and jet. h is measured from 0 K (h = cp*T for constant cp), so h + V^2/2 = h0 must
    stay constant in an adiabatic nozzle, including across the shock.
    """
    model = _model(sol)
    hf = lambda T: float(model.h(T))

    def row(name, M, T, P, V, P0loc, s):
        return {"Station": name, "M": M, "P [kPa]": P / 1e3, "T [K]": T, "V [m/s]": V,
                "h [kJ/kg]": hf(T) / 1e3, "V²/2 [kJ/kg]": 0.5 * V ** 2 / 1e3,
                "h0 [kJ/kg]": (hf(T) + 0.5 * V ** 2) / 1e3, "P0 [kPa]": P0loc / 1e3,
                "s - s0 [J/(kg K)]": s}

    rows = [row("Reservoir", 0.0, sol.T0, sol.P0, 0.0, sol.P0, 0.0)]
    if sol.regime == "NO_FLOW":
        return rows
    rows.append(row("Inlet", sol.M[0], sol.T[0], sol.P[0], sol.V[0], sol.P0_local[0], sol.s[0]))
    it = int(np.argmin(np.abs(sol.x - sol.geom.x_throat)))
    rows.append(row("Throat", sol.M[it], sol.T[it], sol.P[it], sol.V[it], sol.P0_local[it], sol.s[it]))
    if sol.shock:
        i1 = int(np.searchsorted(sol.x, sol.shock["x"], side="left"))
        rows.append(row("Before shock", sol.M[i1], sol.T[i1], sol.P[i1], sol.V[i1], sol.P0_local[i1], sol.s[i1]))
        rows.append(row("After shock", sol.M[i1 + 1], sol.T[i1 + 1], sol.P[i1 + 1], sol.V[i1 + 1],
                        sol.P0_local[i1 + 1], sol.s[i1 + 1]))
    rows.append(row("Exit", sol.M[-1], sol.T[-1], sol.P[-1], sol.V[-1], sol.P0_local[-1], sol.s[-1]))
    if sol.exit_flow:
        j = jet_state(sol)
        rows.append(row("Jet (after exit waves)", j["M"], j["T"], j["P"], j["V"], np.nan, np.nan))
    return rows


def sssf_performance(res, gas, T_surr=T_SURR):
    """Performance indicators for a Module-1 SSSF nozzle."""
    T_sat2 = float(saturation_temperature(gas, res.P2))
    return {
        "KE_power": res.KE_rate_out,
        "eta_N": res.V2 ** 2 / res.V2s ** 2 if res.V2s > 0 else np.nan,
        "S_gen": res.S_gen,
        "X_dest": T_surr * res.S_gen,
        "T_sat_exit": T_sat2,
        "condensation_margin": res.T2 - T_sat2,
    }
