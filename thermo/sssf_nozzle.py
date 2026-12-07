"""
sssf_nozzle.py
--------------
Module 1: the classic AME 310 SSSF nozzle (inlet state -> outlet state).

Control volume: the nozzle, steady state, steady flow, one inlet and one outlet.

Mass:    mdot = rho1 V1 A1 = rho2 V2 A2
Energy:  q + h1 + V1^2/2 = h2 + V2^2/2      (w = 0, dPE = 0, per unit mass)
         with ideal gas, constant cp: h2 - h1 = cp (T2 - T1)
Entropy: s2 - s1 = cp ln(T2/T1) - R ln(P2/P1)
         S_gen  = mdot (s2 - s1) - Qdot / T_surr   >= 0

Isentropic nozzle efficiency (Cengel definition):
         eta_N = (V2^2/2) / (V2s^2/2)
where V2s is the exit velocity of an adiabatic, reversible expansion from the
same inlet state to the same exit pressure P2.

Heat transfer: q is applied after the efficiency is used to set the exit KE,
so a heat loss (q < 0) lowers T2 rather than V2. eta_N itself is defined for an
adiabatic nozzle, so set q = 0 to reproduce textbook problems.
"""

from dataclasses import dataclass, field
import numpy as np

from .isentropic import critical_pressure_ratio


@dataclass
class SSSFResult:
    T1: float
    P1: float
    V1: float
    T2: float
    P2: float
    V2: float
    T2s: float
    V2s: float
    M1: float
    M2: float
    mdot: float
    A1: float
    A2: float
    ds: float           # J/(kg*K)
    S_gen: float        # W/K
    Qdot: float         # W
    KE_rate_out: float  # W, mdot * V2^2/2
    T01: float
    P01: float
    choke_warning: bool
    warnings: list = field(default_factory=list)
    valid: bool = True
    model: object = None


def solve_sssf_nozzle(gas, P1, T1, V1, P2, eta=1.0, q=0.0, mdot=1.0, T_surr=298.15, variable_cp=False):
    """
    Solve an SSSF nozzle.

    Parameters (SI): P1, P2 [Pa]; T1 [K]; V1 [m/s]; eta [-]; q [J/kg] (+ into gas);
    mdot [kg/s]; T_surr [K]: temperature of the boundary where heat crosses (the surroundings for
    a heat loss, the heat source for heat addition), used in S_gen = mdot*ds - Qdot/T_surr.
    variable_cp: False = constant specific heats (AME 310); True = cp(T) gas model, where the
    same balances are written with h(T) and s0(T) instead of cp*T and cp*ln T.
    """
    from .gas_models import make_model
    model = make_model(gas, variable_cp)
    R = gas.R
    warnings = []
    valid = True

    if P2 >= P1:
        warnings.append("Outlet pressure >= inlet pressure: the flow would decelerate "
                        "(that is a diffuser, not a nozzle).")
        valid = False
    if not (0.0 < eta <= 1.0):
        warnings.append("Nozzle efficiency must satisfy 0 < eta <= 1 "
                        "(eta > 1 would violate the second law).")
        valid = False

    # Isentropic reference expansion: s0(T2s) = s0(T1) + R ln(P2/P1)
    h1 = float(model.h(T1))
    T2s = float(model.T_isentropic(P2, P1, T1))
    V2s_sq = V1 ** 2 + 2.0 * (h1 - float(model.h(T2s)))
    V2s = np.sqrt(max(V2s_sq, 0.0))

    # Actual exit KE from efficiency, then energy balance for h2 (and T2)
    V2 = np.sqrt(max(eta * V2s_sq, 0.0))
    h2 = h1 + q + 0.5 * (V1 ** 2 - V2 ** 2)
    T2 = float(model.T_from_h(h2)) if h2 > 0 else -1.0
    if T2 <= 0.0:
        warnings.append("Computed exit temperature is <= 0 K: the requested heat removal "
                        "or expansion is not physically possible.")
        valid = False
        T2 = max(T2, 1e-6)

    rho1 = P1 / (R * T1)
    rho2 = P2 / (R * T2)
    A1 = mdot / (rho1 * V1) if V1 > 0 else np.inf
    A2 = mdot / (rho2 * V2) if V2 > 0 else np.inf
    M1 = V1 / float(model.a(T1))
    M2 = V2 / float(model.a(T2))

    ds = float(model.entropy(T2, P2, T1, P1))
    Qdot = mdot * q
    S_gen = mdot * ds - Qdot / T_surr
    if S_gen < -1e-9 * max(1.0, abs(mdot * ds)):
        msg = f"Entropy generation is negative ({S_gen:.4g} W/K): this operating point violates the second law."
        if q > 0:
            msg += (f" Heat cannot flow into the gas from a boundary at {T_surr:.0f} K, which is colder than the "
                    "gas: raise the heat-source temperature.")
        warnings.append(msg)
        valid = False

    # Inlet stagnation state -> can a simple converging nozzle reach P2?
    T01 = float(model.T_from_h(h1 + 0.5 * V1 ** 2))
    P01 = float(model.stagnation_pressure(T1, P1, T01))
    crit_ratio = model.sonic(P01, T01)[0] / P01
    choke = P2 / P01 < crit_ratio
    if choke:
        warnings.append(
            f"P2/P01 = {P2 / P01:.3f} is below the critical ratio {crit_ratio:.4f}: "
            "the exit must be supersonic, which needs a converging-diverging nozzle "
            "(see Module 2). A converging-only nozzle would choke.")
    if A2 > A1 and M1 < 1 and M2 < 1:
        warnings.append("Exit area exceeds inlet area while the flow stays subsonic: "
                        "check your inlet velocity (subsonic nozzles converge).")

    res = SSSFResult(T1, P1, V1, T2, P2, V2, T2s, V2s, M1, M2, mdot, A1, A2, ds, S_gen,
                      Qdot, 0.5 * mdot * V2 ** 2, T01, P01, choke, warnings, valid)
    res.model = model
    return res


def sssf_path_profile(res, gas, n=300):
    """
    Illustrative internal path between the computed inlet (1) and exit (2) states, used
    only to draw and animate the Module-1 nozzle. The endpoint states are exact; inside
    the nozzle the process is taken as polytropic, P v^n = const, with the exponent
    chosen so the path passes through both endpoints:

        T/T1 = (P/P1)^k,   k = (n-1)/n = ln(T2/T1) / ln(P2/P1)

    Pressure falls linearly along x, heat transfer q is added in proportion to the
    pressure drop, and V(x) follows from the energy balance at every station. The
    area then comes from continuity, A = mdot / (rho V), so the drawn shape is the one
    this flow would actually need (it develops a throat if the flow goes supersonic).
    """
    R = gas.R
    model = res.model if res.model is not None else __import__("thermo.gas_models", fromlist=["x"]).make_model(gas, False)
    P = np.linspace(res.P1, res.P2, n)
    f = (res.P1 - P) / (res.P1 - res.P2)                 # fraction of the pressure drop
    k = np.log(res.T2 / res.T1) / np.log(res.P2 / res.P1)
    T = res.T1 * (P / res.P1) ** k
    q = res.Qdot / res.mdot if res.mdot > 0 else 0.0
    V = np.sqrt(np.maximum(res.V1 ** 2 + 2.0 * (model.h(res.T1) - model.h(T)) + 2.0 * q * f, 1e-6))
    rho = P / (R * T)
    A = res.mdot / (rho * V)
    r = np.sqrt(A / np.pi)
    L = 6.0 * float(np.max(r))
    x = f * L
    M = V / model.a(T)
    return {"x": x, "P": P, "T": T, "V": V, "rho": rho, "A": A, "r": r, "M": M, "L": L}
