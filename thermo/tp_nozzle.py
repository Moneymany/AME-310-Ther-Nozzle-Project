"""
tp_nozzle.py
------------
General quasi-1D nozzle solver for ANY gas model (used when the constant-specific-
heat assumption is switched off). No closed-form gas-dynamic tables are used:
everything comes from the conservation laws and the gas model's h(T), s0(T).

Isentropic flow from a reservoir (P0, T0) is parameterised by the static pressure P:
    s0(T) = s0(T0) + R ln(P/P0)          (isentropic)        -> T(P)
    V     = sqrt(2 [h(T0) - h(T)])         (energy, adiabatic) -> V(P)
    G     = rho V = P V / (R T)            (mass flux)
G(P) has a single maximum G* at the throat (where V equals the local speed of sound).
Continuity, mdot = G A, then gives the pressure at each area by inverting
    G(P) = mdot / A
on the subsonic branch (P* < P < P0) or the supersonic branch (P < P*).

Numerical methods
  * Inversion of G(P): vectorised bisection in log P (100 halvings, machine precision)
  * Sonic point: Brent's method on V(P) - a(T(P)) = 0
  * Normal shock: Rankine-Hugoniot equations solved for the density ratio with Brent's
    method, using h(T) for the energy equation
  * Shock position: Brent's method on Pe(x_s) - Pb = 0 (same as the closed-form solver)

With the ConstantCp model this solver reproduces the closed-form solver to about
1e-9; that agreement is part of the validation evidence.
"""

import numpy as np
from scipy.optimize import brentq

from .cd_nozzle import NozzleSolution, CriticalPressures, NozzleGeometry
from .exit_waves import exit_waves


# ----------------------------------------------------------------- utilities
def P_from_flux(model, P0, T0, G_target, branch, Ps):
    """Static pressure(s) where the isentropic mass flux equals G_target (vectorised bisection)."""
    G_target = np.atleast_1d(np.asarray(G_target, dtype=float))
    n = G_target.size
    if branch == "sub":
        lo, hi = np.full(n, np.log(Ps)), np.full(n, np.log(P0))
    else:
        lo, hi = np.full(n, np.log(Ps * 1e-9)), np.full(n, np.log(Ps))
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        G = model.flux(np.exp(mid), P0, T0)[0]
        too_high = G > G_target
        if branch == "sub":           # G decreases with P on the subsonic branch
            lo = np.where(too_high, mid, lo)
            hi = np.where(too_high, hi, mid)
        else:                         # G increases with P on the supersonic branch
            hi = np.where(too_high, mid, hi)
            lo = np.where(too_high, lo, mid)
    return np.exp(0.5 * (lo + hi))


def normal_shock_general(model, P1, T1, V1):
    """
    Rankine-Hugoniot jump for any gas model. Unknown: eps = rho1/rho2 = V2/V1.
        momentum: P2 = P1 + rho1 V1^2 (1 - eps)
        energy:   h(T2) = h(T1) + V1^2 (1 - eps^2) / 2
        state:    P2 = (rho1/eps) R T2
    """
    R = model.R
    rho1 = P1 / (R * T1)
    h0 = float(model.h(T1)) + 0.5 * V1 ** 2

    def f(eps):
        T2 = float(model.T_from_h(h0 - 0.5 * (V1 * eps) ** 2))
        return P1 + rho1 * V1 ** 2 * (1.0 - eps) - rho1 / eps * R * T2

    # eps = 1 is always a (trivial, no-shock) root. Search for the physical root below it on a
    # grid that is refined toward 1, because weak shocks (M1 -> 1) have eps -> 1.
    grid = np.sort(1.0 - np.logspace(-9, np.log10(0.99), 400))
    vals = np.array([f(e) for e in grid])
    idx = np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    if idx.size == 0:
        if V1 / float(model.a(T1)) < 1.0 + 1e-6:
            eps = 1.0                 # sonic limit: the shock vanishes
        else:
            raise ValueError("No normal-shock solution found (is the upstream flow supersonic?).")
    else:
        k = idx[0]
        eps = brentq(f, grid[k], grid[k + 1], xtol=1e-16, rtol=1e-15, maxiter=300)
    V2 = V1 * eps
    T2 = float(model.T_from_h(h0 - 0.5 * V2 ** 2))
    P2 = P1 + rho1 * V1 ** 2 * (1.0 - eps)
    T0 = float(model.T_from_h(h0))
    P01 = float(model.stagnation_pressure(T1, P1, T0))
    P02 = float(model.stagnation_pressure(T2, P2, T0))
    ds = float(model.entropy(T2, P2, T1, P1))
    return {"P2": P2, "T2": T2, "V2": V2, "rho1": rho1, "rho2": rho1 / eps,
            "M1": V1 / float(model.a(T1)), "M2": V2 / float(model.a(T2)),
            "P2_P1": P2 / P1, "T2_T1": T2 / T1, "rho2_rho1": 1.0 / eps,
            "P02_P01": P02 / P01, "ds": ds, "ds_R": ds / R}


def _states(model, P, P0, T0, P0loc_ref):
    G, T, V = model.flux(P, P0, T0)
    return T, V, P / (model.R * T)


# --------------------------------------------------------------- the solver
def critical_pressures_general(model, P0, T0, geom):
    Ps, Ts, Gs = model.sonic(P0, T0)
    if geom.converging_only:
        return CriticalPressures(Ps, Ps, Ps), (Ps, Ts, Gs)
    Ge = Gs * geom.A_throat / geom.A_exit
    P_choke = float(P_from_flux(model, P0, T0, Ge, "sub", Ps)[0])
    P_design = float(P_from_flux(model, P0, T0, Ge, "sup", Ps)[0])
    _, Te, Ve = model.flux(P_design, P0, T0)
    ns = normal_shock_general(model, P_design, float(Te), float(Ve))
    return CriticalPressures(P_choke, ns["P2"], P_design), (Ps, Ts, Gs)


def solve_cd_nozzle_general(model, P0, T0, Pb, geom: NozzleGeometry, n=400, design_tol=2e-3, shock_xtol=1e-12):
    """Same interface and result type as cd_nozzle.solve_cd_nozzle, for any gas model."""
    gas, R = model.gas, model.R
    x = np.linspace(0.0, geom.L, n)
    A = geom.area(x)
    xt = geom.x_throat
    warnings = []
    if Pb <= 0:
        raise ValueError("Back pressure must be positive.")
    crit, (Ps, Ts, Gs) = critical_pressures_general(model, P0, T0, geom)
    shock = None
    exit_flow = None

    def pack(regime, x_, A_, P_, P0loc, mdot, choked):
        P_ = np.asarray(P_, dtype=float)
        P0loc = np.asarray(P0loc, dtype=float)
        T_ = np.empty_like(P_); V_ = np.empty_like(P_)
        for val in np.unique(P0loc):                 # isentropic pieces (before / after a shock)
            m = P0loc == val
            _, T_[m], V_[m] = model.flux(P_[m], val, T0)
        rho_ = P_ / (R * T_)
        M_ = V_ / model.a(T_)
        s_ = model.entropy(T_, P_, T0, P0)
        Pe, Ve, Ae = P_[-1], V_[-1], A_[-1]
        w = model.out_of_range(float(T_.min()), float(T0))
        if w:
            warnings.append(w)
        return NozzleSolution(regime, x_, A_, M_, P_, T_, rho_, V_, P0loc, s_, mdot, choked, P0, T0, Pb, gas, geom,
                              crit, shock=shock, exit_flow=exit_flow, thrust=mdot * Ve + (Pe - Pb) * Ae,
                              warnings=warnings, model=model)

    # No flow
    if Pb >= P0:
        return pack("NO_FLOW", x, A, np.full_like(x, P0), np.full_like(x, P0), 0.0, False)

    # Subsonic, not choked
    if Pb > crit.P_choke * (1.0 + 1e-12):
        Ge = float(model.flux(Pb, P0, T0)[0])
        mdot = Ge * geom.A_exit
        P = P_from_flux(model, P0, T0, np.minimum(mdot / A, Gs), "sub", Ps)
        P[-1] = Pb
        return pack("SUBSONIC", x, A, P, np.full_like(x, P0), mdot, False)

    mdot = Gs * geom.A_throat
    G = np.minimum(mdot / A, Gs)
    is_div = x > xt

    if geom.converging_only:
        P = P_from_flux(model, P0, T0, G, "sub", Ps)
        P[-1] = Ps
        regime = "CHOKED_SUBSONIC"
        if Pb < Ps * (1 - design_tol):
            regime, exit_flow = exit_waves(model, 1.0, Ps, Ts, P0, T0, Pb, design_tol)
        warnings.append("Converging-only nozzle is choked: lowering Pb further no longer increases the mass flow.")
        return pack(regime, x, A, P, np.full_like(x, P0), mdot, True)

    P_sup = np.where(is_div, P_from_flux(model, P0, T0, G, "sup", Ps), P_from_flux(model, P0, T0, G, "sub", Ps))

    # Normal shock in the diverging section
    if Pb >= crit.P_exit_shock * (1.0 - 1e-12):
        if Pb >= crit.P_choke * (1.0 - 1e-9):
            P = P_from_flux(model, P0, T0, G, "sub", Ps)
            return pack("CHOKED_SUBSONIC", x, A, P, np.full_like(x, P0), mdot, True)

        def shock_at(xs):
            As = float(geom.area(xs))
            P1 = float(P_from_flux(model, P0, T0, mdot / As, "sup", Ps)[0])
            _, T1, V1 = model.flux(P1, P0, T0)
            ns = normal_shock_general(model, P1, float(T1), float(V1))
            P02 = P0 * ns["P02_P01"]
            Pe = float(P_from_flux(model, P02, T0, mdot / geom.A_exit, "sub", Ps * P02 / P0)[0])
            return As, P1, float(T1), float(V1), ns, P02, Pe

        f = lambda xs: shock_at(xs)[-1] - Pb
        x_lo = xt + 1e-6 * geom.L
        fL = f(geom.L)
        x_s = geom.L if (abs(fL) <= 1e-10 * Pb or fL > 0) else brentq(f, x_lo, geom.L, xtol=shock_xtol, rtol=1e-14)
        As, P1, T1, V1, ns, P02, Pe = shock_at(x_s)
        up, dn = x < x_s, x > x_s
        x_full = np.concatenate([x[up], [x_s, x_s], x[dn]])
        A_full = geom.area(x_full)
        P_dn = P_from_flux(model, P02, T0, mdot / A[dn], "sub", Ps * P02 / P0)
        if dn.any():
            P_dn[-1] = Pb
        P_full = np.concatenate([P_sup[up], [P1, ns["P2"]], P_dn])
        P0_full = np.concatenate([np.full(up.sum() + 1, P0), np.full(dn.sum() + 1, P02)])
        shock = {"x": x_s, "A": As, "A_At": As / geom.A_throat, "P1": P1, "T1": T1, "V1": V1, **ns}
        regime = "SHOCK_AT_EXIT" if x_s >= geom.L - 1e-9 * geom.L else "SHOCK_IN_NOZZLE"
        return pack(regime, x_full, A_full, P_full, P0_full, mdot, True)

    # Fully supersonic diverging section; waves outside the exit
    Pe = float(P_sup[-1])
    _, Te, Ve = model.flux(Pe, P0, T0)
    Me = float(Ve / model.a(Te))
    regime, exit_flow = exit_waves(model, Me, Pe, float(Te), P0, T0, Pb, design_tol)
    if exit_flow and exit_flow.get("detached"):
        warnings.append("Required exit compression is too strong for an attached oblique shock: "
                        "a Mach disk (normal shock) would form in the jet.")
    return pack(regime, x, A, P_sup, np.full_like(x, P0), mdot, True)
