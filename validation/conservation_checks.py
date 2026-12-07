"""
conservation_checks.py
----------------------
Quantitative validation of the nozzle solutions (Section 6 of the project
instructions). Every check returns a dict that the UI shows in a table and that
the report can quote directly:

    {"check": str, "value": float, "reference": float, "error": float, "tol": float, "passed": bool}
"""

import numpy as np

from thermo import isentropic as isen
from thermo import shocks
from thermo.cd_nozzle import solve_cd_nozzle, shock_location_closed_form


def _cp_model(gas):
    from thermo.gas_models import make_model
    return make_model(gas, False)


def _check(name, value, reference, tol, relative=True):
    value, reference = float(value), float(reference)
    err = abs(value - reference) / (abs(reference) if relative and reference != 0 else 1.0)
    return {"check": name, "value": value, "reference": reference, "error": err,
            "tol": tol, "passed": bool(err <= tol)}


# ------------------------------------------------------------- CD nozzle
def validate_cd_solution(sol, tol=1e-8):
    """Mass, energy and second-law checks on one CD-nozzle solution."""
    gas = sol.gas
    out = []
    if sol.regime == "NO_FLOW":
        return [_check("No flow: mass flow is zero", sol.mdot, 0.0, tol, relative=False)]

    # Mass conservation: rho V A must equal mdot at every station
    mdot_local = sol.rho * sol.V * sol.A
    out.append(_check("Mass: max |rho V A - mdot| / mdot", np.max(np.abs(mdot_local - sol.mdot)) / sol.mdot,
                      0.0, tol, relative=False))

    # Energy conservation: h0 = h(T) + V^2/2 must equal h(T0) everywhere (adiabatic, no work)
    model = sol.model if getattr(sol, "model", None) is not None else _cp_model(gas)
    h0_local = model.h(sol.T) + 0.5 * sol.V ** 2
    h0 = float(model.h(sol.T0))
    out.append(_check("Energy: max |h0(x) - h(T0)| / h(T0)", np.max(np.abs(h0_local - h0)) / h0,
                      0.0, tol, relative=False))

    # Equation of state
    out.append(_check("Ideal gas: max |P - rho R T| / P",
                      np.max(np.abs(sol.P - sol.rho * gas.R * sol.T) / sol.P), 0.0, tol, relative=False))

    # Second law: entropy never decreases along the flow
    ds_min = float(np.min(np.diff(sol.s)))
    out.append({"check": "2nd law: entropy never decreases along x", "value": ds_min, "reference": 0.0,
                "error": max(0.0, -ds_min), "tol": 1e-9, "passed": ds_min >= -1e-9})

    if sol.shock:
        sh = sol.shock
        out.append({"check": "2nd law: entropy rise across shock > 0 [J/(kg K)]", "value": sh["ds"],
                    "reference": 0.0, "error": 0.0, "tol": 0.0, "passed": sh["ds"] > 0})
        # Rankine-Hugoniot momentum check: P + rho V^2 conserved across the shock
        R = gas.R
        rho1 = sh["P1"] / (R * sh["T1"]); V1 = sh["V1"]
        rho2 = sh["P2"] / (R * sh["T2"]); V2 = sh["V2"]
        out.append(_check("Shock momentum: P + rho V^2 (down vs up)", sh["P2"] + rho2 * V2 ** 2,
                          sh["P1"] + rho1 * V1 ** 2, tol))
        out.append(_check("Shock mass flux: rho2 V2 vs rho1 V1", rho2 * V2, rho1 * V1, tol))
        out.append(_check("Shock energy: h0 downstream vs upstream", float(model.h(sh["T2"])) + 0.5 * V2 ** 2,
                          float(model.h(sh["T1"])) + 0.5 * V1 ** 2, tol))
        if not getattr(model, "variable_cp", False):
            # Independent closed-form shock location (constant cp only)
            cf = shock_location_closed_form(sol.P0, sol.Pb, gas, sol.geom)
            out.append(_check("Shock location As/At: Brent root vs closed form", sh["A_At"], cf["As_At"], 1e-7))
        # Exit pressure must match the back pressure for a subsonic exit
        out.append(_check("Exit pressure equals back pressure (subsonic exit)", sol.P[-1], sol.Pb, 1e-8))

    if sol.regime == "SUBSONIC":
        out.append(_check("Exit pressure equals back pressure (subsonic exit)", sol.P[-1], sol.Pb, 1e-8))
    if sol.choked:
        if getattr(model, "variable_cp", False):
            mdot_star = model.sonic(sol.P0, sol.T0)[2] * sol.geom.A_throat
            name = "Choked mass flow = G* At (numerical sonic point)"
        else:
            mdot_star = isen.choked_mass_flux(sol.P0, sol.T0, gas) * sol.geom.A_throat
            name = "Choked mass flow = mdot* (closed form)"
        out.append(_check(name, sol.mdot, mdot_star, 1e-10))
    return out


def grid_independence(gas, P0, T0, Pb, geom, grids=(100, 200, 400, 800, 1600), A=None):
    """Re-solve on several grids; key outputs must not depend on resolution."""
    from thermo.real_nozzle import solve_nozzle
    rows = []
    for n in grids:
        s = solve_nozzle(gas, P0, T0, Pb, geom, A, n=n)
        rows.append({"n": n, "mdot": s.mdot, "Me": s.exit["M"], "Pe": s.exit["P"],
                     "x_shock": s.shock["x"] if s.shock else np.nan, "thrust": s.thrust})
    return rows


# ------------------------------------------------- reference table checks
def textbook_table_checks():
    """Compare against standard compressible-flow tables (gamma = 1.4)."""
    g = 1.4
    ns = shocks.normal_shock(2.0, g)
    return [
        _check("Normal shock M1=2: M2 (table 0.5774)", ns["M2"], 0.57735, 1e-4),
        _check("Normal shock M1=2: P2/P1 (table 4.5000)", ns["P2_P1"], 4.5, 1e-6),
        _check("Normal shock M1=2: T2/T1 (table 1.6875)", ns["T2_T1"], 1.6875, 1e-6),
        _check("Normal shock M1=2: P02/P01 (table 0.7209)", ns["P02_P01"], 0.72087, 1e-4),
        _check("Isentropic M=2: A/A* (table 1.6875)", isen.area_ratio(2.0, g), 1.6875, 1e-4),
        _check("Isentropic M=2: P/P0 (table 0.1278)", 1 / isen.P0_over_P(2.0, g), 0.12780, 1e-3),
        _check("Critical ratio P*/P0 (0.5283)", isen.critical_pressure_ratio(g), 0.52828, 1e-4),
        _check("Prandtl-Meyer nu(M=2) (26.38 deg)", np.degrees(shocks.prandtl_meyer_nu(2.0, g)), 26.3798, 1e-4),
    ]


# ------------------------------------------------------------- SSSF nozzle
def validate_sssf(res, gas):
    """Mass, energy and entropy checks on a Module-1 SSSF nozzle result."""
    out = []
    rho1 = res.P1 / (gas.R * res.T1); rho2 = res.P2 / (gas.R * res.T2)
    out.append(_check("Mass: rho2 V2 A2 vs rho1 V1 A1", rho2 * res.V2 * res.A2, rho1 * res.V1 * res.A1, 1e-10))
    model = res.model if getattr(res, "model", None) is not None else _cp_model(gas)
    lhs = float(model.h(res.T1)) + 0.5 * res.V1 ** 2 + res.Qdot / res.mdot
    rhs = float(model.h(res.T2)) + 0.5 * res.V2 ** 2
    out.append(_check("Energy: q + h1 + V1^2/2 = h2 + V2^2/2", rhs, lhs, 1e-10))
    out.append({"check": "2nd law: S_gen >= 0 [W/K]", "value": res.S_gen, "reference": 0.0,
                "error": max(0.0, -res.S_gen), "tol": 0.0, "passed": res.S_gen >= -1e-9})
    return out


# ------------------------------------------------- batch evidence for the report
def batch_validation(n_pb=40, P0=1.0e6, T0=500.0):
    """
    Run every gas over a sweep of back pressures (all regimes) and record the worst
    conservation errors. Returns a pandas DataFrame with one row per gas.
    """
    import pandas as pd
    from thermo import GASES, NozzleGeometry
    geom = NozzleGeometry(A_inlet=3e-3, A_throat=1e-3, A_exit=2e-3)
    rows = []
    for name, gas in GASES.items():
        worst = {"mass": 0.0, "energy": 0.0, "eos": 0.0, "shock_mom": 0.0}
        n_checks = n_fail = 0
        regimes = set()
        for f in np.linspace(0.01, 0.999, n_pb):
            sol = solve_cd_nozzle(gas, P0, T0, f * P0, geom)
            regimes.add(sol.regime)
            for c in validate_cd_solution(sol):
                n_checks += 1
                n_fail += (not c["passed"])
                key = c["check"]
                if key.startswith("Mass:"):
                    worst["mass"] = max(worst["mass"], c["error"])
                elif key.startswith("Energy:"):
                    worst["energy"] = max(worst["energy"], c["error"])
                elif key.startswith("Ideal gas"):
                    worst["eos"] = max(worst["eos"], c["error"])
                elif key.startswith("Shock momentum"):
                    worst["shock_mom"] = max(worst["shock_mom"], c["error"])
        rows.append({"gas": name, "runs": n_pb, "regimes covered": len(regimes), "checks": n_checks,
                     "failed": n_fail, "max mass error": worst["mass"], "max energy error": worst["energy"],
                     "max EOS error": worst["eos"], "max shock momentum error": worst["shock_mom"]})
    return pd.DataFrame(rows)


def solver_tolerance_study(gas, P0, T0, Pb, geom, xtols=(1e-4, 1e-6, 1e-8, 1e-10, 1e-12)):
    """Shock position and exit state vs the root-finder tolerance (stability under solver settings)."""
    ref = solve_cd_nozzle(gas, P0, T0, Pb, geom, shock_xtol=1e-14)
    rows = []
    for tol in xtols:
        s = solve_cd_nozzle(gas, P0, T0, Pb, geom, shock_xtol=tol)
        rows.append({"brentq xtol [m]": tol, "x_shock [m]": s.shock["x"] if s.shock else np.nan,
                     "|x - x_ref| [m]": abs(s.shock["x"] - ref.shock["x"]) if s.shock else np.nan,
                     "Pe [Pa]": s.exit["P"], "|Pe - Pb| / Pb": abs(s.exit["P"] - Pb) / Pb})
    return rows



# ------------------------------------------- evidence for the ASTE 475 models
def solver_agreement_study(gas_names=("Air", "Helium", "Carbon dioxide"), fracs=(0.97, 0.8, 0.5, 0.2, 0.05)):
    """Numerical (general) solver run with constant cp vs the closed-form solver."""
    import pandas as pd
    from thermo import get_gas, NozzleGeometry
    from thermo.gas_models import make_model
    from thermo.tp_nozzle import solve_cd_nozzle_general
    geom = NozzleGeometry(3e-3, 1e-3, 2e-3)
    rows = []
    for name in gas_names:
        gas = get_gas(name)
        for f in fracs:
            a = solve_cd_nozzle(gas, 1e6, 500.0, f * 1e6, geom)
            b = solve_cd_nozzle_general(make_model(gas, False), 1e6, 500.0, f * 1e6, geom)
            rows.append({"gas": name, "Pb/P0": f, "regime": a.regime, "same regime": a.regime == b.regime,
                         "max |ΔM|": float(np.max(np.abs(a.M - b.M))),
                         "max |ΔP|/P0": float(np.max(np.abs(a.P - b.P)) / 1e6),
                         "|Δmdot|/mdot": abs(a.mdot - b.mdot) / a.mdot,
                         "|Δx_shock| [m]": abs(a.shock["x"] - b.shock["x"]) if a.shock else 0.0})
    return pd.DataFrame(rows)


def real_model_batch(gas_names=("Air", "Helium", "Carbon dioxide", "Hydrogen", "Steam (ideal gas)", "Methane"),
                     fracs=(0.97, 0.9, 0.8, 0.6, 0.3, 0.1, 0.02), T0=1200.0):
    """All conservation checks for every assumption combination (except transient) and gas."""
    import pandas as pd
    from thermo import get_gas, NozzleGeometry
    from thermo.real_nozzle import solve_nozzle, Assumptions
    sets = {"Ideal (all ON)": Assumptions(), "cp(T)": Assumptions(constant_cp=False),
            "Cd, ζv losses": Assumptions(isentropic=False), "Finite chamber": Assumptions(stagnant_chamber=False),
            "Divergence": Assumptions(axial_exit=False), "All real effects": Assumptions(False, False, False, False)}
    geom = NozzleGeometry(3e-3, 1e-3, 2e-3)
    rows = []
    for label, A in sets.items():
        n = fails = 0
        worst_m = worst_e = 0.0
        for name in gas_names:
            for f in fracs:
                sol = solve_nozzle(get_gas(name), 1e6, T0, f * 1e6, geom, A)
                for c in validate_cd_solution(sol):
                    n += 1
                    fails += not c["passed"]
                    if c["check"].startswith("Mass"):
                        worst_m = max(worst_m, c["error"])
                    if c["check"].startswith("Energy"):
                        worst_e = max(worst_e, c["error"])
        rows.append({"assumption set": label, "runs": len(gas_names) * len(fracs), "checks": n, "failed": fails,
                     "max mass error": worst_m, "max energy error": worst_e})
    return pd.DataFrame(rows)


def rayleigh_check(gammas=(1.2, 1.3, 1.4, 1.667), contractions=(1.5, 2.0, 3.0, 5.0)):
    """Finite-chamber stagnation-pressure ratio vs the Rayleigh-table form P0/P0*(M)."""
    from thermo.real_nozzle import rayleigh_chamber
    out = []
    for g in gammas:
        for cr in contractions:
            ratio, Mc, _ = rayleigh_chamber(1.0, cr, g)
            p0ps = lambda M: (g + 1) / (1 + g * M ** 2) * ((2 + (g - 1) * M ** 2) / (g + 1)) ** (g / (g - 1))
            ref = p0ps(Mc) / p0ps(0.0)
            out.append(_check(f"Rayleigh P0 loss, γ={g}, Ac/At={cr} (Mc={Mc:.3f})", ratio, ref, 1e-12))
    return out


def blowdown_validation():
    """Tank mass and energy balances for adiabatic / isothermal tanks and both gas models."""
    import pandas as pd
    from thermo import get_gas, NozzleGeometry
    from thermo.blowdown import simulate_blowdown, blowdown_balances
    from thermo.real_nozzle import Assumptions
    gas = get_gas("Nitrogen")
    geom = NozzleGeometry(3e-4, 1e-4, 2.5e-4)
    rows = []
    for adiabatic in (True, False):
        for vc in (False, True):
            r = simulate_blowdown(gas, 0.05, 2e6, 300.0, 101325.0, geom, Assumptions(constant_cp=not vc),
                                  adiabatic=adiabatic, n_out=81)
            b = blowdown_balances(r)
            rows.append({"tank": "adiabatic" if adiabatic else "isothermal", "gas model": "cp(T)" if vc else "constant cp",
                         "burn time [s]": r.t_end, "impulse [N s]": r.total_impulse,
                         "mass balance error": b["mass_error"], "energy balance error": b["energy_error"]})
    return pd.DataFrame(rows)
