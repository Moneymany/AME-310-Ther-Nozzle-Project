"""
investigations.py
-----------------
Parametric investigations (deliverable: "results from at least five investigations"
and "graphs demonstrating multiple parameter variations"). Each function returns a
pandas DataFrame, so the UI can plot it and the user can download the CSV for the
report. All numbers come from the thermo package.
"""

import numpy as np
import pandas as pd

from thermo import GASES, get_gas, NozzleGeometry, solve_cd_nozzle, critical_pressures, solve_sssf_nozzle
from thermo.isentropic import area_ratio, mach_from_pressure_ratio
from thermo.performance import cd_performance
from thermo import shocks

P_ATM = 101325.0


def _geom(At, AR):
    return NozzleGeometry(A_inlet=3 * At, A_throat=At, A_exit=AR * At)


def inv1_back_pressure(gas_name="Air", P0=1e6, T0=500.0, At=1e-3, ARs=(1.5, 2.0, 3.0), n=120):
    """1. Back-pressure sweep for several area ratios: choking, shock travel, thrust, losses."""
    rows = []
    gas = get_gas(gas_name)
    for AR in ARs:
        geom = _geom(At, AR)
        for f in np.linspace(0.02, 0.999, n):
            s = solve_cd_nozzle(gas, P0, T0, f * P0, geom, n=150)
            p = cd_performance(s)
            rows.append({"Ae/At": AR, "Pb/P0": f, "regime": s.regime, "mdot [kg/s]": s.mdot,
                         "thrust [N]": s.thrust, "Me": s.exit["M"],
                         "shock A/At": s.shock["A_At"] if s.shock else np.nan,
                         "P0 recovery": p["P0_recovery"], "S_gen [W/K]": p["S_gen"], "eta_KE": p["eta_KE"]})
    return pd.DataFrame(rows)


def inv2_gas_comparison(P0=1e6, T0=500.0, At=1e-3, Pb=P_ATM):
    """2. Every gas in a nozzle designed for perfect expansion from P0 to Pb at the same P0, T0."""
    rows = []
    for name, gas in GASES.items():
        g = gas.gamma
        Me = float(mach_from_pressure_ratio(Pb / P0, g))
        AR = float(area_ratio(Me, g))
        s = solve_cd_nozzle(gas, P0, T0, Pb, _geom(At, AR))
        p = cd_performance(s)
        rows.append({"gas": name, "M [kg/kmol]": gas.molar_mass, "gamma": g, "cp [J/(kg K)]": gas.cp,
                     "design Ae/At": AR, "Me": s.exit["M"], "Ve [m/s]": s.exit["V"], "Te [K]": s.exit["T"],
                     "mdot [kg/s]": s.mdot, "thrust [N]": s.thrust, "Isp [s]": p["Isp"],
                     "condensation margin [K]": p["condensation_margin"]})
    return pd.DataFrame(rows)


def inv3_area_ratio(gas_names=("Air", "Helium", "Carbon dioxide"), ARs=None):
    """3. Regime map: critical back-pressure ratios and design exit Mach vs area ratio, for several gamma."""
    ARs = np.linspace(1.02, 8.0, 80) if ARs is None else ARs
    rows = []
    for name in gas_names:
        gas = get_gas(name)
        for AR in ARs:
            c = critical_pressures(1.0, gas, _geom(1e-3, AR))
            from thermo.isentropic import mach_from_area_ratio
            rows.append({"gas": name, "gamma": gas.gamma, "Ae/At": AR, "P_choke/P0": c.P_choke,
                         "P_exit-shock/P0": c.P_exit_shock, "P_design/P0": c.P_design,
                         "Me design": mach_from_area_ratio(AR, gas.gamma, True)})
    return pd.DataFrame(rows)


def inv4_shock_strength(gammas=(1.1, 1.289, 1.4, 1.667), M1s=None):
    """4. Normal-shock losses vs upstream Mach number for several gamma: P0 loss and entropy rise."""
    M1s = np.linspace(1.0, 4.0, 121) if M1s is None else M1s
    rows = []
    for g in gammas:
        for M1 in M1s:
            ns = shocks.normal_shock(M1, g)
            rows.append({"gamma": g, "M1": M1, "M2": ns["M2"], "P2/P1": ns["P2_P1"], "T2/T1": ns["T2_T1"],
                         "P02/P01": ns["P02_P01"], "ds/R": ns["ds_R"]})
    return pd.DataFrame(rows)


def inv5_sssf_efficiency(gas_name="Air", P1=300e3, T1=473.15, V1=30.0, P2s=(200e3, 150e3, 100e3),
                         etas=None, T_surr=298.15):
    """5. Module 1: effect of nozzle efficiency and outlet pressure on V2, T2, entropy generation, exergy loss."""
    etas = np.linspace(0.6, 1.0, 41) if etas is None else etas
    gas = get_gas(gas_name)
    rows = []
    for P2 in P2s:
        for eta in etas:
            r = solve_sssf_nozzle(gas, P1, T1, V1, P2, eta, 0.0, 1.0)
            rows.append({"P2 [kPa]": P2 / 1e3, "eta_N": eta, "V2 [m/s]": r.V2, "T2 [K]": r.T2,
                         "S_gen [W/K per kg/s]": r.S_gen, "X_dest [kW per kg/s]": T_surr * r.S_gen / 1e3,
                         "KE [kJ/kg]": 0.5 * r.V2 ** 2 / 1e3})
    return pd.DataFrame(rows)


def inv6_stagnation_temperature(gas_name="Air", P0s=(0.5e6, 1e6, 2e6), T0s=None, At=1e-3, Pb=P_ATM):
    """6. Effect of T0 at fixed geometry (designed for each P0): mdot ~ 1/sqrt(T0), Ve ~ sqrt(T0), F ~ const."""
    T0s = np.linspace(300.0, 2000.0, 35) if T0s is None else T0s
    gas = get_gas(gas_name)
    rows = []
    for P0 in P0s:
        AR = float(area_ratio(float(mach_from_pressure_ratio(Pb / P0, gas.gamma)), gas.gamma))
        for T0 in T0s:
            s = solve_cd_nozzle(gas, P0, T0, Pb, _geom(At, AR))
            p = cd_performance(s)
            rows.append({"P0 [kPa]": P0 / 1e3, "T0 [K]": T0, "mdot [kg/s]": s.mdot, "Ve [m/s]": s.exit["V"],
                         "thrust [N]": s.thrust, "Isp [s]": p["Isp"], "jet power [kW]": p["jet_power"] / 1e3})
    return pd.DataFrame(rows)


def inv7_variable_cp(gas_names=("Air", "Carbon dioxide", "Steam (ideal gas)"), T0s=None, P0=2e6, Pb=P_ATM, At=1e-3):
    """7. ASTE 475: constant cp vs cp(T): c*, Isp and mass flow vs T0 (same nozzle, designed at 300 K)."""
    from thermo.real_nozzle import solve_nozzle, Assumptions
    T0s = np.linspace(300.0, 1800.0, 16) if T0s is None else T0s
    rows = []
    for name in gas_names:
        gas = get_gas(name)
        AR = float(area_ratio(float(mach_from_pressure_ratio(Pb / P0, gas.gamma)), gas.gamma))
        for T0 in T0s:
            for vc in (False, True):
                s = solve_nozzle(gas, P0, T0, Pb, _geom(At, AR), Assumptions(constant_cp=not vc), n=60)
                p = cd_performance(s)
                rows.append({"gas": name, "model": "cp(T)" if vc else "constant cp", "T0 [K]": T0,
                             "series": f"{name}, {'cp(T)' if vc else 'const cp'}",
                             "c* [m/s]": p["c_star"], "Isp [s]": p["Isp"], "mdot [kg/s]": s.mdot,
                             "C_F": p["C_F"], "Te [K]": s.exit["T"]})
    return pd.DataFrame(rows)


def inv8_real_losses(ARs=None, P0=2e6, T0=1200.0, Pb=P_ATM, At=1e-3):
    """8. ASTE 475: C_F vs area ratio for the ideal nozzle and with each real-nozzle effect."""
    from thermo.real_nozzle import solve_nozzle, Assumptions
    ARs = np.linspace(1.2, 8.0, 30) if ARs is None else ARs
    sets = {"Ideal (AME 310)": Assumptions(), "cp(T)": Assumptions(constant_cp=False),
            "Cd = 0.98, ζv = 0.97": Assumptions(isentropic=False), "15° cone": Assumptions(axial_exit=False),
            "Finite chamber Ac/At = 3": Assumptions(stagnant_chamber=False),
            "All real effects": Assumptions(False, False, False, False)}
    gas = get_gas("Air")
    rows = []
    for label, A in sets.items():
        for AR in ARs:
            s = solve_nozzle(gas, P0, T0, Pb, _geom(At, AR), A, n=60)
            p = cd_performance(s)
            rows.append({"model": label, "Ae/At": AR, "C_F": p["C_F"], "Isp [s]": p["Isp"], "thrust [N]": s.thrust,
                         "regime": s.regime})
    return pd.DataFrame(rows)


INVESTIGATIONS = {
    "1 · Back pressure and area ratio (CD nozzle)": inv1_back_pressure,
    "2 · Working-gas comparison": inv2_gas_comparison,
    "3 · Regime map vs area ratio and γ": inv3_area_ratio,
    "4 · Normal-shock losses vs Mach number": inv4_shock_strength,
    "5 · Nozzle efficiency and outlet pressure (SSSF)": inv5_sssf_efficiency,
    "6 · Stagnation temperature and pressure": inv6_stagnation_temperature,
    "7 · ASTE 475: constant cp vs cp(T)": inv7_variable_cp,
    "8 · ASTE 475: real-nozzle losses and C_F": inv8_real_losses,
}
