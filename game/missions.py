"""
missions.py
-----------
Mission mode: engineering challenges built on the same solvers as free play,
in two tracks:

  AME 310 · Thermodynamics   SSSF energy-balance problems: inlet/outlet states,
                             heat transfer, mass flow, efficiency, entropy generation
  ASTE 475 · Rocket propulsion  stagnation conditions, c*, C_F, Isp, shocks,
                             real-nozzle effects and transient blowdown

Each mission defines
  * a briefing and the fixed operating conditions,
  * the controls the player may change (with ranges),
  * run(controls)      -> solves the nozzle (used for the live preview),
  * evaluate(controls) -> score card based on engineering criteria only.

Reference values (best achievable Isp, minimum start pressure, condensation limit,
...) are computed from the thermodynamic model, never hard-coded, so the scoring
stays consistent if the model changes.
"""

from dataclasses import dataclass, field
from typing import Callable
import numpy as np
from scipy.optimize import brentq

from functools import lru_cache
from scipy.optimize import minimize_scalar

from thermo import get_gas, NozzleGeometry, solve_cd_nozzle, critical_pressures, solve_sssf_nozzle
from thermo.real_nozzle import solve_nozzle, Assumptions
from thermo.blowdown import simulate_blowdown
from thermo.isentropic import area_ratio, mach_from_area_ratio
from thermo.performance import cd_performance, sssf_performance, G0
from thermo.phase_limits import saturation_temperature
from .scoring import linear_score, grade, criterion

P_ATM = 101325.0
SHOCK_FREE = {"OVEREXPANDED", "DESIGN", "UNDEREXPANDED"}


@dataclass
class Control:
    key: str
    label: str
    kind: str              # "slider", "number", "select"
    default: object
    lo: float = None
    hi: float = None
    step: float = None
    options: list = field(default_factory=list)
    fmt: str = None


TRACK_310 = "AME 310 · Thermodynamics (SSSF energy balance)"
TRACK_475 = "ASTE 475 · Rocket propulsion (stagnation, c*, C_F, shocks)"


@dataclass
class Mission:
    id: str
    title: str
    module: str            # "cd", "sssf" or "blowdown"
    briefing: str
    fixed: dict
    controls: list
    run: Callable
    evaluate: Callable
    hint: str = ""
    track: str = TRACK_475


def _result(criteria, passed, feedback, extra=None):
    score = sum(c["Points"] for c in criteria)
    if not passed:
        feedback = ["Mission objective not met: score capped at 50."] + feedback
        score = min(score, 50.0)
    return {"score": round(score, 1), "passed": passed, "grade": grade(score) if passed else "Not completed",
            "criteria": criteria, "feedback": feedback, **(extra or {})}


def _geom(At_cm2, AR):
    At = At_cm2 * 1e-4
    return NozzleGeometry(A_inlet=3.0 * At, A_throat=At, A_exit=AR * At)


# ---------------------------------------------------------------- Mission 1
_M1 = dict(gas="Air", T0=600.0, At_cm2=10.0, Pb=P_ATM, F_target=2500.0)


def _m1_run(c):
    sol = solve_cd_nozzle(get_gas(_M1["gas"]), c["P0"] * 1e3, _M1["T0"], _M1["Pb"], _geom(_M1["At_cm2"], c["AR"]))
    return sol, cd_performance(sol)


def _m1_eval(c):
    sol, perf = _m1_run(c)
    exp_err = (sol.exit["P"] - sol.Pb) / sol.Pb
    F_err = (sol.thrust - _M1["F_target"]) / _M1["F_target"]
    crit = [
        criterion("Perfect expansion", "Exit pressure vs ambient |Pe - Pb| / Pb",
                  f"Pe = {sol.exit['P']/1e3:.1f} kPa ({exp_err*100:+.1f}%)", "Pe = 101.3 kPa (within 2%)",
                  linear_score(exp_err, 0.01, 0.15), 50),
        criterion("Thrust target", "|F - F_target| / F_target",
                  f"F = {sol.thrust:.0f} N ({F_err*100:+.1f}%)", "2500 N (within 5%)",
                  linear_score(F_err, 0.02, 0.20), 50),
    ]
    passed = abs(exp_err) <= 0.02 and abs(F_err) <= 0.05 and sol.regime in SHOCK_FREE
    fb = []
    if sol.regime not in SHOCK_FREE:
        fb.append("The nozzle is not running supersonic all the way to the exit (shock or subsonic flow inside).")
    if exp_err > 0.02:
        fb.append("Pe > Pb: the jet is under-expanded. More area ratio would turn that pressure into velocity.")
    elif exp_err < -0.02:
        fb.append("Pe < Pb: the jet is over-expanded and the exit oblique shocks waste thrust. Reduce Ae/At "
                  "or raise P0.")
    if abs(F_err) > 0.05:
        fb.append("At the design point F = mdot*Ve and mdot is proportional to P0: change P0 to move the thrust, "
                  "then re-match Ae/At.")
    fb.append(f"Specific impulse {perf['Isp']:.1f} s = c* C_F / g0 with c* = {perf['c_star']:.0f} m/s "
              f"(set by the gas and T0 only) and C_F = {perf['C_F']:.3f} (set by the nozzle and Pb/P0).")
    return _result(crit, passed, fb, {"sol": sol, "perf": perf})


# ---------------------------------------------------------------- Mission 2
_M2 = dict(gas="Air", T0=300.0, At_cm2=10.0, AR=2.5, Pb=P_ATM)


def _m2_P0_min():
    c = critical_pressures(1.0, get_gas(_M2["gas"]), _geom(_M2["At_cm2"], _M2["AR"]))
    return _M2["Pb"] / c.P_exit_shock


def _m2_run(c):
    sol = solve_cd_nozzle(get_gas(_M2["gas"]), c["P0"] * 1e3, _M2["T0"], _M2["Pb"], _geom(_M2["At_cm2"], _M2["AR"]))
    return sol, cd_performance(sol)


def _m2_eval(c):
    sol, perf = _m2_run(c)
    P0_min = _m2_P0_min()
    ratio = sol.P0 / P0_min
    started = sol.regime in SHOCK_FREE
    if not started:
        frac = 0.0
    elif ratio < 1.02:
        frac = 0.7          # started but with almost no margin: shock can be swallowed back
    elif ratio <= 1.06:
        frac = 1.0
    else:
        frac = max(0.0, 1.06 / ratio)
    crit = [
        criterion("Tunnel started", "No normal shock inside the nozzle", sol.regime.replace("_", " ").lower(),
                  "supersonic to the exit", 1.0 if started else 0.0, 40),
        criterion("Compressor economy + stability", "P0 / P0,min (2 to 6% margin is ideal)",
                  f"{ratio:.3f}", "1.02 to 1.06", frac, 60),
    ]
    fb = []
    if not started:
        where = f" at A/At = {sol.shock['A_At']:.2f}" if sol.shock else ""
        fb.append(f"The normal shock is still inside the nozzle{where}. Raising P0 pushes it downstream; it leaves "
                  "the nozzle when the shock-at-exit back pressure exceeds the room pressure.")
    elif ratio < 1.02:
        fb.append("Started, but with less than 2% pressure margin: a small drop in supply pressure would let the "
                  "shock back in.")
    elif ratio > 1.06:
        fb.append(f"Started, but the reservoir pressure is {(ratio-1)*100:.0f}% above the minimum: the compressor "
                  "works harder than necessary.")
    fb.append(f"Minimum start pressure from theory: {P0_min/1e3:.1f} kPa.")
    return _result(crit, started, fb, {"sol": sol, "perf": perf})


# ---------------------------------------------------------------- Mission 3
_M3 = dict(gas="Air", P0=500e3, T0=400.0, At_cm2=10.0, AR=3.0, target_AAt=2.0)


def _m3_run(c):
    sol = solve_cd_nozzle(get_gas(_M3["gas"]), _M3["P0"], _M3["T0"], c["Pb"] * 1e3, _geom(_M3["At_cm2"], _M3["AR"]))
    return sol, cd_performance(sol)


def _m3_eval(c):
    sol, perf = _m3_run(c)
    if sol.shock is None:
        crit = [criterion("Shock position", "|A_s/A_t - 2.0| / 2.0", "no shock in nozzle", "A/At = 2.00 (within 1%)",
                          0.0, 70),
                criterion("Loss bookkeeping", "Entropy rise across the shock", "-", "-", 0.0, 30)]
        return _result(crit, False, ["There is no normal shock inside the nozzle at this back pressure. "
                                     "A shock exists only between P_exit-shock and P_choke."], {"sol": sol, "perf": perf})
    err = (sol.shock["A_At"] - _M3["target_AAt"]) / _M3["target_AAt"]
    crit = [
        criterion("Shock position", "|A_s/A_t - 2.0| / 2.0", f"A/At = {sol.shock['A_At']:.3f} ({err*100:+.2f}%)",
                  "A/At = 2.00 (within 1%)", linear_score(err, 0.005, 0.15), 70),
        criterion("Operating-point stability", "Distance from nearest regime boundary",
                  f"{perf['regime_margin']*100:.1f}%", "> 3%", 1.0 if perf["regime_margin"] > 0.03 else 0.5, 30),
    ]
    passed = abs(err) <= 0.01
    fb = [f"Shock: M {sol.shock['M1']:.3f} -> {sol.shock['M2']:.3f}, P0 drops {100*(1-sol.shock['P02_P01']):.1f}%, "
          f"entropy rises {sol.shock['ds']:.1f} J/(kg K), exergy destroyed {perf['X_dest']/1e3:.1f} kW."]
    if err > 0.01:
        fb.append("The shock is too far downstream: raise the back pressure to push it toward the throat.")
    elif err < -0.01:
        fb.append("The shock is too far upstream: lower the back pressure to move it toward the exit.")
    return _result(crit, passed, fb, {"sol": sol, "perf": perf})


# ---------------------------------------------------------------- Mission 4
_M4 = dict(Pb=P_ATM, F_target=1000.0, T0_max=1500.0, P0_max=5.0e6,
           gases=["Air", "Nitrogen", "Carbon dioxide", "Argon", "Methane", "Helium", "Hydrogen"])


def _m4_isp_ref():
    """Best ideal Isp within the mission limits: perfectly expanded at T0_max and P0_max, best gas."""
    best = 0.0
    for name in _M4["gases"]:
        g = get_gas(name)
        Ve = np.sqrt(2 * g.cp * _M4["T0_max"] * (1 - (_M4["Pb"] / _M4["P0_max"]) ** ((g.gamma - 1) / g.gamma)))
        best = max(best, Ve / G0)
    return best


def _m4_run(c):
    sol = solve_cd_nozzle(get_gas(c["gas"]), c["P0"] * 1e3, c["T0"], _M4["Pb"], _geom(c["At_cm2"], c["AR"]))
    return sol, cd_performance(sol)


def _m4_eval(c):
    sol, perf = _m4_run(c)
    F_err = (sol.thrust - _M4["F_target"]) / _M4["F_target"]
    isp_ref = _m4_isp_ref()
    ok_flow = sol.regime in SHOCK_FREE
    ok_cond = perf["condensation_margin"] > 0
    crit = [
        criterion("Thrust target", "|F - 1000 N| / 1000 N", f"{sol.thrust:.0f} N ({F_err*100:+.1f}%)",
                  "1000 N (within 3%)", linear_score(F_err, 0.01, 0.20), 30),
        criterion("Specific impulse", "Isp / Isp,best (best = ideal within limits)",
                  f"{perf['Isp']:.0f} s", f"{isp_ref:.0f} s", min(perf["Isp"] / isp_ref, 1.0), 60),
        criterion("Clean operation", "No shock inside, no condensation", "yes" if (ok_flow and ok_cond) else "no",
                  "yes", 1.0 if (ok_flow and ok_cond) else 0.0, 10),
    ]
    passed = abs(F_err) <= 0.03 and ok_flow and ok_cond
    fb = [f"Mass flow {sol.mdot:.3f} kg/s; exit velocity {sol.exit['V']:.0f} m/s."]
    if not ok_flow:
        fb.append("A shock or subsonic flow inside the nozzle wastes stagnation pressure.")
    if not ok_cond:
        fb.append("The expansion is cold enough to condense the gas.")
    fb.append("Isp scales with sqrt(cp*T0): hot, light gases (low molar mass) give the highest exhaust velocity. "
              "Matching Pe to Pb also helps.")
    return _result(crit, passed, fb, {"sol": sol, "perf": perf})


# ---------------------------------------------------------------- Mission 5
_M5 = dict(gas="Steam (ideal gas)", P1=1500e3, T1=650.0, V1=20.0, eta=0.93, P_target=400e3)


def _m5_ke_max():
    """Largest exit KE per kg without condensation: solve T2(P2) = Tsat(P2)."""
    st = get_gas(_M5["gas"])
    f = lambda P2: solve_sssf_nozzle(st, _M5["P1"], _M5["T1"], _M5["V1"], P2, _M5["eta"]).T2 - saturation_temperature(st, P2)
    P2c = brentq(f, 20e3, _M5["P1"] * 0.95)
    r = solve_sssf_nozzle(st, _M5["P1"], _M5["T1"], _M5["V1"], P2c, _M5["eta"])
    return 0.5 * r.V2 ** 2, P2c


def _m5_run(c):
    st = get_gas(_M5["gas"])
    res = solve_sssf_nozzle(st, _M5["P1"], _M5["T1"], _M5["V1"], c["P2"] * 1e3, _M5["eta"], 0.0, c["mdot"])
    return res, sssf_performance(res, st)


def _m5_eval(c):
    res, perf = _m5_run(c)
    P_err = (res.KE_rate_out - _M5["P_target"]) / _M5["P_target"]
    ke_max, P2c = _m5_ke_max()
    ke = 0.5 * res.V2 ** 2
    dry = perf["condensation_margin"] > 0
    crit = [
        criterion("Jet power target", "|KE rate - 400 kW| / 400 kW", f"{res.KE_rate_out/1e3:.1f} kW ({P_err*100:+.1f}%)",
                  "400 kW (within 3%)", linear_score(P_err, 0.01, 0.20), 50),
        criterion("Steam economy", "Exit KE per kg / best dry KE per kg", f"{ke/1e3:.0f} kJ/kg",
                  f"{ke_max/1e3:.0f} kJ/kg", min(ke / ke_max, 1.0) if dry else 0.0, 40),
        criterion("Dry exit", "T2 above saturation temperature at P2", f"T2 - Tsat = {perf['condensation_margin']:.1f} K",
                  "> 0 K", 1.0 if dry else 0.0, 10),
    ]
    passed = abs(P_err) <= 0.03 and dry and res.valid
    fb = [f"Exit: V2 = {res.V2:.0f} m/s, T2 = {res.T2:.1f} K, Tsat(P2) = {perf['T_sat_exit']:.1f} K, "
          f"S_gen = {res.S_gen:.3f} W/K."]
    if not dry:
        fb.append("The steam would start to condense at the exit (wet expansion): raise P2.")
    else:
        fb.append(f"Expanding further, down to the condensation limit (P2 = {P2c/1e3:.0f} kPa), gives more KE per kg "
                  "so less steam is needed for the same power.")
    if res.choke_warning:
        fb.append("P2/P01 is below the critical ratio, so this nozzle needs a throat (converging-diverging).")
    return _result(crit, passed, fb, {"res": res, "perf": perf})


# =============================================================== AME 310 track
P_ATM_ = P_ATM


# ---------------------------------------------------------- 310-A size the nozzle
_A1 = dict(gas="Air", P1=400e3, T1=550.0, V1=40.0, eta=0.95, V2_target=520.0, A2_target_cm2=25.0)


def _a1_run(c):
    gas = get_gas(_A1["gas"])
    res = solve_sssf_nozzle(gas, _A1["P1"], _A1["T1"], _A1["V1"], c["P2"] * 1e3, _A1["eta"], 0.0, c["mdot"])
    return res, sssf_performance(res, gas)


def _a1_eval(c):
    res, perf = _a1_run(c)
    if not res.valid:
        crit = [criterion("Valid operating point", "Mass, energy and 2nd law", "invalid", "valid", 0.0, 100)]
        return _result(crit, False, res.warnings[:1], {"res": res, "perf": perf})
    eV = (res.V2 - _A1["V2_target"]) / _A1["V2_target"]
    eA = (res.A2 * 1e4 - _A1["A2_target_cm2"]) / _A1["A2_target_cm2"]
    crit = [criterion("Exit velocity", "|V2 - 520| / 520 (energy balance + η_N)", f"{res.V2:.1f} m/s ({eV*100:+.2f}%)",
                      "520 m/s (within 1%)", linear_score(eV, 0.003, 0.10), 50),
            criterion("Exit area", "|A2 - 25 cm²| / 25 cm² (continuity A2 = ṁ/ρ2V2)",
                      f"{res.A2*1e4:.2f} cm² ({eA*100:+.2f}%)", "25 cm² (within 2%)", linear_score(eA, 0.005, 0.15), 50)]
    passed = abs(eV) <= 0.01 and abs(eA) <= 0.02
    fb = [f"T2 = {res.T2:.1f} K, ρ2 = {res.P2/(get_gas('Air').R*res.T2):.3f} kg/m³, M2 = {res.M2:.3f}, "
          f"S_gen = {res.S_gen:.3f} W/K."]
    if abs(eV) > 0.01:
        fb.append("The outlet pressure sets how much enthalpy turns into kinetic energy: lower P2 for a faster exit.")
    if abs(eA) > 0.02:
        fb.append("With the exit state fixed by P2, the exit area scales with the mass flow (A2 = ṁ/(ρ2 V2)).")
    if res.M2 > 1:
        fb.append("The exit is supersonic, so this nozzle would need a converging-diverging shape.")
    return _result(crit, passed, fb, {"res": res, "perf": perf})


# ---------------------------------------------------------- 310-B diagnose the nozzle
_B1 = dict(gas="Air", P1=500e3, T1=600.0, V1=50.0, P2=200e3, T_b=298.15, eta_true=0.90, q_true=-12e3)


@lru_cache(maxsize=1)
def _b1_measured():
    r = solve_sssf_nozzle(get_gas(_B1["gas"]), _B1["P1"], _B1["T1"], _B1["V1"], _B1["P2"], _B1["eta_true"],
                          _B1["q_true"], 1.0, T_surr=_B1["T_b"])
    return round(r.V2, 1), round(r.T2, 1)


def _b1_run(c):
    gas = get_gas(_B1["gas"])
    res = solve_sssf_nozzle(gas, _B1["P1"], _B1["T1"], _B1["V1"], _B1["P2"], c["eta"], c["q"] * 1e3, 1.0,
                            T_surr=_B1["T_b"])
    return res, sssf_performance(res, gas)


def _b1_eval(c):
    res, perf = _b1_run(c)
    V2m, T2m = _b1_measured()
    eV = (res.V2 - V2m) / V2m
    eT = (res.T2 - T2m) / (_B1["T1"] - T2m)        # error relative to the measured temperature drop
    crit = [criterion("Match measured V2", "|V2 - V2,meas| / V2,meas  (identifies η_N)", f"{res.V2:.1f} m/s",
                      f"{V2m:.1f} m/s", linear_score(eV, 0.001, 0.05), 50),
            criterion("Match measured T2", "|T2 - T2,meas| / (T1 - T2,meas)  (identifies q)", f"{res.T2:.1f} K",
                      f"{T2m:.1f} K", linear_score(eT, 0.005, 0.20), 50)]
    passed = abs(eV) <= 0.005 and abs(eT) <= 0.02
    fb = [f"Your model: η_N = {c['eta']:.3f}, q = {c['q']:.1f} kJ/kg -> S_gen = {res.S_gen:.3f} W/K per kg/s, "
          f"exergy destroyed {perf['X_dest']/1e3:.2f} kW per kg/s."]
    fb.append("In this model η_N fixes the exit kinetic energy, and the heat loss then sets the exit temperature "
              "through h1 + V1²/2 + q = h2 + V2²/2.")
    return _result(crit, passed, fb, {"res": res, "perf": perf})


# ---------------------------------------------------------- 310-C choke limit
_C1 = dict(gas="Air", P1=250e3, T1=500.0, V1=50.0)


def _c1_run(c):
    gas = get_gas(_C1["gas"])
    res = solve_sssf_nozzle(gas, _C1["P1"], _C1["T1"], _C1["V1"], c["P2"] * 1e3, 1.0, 0.0, 1.0)
    return res, sssf_performance(res, gas)


def _c1_eval(c):
    res, perf = _c1_run(c)
    M2 = res.M2
    if M2 > 1.0 + 1e-3:
        frac, ok = 0.0, False
    elif M2 >= 0.99:
        frac, ok = 1.0, True
    else:
        frac, ok = max(0.0, (M2 - 0.6) / 0.39), False
    from thermo.isentropic import critical_pressure_ratio
    Pcrit = res.P01 * critical_pressure_ratio(get_gas("Air").gamma)
    crit = [criterion("Largest exit speed of a converging nozzle", "Exit Mach number M2 must reach 1 but not exceed it",
                      f"M2 = {M2:.4f}", "0.99 ≤ M2 ≤ 1.00", frac, 100)]
    fb = [f"V2 = {res.V2:.1f} m/s at P2 = {res.P2/1e3:.2f} kPa."]
    if M2 > 1.0 + 1e-3:
        fb.append("M2 > 1: a converging nozzle cannot do this; the exit would choke and the rest of the expansion "
                  "would happen outside the nozzle.")
    else:
        fb.append(f"Theory: the exit chokes at P2 = P01 × 0.5283 = {Pcrit/1e3:.2f} kPa (P01 = {res.P01/1e3:.2f} kPa "
                  "includes the inlet kinetic energy).")
    return _result(crit, ok, fb, {"res": res, "perf": perf})


# =============================================================== ASTE 475 extra
# ---------------------------------------------------------- 475-5 upper-stage C_F
_U1 = dict(gas="Air", P0=2.0e6, T0=800.0, Pb=2.0e3, At_cm2=10.0, alpha=15.0)
_U1_A = Assumptions(constant_cp=False, axial_exit=False, alpha_deg=_U1["alpha"])


def _u1_run(c):
    sol = solve_nozzle(get_gas(_U1["gas"]), _U1["P0"], _U1["T0"], _U1["Pb"], _geom(_U1["At_cm2"], c["AR"]), _U1_A, n=150)
    return sol, cd_performance(sol)


@lru_cache(maxsize=1)
def _u1_best():
    f = lambda AR: -solve_nozzle(get_gas(_U1["gas"]), _U1["P0"], _U1["T0"], _U1["Pb"], _geom(_U1["At_cm2"], AR),
                                 _U1_A, n=40).info["C_F"]
    r = minimize_scalar(f, bounds=(5.0, 100.0), method="bounded", options={"xatol": 0.05})
    return float(r.x), float(-r.fun)


def _u1_eval(c):
    sol, perf = _u1_run(c)
    AR_best, CF_best = _u1_best()
    ratio = perf["C_F"] / CF_best
    crit = [criterion("Thrust coefficient", "C_F / C_F,max (cp(T) gas, 15° cone, Pb = 2 kPa)",
                      f"{perf['C_F']:.4f}", f"{CF_best:.4f}", linear_score(1 - ratio, 0.002, 0.10), 80),
            criterion("No condensation", "Exit above saturation temperature", f"{perf['condensation_margin']:.0f} K",
                      "> 0 K", 1.0 if perf["condensation_margin"] > 0 else 0.0, 20)]
    passed = ratio >= 0.99 and perf["condensation_margin"] > 0
    fb = [f"Pe = {sol.exit['P']/1e3:.2f} kPa vs Pb = 2 kPa; Me = {sol.exit['M']:.2f}; Isp = {perf['Isp']:.0f} s."]
    fb.append(f"C_F is maximum near Pe = Pb (here Ae/At ≈ {AR_best:.1f}). A smaller nozzle wastes pressure "
              "(under-expanded); a larger one has Pe < Pb, so the pressure term on the exit area becomes negative.")
    return _result(crit, passed, fb, {"sol": sol, "perf": perf})


# ---------------------------------------------------------- 475-6 cold-gas blowdown
_K1 = dict(gas="Nitrogen", Vt=0.05, T_i=300.0, Pb=P_ATM, I_target=2050.0, F_max=900.0, frac_target=0.80)


@lru_cache(maxsize=64)
def _k1_sim(P_i_kPa, At_cm2, AR):
    At = At_cm2 * 1e-4
    geom = NozzleGeometry(3 * At, At, AR * At)
    return simulate_blowdown(get_gas(_K1["gas"]), _K1["Vt"], P_i_kPa * 1e3, _K1["T_i"], _K1["Pb"], geom,
                             adiabatic=True, n_out=61)


def _k1_run(c):
    r = _k1_sim(round(c["P_i"], 1), round(c["At_cm2"], 3), round(c["AR"], 3))
    bad = {"SHOCK_IN_NOZZLE", "SHOCK_AT_EXIT", "SUBSONIC", "CHOKED_SUBSONIC"}
    t_bad = r.first_time(bad)
    frac = (t_bad if t_bad is not None else r.t_end) / r.t_end if r.t_end > 0 else 0.0
    return r, {"impulse": r.total_impulse, "F_peak": float(np.max(r.thrust)), "clean_frac": frac,
               "burn_time": r.t_end, "t_shock": t_bad}


def _k1_eval(c):
    r, p = _k1_run(c)
    eI = (p["impulse"] - _K1["I_target"]) / _K1["I_target"]
    crit = [criterion("Total impulse", "∫F dt over the blowdown", f"{p['impulse']:.0f} N·s", f"≥ {_K1['I_target']:.0f} N·s",
                      1.0 if eI >= 0 else linear_score(eI, 0.0, 0.30), 40),
            criterion("Peak thrust (structure limit)", "max F(t)", f"{p['F_peak']:.0f} N", f"≤ {_K1['F_max']:.0f} N",
                      1.0 if p["F_peak"] <= _K1["F_max"] else linear_score((p["F_peak"] - _K1["F_max"]) / _K1["F_max"], 0.0, 0.3), 20),
            criterion("Full-flowing nozzle", "Fraction of the firing with no shock inside / subsonic exit",
                      f"{p['clean_frac']*100:.1f}%", f"≥ {_K1['frac_target']*100:.0f}%",
                      1.0 if p["clean_frac"] >= _K1["frac_target"] else linear_score(_K1["frac_target"] - p["clean_frac"], 0.0, 0.25), 40)]
    passed = eI >= 0 and p["F_peak"] <= _K1["F_max"] and p["clean_frac"] >= _K1["frac_target"]
    fb = [f"Burn time {p['burn_time']:.1f} s; tank ends at {r.T0[-1]:.0f} K (adiabatic expansion cools the gas)."]
    fb.append("Impulse grows with the stored mass (tank pressure). Peak thrust ≈ C_F·P_i·At, so the throat sets it. "
              "A larger area ratio raises Isp early in the burn but lets the shock in sooner as the tank pressure falls.")
    return _result(crit, passed, fb, {"bd": r, "perf": p})


# ---------------------------------------------------------------- registry
MISSIONS = [
    Mission("perfect_expansion", "1 · Sea-level perfect expansion", "cd",
            "Design the nozzle of a sea-level air thruster. The jet must be **perfectly expanded** "
            "(exit pressure equal to the 101.3 kPa ambient) **and** deliver **2500 N** of thrust.",
            {"Gas": "Air", "T0": "600 K", "Throat area": "10 cm²", "Ambient Pb": "101.3 kPa"},
            [Control("P0", "Reservoir pressure P0 [kPa]", "slider", 1000.0, 200.0, 5000.0, 5.0),
             Control("AR", "Exit area ratio Ae/At", "slider", 2.0, 1.0, 8.0, 0.01)],
            _m1_run, _m1_eval, "Thrust is mostly set by P0; the area ratio sets whether Pe matches Pb."),
    Mission("start_tunnel", "2 · Start the supersonic wind tunnel", "cd",
            "A blow-down tunnel nozzle (Ae/At = 2.5) exhausts to the room. **Start the tunnel** (supersonic all "
            "the way to the exit, no normal shock inside) using the **smallest compressor pressure**, but keep a "
            "**2 to 6% safety margin** so the shock does not come back.",
            {"Gas": "Air", "T0": "300 K", "Ae/At": "2.5", "Room Pb": "101.3 kPa"},
            [Control("P0", "Reservoir pressure P0 [kPa]", "number", 150.0, 101.4, 2000.0, 0.5)],
            _m2_run, _m2_eval, "Watch where the red shock sits as you raise P0."),
    Mission("shock_placement", "3 · Place the normal shock", "cd",
            "For a diffuser test you need the normal shock to stand where **A/At = 2.00** (within 1%). Adjust the "
            "**back pressure** to put it there, away from any regime boundary.",
            {"Gas": "Air", "P0": "500 kPa", "T0": "400 K", "Ae/At": "3.0"},
            [Control("Pb", "Back pressure Pb [kPa]", "number", 350.0, 10.0, 499.0, 0.1)],
            _m3_run, _m3_eval, "Higher back pressure pushes the shock upstream toward the throat."),
    Mission("best_isp", "4 · 1000 N at the best specific impulse", "cd",
            "Deliver **1000 N ± 3%** at sea level with the **highest specific impulse** you can. You choose the gas, "
            "temperature, pressure and geometry, within the stand limits (T0 ≤ 1500 K, P0 ≤ 5 MPa). No shock "
            "inside the nozzle and no condensation.",
            {"Ambient Pb": "101.3 kPa", "Limits": "T0 ≤ 1500 K, P0 ≤ 5000 kPa"},
            [Control("gas", "Working gas", "select", "Air", options=_M4["gases"]),
             Control("T0", "Stagnation temperature T0 [K]", "slider", 600.0, 300.0, _M4["T0_max"], 10.0),
             Control("P0", "Reservoir pressure P0 [kPa]", "slider", 1000.0, 200.0, _M4["P0_max"] / 1e3, 10.0),
             Control("At_cm2", "Throat area At [cm²]", "slider", 5.0, 0.5, 50.0, 0.01),
             Control("AR", "Exit area ratio Ae/At", "slider", 2.0, 1.0, 10.0, 0.01)],
            _m4_run, _m4_eval, "Isp = F/(mdot g0). Light gases and high T0 give a large exhaust velocity."),
    Mission("steam_power", "D · Steam nozzle jet power", "sssf",
            "A steam nozzle (η_N = 0.93) feeds an impulse-turbine stage. Deliver **400 kW ± 3%** of jet kinetic "
            "power using as **little steam** as possible, without the steam **condensing** at the exit.",
            {"Gas": "Steam (ideal gas)", "Inlet": "1500 kPa, 650 K, 20 m/s", "η_N": "0.93", "q": "0 (adiabatic)"},
            [Control("P2", "Outlet pressure P2 [kPa]", "slider", 600.0, 50.0, 1400.0, 1.0),
             Control("mdot", "Steam mass flow [kg/s]", "slider", 1.5, 0.1, 6.0, 0.01)],
            _m5_run, _m5_eval, "Lower P2 means more KE per kg, but the steam cools toward saturation.", TRACK_310),
    Mission("size_nozzle", "A · Size the nozzle", "sssf",
            "An air nozzle (η_N = 0.95, adiabatic) must deliver an exit velocity of **520 m/s** through an exit area of "
            "**25 cm²**. Choose the outlet pressure and the mass flow rate.",
            {"Gas": "Air", "Inlet": "400 kPa, 550 K, 40 m/s", "η_N": "0.95", "q": "0"},
            [Control("P2", "Outlet pressure P2 [kPa]", "number", 250.0, 20.0, 390.0, 0.5),
             Control("mdot", "Mass flow rate [kg/s]", "number", 1.0, 0.05, 10.0, 0.005)],
            _a1_run, _a1_eval, "Velocity comes from the energy balance; area then comes from continuity.", TRACK_310),
    Mission("diagnose", "B · Diagnose the test nozzle", "sssf",
            "A test nozzle loses heat to the 298 K lab. The measured exit velocity is **{V2} m/s** and the exit "
            "temperature is **{T2} K**. Find the nozzle efficiency η_N and the heat transfer q that reproduce both "
            "measurements.",
            {"Gas": "Air", "Inlet": "500 kPa, 600 K, 50 m/s", "Outlet": "200 kPa", "Surroundings": "298 K"},
            [Control("eta", "Nozzle efficiency η_N", "slider", 1.0, 0.70, 1.0, 0.001),
             Control("q", "Heat transfer q [kJ/kg] (+ in)", "slider", 0.0, -50.0, 0.0, 0.1)],
            _b1_run, _b1_eval, "Match V2 with η_N first, then T2 with q.", TRACK_310),
    Mission("choke_limit", "C · Fastest converging nozzle", "sssf",
            "A converging (no throat) isentropic air nozzle: find the outlet pressure that gives the **largest exit "
            "velocity it can physically deliver**, so the exit reaches Mach 1 but does not exceed it.",
            {"Gas": "Air", "Inlet": "250 kPa, 500 K, 50 m/s", "η_N": "1 (isentropic)", "q": "0"},
            [Control("P2", "Outlet pressure P2 [kPa]", "number", 200.0, 50.0, 249.0, 0.1)],
            _c1_run, _c1_eval, "The critical pressure ratio applies to the inlet STAGNATION pressure.", TRACK_310),
    Mission("upper_stage", "5 · Upper-stage nozzle: maximize C_F", "cd",
            "An upper-stage nozzle fires at **Pb = 2 kPa**. With a real gas (cp(T)) and a 15° conical nozzle, choose the "
            "area ratio that gives the **highest thrust coefficient C_F**.",
            {"Gas": "Air, cp(T)", "P0": "2 MPa", "T0": "800 K", "Cone half-angle": "15° (λ = 0.983)", "Pb": "2 kPa"},
            [Control("AR", "Exit area ratio Ae/At", "slider", 10.0, 2.0, 100.0, 0.1)],
            _u1_run, _u1_eval, "C_F = λ·(momentum term) + (Pe - Pb)/P0 · Ae/At. Where is it maximum?"),
    Mission("blowdown", "6 · Cold-gas thruster blowdown (transient)", "blowdown",
            "A 50 L nitrogen tank (300 K, adiabatic) blows down through the nozzle at sea level. Deliver **≥ 2050 N·s** "
            "total impulse with **peak thrust ≤ 900 N**, and keep the nozzle **flowing full (no shock inside) for at "
            "least 80% of the firing**.",
            {"Gas": "Nitrogen", "Tank": "50 L, 300 K, adiabatic", "Pb": "101.3 kPa", "Vessel rating": "10 MPa"},
            [Control("P_i", "Initial tank pressure [kPa]", "slider", 5000.0, 1000.0, 10000.0, 50.0),
             Control("At_cm2", "Throat area At [cm²]", "slider", 1.0, 0.2, 3.0, 0.01),
             Control("AR", "Exit area ratio Ae/At", "slider", 3.0, 1.0, 5.0, 0.05)],
            _k1_run, _k1_eval, "Three knobs, three requirements: tank pressure, throat, area ratio."),
]

TRACKS = [TRACK_310, TRACK_475]
ORDER_310 = ["size_nozzle", "diagnose", "choke_limit", "steam_power"]

MISSION_BY_ID = {m.id: m for m in MISSIONS}


def missions_for(track):
    if track == TRACK_310:
        return [MISSION_BY_ID[k] for k in ORDER_310]
    return [m for m in MISSIONS if m.track == TRACK_475]


def briefing_text(m):
    if m.id == "diagnose":
        V2, T2 = _b1_measured()
        return m.briefing.replace("{V2}", f"{V2:.1f}").replace("{T2}", f"{T2:.1f}")
    return m.briefing
