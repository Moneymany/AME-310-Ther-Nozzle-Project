"""
solutions.py
------------
Relevant equations and worked answers for every mission.

EQUATIONS[mission_id] is a list of (description, LaTeX) pairs shown in the
"Relevant equations" panel.

solve(mission_id) returns a worked solution:
    {"controls": {key: value}, "steps": [markdown strings], "note": str}
The answer is computed from the same thermodynamic model the mission is scored
with (root-finding where needed), rounded to the step size of each control, and
then graded with the mission's own evaluate() so the score shown is the one the
answer actually earns.
"""

from functools import lru_cache
import numpy as np
from scipy.optimize import brentq

from thermo import get_gas, solve_sssf_nozzle, critical_pressures
from thermo.isentropic import area_ratio, mach_from_pressure_ratio, critical_pressure_ratio
from thermo.cd_nozzle import exit_pressure_for_shock_at
from . import missions as M

# ------------------------------------------------------------------ equations
_MASS = ("Conservation of mass (SSSF)", r"\dot m=\rho_1V_1A_1=\rho_2V_2A_2,\qquad \rho=\frac{P}{RT}")
_ENERGY = ("Energy balance (SSSF, no work, ΔPE ≈ 0)", r"q+h_1+\frac{V_1^2}{2}=h_2+\frac{V_2^2}{2},\qquad h_2-h_1=c_p(T_2-T_1)")
_ISEN_T = ("Isentropic ideal-gas relation", r"\frac{T_{2s}}{T_1}=\left(\frac{P_2}{P_1}\right)^{(k-1)/k}")
_ETA_N = ("Isentropic nozzle efficiency", r"\eta_N=\frac{V_2^2/2}{V_{2s}^2/2},\qquad V_{2s}^2=V_1^2+2c_p(T_1-T_{2s})")
_ENTROPY = ("Entropy change and generation", r"s_2-s_1=c_p\ln\frac{T_2}{T_1}-R\ln\frac{P_2}{P_1},\qquad \dot S_{gen}=\dot m(s_2-s_1)-\frac{\dot Q}{T_b}\ge 0")
_STAG = ("Stagnation state", r"T_0=T+\frac{V^2}{2c_p},\qquad \frac{P_0}{P}=\left(\frac{T_0}{T}\right)^{k/(k-1)}")
_ISEN_M = ("Isentropic flow vs Mach number", r"\frac{T_0}{T}=1+\frac{k-1}{2}M^2,\qquad \frac{P_0}{P}=\left(1+\frac{k-1}{2}M^2\right)^{k/(k-1)}")
_AREA = ("Area-Mach relation", r"\frac{A}{A^*}=\frac{1}{M}\left[\frac{2}{k+1}\left(1+\frac{k-1}{2}M^2\right)\right]^{\frac{k+1}{2(k-1)}}")
_CRIT = ("Critical (choking) pressure ratio", r"\frac{P^*}{P_0}=\left(\frac{2}{k+1}\right)^{k/(k-1)}=0.5283\ (k=1.4)")
_MDOT_CHOKED = ("Choked mass flow", r"\dot m=\frac{P_0A_t}{\sqrt{RT_0}}\sqrt{k}\left(\frac{2}{k+1}\right)^{\frac{k+1}{2(k-1)}}")
_THRUST = ("Thrust", r"F=\lambda\,\dot m V_e+(P_e-P_b)A_e")
_CSTAR = ("Characteristic velocity, thrust coefficient, Isp", r"c^*=\frac{P_0A_t}{\dot m},\qquad C_F=\frac{F}{P_0A_t},\qquad I_{sp}=\frac{F}{\dot m g_0}=\frac{c^*C_F}{g_0}")
_VE = ("Ideal exhaust velocity", r"V_e=\sqrt{\frac{2k}{k-1}RT_0\left[1-\left(\frac{P_e}{P_0}\right)^{(k-1)/k}\right]}")
_NS = ("Normal shock", r"M_2^2=\frac{1+\frac{k-1}{2}M_1^2}{kM_1^2-\frac{k-1}{2}},\qquad \frac{P_2}{P_1}=1+\frac{2k}{k+1}(M_1^2-1)")
_NS_P0 = ("Stagnation-pressure loss across a shock (adiabatic: T0 constant)", r"\frac{P_{02}}{P_{01}}=e^{-\Delta s/R},\qquad P_{01}A_1^*=P_{02}A_2^*")
_CF_MAX = ("Optimum expansion", r"\frac{\partial C_F}{\partial(A_e/A_t)}=0\ \Longleftrightarrow\ P_e=P_b,\qquad \lambda=\frac{1+\cos\alpha}{2}")
_CLAUSIUS = ("Condensation limit (Clausius-Clapeyron estimate)", r"\frac{1}{T_{sat}}=\frac{1}{T_b}-\frac{R}{h_{fg}}\ln\frac{P}{P_{atm}}")
_TANK = ("Tank blowdown (transient control volume)", r"\frac{dm}{dt}=-\dot m,\qquad \frac{d(mu)}{dt}=-\dot m h_0+\dot Q,\qquad \text{adiabatic: } \frac{T}{T_i}=\left(\frac{P}{P_i}\right)^{(k-1)/k}")
_IMPULSE = ("Total impulse", r"I=\int_0^{t_b}F\,dt")

EQUATIONS = {
    "size_nozzle": [_ENERGY, _ISEN_T, _ETA_N, _MASS],
    "diagnose": [_ENERGY, _ISEN_T, _ETA_N, _ENTROPY],
    "choke_limit": [_STAG, _CRIT, _ENERGY, ("Exit Mach number", r"M_2=\frac{V_2}{\sqrt{kRT_2}}")],
    "steam_power": [_ENERGY, _ETA_N, ("Jet kinetic power", r"\dot{KE}=\dot m\frac{V_2^2}{2}"), _CLAUSIUS],
    "perfect_expansion": [_ISEN_M, _AREA, _VE, _THRUST, _CSTAR],
    "start_tunnel": [_AREA, _ISEN_M, _NS, ("Start condition", r"P_b\le P_{exit\text{-}shock}=P_e\cdot\frac{P_2}{P_1}\Big|_{M_e}")],
    "shock_placement": [_AREA, _NS, _NS_P0, ("Subsonic exit after the shock", r"P_e=P_b,\qquad \frac{A_e}{A_2^*}\rightarrow M_e\rightarrow \frac{P_e}{P_{02}}")],
    "best_isp": [_VE, _MDOT_CHOKED, _THRUST, _CSTAR, ("Gas constant", r"R=\frac{R_u}{\mathcal{M}}\ \Rightarrow\ V_e\propto\sqrt{T_0/\mathcal{M}}")],
    "upper_stage": [_THRUST, _CSTAR, _CF_MAX],
    "blowdown": [_TANK, _MDOT_CHOKED, _THRUST, _IMPULSE, _NS],
}


# ------------------------------------------------------------------ helpers
def _step_round(m, key, value, mode="nearest"):
    c = next(c for c in m.controls if c.key == key)
    if c.kind == "select":
        return value
    k = (value - c.lo) / c.step
    k = {"nearest": np.round, "up": np.ceil, "down": np.floor}[mode](k - 1e-9 if mode == "up" else k)
    v = float(np.clip(c.lo + k * c.step, c.lo, c.hi))
    return round(v, 6)


# ------------------------------------------------------------------ solvers
def _size_nozzle(m):
    d = M._A1
    air = get_gas(d["gas"])
    V2 = lambda P2: solve_sssf_nozzle(air, d["P1"], d["T1"], d["V1"], P2, d["eta"]).V2
    P2 = brentq(lambda P: V2(P) - d["V2_target"], 20e3, d["P1"] * 0.999)
    r = solve_sssf_nozzle(air, d["P1"], d["T1"], d["V1"], P2, d["eta"])
    rho2 = P2 / (air.R * r.T2)
    mdot = rho2 * r.V2 * d["A2_target_cm2"] * 1e-4
    steps = [
        f"**1. Required isentropic velocity.** η_N = V2²/V2s², so V2s = V2/√η_N = 520/√0.95 = **{520/np.sqrt(0.95):.1f} m/s**.",
        f"**2. Isentropic exit temperature** from the energy balance: T2s = T1 + (V1² − V2s²)/(2cp) = **{r.T2s:.1f} K**.",
        f"**3. Outlet pressure** from the isentropic relation: P2 = P1 (T2s/T1)^(k/(k−1)) = **{P2/1e3:.2f} kPa**.",
        f"**4. Actual exit temperature:** T2 = T1 + (V1² − V2²)/(2cp) = **{r.T2:.1f} K**, so ρ2 = P2/(R T2) = **{rho2:.4f} kg/m³**.",
        f"**5. Mass flow** from continuity: ṁ = ρ2 V2 A2 = {rho2:.4f} × 520 × 0.0025 = **{mdot:.4f} kg/s**.",
    ]
    return {"P2": _step_round(m, "P2", P2 / 1e3), "mdot": _step_round(m, "mdot", mdot)}, steps


def _diagnose(m):
    d = M._B1
    air = get_gas(d["gas"])
    V2m, T2m = M._b1_measured()
    k, cp = air.gamma, air.cp
    T2s = d["T1"] * (d["P2"] / d["P1"]) ** ((k - 1) / k)
    V2s2 = d["V1"] ** 2 + 2 * cp * (d["T1"] - T2s)
    eta = V2m ** 2 / V2s2
    q = cp * (T2m - d["T1"]) + 0.5 * (V2m ** 2 - d["V1"] ** 2)
    steps = [
        f"**1. Isentropic reference:** T2s = 600 (200/500)^(0.4/1.4) = **{T2s:.2f} K**; "
        f"V2s² = V1² + 2cp(T1 − T2s) → V2s = **{np.sqrt(V2s2):.1f} m/s**.",
        f"**2. Efficiency from the measured velocity:** η_N = V2²/V2s² = {V2m:.1f}²/{np.sqrt(V2s2):.1f}² = **{eta:.3f}**.",
        f"**3. Heat transfer from the energy balance:** q = cp(T2 − T1) + (V2² − V1²)/2 = "
        f"{cp:.1f}×({T2m:.1f} − 600) + ({V2m:.1f}² − 50²)/2 = **{q/1e3:.2f} kJ/kg** (negative: heat lost to the lab).",
        "**4. Check the second law:** S_gen = ṁ(s2 − s1) − Q̇/T_b must be > 0. A heat loss to a 298 K lab plus friction "
        "both generate entropy, so the point is physically valid.",
    ]
    return {"eta": _step_round(m, "eta", eta), "q": _step_round(m, "q", q / 1e3)}, steps


def _choke_limit(m):
    d = M._C1
    air = get_gas(d["gas"])
    k, cp = air.gamma, air.cp
    T01 = d["T1"] + d["V1"] ** 2 / (2 * cp)
    P01 = d["P1"] * (T01 / d["T1"]) ** (k / (k - 1))
    P2 = P01 * critical_pressure_ratio(k)
    P2_entry = _step_round(m, "P2", P2 / 1e3, "up")
    steps = [
        f"**1. Inlet stagnation temperature:** T01 = T1 + V1²/(2cp) = 500 + 50²/(2×{cp:.1f}) = **{T01:.2f} K**.",
        f"**2. Inlet stagnation pressure:** P01 = P1 (T01/T1)^(k/(k−1)) = **{P01/1e3:.3f} kPa**. "
        "(Using P1 instead of P01 is the classic mistake.)",
        f"**3. Choking:** the exit reaches M = 1 when P2/P01 = 0.5283, so P2* = **{P2/1e3:.3f} kPa**.",
        f"**4. Enter a value just above P2*:** {P2_entry:.1f} kPa (the input steps in 0.1 kPa). Any lower and the "
        "nozzle would need M2 > 1, which a converging nozzle cannot produce.",
    ]
    return {"P2": P2_entry}, steps


def _steam_power(m):
    d = M._M5
    st = get_gas(d["gas"])
    ke_max, P2c = M._m5_ke_max()
    P2 = _step_round(m, "P2", P2c / 1e3, "up")
    r = solve_sssf_nozzle(st, d["P1"], d["T1"], d["V1"], P2 * 1e3, d["eta"])
    ke = 0.5 * r.V2 ** 2
    mdot = d["P_target"] / ke
    steps = [
        "**1. Trade-off:** the jet power is ṁ·V2²/2. The less steam you use, the more kinetic energy each kilogram must "
        "carry, so expand as far as possible, but stop before the steam reaches its saturation temperature.",
        f"**2. Condensation limit:** solve T2(P2) = Tsat(P2) with the energy balance and η_N = 0.93 → "
        f"P2 ≈ **{P2c/1e3:.1f} kPa**. Round up to {P2:.0f} kPa to stay dry: T2 = {r.T2:.1f} K.",
        f"**3. KE per kilogram** at that pressure: V2 = {r.V2:.1f} m/s → V2²/2 = **{ke/1e3:.1f} kJ/kg**.",
        f"**4. Steam flow:** ṁ = 400 kW / {ke/1e3:.1f} kJ/kg = **{mdot:.3f} kg/s**.",
    ]
    return {"P2": P2, "mdot": _step_round(m, "mdot", mdot)}, steps


def _perfect_expansion(m):
    d = M._M1
    air = get_gas(d["gas"])
    k = air.gamma

    def design(P0):
        Me = float(mach_from_pressure_ratio(d["Pb"] / P0, k))
        AR = float(area_ratio(Me, k))
        return AR, M.solve_cd_nozzle(air, P0, d["T0"], d["Pb"], M._geom(d["At_cm2"], AR))

    P0 = brentq(lambda p: design(p)[1].thrust - d["F_target"], 2e5, 5e6)
    AR, sol = design(P0)
    steps = [
        "**1. Perfect expansion** means Pe = Pb, so the exit Mach number depends only on P0/Pb: "
        "Me = √{[ (P0/Pb)^((k−1)/k) − 1 ] · 2/(k−1)}, and Ae/At = A/A*(Me).",
        "**2. At the design point** F = ṁ Ve with ṁ ∝ P0 (choked). Both ṁ and Ve rise with P0, so solve F(P0) = 2500 N "
        "numerically (Brent's method).",
        f"**3. Result:** P0 = **{P0/1e3:.1f} kPa** → Me = {sol.exit['M']:.3f}, Ae/At = **{AR:.3f}**, "
        f"ṁ = {sol.mdot:.3f} kg/s, Ve = {sol.exit['V']:.0f} m/s.",
        f"**4. Rocket parameters:** c* = P0At/ṁ = {P0*1e-3/sol.mdot:.0f} m/s, C_F = F/(P0At) = {sol.thrust/(P0*1e-3):.3f}.",
    ]
    return {"P0": _step_round(m, "P0", P0 / 1e3), "AR": _step_round(m, "AR", AR)}, steps


def _start_tunnel(m):
    d = M._M2
    air = get_gas(d["gas"])
    c = critical_pressures(1.0, air, M._geom(d["At_cm2"], d["AR"]))
    from thermo.isentropic import mach_from_area_ratio
    Me = mach_from_area_ratio(d["AR"], air.gamma, True)
    P0min = d["Pb"] / c.P_exit_shock
    P0 = _step_round(m, "P0", 1.04 * P0min / 1e3)
    steps = [
        f"**1. Supersonic exit Mach number** for Ae/At = 2.5: Me = **{Me:.4f}** (area-Mach relation, supersonic root).",
        f"**2. Exit pressure ratio:** Pe/P0 = **{c.P_design:.5f}**.",
        f"**3. Normal shock standing at the exit:** P2/P1 at M = {Me:.3f} → P_exit-shock/P0 = **{c.P_exit_shock:.5f}**.",
        f"**4. The tunnel starts** when the room pressure is below that: P0,min = 101.325 / {c.P_exit_shock:.5f} = "
        f"**{P0min/1e3:.1f} kPa**.",
        f"**5. Add a 2-6% margin:** 1.04 × P0,min ≈ **{P0:.1f} kPa**.",
    ]
    return {"P0": P0}, steps


def _shock_placement(m):
    d = M._M3
    air = get_gas(d["gas"])
    geom = M._geom(d["At_cm2"], d["AR"])
    xs = brentq(lambda x: geom.area(x) / geom.A_throat - d["target_AAt"], geom.x_throat, geom.L)
    Pb = exit_pressure_for_shock_at(xs, d["P0"], air, geom)
    from thermo.isentropic import mach_from_area_ratio
    from thermo.shocks import normal_shock
    M1 = mach_from_area_ratio(2.0, air.gamma, True)
    ns = normal_shock(M1, air.gamma)
    Me = mach_from_area_ratio(3.0 * ns["P02_P01"], air.gamma, False)
    steps = [
        f"**1. Mach number before the shock** at A/At = 2.00 (supersonic root): M1 = **{M1:.4f}**.",
        f"**2. Normal shock:** M2 = {ns['M2']:.4f}, P02/P01 = **{ns['P02_P01']:.4f}**.",
        f"**3. New sonic area downstream:** P01A1* = P02A2*, so A2*/At = 1/{ns['P02_P01']:.4f}, and "
        f"Ae/A2* = 3.0 × {ns['P02_P01']:.4f} = {3*ns['P02_P01']:.4f} → subsonic exit Mach Me = **{Me:.4f}**.",
        f"**4. Exit pressure = back pressure:** Pb = P02 / (P0/P)(Me) = **{Pb/1e3:.2f} kPa**.",
    ]
    return {"Pb": _step_round(m, "Pb", Pb / 1e3)}, steps


def _best_isp(m):
    d = M._M4
    h2 = get_gas("Hydrogen")
    k = h2.gamma
    P0, T0 = d["P0_max"], d["T0_max"]
    Me = float(mach_from_pressure_ratio(d["Pb"] / P0, k))
    AR = _step_round(m, "AR", float(area_ratio(Me, k)))
    At = brentq(lambda a: M._m4_run({"gas": "Hydrogen", "T0": T0, "P0": P0 / 1e3, "At_cm2": a, "AR": AR})[0].thrust
                - d["F_target"], 0.1, 10.0)
    At_r = _step_round(m, "At_cm2", At)
    sol, perf = M._m4_run({"gas": "Hydrogen", "T0": T0, "P0": P0 / 1e3, "At_cm2": At_r, "AR": AR})
    steps = [
        "**1. Isp depends on the exhaust velocity,** Ve ∝ √(R T0) = √(Ru T0/𝓜). Pick the lightest gas (hydrogen, "
        "𝓜 = 2.016 kg/kmol) and the hottest allowed T0 (1500 K).",
        "**2. Use the highest allowed P0 (5 MPa):** a larger pressure ratio converts more enthalpy into velocity.",
        f"**3. Match the nozzle to sea level** (Pe = Pb): Me = {Me:.3f} → Ae/At = **{AR:.2f}**.",
        f"**4. Size the throat for 1000 N:** F ≈ C_F·P0·At → At = **{At_r:.2f} cm²** "
        f"(ṁ = {sol.mdot*1000:.1f} g/s).",
        f"**5. Result:** Isp = **{perf['Isp']:.0f} s**, which is the best achievable within the limits.",
    ]
    return {"gas": "Hydrogen", "T0": T0, "P0": P0 / 1e3, "At_cm2": At_r, "AR": AR}, steps


def _upper_stage(m):
    AR_best, CF_best = M._u1_best()
    AR = _step_round(m, "AR", AR_best)
    sol, perf = M._u1_run({"AR": AR})
    steps = [
        "**1. Write the thrust coefficient:** C_F = λ·ṁVe/(P0At) + (Pe − Pb)/P0 · Ae/At.",
        "**2. Differentiate with respect to Ae/At:** the momentum term grows while Pe falls, and the pressure term "
        "changes sign at Pe = Pb. The derivative is zero exactly at Pe = Pb (optimum expansion).",
        "**3. With cp(T) and λ = 0.983 there is no closed form,** so C_F(Ae/At) is maximized numerically "
        "(bounded Brent search).",
        f"**4. Result:** Ae/At ≈ **{AR:.1f}**, Pe = {sol.exit['P']/1e3:.2f} kPa ≈ Pb, C_F = **{CF_best:.4f}**, "
        f"Isp = {perf['Isp']:.0f} s.",
    ]
    return {"AR": AR}, steps


def _blowdown(m):
    ans = {"P_i": 8000.0, "At_cm2": 0.70, "AR": 1.80}
    _, p = M._k1_run(ans)
    steps = [
        "**1. Impulse comes from stored mass:** I ≈ (average Isp) × g0 × m_used, and m ∝ P_i Vt / (R T_i). "
        "2050 N·s needs a high tank pressure (about 8 MPa, below the 10 MPa vessel rating).",
        "**2. Peak thrust happens at t = 0:** F_peak ≈ C_F · P_i · At. With C_F ≈ 1.4 and P_i = 8 MPa, "
        "F ≤ 900 N requires At ≲ 0.75 cm².",
        "**3. Area ratio trade-off:** a bigger Ae/At gives more Isp early, but its exit-shock pressure ratio is lower, "
        "so as P0 falls the normal shock enters sooner. Ae/At ≈ 1.8 keeps the nozzle full for more than 80% of the burn.",
        f"**4. Result:** P_i = 8000 kPa, At = 0.70 cm², Ae/At = 1.8 → I = **{p['impulse']:.0f} N·s**, "
        f"F_peak = **{p['F_peak']:.0f} N**, full-flowing for **{p['clean_frac']*100:.1f}%** of {p['burn_time']:.1f} s.",
    ]
    return ans, steps


_SOLVERS = {"size_nozzle": _size_nozzle, "diagnose": _diagnose, "choke_limit": _choke_limit,
            "steam_power": _steam_power, "perfect_expansion": _perfect_expansion, "start_tunnel": _start_tunnel,
            "shock_placement": _shock_placement, "best_isp": _best_isp, "upper_stage": _upper_stage,
            "blowdown": _blowdown}


@lru_cache(maxsize=None)
def _solve_cached(mid):
    m = M.MISSION_BY_ID[mid]
    controls, steps = _SOLVERS[mid](m)
    r = m.evaluate(controls)
    return {"controls": controls, "steps": steps, "score": r["score"], "passed": r["passed"]}


def solve(mid):
    """Worked solution for a mission (controls, steps, and the score the answer earns)."""
    out = _solve_cached(mid)
    return {**out, "controls": dict(out["controls"]), "steps": list(out["steps"])}
