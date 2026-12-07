"""
app.py: AME 310 Nozzle Virtual Lab (Streamlit user interface)

Run from the nozzle_lab folder:
    streamlit run app.py          (or double-click run_app.bat on Windows)

The interface only collects inputs and displays results. Thermodynamics lives in
`thermo/`, validation in `validation/`, parametric studies in `analysis/`, missions
and scoring in `game/`, figures and the particle animation in `ui/`. This keeps the
model separate from the GUI, as the project instructions require.
"""

import datetime
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from thermo import GASES, get_gas, solve_sssf_nozzle, NozzleGeometry, REGIME_LABELS
from thermo.sssf_nozzle import sssf_path_profile
from thermo.real_nozzle import Assumptions, solve_nozzle, solve_P0_for_mass_flow_general, divergence_factor
from thermo.blowdown import simulate_blowdown, blowdown_balances
from thermo.performance import cd_performance, sssf_performance, energy_stations
from validation import (validate_cd_solution, validate_sssf, grid_independence, textbook_table_checks,
                        batch_validation, solver_tolerance_study, solver_agreement_study, real_model_batch,
                        rayleigh_check, blowdown_validation)
from analysis.investigations import INVESTIGATIONS
from game.missions import MISSION_BY_ID, TRACKS, TRACK_310, missions_for, briefing_text
from ui import plots
from ui.animation import animation_html, data_from_cd_solution, data_from_sssf

st.set_page_config(page_title="Nozzle Virtual Lab", layout="wide")
st.markdown("<style>[data-testid='stMetricValue'] {font-size: 1.55rem;}</style>", unsafe_allow_html=True)

REGIME_COLORS = {"NO_FLOW": "gray", "SUBSONIC": "green", "CHOKED_SUBSONIC": "green",
                 "SHOCK_IN_NOZZLE": "red", "SHOCK_AT_EXIT": "red", "OVEREXPANDED": "orange",
                 "DESIGN": "blue", "UNDEREXPANDED": "violet"}
ANIM_H = 380


# ============================================================== shared helpers
def show_animation(data, height=ANIM_H):
    html = animation_html(data, height)
    if hasattr(st, "iframe"):          # newer Streamlit
        st.iframe(html, height=height + 60)
    else:                              # older Streamlit
        components.html(html, height=height + 60)


def checks_table(checks):
    df = pd.DataFrame(checks)
    df["passed"] = df["passed"].map({True: "PASS", False: "FAIL"})
    return df[["check", "value", "reference", "error", "tol", "passed"]]


def show_checks(checks):
    n_fail = sum(not c["passed"] for c in checks)
    if n_fail == 0:
        st.success(f"All {len(checks)} conservation / consistency checks pass.")
    else:
        st.error(f"{n_fail} of {len(checks)} checks fail.")
    st.dataframe(checks_table(checks), hide_index=True, width="stretch")


def worst_balance_error(checks):
    errs = [c["error"] for c in checks if c["check"].startswith(("Mass", "Energy"))]
    return max(errs) if errs else 0.0


def a_key(A):
    return tuple(sorted(A.as_dict().items()))


def assumptions_panel(prefix, allow_steady=True, real_default=False, expanded=True):
    """AME 310 ideal-nozzle assumptions as toggles; switching one off adds an ASTE 475 model."""
    d = not real_default
    with st.expander("Model assumptions: ON = ideal AME 310 SSSF nozzle · OFF = more realistic (ASTE 475)",
                     expanded=expanded):
        n = 5 if allow_steady else 4
        c = st.columns(n)
        cp_on = c[0].toggle("Constant specific heats", d, key=f"{prefix}a_cp",
                            help="OFF: temperature-dependent cp(T) (Cengel A-2c) with a general numerical solver.")
        isen_on = c[1].toggle("Isentropic (no friction)", d, key=f"{prefix}a_isen",
                              help="OFF: boundary-layer discharge coefficient Cd and wall-friction velocity coefficient ζv.")
        axial_on = c[2].toggle("1-D axial exit flow", d, key=f"{prefix}a_axial",
                               help="OFF: conical nozzle, divergence factor λ = (1 + cos α)/2 on the momentum thrust.")
        stag_on = c[3].toggle("Stagnant reservoir", True, key=f"{prefix}a_stag",
                              help="OFF: finite-area combustion chamber; heat addition (Rayleigh flow) lowers P0.")
        steady_on = True
        if allow_steady:
            steady_on = c[4].toggle("Steady state", True, key=f"{prefix}a_steady",
                                    help="OFF: finite tank blowdown (transient), nozzle solved quasi-steadily.")
        A = Assumptions(constant_cp=cp_on, isentropic=isen_on, axial_exit=axial_on, stagnant_chamber=stag_on,
                        steady=steady_on)
        p = st.columns(4)
        if not isen_on:
            A.Cd = p[0].number_input("Discharge coefficient Cd", 0.80, 1.0, 0.98, 0.005, key=f"{prefix}a_Cd")
            A.zeta_v = p[1].number_input("Velocity coefficient ζv", 0.80, 1.0, 0.97, 0.005, key=f"{prefix}a_zv")
        if not axial_on:
            A.alpha_deg = p[2].slider("Cone half-angle α [deg]", 0.0, 30.0, 15.0, 0.5, key=f"{prefix}a_alpha")
            p[2].caption(f"λ = {divergence_factor(A.alpha_deg):.4f}")
        if not stag_on:
            A.contraction = p[3].number_input("Chamber contraction Ac/At", 1.2, 10.0, 3.0, 0.1, key=f"{prefix}a_cr")
        st.caption(("✅ " if A.ideal else "⚙️ ") + A.summary())
    return A


def cd_geometry_inputs(prefix, d):
    c = st.columns(4)
    gas = c[0].selectbox("Working gas", list(GASES), index=list(GASES).index(d["gas"]), key=f"{prefix}gas")
    T0 = c[1].number_input("Stagnation temperature T0 [K]", 150.0, 3500.0, d["T0"], 10.0, key=f"{prefix}T0")
    At = c[2].number_input("Throat area At [cm²]", 0.1, 500.0, d["At"], 1.0, key=f"{prefix}At") * 1e-4
    AR = c[3].number_input("Exit area ratio Ae/At", 1.0, 100.0, d["AR"], 0.1, key=f"{prefix}AR",
                           help="1.0 gives a converging-only nozzle")
    return gas, T0, At, AR


def cd_operating_inputs(prefix, d, A, show_mode=True):
    p0_label = "Injector pressure P_inj [kPa]" if not A.stagnant_chamber else "Reservoir pressure P0 [kPa]"
    c = st.columns([2, 1])
    mode = "P0"
    if show_mode:
        mode = c[0].radio("Operate by", ["Pressure", "Mass flow rate"], horizontal=True, key=f"{prefix}mode")
        mode = "P0" if mode == "Pressure" else "mdot"
    valve = c[1].toggle("Supply valve open", value=True, key=f"{prefix}valve")
    c = st.columns([1, 3])
    if mode == "P0":
        P0 = c[0].number_input(p0_label, 50.0, 20000.0, d["P0"], 50.0, key=f"{prefix}P0") * 1e3
        frac = c[1].slider("Back pressure Pb / P0", 0.001, 1.0, d["Pb_frac"], 0.001, format="%.3f", key=f"{prefix}Pbf")
        return dict(mode=mode, valve=valve, P0=P0, Pb=frac * P0)
    mdot = c[0].number_input("Mass flow rate [kg/s]", 0.001, 500.0, 1.0, 0.05, key=f"{prefix}mdot")
    Pb = c[1].number_input("Back pressure Pb [kPa]", 1.0, 5000.0, 101.325, 1.0, key=f"{prefix}Pbabs") * 1e3
    return dict(mode=mode, valve=valve, mdot=mdot, Pb=Pb)


def make_geom(At, AR):
    return NozzleGeometry(A_inlet=3.0 * At, A_throat=At, A_exit=AR * At)


def solve_case(gas_name, T0, At, AR, op, A):
    gas, geom = get_gas(gas_name), make_geom(At, AR)
    if not op["valve"]:
        P0 = op.get("P0", op["Pb"])
        return solve_nozzle(gas, P0, T0, P0, geom, A)
    if op["mode"] == "mdot":
        return solve_P0_for_mass_flow_general(gas, T0, op["Pb"], geom, op["mdot"], A)[1]
    return solve_nozzle(gas, op["P0"], T0, op["Pb"], geom, A)


def performance_feedback_cd(sol, perf, checks):
    st.subheader("Performance feedback")
    if sol.regime == "NO_FLOW":
        st.info("Equipment idle: no flow through the nozzle.")
        return
    c = st.columns(8)
    c[0].metric("η_KE", f"{perf['eta_KE']:.3f}", help="Ve² / Ve,s² at the same exit pressure (AME 310 efficiency).")
    c[1].metric("P0 recovery", f"{perf['P0_recovery']:.3f}", help="P0 at exit / P0 at nozzle inlet")
    c[2].metric("c* [m/s]", f"{perf['c_star']:.0f}", help="Characteristic velocity c* = P0·At/ṁ (ASTE 475)")
    c[3].metric("C_F", f"{perf['C_F']:.3f}", help="Thrust coefficient C_F = F/(P0·At) (ASTE 475)")
    c[4].metric("Isp [s]", f"{perf['Isp']:.1f}", help="F/(ṁ g0) = c*·C_F/g0")
    c[5].metric("Exergy destroyed", f"{perf['X_dest']/1e3:.2f} kW", help="T_surr × S_gen (Gouy-Stodola)")
    c[6].metric("Regime margin", f"{perf['regime_margin']*100:.1f}%",
                help=f"Distance of Pb from the {perf['margin_boundary']} boundary")
    c[7].metric("Balance error", f"{worst_balance_error(checks):.0e}", help="Worst relative mass / energy balance error")
    if sol.regime in ("SHOCK_IN_NOZZLE", "SHOCK_AT_EXIT"):
        st.error(f"Shock losses: {100*(1-perf['P0_recovery']):.1f}% of the stagnation pressure is destroyed "
                 f"(S_gen = {perf['S_gen']:.2f} W/K).")
    elif sol.regime == "DESIGN":
        st.success("Perfectly expanded operation: Pe = Pb.")
    elif sol.regime in ("OVEREXPANDED", "UNDEREXPANDED"):
        st.info("Supersonic all the way to the exit; the jet adjusts to Pb through waves outside the exit, "
                "so the thrust is below the perfectly expanded value for this P0.")
    for w in perf["warnings"] + sol.warnings:
        st.warning(w)


def cd_results(sol, valve=True, A=None, show_sweep=True, box=None, anim=True):
    """Full results panel for one CD-nozzle solution."""
    A = A or Assumptions()
    perf = cd_performance(sol)
    checks = validate_cd_solution(sol)
    color = REGIME_COLORS.get(sol.regime, "gray")
    st.markdown(f"### Flow regime: :{color}[{REGIME_LABELS[sol.regime]}]")
    info = sol.info or {}
    for note in info.get("notes", []):
        st.caption("⚙️ " + note)

    m = st.columns(6)
    m[0].metric("Mass flow (choked)" if sol.choked else "Mass flow (not choked)", f"{sol.mdot:.4f} kg/s")
    m[1].metric("Nozzle-inlet P0", f"{sol.P0/1e3:.1f} kPa")
    m[2].metric("Exit Mach", f"{sol.exit['M']:.3f}")
    m[3].metric("Exit velocity", f"{sol.exit['V']:.1f} m/s")
    m[4].metric("Thrust", f"{sol.thrust:.1f} N")
    m[5].metric("Jet power", f"{perf['jet_power']/1e3:.1f} kW")

    if anim:
        show_animation(data_from_cd_solution(sol, valve_open=valve, box=box))
    st.plotly_chart(plots.regime_bar_figure(sol), width="stretch")
    performance_feedback_cd(sol, perf, checks)

    if sol.shock:
        sh = sol.shock
        with st.container(border=True):
            st.subheader("Normal shock")
            c = st.columns(6)
            c[0].metric(f"Location (A/At = {sh['A_At']:.3f})", f"{sh['x']*100:.2f} cm")
            c[1].metric("M upstream → downstream", f"{sh['M1']:.3f} → {sh['M2']:.3f}")
            c[2].metric("P2 / P1", f"{sh['P2_P1']:.3f}")
            c[3].metric("T2 / T1", f"{sh['T2_T1']:.3f}")
            c[4].metric("P02 / P01", f"{sh['P02_P01']:.4f}")
            c[5].metric("Entropy rise Δs", f"{sh['ds']:.2f} J/(kg K)")
    if sol.exit_flow:
        ef = sol.exit_flow
        with st.container(border=True):
            if ef["type"] == "oblique_shock" and not ef.get("detached"):
                st.subheader("Exit oblique shocks (jet compresses to Pb)")
                c = st.columns(4)
                c[0].metric("Pb / Pe", f"{ef['Pb_Pe']:.3f}")
                c[1].metric("Shock angle β", f"{ef['beta_deg']:.2f}°")
                c[2].metric("Jet deflection θ", f"{ef['theta_deg']:.2f}°")
                c[3].metric("Jet Mach after shock", f"{ef['jet']['M']:.3f}")
            elif ef["type"] == "expansion_fan":
                st.subheader("Exit Prandtl-Meyer expansion (jet expands to Pb)")
                c = st.columns(3)
                c[0].metric("Jet Mach after fan", f"{ef['M_jet']:.3f}")
                c[1].metric("Flow turning angle", f"{ef['turning_deg']:.2f}°")
                c[2].metric("Mach angle μ: exit → jet", f"{ef['mu_e_deg']:.1f}° → {ef['mu_j_deg']:.1f}°")

    st.subheader("Inlet, outlet and station conditions; energy transfer")
    rows = energy_stations(sol)
    c1, c2 = st.columns([3, 2])
    c1.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    c2.plotly_chart(plots.energy_stations_figure(rows), width="stretch")
    st.caption("Energy balance (adiabatic, no work): h0 = h + V²/2 is the same at every station, even across "
               "the shock and with friction. Shocks and friction destroy stagnation pressure (exergy), not energy.")

    st.plotly_chart(plots.property_profiles_figure(sol), width="stretch")
    if show_sweep and sol.regime != "NO_FLOW":
        st.subheader("Performance versus back pressure")
        g = sol.geom
        P_in = info.get("P_inj", sol.P0)
        c = A.Cd if not A.isentropic else 1.0
        geom_tuple = (g.A_inlet / c, g.A_throat / c, g.A_exit / c, g.L_conv, g.L_div)
        rows_s = cached_sweep(sol.gas.name, P_in, sol.T0, geom_tuple, a_key(A))
        st.plotly_chart(plots.sweep_figure(rows_s, sol.Pb, P_in), width="stretch")
    with st.expander("Mass / energy / entropy validation for this run"):
        show_checks(checks)
        if sol.regime != "NO_FLOW":
            st.write("Grid independence (same case on finer and finer grids):")
            st.dataframe(pd.DataFrame(cached_grid(sol.gas.name, info.get("P_inj", sol.P0), sol.T0, sol.Pb,
                                                  (geom_tuple_of(sol, A)), a_key(A))), hide_index=True)
    return perf


def geom_tuple_of(sol, A):
    g = sol.geom
    c = A.Cd if not A.isentropic else 1.0
    return (g.A_inlet / c, g.A_throat / c, g.A_exit / c, g.L_conv, g.L_div)


@st.cache_data(show_spinner=False)
def cached_sweep(gas_name, P0, T0, geom_tuple, akey, n_pts=None):
    A = Assumptions(**dict(akey))
    n_pts = n_pts or (120 if A.constant_cp else 45)
    geom = NozzleGeometry(*geom_tuple)
    rows = []
    for f in np.linspace(0.01, 0.999, n_pts):
        s = solve_nozzle(get_gas(gas_name), P0, T0, f * P0, geom, A, n=60)
        rows.append({"Pb": f * P0, "regime": s.regime, "mdot": s.mdot, "thrust": s.thrust})
    return rows


@st.cache_data(show_spinner=False)
def cached_grid(gas_name, P0, T0, Pb, geom_tuple, akey):
    return grid_independence(get_gas(gas_name), P0, T0, Pb, NozzleGeometry(*geom_tuple),
                             A=Assumptions(**dict(akey)))


@st.cache_data(show_spinner="Simulating the tank blowdown...")
def cached_blowdown(gas_name, Vt, P_i, T_i, Pb, geom_tuple, akey, adiabatic):
    return simulate_blowdown(get_gas(gas_name), Vt, P_i, T_i, Pb, NozzleGeometry(*geom_tuple),
                             Assumptions(**dict(akey)), adiabatic=adiabatic)


@st.cache_data(show_spinner="Running investigation...")
def cached_investigation(key, kwargs_items):
    return INVESTIGATIONS[key](**dict(kwargs_items))


@st.cache_data(show_spinner="Running batch validation (all gases, all regimes)...")
def cached_batch_validation():
    return batch_validation()


@st.cache_data(show_spinner="Comparing the numerical and closed-form solvers...")
def cached_agreement():
    return solver_agreement_study()


@st.cache_data(show_spinner="Checking every assumption combination...")
def cached_real_batch():
    return real_model_batch()


@st.cache_data(show_spinner="Running blowdown balance checks...")
def cached_blowdown_validation():
    return blowdown_validation()


def blowdown_panel(res, gas_name, geom, A, key, Pb):
    """Time slider + animation + histories for a blowdown result."""
    b = blowdown_balances(res)
    k = st.columns(6)
    k[0].metric("Burn time", f"{res.t_end:.2f} s")
    k[1].metric("Total impulse", f"{res.total_impulse:.0f} N·s")
    k[2].metric("Full-flowing impulse", f"{res.clean_impulse():.0f} N·s")
    t_sh = res.first_time({"SHOCK_IN_NOZZLE", "SHOCK_AT_EXIT"})
    k[3].metric("Shock enters nozzle at", f"{t_sh:.2f} s" if t_sh is not None else "never")
    k[4].metric("Gas left in tank", f"{b['mass_left_frac']*100:.1f}%")
    k[5].metric("Tank energy-balance error", f"{b['energy_error']:.0e}")
    st.caption(f"Stop: {res.stop_reason}. Tank {'adiabatic (isentropic gas left in the tank)' if res.adiabatic else 'isothermal (walls supply heat)'}.")
    t = st.slider("Time [s]", 0.0, float(res.t_end), 0.0, float(res.t_end) / 200, key=f"{key}_t")
    i = int(np.argmin(np.abs(res.t - t)))
    A_s = Assumptions(**{**A.as_dict(), "steady": True})
    sol_t = solve_nozzle(get_gas(gas_name), float(res.P0[i]), float(res.T0[i]), Pb, geom, A_s)
    st.markdown(f"**At t = {res.t[i]:.2f} s:** tank P = {res.P0[i]/1e3:.1f} kPa, T = {res.T0[i]:.1f} K")
    show_animation(data_from_cd_solution(sol_t, box="Tank"))
    st.plotly_chart(plots.blowdown_figure(res, t_now=float(res.t[i])), width="stretch")
    return sol_t


def sssf_inputs(prefix, d):
    c = st.columns(4)
    gas = c[0].selectbox("Working gas", list(GASES), index=list(GASES).index(d["gas"]), key=f"{prefix}gas")
    P1 = c[1].number_input("Inlet pressure P1 [kPa]", 10.0, 20000.0, d["P1"], 10.0, key=f"{prefix}P1") * 1e3
    T1 = c[2].number_input("Inlet temperature T1 [K]", 100.0, 3000.0, d["T1"], 5.0, key=f"{prefix}T1")
    V1 = c[3].number_input("Inlet velocity V1 [m/s]", 1.0, 500.0, d["V1"], 5.0, key=f"{prefix}V1")
    c = st.columns(5)
    P2 = c[0].number_input("Outlet pressure P2 [kPa]", 1.0, 20000.0, d["P2"], 10.0, key=f"{prefix}P2") * 1e3
    eta = c[1].slider("Nozzle efficiency η_N", 0.50, 1.00, d["eta"], 0.01, key=f"{prefix}eta")
    q = c[2].number_input("Heat transfer q [kJ/kg] (+ in)", -200.0, 200.0, d["q"], 1.0, key=f"{prefix}q") * 1e3
    Tb = c[3].number_input("Boundary temp. T_b [K]", 100.0, 3000.0, 298.15, 10.0, key=f"{prefix}Tb",
                           help="Temperature where heat crosses the boundary: surroundings for a heat loss, "
                                "heat-source temperature for heat addition. Used for entropy generation.")
    mdot = c[4].number_input("Mass flow rate [kg/s]", 0.01, 500.0, d["mdot"], 0.1, key=f"{prefix}mdot")
    vc = not st.toggle("Constant specific heats (AME 310 assumption)", True, key=f"{prefix}cp",
                       help="OFF: cp(T) from Cengel A-2c; the balances use h(T) and s0(T).")
    return dict(gas=gas, P1=P1, T1=T1, V1=V1, P2=P2, eta=eta, q=q, mdot=mdot, Tb=Tb, variable_cp=vc)


def solve_sssf_inputs(i):
    return solve_sssf_nozzle(get_gas(i["gas"]), i["P1"], i["T1"], i["V1"], i["P2"], i["eta"], i["q"], i["mdot"],
                             T_surr=i["Tb"], variable_cp=i["variable_cp"])


SSSF_DEFAULT = dict(gas="Air", P1=300.0, T1=473.15, V1=30.0, P2=100.0, eta=0.92, q=0.0, mdot=1.0)
CD_DEFAULT = dict(gas="Air", T0=500.0, At=10.0, AR=2.0, P0=1000.0, Pb_frac=0.80)
CMP_DEFAULT = dict(gas="Air", T0=1400.0, At=10.0, AR=3.0, P0=2000.0, Pb_frac=0.05)


# ======================================================================= menu
st.sidebar.title("Nozzle Virtual Lab")
PAGES = ["Home", "Free play · Module 1: SSSF nozzle", "Free play · Module 2: Supersonic nozzle",
         "Mission mode", "Comparison mode", "Investigations", "Validation"]
page = st.sidebar.radio("Main menu", PAGES)
st.sidebar.caption("AME 310 · SSSF devices · Fall 2026")
hist = st.session_state.setdefault("mission_history", {})
if hist:
    st.sidebar.markdown("**Mission best scores**")
    for mid, attempts in hist.items():
        st.sidebar.write(f"{MISSION_BY_ID[mid].title}: {max(a['Score'] for a in attempts):.0f}")


# ======================================================================= home
if page == "Home":
    st.title("Nozzle Virtual Lab")
    st.write("An interactive steady-state, steady-flow (SSSF) laboratory for nozzles: operate the equipment, "
             "watch the gas move through the nozzle, complete engineering missions and compare designs.")
    c = st.columns(3)
    with c[0]:
        st.subheader("Free play")
        st.write("**Module 1: SSSF nozzle.** The AME 310 energy-balance nozzle with efficiency and heat transfer.\n\n"
                 "**Module 2: Supersonic CD nozzle.** Choking, normal shocks, oblique shocks and expansion fans, "
                 "with assumption toggles that turn the ideal SSSF nozzle into a real rocket nozzle.")
    with c[1]:
        st.subheader("Mission mode, two tracks")
        st.write("**AME 310 · Thermodynamics:** size a nozzle, diagnose a test nozzle (η_N and q), find the choking "
                 "limit, steam-nozzle power.\n\n**ASTE 475 · Rocket propulsion:** perfect expansion, starting a "
                 "wind tunnel, shock placement, best Isp, upper-stage C_F, cold-gas blowdown.")
    with c[2]:
        st.subheader("Compare, investigate, validate")
        st.write("Compare ideal vs real nozzles side by side, run eight parametric investigations (with CSV export), "
                 "and review quantitative mass, energy and entropy validation.")
    st.subheader("Model assumptions you can switch off (Module 2)")
    st.dataframe(pd.DataFrame([
        {"Assumption (ON = AME 310 ideal SSSF)": "Constant specific heats",
         "When OFF (ASTE 475)": "cp(T) from Cengel A-2c; h(T), s0(T) integrated; general numerical solver and Rankine-Hugoniot shock solver"},
        {"Assumption (ON = AME 310 ideal SSSF)": "Isentropic flow (no friction / boundary layer)",
         "When OFF (ASTE 475)": "Discharge coefficient Cd (effective area) and velocity coefficient ζv (friction), mass and energy still conserved"},
        {"Assumption (ON = AME 310 ideal SSSF)": "One-dimensional axial exit flow",
         "When OFF (ASTE 475)": "Conical nozzle: divergence factor λ = (1 + cos α)/2 on the momentum thrust"},
        {"Assumption (ON = AME 310 ideal SSSF)": "Stagnant reservoir (negligible chamber velocity)",
         "When OFF (ASTE 475)": "Finite combustion chamber: Rayleigh stagnation-pressure loss set by Ac/At"},
        {"Assumption (ON = AME 310 ideal SSSF)": "Steady state",
         "When OFF (ASTE 475)": "Finite-tank blowdown: unsteady tank mass and energy balances (ODE), nozzle quasi-steady"},
    ]), hide_index=True, width="stretch")
    st.subheader("How to use the animation")
    st.markdown("Every dot is a parcel of gas carried at the **local velocity computed by the solver**, colored by "
                "the local Mach number, temperature, pressure or velocity. Use **Start/Pause**, **Reset** and **Speed**, "
                "and hover over the nozzle for a probe reading. Real speeds are hundreds of m/s, so the animation runs "
                "in slow motion with one time scale for the whole nozzle.")
    st.subheader("Baseline modeling assumptions")
    st.markdown("""
- Steady state, steady flow; one inlet and one outlet; no shaft work; negligible potential-energy change
- Ideal gas (P = ρRT); constant specific heats unless switched off
- Module 1: inlet and exit states from the mass, energy and entropy balances with isentropic efficiency η_N; the
  drawn internal path is an illustrative polytropic process through the two computed end states
- Module 2: quasi-one-dimensional flow, adiabatic walls; isentropic except across shocks (and friction, if enabled)
- Shocks are thin, adiabatic and irreversible: T0 is conserved, P0 drops and entropy rises
- Condensation limits use a Clausius-Clapeyron estimate and are used only as warnings
""")
    st.subheader("Governing equations")
    st.latex(r"\dot m=\rho_1V_1A_1=\rho_2V_2A_2,\qquad \dot Q+\dot m\left(h_1+\tfrac{V_1^2}{2}\right)=\dot m\left(h_2+\tfrac{V_2^2}{2}\right)")
    st.latex(r"s_2-s_1=s^0(T_2)-s^0(T_1)-R\ln\frac{P_2}{P_1},\qquad \dot S_{gen}=\dot m(s_2-s_1)-\frac{\dot Q}{T_b}\ge 0,\qquad \eta_N=\frac{V_2^2}{V_{2s}^2}")
    st.latex(r"c^*=\frac{P_0A_t}{\dot m},\qquad C_F=\frac{F}{P_0A_t}=\frac{\lambda\,\dot m V_e+(P_e-P_b)A_e}{P_0A_t},\qquad I_{sp}=\frac{c^*C_F}{g_0}")

# ================================================================== module 1
elif page == PAGES[1]:
    st.title("Free play · Module 1: SSSF nozzle (energy balance)")
    with st.container(border=True):
        inp = sssf_inputs("m1_", SSSF_DEFAULT)
        flow_on = st.toggle("Flow on (start / stop equipment)", value=True, key="m1_flow")
    gas = get_gas(inp["gas"])
    res = solve_sssf_inputs(inp)
    if not res.valid:
        st.error("**Physically invalid operating point.** " + " ".join(res.warnings[:1]))
        st.stop()

    prof = sssf_path_profile(res, gas)
    show_animation(data_from_sssf(res, gas, prof, flow_on=flow_on))
    st.caption("Inlet and exit states are exact; the internal path drawn is an illustrative polytropic process "
               "through them. The area comes from continuity, A = ṁ/(ρV), so a throat appears when the exit is supersonic.")
    if not flow_on:
        st.info("Equipment stopped: no flow.")
        st.stop()

    perf = sssf_performance(res, gas)
    m = st.columns(6)
    m[0].metric("Exit velocity V2", f"{res.V2:.1f} m/s")
    m[1].metric(f"Exit temperature T2 ({res.T2 - res.T1:+.1f} K)", f"{res.T2:.1f} K")
    m[2].metric("Exit Mach M2", f"{res.M2:.3f}")
    m[3].metric(f"Exit area A2 (inlet {res.A1 * 1e4:.1f} cm²)", f"{res.A2 * 1e4:.2f} cm²")
    m[4].metric("Jet KE power", f"{res.KE_rate_out / 1e3:.2f} kW")
    m[5].metric("Entropy generation", f"{res.S_gen:.3f} W/K")

    checks = validate_sssf(res, gas)
    st.subheader("Performance feedback")
    c = st.columns(5)
    c[0].metric("Nozzle efficiency η_N", f"{perf['eta_N']:.3f}")
    c[1].metric("Exergy destroyed", f"{perf['X_dest']/1e3:.2f} kW")
    c[2].metric("Heat transfer rate", f"{res.Qdot/1e3:.2f} kW")
    c[3].metric("Exit superheat T2 - Tsat", f"{perf['condensation_margin']:.1f} K")
    c[4].metric("Balance error", f"{worst_balance_error(checks):.0e}")
    if inp["variable_cp"]:
        st.caption(f"⚙️ cp(T) model: cp = {float(res.model.cp(res.T1)):.1f} J/(kg K) at the inlet and "
                   f"{float(res.model.cp(res.T2)):.1f} J/(kg K) at the exit.")
    for w in res.warnings:
        st.warning(w)
    if perf["condensation_margin"] < 0:
        st.warning(f"Exit temperature is {-perf['condensation_margin']:.0f} K below the approximate saturation "
                   f"temperature at P2 ({perf['T_sat_exit']:.0f} K): the gas would condense.")

    c1, c2 = st.columns(2)
    c1.plotly_chart(plots.sssf_comparison_figure(res), width="stretch")
    c2.plotly_chart(plots.sssf_energy_figure(res, gas), width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(plots.sssf_Ts_figure(res, gas), width="stretch")
    with c2:
        st.subheader("States")
        st.dataframe(pd.DataFrame({
            "State": ["1 (inlet)", "2s (isentropic exit)", "2 (actual exit)"],
            "P [kPa]": [res.P1 / 1e3, res.P2 / 1e3, res.P2 / 1e3],
            "T [K]": [res.T1, res.T2s, res.T2],
            "V [m/s]": [res.V1, res.V2s, res.V2],
        }), hide_index=True, width="stretch")
        st.caption(f"Inlet stagnation state: T01 = {res.T01:.2f} K, P01 = {res.P01 / 1e3:.2f} kPa. "
                   f"Gas: R = {gas.R:.2f} J/(kg K), cp(300 K) = {gas.cp:.1f} J/(kg K), γ = {gas.gamma}.")
    with st.expander("Mass / energy / entropy validation"):
        show_checks(checks)

# ================================================================== module 2
elif page == PAGES[2]:
    st.title("Free play · Module 2: converging-diverging nozzle with shocks")
    with st.container(border=True):
        gas_name, T0, At, AR = cd_geometry_inputs("m2_", CD_DEFAULT)
        A = assumptions_panel("m2_")
        if A.steady:
            op = cd_operating_inputs("m2_", CD_DEFAULT, A)
        else:
            st.markdown("**Transient blowdown:** a finite tank feeds the nozzle; T0 above is the initial tank temperature.")
            c = st.columns(4)
            Vt = c[0].number_input("Tank volume [L]", 1.0, 10000.0, 50.0, 5.0, key="m2_Vt") / 1e3
            P_i = c[1].number_input("Initial tank pressure [kPa]", 150.0, 20000.0, 2000.0, 50.0, key="m2_Pi") * 1e3
            Pb_bd = c[2].number_input("Back pressure Pb [kPa]", 1.0, 5000.0, 101.325, 1.0, key="m2_Pbbd") * 1e3
            adiabatic = c[3].radio("Tank walls", ["Adiabatic", "Isothermal"], horizontal=True, key="m2_tank") == "Adiabatic"
    if A.steady:
        try:
            sol = solve_case(gas_name, T0, At, AR, op, A)
        except ValueError as e:
            st.error(f"Invalid operating point: {e}")
            st.stop()
        cd_results(sol, valve=op["valve"], A=A)
    else:
        if P_i <= Pb_bd:
            st.error("The initial tank pressure must exceed the back pressure.")
            st.stop()
        geom = make_geom(At, AR)
        gt = (geom.A_inlet, geom.A_throat, geom.A_exit, geom.L_conv, geom.L_div)
        res = cached_blowdown(gas_name, Vt, P_i, T0, Pb_bd, gt, a_key(A), adiabatic)
        sol_t = blowdown_panel(res, gas_name, geom, A, "m2bd", Pb_bd)
        if st.toggle("Show full nozzle details at the selected time", False, key="m2bd_details"):
            cd_results(sol_t, A=A, show_sweep=False, box="Tank", anim=False)

# ================================================================== missions
elif page == "Mission mode":
    st.title("Mission mode")
    track = st.radio("Track", TRACKS, horizontal=True)
    ms = missions_for(track)
    titles = [m.title for m in ms]
    title = st.selectbox("Choose a mission", titles)
    m = ms[titles.index(title)]
    st.info(briefing_text(m))
    st.write("**Fixed conditions:** " + " · ".join(f"{k}: {v}" for k, v in m.fixed.items()))
    with st.expander("Hint"):
        st.write(m.hint)

    controls = {}
    with st.container(border=True):
        cols = st.columns(len(m.controls))
        for col, c in zip(cols, m.controls):
            key = f"mis_{m.id}_{c.key}"
            if c.kind == "select":
                controls[c.key] = col.selectbox(c.label, c.options, index=c.options.index(c.default), key=key)
            elif c.kind == "slider":
                controls[c.key] = col.slider(c.label, float(c.lo), float(c.hi), float(c.default), float(c.step), key=key)
            else:
                controls[c.key] = col.number_input(c.label, float(c.lo), float(c.hi), float(c.default), float(c.step), key=key)

    # Live preview of the equipment
    if m.module == "cd":
        sol, perf = m.run(controls)
        color = REGIME_COLORS.get(sol.regime, "gray")
        st.markdown(f"**Live:** :{color}[{REGIME_LABELS[sol.regime]}]")
        for note in (sol.info or {}).get("notes", []):
            st.caption("⚙️ " + note)
        k = st.columns(6)
        k[0].metric("Thrust", f"{sol.thrust:.0f} N")
        k[1].metric(f"Exit pressure (Pb = {sol.Pb/1e3:.1f} kPa)", f"{sol.exit['P']/1e3:.2f} kPa")
        k[2].metric("Mass flow", f"{sol.mdot:.3f} kg/s")
        k[3].metric("c*", f"{perf['c_star']:.0f} m/s")
        k[4].metric("C_F", f"{perf['C_F']:.4f}")
        k[5].metric("Isp", f"{perf['Isp']:.1f} s")
        if sol.shock:
            st.caption(f"Normal shock at A/At = {sol.shock['A_At']:.3f} (M {sol.shock['M1']:.2f} → {sol.shock['M2']:.2f}).")
        show_animation(data_from_cd_solution(sol))
    elif m.module == "sssf":
        res, perf = m.run(controls)
        k = st.columns(6)
        k[0].metric("Exit velocity", f"{res.V2:.1f} m/s")
        k[1].metric("Exit temperature", f"{res.T2:.1f} K")
        k[2].metric("Exit Mach", f"{res.M2:.4f}")
        k[3].metric("Exit area", f"{res.A2*1e4:.2f} cm²")
        k[4].metric("Jet KE power", f"{res.KE_rate_out/1e3:.1f} kW")
        k[5].metric("S_gen", f"{res.S_gen:.3f} W/K")
        gas = res.model.gas
        if not res.valid:
            st.error(res.warnings[0] if res.warnings else "Invalid operating point.")
        else:
            show_animation(data_from_sssf(res, gas, sssf_path_profile(res, gas)))
    else:  # blowdown
        with st.spinner("Simulating the blowdown..."):
            bd, p = m.run(controls)
        k = st.columns(4)
        k[0].metric("Total impulse", f"{p['impulse']:.0f} N·s")
        k[1].metric("Peak thrust", f"{p['F_peak']:.0f} N")
        k[2].metric("Full-flowing fraction", f"{p['clean_frac']*100:.1f}%")
        k[3].metric("Burn time", f"{p['burn_time']:.1f} s")
        At = controls["At_cm2"] * 1e-4
        blowdown_panel(bd, "Nitrogen", make_geom(At, controls["AR"]), Assumptions(), f"mis_{m.id}", 101325.0)

    if st.button("Submit attempt", type="primary"):
        r = m.evaluate(controls)
        st.session_state[f"last_{m.id}"] = {k: v for k, v in r.items() if k not in ("sol", "perf", "res", "bd")}
        hist.setdefault(m.id, []).append({"Time": datetime.datetime.now().strftime("%H:%M:%S"),
                                          **{c.label: controls[c.key] for c in m.controls},
                                          "Score": r["score"], "Result": r["grade"]})
    last = st.session_state.get(f"last_{m.id}")
    if last:
        with st.container(border=True):
            st.subheader("Mission debrief")
            c = st.columns(3)
            c[0].metric("Score", f"{last['score']:.0f} / 100")
            c[1].metric("Result", last["grade"])
            c[2].metric("Objective met", "Yes" if last["passed"] else "No")
            st.dataframe(pd.DataFrame(last["criteria"]), hide_index=True, width="stretch")
            for f in last["feedback"]:
                st.write("• " + f)
    if m.id in hist:
        st.subheader("Attempt history")
        st.dataframe(pd.DataFrame(hist[m.id]), hide_index=True, width="stretch")

# ================================================================ comparison
elif page == "Comparison mode":
    st.title("Comparison mode")
    device = st.radio("Compare", ["Supersonic CD nozzle (Module 2)", "SSSF nozzle (Module 1)"], horizontal=True)
    colA, colB = st.columns(2)
    if device.startswith("Supersonic"):
        st.caption("Default: Case A uses every AME 310 ideal assumption; Case B switches on the ASTE 475 real-nozzle "
                   "effects. Change anything to compare other cases.")
        with colA:
            st.subheader("Case A")
            gA = cd_geometry_inputs("cA_", CMP_DEFAULT)
            AA = assumptions_panel("cA_", allow_steady=False, expanded=False)
            opA = cd_operating_inputs("cA_", CMP_DEFAULT, AA, show_mode=False)
        with colB:
            st.subheader("Case B")
            gB = cd_geometry_inputs("cB_", CMP_DEFAULT)
            AB = assumptions_panel("cB_", allow_steady=False, real_default=True, expanded=False)
            opB = cd_operating_inputs("cB_", CMP_DEFAULT, AB, show_mode=False)
        solA, solB = solve_case(*gA, opA, AA), solve_case(*gB, opB, AB)
        pA, pB = cd_performance(solA), cd_performance(solB)

        def row(name, a, b, fmt="{:.3f}"):
            num = isinstance(a, (int, float, np.floating)) and isinstance(b, (int, float, np.floating))
            d = b - a if num else None
            pct = (100 * d / a) if (num and a not in (0, 0.0) and np.isfinite(a) and np.isfinite(b)) else None
            return {"Quantity": name, "Case A": fmt.format(a) if num else a, "Case B": fmt.format(b) if num else b,
                    "B - A": fmt.format(d) if num else "", "Change": f"{pct:+.1f}%" if pct is not None else ""}

        hA = float(solA.model.h(solA.T0) - solA.model.h(solA.exit["T"]))
        hB = float(solB.model.h(solB.T0) - solB.model.h(solB.exit["T"]))
        rows = [row("Model", AA.summary(), AB.summary()),
                row("Regime", REGIME_LABELS[solA.regime], REGIME_LABELS[solB.regime]),
                row("Nozzle-inlet P0 [kPa]", solA.P0 / 1e3, solB.P0 / 1e3, "{:.1f}"),
                row("Stagnation temperature T0 [K]", solA.T0, solB.T0, "{:.1f}"),
                row("Back pressure Pb [kPa]", solA.Pb / 1e3, solB.Pb / 1e3, "{:.2f}"),
                row("Exit pressure Pe [kPa]", solA.exit["P"] / 1e3, solB.exit["P"] / 1e3, "{:.2f}"),
                row("Exit temperature Te [K]", solA.exit["T"], solB.exit["T"], "{:.1f}"),
                row("Exit Mach Me", solA.exit["M"], solB.exit["M"]),
                row("Exit velocity Ve [m/s]", solA.exit["V"], solB.exit["V"], "{:.1f}"),
                row("Mass flow [kg/s]", solA.mdot, solB.mdot, "{:.4f}"),
                row("Exit density [kg/m³]", solA.exit["rho"], solB.exit["rho"], "{:.4f}"),
                row("Enthalpy converted to KE [kJ/kg]", hA / 1e3, hB / 1e3, "{:.1f}"),
                row("Jet power (work-rate equivalent) [kW]", pA["jet_power"] / 1e3, pB["jet_power"] / 1e3, "{:.2f}"),
                row("Thrust [N]", solA.thrust, solB.thrust, "{:.1f}"),
                row("Characteristic velocity c* [m/s]", pA["c_star"], pB["c_star"], "{:.1f}"),
                row("Thrust coefficient C_F", pA["C_F"], pB["C_F"], "{:.4f}"),
                row("Specific impulse [s]", pA["Isp"], pB["Isp"], "{:.1f}"),
                row("KE efficiency η_KE", pA["eta_KE"], pB["eta_KE"]),
                row("P0 recovery", pA["P0_recovery"], pB["P0_recovery"], "{:.4f}"),
                row("Entropy generation [W/K]", pA["S_gen"], pB["S_gen"]),
                row("Exergy destroyed [kW]", pA["X_dest"] / 1e3, pB["X_dest"] / 1e3)]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        a1, a2 = st.columns(2)
        with a1:
            st.markdown("**Case A**")
            show_animation(data_from_cd_solution(solA, opA["valve"]), height=300)
        with a2:
            st.markdown("**Case B**")
            show_animation(data_from_cd_solution(solB, opB["valve"]), height=300)
        if solA.regime != "NO_FLOW" and solB.regime != "NO_FLOW":
            st.plotly_chart(plots.comparison_profiles_figure(solA, solB), width="stretch")
    else:
        with colA:
            st.subheader("Case A")
            iA = sssf_inputs("sA_", SSSF_DEFAULT)
        with colB:
            st.subheader("Case B")
            iB = sssf_inputs("sB_", {**SSSF_DEFAULT, "eta": 0.80})
        gA, gB = get_gas(iA["gas"]), get_gas(iB["gas"])
        rA, rB = solve_sssf_inputs(iA), solve_sssf_inputs(iB)
        if not (rA.valid and rB.valid):
            st.error("One of the cases is physically invalid: " + " ".join((rA.warnings + rB.warnings)[:2]))
            st.stop()
        items = [("Outlet pressure P2 [kPa]", rA.P2 / 1e3, rB.P2 / 1e3), ("Exit temperature T2 [K]", rA.T2, rB.T2),
                 ("Exit velocity V2 [m/s]", rA.V2, rB.V2), ("Exit Mach M2", rA.M2, rB.M2),
                 ("Mass flow [kg/s]", rA.mdot, rB.mdot), ("Exit area A2 [cm²]", rA.A2 * 1e4, rB.A2 * 1e4),
                 ("Heat transfer rate [kW]", rA.Qdot / 1e3, rB.Qdot / 1e3),
                 ("Jet KE power [kW]", rA.KE_rate_out / 1e3, rB.KE_rate_out / 1e3),
                 ("Nozzle efficiency", rA.V2 ** 2 / rA.V2s ** 2, rB.V2 ** 2 / rB.V2s ** 2),
                 ("Entropy generation [W/K]", rA.S_gen, rB.S_gen),
                 ("Exergy destroyed [kW]", 298.15 * rA.S_gen / 1e3, 298.15 * rB.S_gen / 1e3)]
        st.dataframe(pd.DataFrame([{"Quantity": n, "Case A": round(a, 4), "Case B": round(b, 4),
                                    "B - A": round(b - a, 4), "Change": f"{100*(b-a)/a:+.1f}%" if a else ""}
                                   for n, a, b in items]), hide_index=True, width="stretch")
        a1, a2 = st.columns(2)
        with a1:
            show_animation(data_from_sssf(rA, gA, sssf_path_profile(rA, gA)), height=300)
            st.plotly_chart(plots.sssf_Ts_figure(rA, gA, height=320), width="stretch")
        with a2:
            show_animation(data_from_sssf(rB, gB, sssf_path_profile(rB, gB)), height=300)
            st.plotly_chart(plots.sssf_Ts_figure(rB, gB, height=320), width="stretch")

# ============================================================ investigations
elif page == "Investigations":
    st.title("Investigations")
    st.write("Parametric studies that vary several parameters at once. Each one can be downloaded as CSV for the report.")
    key = st.selectbox("Investigation", list(INVESTIGATIONS))
    kwargs = {}
    if key.startswith("1"):
        c = st.columns(3)
        kwargs["gas_name"] = c[0].selectbox("Gas", list(GASES), key="inv_gas1")
        kwargs["P0"] = c[1].number_input("P0 [kPa]", 100.0, 10000.0, 1000.0, 100.0) * 1e3
        kwargs["T0"] = c[2].number_input("T0 [K]", 200.0, 2500.0, 500.0, 50.0)
    elif key.startswith("5"):
        kwargs["gas_name"] = st.selectbox("Gas", list(GASES), key="inv_gas5")
    elif key.startswith("2"):
        c = st.columns(2)
        kwargs["P0"] = c[0].number_input("P0 [kPa]", 200.0, 10000.0, 1000.0, 100.0) * 1e3
        kwargs["T0"] = c[1].number_input("T0 [K]", 200.0, 2500.0, 500.0, 50.0)
    elif key.startswith("8"):
        c = st.columns(2)
        kwargs["P0"] = c[0].number_input("P0 [kPa]", 200.0, 10000.0, 2000.0, 100.0) * 1e3
        kwargs["T0"] = c[1].number_input("T0 [K]", 300.0, 1800.0, 1200.0, 50.0)
    df = cached_investigation(key, tuple(sorted(kwargs.items())))
    figs = plots.investigation_figures(key, df)
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, f in zip(cols, figs[i:i + 2]):
            col.plotly_chart(f, width="stretch")
    NOTES = {
        "1": "Above P_choke the mass flow rises as Pb falls; once the throat is sonic it stays constant, because nothing "
             "downstream can send information upstream through M = 1. In the shock regime, lowering Pb pushes the "
             "shock toward the exit. P0 recovery is lowest when the shock is strongest, just before it leaves the "
             "nozzle. Larger area ratios have a higher design Mach number and a wider shock band.",
        "2": "With equal P0, T0 and throat area, the thrust is almost the same for every gas (F ≈ C_F·P0·At, and C_F "
             "depends only weakly on γ). The exit velocity and Isp scale like √(R·T0), so light gases (H2, He) give "
             "far more impulse per kilogram. The mass flow is correspondingly lower.",
        "3": "The three critical pressure ratios divide the operating map. Raising Ae/At lowers P_design sharply "
             "(higher exit Mach) and widens the band where a shock sits inside the nozzle. Monatomic gases "
             "(γ = 1.667) reach a higher exit Mach number for the same area ratio.",
        "4": "Shock losses grow rapidly with the upstream Mach number: P02/P01 falls and Δs/R rises. Near M1 = 1 the "
             "shock is almost isentropic (Δs ∝ (M1²-1)³), which is why weak shocks are nearly loss-free.",
        "5": "Lower efficiency means less kinetic energy and a hotter exit (the unconverted enthalpy stays in the gas). "
             "Entropy generation and exergy destruction rise linearly as η_N falls. Bigger pressure drops amplify all "
             "three effects.",
        "6": "At the design point, mdot ∝ P0·At/√T0 and Ve ∝ √T0, so the thrust is independent of T0 while Isp grows "
             "as √T0. Hotter gas gives the same thrust with less propellant. Thrust scales with P0.",
        "7": "At low T0 the two gas models agree. As T0 rises, vibrational modes absorb energy: cp increases and γ "
             "falls, so the same pressure ratio releases more enthalpy. c* and Isp come out higher with cp(T), and the "
             "mass flow lower. CO2 and steam (more vibrational modes) show the largest difference. This is why rocket "
             "analyses (ASTE 475) never use the 300 K value of γ.",
        "8": "Each real effect lowers C_F by a roughly constant fraction: divergence by (1 - λ), friction by about "
             "(1 - ζv), the finite chamber through the lower P0 it delivers to the nozzle. The best area ratio stays "
             "near Pe = Pb, but the peak is lower. With every effect on, C_F drops several percent below the ideal "
             "AME 310 value.",
    }
    st.info(NOTES[key[0]])
    st.dataframe(df.round(5), hide_index=True, width="stretch", height=260)
    st.download_button("Download CSV", df.to_csv(index=False).encode(), file_name=f"investigation_{key[0]}.csv",
                       mime="text/csv")

# ================================================================ validation
else:
    st.title("Validation")
    st.subheader("1. Comparison with standard compressible-flow tables (γ = 1.4)")
    show_checks(textbook_table_checks())

    st.subheader("2. Mass, energy and second-law checks: all gases, all regimes (ideal model)")
    st.write("Each gas is run at 40 back pressures from 1% to 99.9% of P0 (Ae/At = 2), covering subsonic, shock, "
             "over-expanded and under-expanded flow. Every run passes the full set of checks.")
    bv = cached_batch_validation()
    st.dataframe(bv.style.format({c: "{:.1e}" for c in bv.columns if c.startswith("max")}), hide_index=True,
                 width="stretch")
    st.metric("Total checks run / failed", f"{int(bv['checks'].sum())} / {int(bv['failed'].sum())}")

    st.subheader("3. Stability under solver settings")
    air, geom = get_gas("Air"), NozzleGeometry(3e-3, 1e-3, 2e-3)
    c1, c2 = st.columns(2)
    with c1:
        st.write("Shock position vs root-finder tolerance (air, Pb/P0 = 0.8):")
        st.dataframe(pd.DataFrame(solver_tolerance_study(air, 1e6, 500.0, 0.8e6, geom)), hide_index=True)
    with c2:
        st.write("Grid independence (same case, 100 to 1600 grid points):")
        st.dataframe(pd.DataFrame(grid_independence(air, 1e6, 500.0, 0.8e6, geom)), hide_index=True)

    st.subheader("4. Module 1 (SSSF nozzle) balances")
    rows = []
    for name, gas in GASES.items():
        for vc in (False, True):
            for eta in (0.8, 1.0):
                for q in (-20e3, 0.0, 20e3):
                    Tb = 298.15 if q <= 0 else 1200.0   # heat added from a 1200 K source
                    r = solve_sssf_nozzle(gas, 500e3, 600.0, 40.0, 150e3, eta, q, 1.0, T_surr=Tb, variable_cp=vc)
                    for ck in validate_sssf(r, gas):
                        rows.append({"gas": name, "cp": "cp(T)" if vc else "constant", "eta": eta, "q [kJ/kg]": q / 1e3, **ck})
    df = pd.DataFrame(rows)
    st.write(f"{len(df)} checks over 9 gases × 2 gas models × 2 efficiencies × 3 heat-transfer rates "
             "(heat loss to 298 K surroundings, adiabatic, heat added from a 1200 K source): "
             f"{int((~df['passed']).sum())} failed. Worst mass/energy error: "
             f"{df[df['check'].str.startswith(('Mass', 'Energy'))]['error'].max():.1e}.")
    with st.expander("Show all Module 1 checks"):
        st.dataframe(df, hide_index=True, width="stretch")

    st.subheader("5. ASTE 475 models (assumptions switched off)")
    st.write("These studies take about 20 seconds the first time.")
    if st.button("Run ASTE 475 model validation", type="primary") or st.session_state.get("ran_475"):
        st.session_state["ran_475"] = True
        st.markdown("**5a. Numerical solver (used for cp(T)) run with constant cp vs the closed-form solver**")
        ag = cached_agreement()
        st.dataframe(ag.style.format({c: "{:.1e}" for c in ag.columns if c.startswith(("max", "|"))}),
                     hide_index=True, width="stretch")
        st.markdown("**5b. Conservation checks for every assumption combination (6 gases × 7 back pressures, T0 = 1200 K)**")
        rb = cached_real_batch()
        st.dataframe(rb.style.format({c: "{:.1e}" for c in rb.columns if c.startswith("max")}), hide_index=True,
                     width="stretch")
        st.markdown("**5c. Finite-chamber (Rayleigh) stagnation-pressure loss vs the Rayleigh-table form**")
        show_checks(rayleigh_check())
        st.markdown("**5d. Transient blowdown: tank mass and energy balances**")
        bdv = cached_blowdown_validation()
        st.dataframe(bdv.style.format({c: "{:.1e}" for c in bdv.columns if "error" in c}), hide_index=True,
                     width="stretch")
        st.caption("Energy balance: U(t) - U(0) = Q(t) - ∫ṁ h0 dt, with U computed from the tank state. "
                   "Mass balance: m(0) - m(t) vs Simpson integration of the nozzle mass flow on the output grid.")
