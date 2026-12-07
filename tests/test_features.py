"""Tests for performance metrics, missions, mass-flow control, animation data and investigations."""

import json
import numpy as np
import pytest

from thermo import get_gas, GASES, NozzleGeometry, solve_cd_nozzle, solve_sssf_nozzle, solve_P0_for_mass_flow
from thermo.performance import cd_performance, jet_state, T_SURR
from thermo.sssf_nozzle import sssf_path_profile
from thermo.phase_limits import saturation_temperature
from game.missions import MISSION_BY_ID
from ui.animation import data_from_cd_solution, data_from_sssf, animation_html
from analysis.investigations import INVESTIGATIONS, inv6_stagnation_temperature

AIR = get_gas("Air")
GEOM = NozzleGeometry(3e-3, 1e-3, 2e-3)


def test_eta_KE_is_one_without_shock_and_below_one_with_shock():
    clean = cd_performance(solve_cd_nozzle(AIR, 1e6, 500, 0.3e6, GEOM))
    shock = cd_performance(solve_cd_nozzle(AIR, 1e6, 500, 0.8e6, GEOM))
    assert clean["eta_KE"] == pytest.approx(1.0, abs=1e-12)
    assert 0 < shock["eta_KE"] < 1 and shock["S_gen"] > 0
    assert shock["X_dest"] == pytest.approx(T_SURR * shock["S_gen"])


@pytest.mark.parametrize("frac", [0.3, 0.05])
def test_jet_reaches_back_pressure(frac):
    sol = solve_cd_nozzle(AIR, 1e6, 500, frac * 1e6, GEOM)
    assert jet_state(sol)["P"] == pytest.approx(sol.Pb, rel=1e-9)


def test_jet_stagnation_enthalpy_conserved():
    for frac in (0.3, 0.05):
        sol = solve_cd_nozzle(AIR, 1e6, 500, frac * 1e6, GEOM)
        j = jet_state(sol)
        assert AIR.cp * j["T"] + 0.5 * j["V"] ** 2 == pytest.approx(AIR.cp * 500, rel=1e-10)


@pytest.mark.parametrize("mdot", [0.2, 1.0, 2.5])
def test_mass_flow_control(mdot):
    P0, sol = solve_P0_for_mass_flow(AIR, 500.0, 101325.0, GEOM, mdot)
    assert sol.mdot == pytest.approx(mdot, rel=1e-6)
    assert P0 > 101325.0


def test_thrust_independent_of_T0_at_design():
    df = inv6_stagnation_temperature(T0s=np.array([300.0, 900.0, 2000.0]))
    for _, d in df.groupby("P0 [kPa]"):
        assert np.ptp(d["thrust [N]"]) / d["thrust [N]"].mean() < 1e-9


def test_saturation_temperature_anchor():
    st = get_gas("Steam (ideal gas)")
    assert float(saturation_temperature(st, 101325.0)) == pytest.approx(373.15)
    assert float(saturation_temperature(st, 200e3)) == pytest.approx(393.4, abs=3.0)   # steam tables: 393.4 K


def test_sssf_path_profile_endpoints_and_continuity():
    r = solve_sssf_nozzle(AIR, 300e3, 473.15, 30.0, 100e3, 0.92, 0.0, 2.0)
    p = sssf_path_profile(r, AIR)
    assert p["T"][0] == pytest.approx(r.T1) and p["T"][-1] == pytest.approx(r.T2)
    assert p["V"][0] == pytest.approx(r.V1, rel=1e-6) and p["V"][-1] == pytest.approx(r.V2, rel=1e-6)
    assert np.allclose(p["rho"] * p["V"] * p["A"], r.mdot, rtol=1e-12)
    assert np.allclose(AIR.cp * p["T"] + 0.5 * p["V"] ** 2, AIR.cp * r.T1 + 0.5 * r.V1 ** 2, rtol=1e-9)


MISSION_SOLUTIONS = {
    "size_nozzle": {"P2": 142.0, "mdot": 1.545},
    "diagnose": {"eta": 0.90, "q": -12.0},
    "choke_limit": {"P2": 133.3},
    "upper_stage": {"AR": 38.0},
    "blowdown": {"P_i": 8000.0, "At_cm2": 0.7, "AR": 1.8},
    "perfect_expansion": {"P0": 1838.9, "AR": 2.734},
    "start_tunnel": {"P0": 240.0},
    "shock_placement": {"Pb": 292.3},
    "best_isp": {"gas": "Hydrogen", "T0": 1500.0, "P0": 5000.0, "At_cm2": 1.35, "AR": 5.08},
    "steam_power": {"P2": 141.0, "mdot": 0.8},
}


@pytest.mark.parametrize("mid", list(MISSION_SOLUTIONS))
def test_missions_have_reachable_full_score(mid):
    r = MISSION_BY_ID[mid].evaluate(MISSION_SOLUTIONS[mid])
    assert r["passed"] and r["score"] >= 95, r


@pytest.mark.parametrize("mid", list(MISSION_SOLUTIONS))
def test_missions_default_controls_do_not_pass(mid):
    m = MISSION_BY_ID[mid]
    r = m.evaluate({c.key: c.default for c in m.controls})
    assert not r["passed"] and r["score"] <= 50


@pytest.mark.parametrize("frac", [1.0, 0.97, 0.8, 0.3, 0.0939, 0.02])
def test_animation_data_is_valid_json(frac):
    d = data_from_cd_solution(solve_cd_nozzle(AIR, 1e6, 500, frac * 1e6, GEOM))
    s = json.dumps(d, allow_nan=False)
    assert "__DATA__" not in animation_html(d) and len(s) > 1000


def test_animation_data_sssf():
    r = solve_sssf_nozzle(AIR, 300e3, 473.15, 30.0, 100e3, 0.92)
    json.dumps(data_from_sssf(r, AIR, sssf_path_profile(r, AIR)), allow_nan=False)


def test_investigations_run():
    for key, f in INVESTIGATIONS.items():
        if key.startswith(("1", "6")):
            continue  # slower sweeps are exercised elsewhere
        assert len(f()) > 0


@pytest.mark.parametrize("mid", list(MISSION_SOLUTIONS))
def test_revealed_answers_score_full_marks(mid):
    from game.solutions import solve, EQUATIONS
    s = solve(mid)
    assert s["passed"] and s["score"] >= 99, s
    assert len(EQUATIONS[mid]) >= 3 and len(s["steps"]) >= 3
