"""Tests for the ASTE 475 models: cp(T) gas, general solver, real-nozzle effects, blowdown, mission tracks."""

import numpy as np
import pytest

from thermo import get_gas, GASES, NozzleGeometry, solve_cd_nozzle, solve_sssf_nozzle
from thermo.gas_models import make_model
from thermo.tp_nozzle import solve_cd_nozzle_general, normal_shock_general
from thermo.real_nozzle import solve_nozzle, Assumptions, rayleigh_chamber, ideal_c_star, divergence_factor
from thermo.performance import cd_performance, G0
from thermo.blowdown import simulate_blowdown, blowdown_balances
from thermo.shocks import normal_shock
from validation import validate_cd_solution, validate_sssf, rayleigh_check
from game.missions import missions_for, TRACK_310, TRACK_475

AIR = get_gas("Air")
GEOM = NozzleGeometry(3e-3, 1e-3, 2e-3)


def test_cp_polynomial_matches_cengel_table():
    tp = make_model(AIR, True)
    assert float(tp.cp(300)) == pytest.approx(1005.0, rel=0.005)     # Cengel A-2b: 1.005 kJ/kg K
    assert float(tp.cp(1000)) == pytest.approx(1142.0, rel=0.01)     # Cengel A-2b: 1.142 kJ/kg K
    assert float(tp.gamma(1000)) < 1.36


def test_h_inverse_is_exact():
    tp = make_model(get_gas("Carbon dioxide"), True)
    T = np.linspace(100, 4000, 501)
    assert np.max(np.abs(tp.T_from_h(tp.h(T)) - T)) < 1e-9


def test_general_shock_matches_tables():
    cp = make_model(AIR, False)
    V1 = 2.0 * np.sqrt(1.4 * AIR.R * 300.0)
    ns, ref = normal_shock_general(cp, 1e5, 300.0, V1), normal_shock(2.0, 1.4)
    for k in ("M2", "P2_P1", "T2_T1", "P02_P01"):
        assert ns[k] == pytest.approx(ref[k], rel=1e-9)


@pytest.mark.parametrize("gas_name", ["Air", "Helium", "Carbon dioxide"])
@pytest.mark.parametrize("frac", [0.97, 0.8, 0.5, 0.2, 0.05])
def test_general_solver_reproduces_closed_form(gas_name, frac):
    gas = get_gas(gas_name)
    a = solve_cd_nozzle(gas, 1e6, 500.0, frac * 1e6, GEOM)
    b = solve_cd_nozzle_general(make_model(gas, False), 1e6, 500.0, frac * 1e6, GEOM)
    assert a.regime == b.regime
    assert b.mdot == pytest.approx(a.mdot, rel=1e-12)
    assert np.max(np.abs(a.M - b.M)) < 1e-6
    if a.shock:
        assert b.shock["x"] == pytest.approx(a.shock["x"], abs=1e-10)


SETS = [Assumptions(), Assumptions(constant_cp=False), Assumptions(isentropic=False),
        Assumptions(axial_exit=False), Assumptions(stagnant_chamber=False), Assumptions(False, False, False, False)]


@pytest.mark.parametrize("A", SETS, ids=lambda a: a.summary()[:30])
@pytest.mark.parametrize("frac", [0.95, 0.8, 0.3, 0.05])
def test_real_models_conserve_mass_and_energy(A, frac):
    sol = solve_nozzle(get_gas("Steam (ideal gas)"), 1e6, 1200.0, frac * 1e6, GEOM, A)
    for c in validate_cd_solution(sol):
        assert c["passed"], c


@pytest.mark.parametrize("A", SETS, ids=lambda a: a.summary()[:30])
def test_isp_equals_cstar_cf(A):
    p = cd_performance(solve_nozzle(AIR, 2e6, 1200.0, 101325.0, NozzleGeometry(3e-3, 1e-3, 3e-3), A))
    assert p["Isp"] == pytest.approx(p["c_star"] * p["C_F"] / G0, rel=1e-12)


def test_ideal_c_star_closed_form():
    p = cd_performance(solve_nozzle(AIR, 1e6, 1500.0, 0.05e6, GEOM))
    assert p["c_star"] == pytest.approx(ideal_c_star(AIR, 1500.0), rel=1e-10)


def test_each_real_effect_lowers_thrust_coefficient():
    g = NozzleGeometry(3e-3, 1e-3, 3e-3)
    base = solve_nozzle(AIR, 2e6, 1200.0, 101325.0, g).info["C_F"]
    for A in (Assumptions(isentropic=False), Assumptions(axial_exit=False), Assumptions(stagnant_chamber=False)):
        assert solve_nozzle(AIR, 2e6, 1200.0, 101325.0, g, A).info["C_F"] < base


def test_divergence_factor():
    assert divergence_factor(0.0) == pytest.approx(1.0)
    assert divergence_factor(15.0) == pytest.approx(0.98296, rel=1e-4)       # Sutton: 0.983 for 15 deg


def test_rayleigh_chamber():
    assert all(c["passed"] for c in rayleigh_check())
    ratio = rayleigh_chamber(1.0, 1e6, 1.4)[2]      # huge chamber -> no loss
    assert ratio == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("adiabatic", [True, False])
def test_blowdown_balances(adiabatic):
    r = simulate_blowdown(get_gas("Nitrogen"), 0.05, 2e6, 300.0, 101325.0, NozzleGeometry(3e-4, 1e-4, 2.5e-4),
                          adiabatic=adiabatic, n_out=81)
    b = blowdown_balances(r)
    assert b["energy_error"] < 1e-8 and b["mass_error"] < 1e-3
    assert np.all(np.diff(r.P0) < 0)                 # tank pressure falls monotonically
    if adiabatic:
        assert r.T0[-1] < r.T0[0]                    # isentropic tank cools
    else:
        assert r.T0[-1] == pytest.approx(r.T0[0])


@pytest.mark.parametrize("gas_name", list(GASES))
def test_sssf_variable_cp_balances(gas_name):
    gas = get_gas(gas_name)
    r = solve_sssf_nozzle(gas, 800e3, 1200.0, 30.0, 150e3, 0.9, -10e3, 1.0, variable_cp=True)
    for c in validate_sssf(r, gas):
        assert c["passed"], c


def test_mission_tracks():
    assert len(missions_for(TRACK_310)) == 4 and len(missions_for(TRACK_475)) == 6
    assert all(m.module == "sssf" for m in missions_for(TRACK_310))
