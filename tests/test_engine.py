"""Automated tests for the thermodynamic engine. Run from nozzle_lab/:  python -m pytest -q"""

import numpy as np
import pytest

from thermo import GASES, get_gas, NozzleGeometry, solve_cd_nozzle, critical_pressures, solve_sssf_nozzle
from validation import validate_cd_solution, textbook_table_checks, grid_independence, validate_sssf

GEOM = NozzleGeometry(A_inlet=3e-3, A_throat=1e-3, A_exit=2e-3)
P0, T0 = 1.0e6, 500.0


def test_textbook_tables():
    for c in textbook_table_checks():
        assert c["passed"], c


@pytest.mark.parametrize("gas_name", list(GASES))
@pytest.mark.parametrize("Pb_frac", [0.995, 0.95, 0.85, 0.7, 0.55, 0.3, 0.0939, 0.05])
def test_conservation_all_gases_all_regimes(gas_name, Pb_frac):
    gas = get_gas(gas_name)
    sol = solve_cd_nozzle(gas, P0, T0, Pb_frac * P0, GEOM)
    for c in validate_cd_solution(sol):
        assert c["passed"], (gas_name, sol.regime, c)


def test_regime_sequence_air():
    air = get_gas("Air")
    c = critical_pressures(P0, air, GEOM)
    expect = [
        (1.0e6, "NO_FLOW"),
        (0.5 * (P0 + c.P_choke), "SUBSONIC"),
        (0.5 * (c.P_choke + c.P_exit_shock), "SHOCK_IN_NOZZLE"),
        (0.5 * (c.P_exit_shock + c.P_design), "OVEREXPANDED"),
        (c.P_design, "DESIGN"),
        (0.5 * c.P_design, "UNDEREXPANDED"),
    ]
    for Pb, regime in expect:
        assert solve_cd_nozzle(air, P0, T0, Pb, GEOM).regime == regime


def test_shock_moves_downstream_as_Pb_drops():
    air = get_gas("Air")
    c = critical_pressures(P0, air, GEOM)
    Pbs = np.linspace(c.P_choke * 0.999, c.P_exit_shock * 1.001, 15)
    xs = [solve_cd_nozzle(air, P0, T0, Pb, GEOM).shock["x"] for Pb in Pbs]
    assert np.all(np.diff(xs) > 0)


def test_mass_flow_plateaus_when_choked():
    air = get_gas("Air")
    c = critical_pressures(P0, air, GEOM)
    m1 = solve_cd_nozzle(air, P0, T0, c.P_choke * 0.99, GEOM).mdot
    m2 = solve_cd_nozzle(air, P0, T0, 0.01 * P0, GEOM).mdot
    m_sub = solve_cd_nozzle(air, P0, T0, 0.5 * (P0 + c.P_choke), GEOM).mdot
    assert m1 == pytest.approx(m2, rel=1e-12)
    assert m_sub < m1


def test_grid_independence():
    air = get_gas("Air")
    rows = grid_independence(air, P0, T0, 0.8 * P0, GEOM)
    xs = np.array([r["x_shock"] for r in rows])
    assert np.ptp(xs) / xs.mean() < 1e-9
    assert np.ptp([r["Me"] for r in rows]) < 1e-9


def test_converging_only_nozzle_chokes():
    air = get_gas("Air")
    geom = NozzleGeometry(A_inlet=3e-3, A_throat=1e-3, A_exit=1e-3)
    sol = solve_cd_nozzle(air, P0, T0, 0.2 * P0, geom)
    assert sol.choked and sol.exit["M"] == pytest.approx(1.0)
    assert sol.exit["P"] == pytest.approx(0.52828 * P0, rel=1e-4)


def test_sssf_cengel_style_example():
    # Air: 300 kPa, 200 C, 30 m/s -> 100 kPa, eta = 0.92 (adiabatic)
    air = get_gas("Air")
    r = solve_sssf_nozzle(air, P1=300e3, T1=473.15, V1=30.0, P2=100e3, eta=0.92, q=0.0, mdot=1.0)
    T2s = 473.15 * (1 / 3) ** (0.4 / 1.4)
    V2s = np.sqrt(30 ** 2 + 2 * air.cp * (473.15 - T2s))
    assert r.V2 == pytest.approx(np.sqrt(0.92) * V2s, rel=1e-12)
    assert r.S_gen > 0
    for c in validate_sssf(r, air):
        assert c["passed"], c


def test_sssf_isentropic_has_zero_entropy_generation():
    air = get_gas("Air")
    r = solve_sssf_nozzle(air, P1=300e3, T1=473.15, V1=30.0, P2=200e3, eta=1.0, q=0.0, mdot=1.0)
    assert abs(r.ds) < 1e-9


def test_sssf_flags_second_law_violation():
    # An efficiency above 1 would mean more KE than a reversible expansion: must be rejected
    air = get_gas("Air")
    r = solve_sssf_nozzle(air, P1=300e3, T1=473.15, V1=30.0, P2=200e3, eta=1.05)
    assert not r.valid
