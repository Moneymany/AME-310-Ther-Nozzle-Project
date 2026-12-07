"""
blowdown.py
-----------
Transient tank blowdown through the nozzle (the steady-state assumption switched OFF).

System: a rigid tank of volume Vt (transient control volume) feeding the nozzle
(steady-flow device, treated quasi-steadily: at each instant the nozzle flow is the
steady solution for the current tank pressure and temperature).

Tank mass and energy balances (unsteady open system, no work):
    dm/dt = -mdot
    d(m u)/dt = -mdot h_tank + Qdot          (h_tank = h0 entering the nozzle; V ~ 0 in tank)

Two tank heat-transfer models:
  * adiabatic:  Qdot = 0. Combined with the balances this gives T ds = 0 for the gas
                that stays in the tank, so it expands isentropically:
                s0(T) - R ln(P) = const,  with P = (m/Vt) R T.
  * isothermal: the tank walls supply exactly the heat that keeps T constant:
                Qdot = mdot (h - u) = mdot R T  (ideal gas).

Numerical method: the ODEs for the tank mass m(t), the enthalpy carried out
H_out(t) = integral of mdot*h0 dt and the wall heat Q(t) are integrated together with an
adaptive Runge-Kutta method (scipy solve_ivp, RK45, rtol 1e-10). An event stops the run
when the tank pressure falls to the back pressure. The ODE needs only the mass flow,
which comes from the choked / unchoked mass-flux relations of the gas model; the full
nozzle solution (shock position, thrust) is then evaluated at the output times, and the
impulse is integrated with Simpson's rule. The tank energy balance
U(t) - U(0) = Q(t) - H_out(t) is checked against the tank state computed from m(t).
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.optimize import brentq
try:
    from scipy.integrate import cumulative_simpson
except ImportError:                      # older SciPy
    cumulative_simpson = None

from .real_nozzle import solve_nozzle, Assumptions, rayleigh_chamber
from .gas_models import make_model
from .tp_nozzle import P_from_flux
from . import isentropic as isen


def _cumint(y, t):
    if cumulative_simpson is not None and len(t) >= 3:
        return cumulative_simpson(y, x=t, initial=0.0)
    return cumulative_trapezoid(y, t, initial=0.0)


@dataclass
class BlowdownResult:
    t: np.ndarray
    m: np.ndarray
    P0: np.ndarray
    T0: np.ndarray
    mdot: np.ndarray
    thrust: np.ndarray
    regime: list
    x_shock: np.ndarray
    Isp: np.ndarray
    Q_cum: np.ndarray            # heat added to the tank so far [J]
    H_out_cum: np.ndarray        # enthalpy carried out so far [J]
    impulse_cum: np.ndarray
    Vt: float
    adiabatic: bool
    t_end: float
    stop_reason: str
    gas: object
    model: object

    @property
    def total_impulse(self):
        return float(self.impulse_cum[-1])

    def clean_impulse(self):
        """Impulse delivered while the nozzle flows full (no normal shock inside, supersonic exit)."""
        ok = np.array([r in ("OVEREXPANDED", "DESIGN", "UNDEREXPANDED") for r in self.regime], dtype=float)
        return float(_cumint(self.thrust * ok, self.t)[-1])

    def first_time(self, regimes):
        for t, r in zip(self.t, self.regime):
            if r in regimes:
                return float(t)
        return None


def _tank_state(model, m, Vt, s_const, T_iso, adiabatic):
    """Tank (stagnation) state from the remaining mass."""
    rho = m / Vt
    R = model.R
    if not adiabatic:
        return rho * R * T_iso, T_iso
    # isentropic: s0(T) - R ln(rho R T) = s_const
    f = lambda T: float(model.s0(T)) - R * np.log(rho * R * T) - s_const
    T = brentq(f, 2.0, 6000.0, xtol=1e-12, rtol=1e-14)
    return rho * R * T, T


def quasi_steady_mdot(gas, model, P_tank, T0, Pb, geom, A):
    """Mass flow for the current tank state (fast path used inside the ODE)."""
    P0 = P_tank
    if not A.stagnant_chamber:
        P0 = rayleigh_chamber(P_tank, A.contraction, float(model.gamma(T0)))[0]
    c = A.Cd if not A.isentropic else 1.0
    At, Ae = c * geom.A_throat, c * geom.A_exit
    if P0 <= Pb:
        return 0.0
    if A.constant_cp:
        g = gas.gamma
        Me_sub = isen.mach_from_area_ratio(Ae / At, g, False) if Ae > At * (1 + 1e-9) else 1.0
        P_choke = P0 / float(isen.P0_over_P(Me_sub, g))
        if Pb <= P_choke:
            return float(isen.choked_mass_flux(P0, T0, gas)) * At
        Me = float(isen.mach_from_pressure_ratio(Pb / P0, g))
        return float(isen.mass_flow(P0, T0, Ae, Me, gas))
    Ps, Ts, Gs = model.sonic(P0, T0)
    P_choke = Ps if Ae <= At * (1 + 1e-9) else float(P_from_flux(model, P0, T0, Gs * At / Ae, "sub", Ps)[0])
    if Pb <= P_choke:
        return Gs * At
    return float(model.flux(Pb, P0, T0)[0]) * Ae


def simulate_blowdown(gas, Vt, P_i, T_i, Pb, geom, A: Assumptions = None, adiabatic=True, t_max=600.0, n_out=121):
    """Integrate the blowdown until the tank pressure reaches Pb (or t_max)."""
    A = A or Assumptions()
    A_steady = Assumptions(**{**A.as_dict(), "steady": True})
    model = make_model(gas, not A.constant_cp)
    R = model.R
    m_i = P_i * Vt / (R * T_i)
    s_const = float(model.s0(T_i)) - R * np.log(P_i)
    n_out = n_out + (1 - n_out % 2)          # odd count for Simpson's rule

    def state(m):
        return _tank_state(model, m, Vt, s_const, T_i, adiabatic)

    def rhs(t, y):
        P0, T0 = state(max(y[0], 1e-12))
        mdot = quasi_steady_mdot(gas, model, P0, T0, Pb, geom, A)
        Qdot = 0.0 if adiabatic else mdot * R * T0
        return [-mdot, mdot * float(model.h(T0)), Qdot]

    def nozzle_P0(P_tank, T0):
        if A.stagnant_chamber:
            return P_tank
        return rayleigh_chamber(P_tank, A.contraction, float(model.gamma(T0)))[0]

    def ev(t, y):                 # flow stops when the nozzle stagnation pressure reaches Pb
        P_t, T_t = state(max(y[0], 1e-12))
        return nozzle_P0(P_t, T_t) - Pb * (1 + 1e-4)
    ev.terminal = True
    ev.direction = -1

    out = solve_ivp(rhs, (0.0, t_max), [m_i, 0.0, 0.0], method="RK45", rtol=1e-10, atol=[1e-13 * m_i, 1e-6, 1e-6],
                    events=ev, dense_output=True, max_step=t_max / 50)
    t_end = float(out.t[-1])
    stop = "flow stopped (nozzle stagnation pressure reached the back pressure)" if out.status == 1 \
        else f"time limit ({t_max:.0f} s) reached"

    t = np.linspace(0.0, t_end, n_out)
    Y = out.sol(t)
    m, H_out, Q = Y[0], Y[1], Y[2]
    P0 = np.empty_like(t); T0 = np.empty_like(t); mdot = np.empty_like(t); F = np.empty_like(t)
    xs = np.full_like(t, np.nan); Isp = np.zeros_like(t); reg = []
    for k, mk in enumerate(m):
        P0[k], T0[k] = state(mk)
        s = solve_nozzle(gas, P0[k], T0[k], Pb, geom, A_steady, n=60)
        mdot[k], F[k] = s.mdot, s.thrust
        reg.append(s.regime)
        if s.shock:
            xs[k] = s.shock["x"]
        if s.mdot > 0:
            Isp[k] = s.thrust / (s.mdot * 9.80665)
    return BlowdownResult(t, m, P0, T0, mdot, F, reg, xs, Isp, Q_cum=Q, H_out_cum=H_out,
                          impulse_cum=_cumint(F, t), Vt=Vt, adiabatic=adiabatic, t_end=t_end, stop_reason=stop,
                          gas=gas, model=model)


def blowdown_balances(res: BlowdownResult):
    """Tank mass and energy balances: change in storage vs integrated flows."""
    model, R = res.model, res.model.R
    m_out = _cumint(res.mdot, res.t)
    u = model.h(res.T0) - R * res.T0
    U = res.m * u
    mass_err = np.max(np.abs((res.m[0] - res.m) - m_out)) / res.m[0]
    energy_err = np.max(np.abs((U - U[0]) - (res.Q_cum - res.H_out_cum))) / abs(U[0])
    return {"mass_error": float(mass_err), "energy_error": float(energy_err),
            "mass_left_frac": float(res.m[-1] / res.m[0])}
