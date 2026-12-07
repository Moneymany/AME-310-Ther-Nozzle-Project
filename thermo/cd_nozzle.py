"""
cd_nozzle.py
------------
Module 2: quasi-one-dimensional converging-diverging (CD) nozzle with shocks.

Assumptions
  * Steady, quasi-1D flow (properties uniform across each cross-section)
  * Calorically perfect ideal gas; adiabatic walls; no friction; no shaft work
  * Isentropic everywhere except across a normal shock (thin, adiabatic, irreversible)
  * Large inlet plenum: the reservoir holds the stagnation state (P0, T0)
  * The back (ambient) pressure Pb sets the operating regime

Operating regimes (as Pb is lowered from P0):
  1. NO_FLOW         Pb >= P0
  2. SUBSONIC        P_choke < Pb < P0        isentropic, throat M < 1
  3. SHOCK_IN_NOZZLE P_exit_shock < Pb <= P_choke   normal shock in diverging part
  4. OVEREXPANDED    P_design < Pb < P_exit_shock   oblique shocks outside the exit
  5. DESIGN          Pb = P_design                  perfectly expanded, Pe = Pb
  6. UNDEREXPANDED   Pb < P_design                  Prandtl-Meyer fans outside the exit

Numerical method for regime 3: the shock position x_s is the root of
    Pe(x_s) - Pb = 0,
solved with Brent's method. Pe(x_s) decreases monotonically from P_choke
(shock at the throat) to P_exit_shock (shock at the exit), so the root is
bracketed and unique. An independent closed-form solution is used to check it
(see validation/).
"""

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import brentq

from . import isentropic as isen
from . import shocks
from .gas_models import make_model
from .exit_waves import exit_waves


# ------------------------------------------------------------------- geometry
@dataclass
class NozzleGeometry:
    """
    Smooth area profile: cosine blends from inlet to throat and throat to exit,
    so dA/dx = 0 at the throat (needed for a smooth sonic transition).
    Areas in m^2, lengths in m.
    """
    A_inlet: float = 3.0e-3
    A_throat: float = 1.0e-3
    A_exit: float = 2.0e-3
    L_conv: float = 0.10
    L_div: float = 0.20

    def __post_init__(self):
        if self.A_throat <= 0:
            raise ValueError("Throat area must be positive.")
        if self.A_inlet < self.A_throat or self.A_exit < self.A_throat:
            raise ValueError("The throat must be the minimum area of the nozzle.")

    @property
    def L(self):
        return self.L_conv + self.L_div

    @property
    def x_throat(self):
        return self.L_conv

    @property
    def exit_area_ratio(self):
        return self.A_exit / self.A_throat

    @property
    def converging_only(self):
        return self.A_exit <= self.A_throat * (1.0 + 1e-9)

    def area(self, x):
        x = np.asarray(x, dtype=float)
        Lc, Ld = self.L_conv, self.L_div
        conv = self.A_throat + (self.A_inlet - self.A_throat) * 0.5 * (1.0 + np.cos(np.pi * np.clip(x, 0, Lc) / Lc))
        div = self.A_throat + (self.A_exit - self.A_throat) * 0.5 * (1.0 - np.cos(np.pi * np.clip(x - Lc, 0, Ld) / Ld))
        return np.where(x <= Lc, conv, div)

    def radius(self, x):
        """Equivalent circular radius, for drawing."""
        return np.sqrt(self.area(x) / np.pi)


# --------------------------------------------------------------- result types
@dataclass
class CriticalPressures:
    P_choke: float       # Pb at which the throat first reaches M = 1 (subsonic exit)
    P_exit_shock: float  # Pb at which a normal shock sits exactly at the exit
    P_design: float      # Pb for perfectly expanded (supersonic, Pe = Pb)


@dataclass
class NozzleSolution:
    regime: str
    x: np.ndarray
    A: np.ndarray
    M: np.ndarray
    P: np.ndarray
    T: np.ndarray
    rho: np.ndarray
    V: np.ndarray
    P0_local: np.ndarray   # local stagnation pressure (drops across a shock)
    s: np.ndarray          # entropy relative to the reservoir, J/(kg*K)
    mdot: float
    choked: bool
    P0: float
    T0: float
    Pb: float
    gas: object
    geom: NozzleGeometry
    crit: CriticalPressures
    shock: dict = None      # normal shock inside the nozzle
    exit_flow: dict = None  # oblique shock / expansion fan outside the exit
    thrust: float = 0.0
    warnings: list = field(default_factory=list)
    model: object = None    # gas model used (ConstantCp or ThermallyPerfect)
    info: dict = field(default_factory=dict)   # real-nozzle corrections applied, if any

    @property
    def exit(self):
        return {"M": self.M[-1], "P": self.P[-1], "T": self.T[-1], "V": self.V[-1], "rho": self.rho[-1]}


REGIME_LABELS = {
    "NO_FLOW": "No flow (Pb >= P0)",
    "SUBSONIC": "Subsonic, not choked",
    "CHOKED_SUBSONIC": "Choked, subsonic exit (M = 1 at throat only)",
    "SHOCK_IN_NOZZLE": "Normal shock inside the diverging section",
    "SHOCK_AT_EXIT": "Normal shock at the exit plane",
    "OVEREXPANDED": "Over-expanded: oblique shocks at the exit",
    "DESIGN": "Perfectly expanded (design condition)",
    "UNDEREXPANDED": "Under-expanded: expansion fans at the exit",
}


# ---------------------------------------------------------- helper functions
def critical_pressures(P0, gas, geom) -> CriticalPressures:
    g = gas.gamma
    if geom.converging_only:
        p = P0 * isen.critical_pressure_ratio(g)
        return CriticalPressures(p, p, p)
    AR = geom.exit_area_ratio
    Me_sub = isen.mach_from_area_ratio(AR, g, supersonic=False)
    Me_sup = isen.mach_from_area_ratio(AR, g, supersonic=True)
    P_choke = P0 / isen.P0_over_P(Me_sub, g)
    P_design = P0 / isen.P0_over_P(Me_sup, g)
    P_exit_shock = P_design * shocks.normal_shock(Me_sup, g)["P2_P1"]
    return CriticalPressures(P_choke, P_exit_shock, P_design)


def _states(M, P0_loc, T0, gas):
    g, R = gas.gamma, gas.R
    T = T0 / isen.T0_over_T(M, g)
    P = P0_loc / isen.P0_over_P(M, g)
    rho = P / (R * T)
    V = M * gas.speed_of_sound(T)
    return P, T, rho, V


def exit_pressure_for_shock_at(x_s, P0, gas, geom):
    """Exit static pressure if a normal shock stands at axial position x_s (diverging part)."""
    g = gas.gamma
    As = float(geom.area(x_s))
    M1 = isen.mach_from_area_ratio(As / geom.A_throat, g, supersonic=True)
    ns = shocks.normal_shock(M1, g)
    P02 = P0 * ns["P02_P01"]
    A_star2 = geom.A_throat / ns["P02_P01"]  # P0*A* is constant for choked adiabatic flow
    Me = isen.mach_from_area_ratio(geom.A_exit / A_star2, g, supersonic=False)
    return P02 / isen.P0_over_P(Me, g)


def shock_location_closed_form(P0, Pb, gas, geom):
    """
    Independent closed-form solution (for validation). Using P0*A* = const:
        (Pb*Ae)/(P0*At) = (P/P0)(Me) * (A/A*)(Me)
    which is solved for Me directly, then P02/P01 -> M1 -> As/At.
    """
    g = gas.gamma
    C = P0 * geom.A_throat / (Pb * geom.A_exit)
    k = 1.0 / (g - 1.0)
    Me = np.sqrt(-k + np.sqrt(k ** 2 + 2.0 * k * (2.0 / (g + 1.0)) ** ((g + 1.0) / (g - 1.0)) * C ** 2))
    P02 = Pb * isen.P0_over_P(Me, g)
    M1 = shocks.M1_from_stagnation_ratio(P02 / P0, g)
    return {"Me": Me, "M1": M1, "As_At": float(isen.area_ratio(M1, g)), "P02_P01": P02 / P0}


# --------------------------------------------------------------- main solver
def solve_cd_nozzle(gas, P0, T0, Pb, geom: NozzleGeometry, n=400, design_tol=2e-3, shock_xtol=1e-12):
    """
    Solve the flow through a CD (or converging-only) nozzle.

    P0 [Pa], T0 [K]: reservoir stagnation state.  Pb [Pa]: back pressure.
    n: number of axial grid points.  design_tol: relative band around P_design
    treated as 'perfectly expanded'.  shock_xtol: absolute tolerance [m] of the
    Brent root-finder for the shock position (varied in the solver-sensitivity study).
    """
    g, R, cp = gas.gamma, gas.R, gas.cp
    x = np.linspace(0.0, geom.L, n)
    A = geom.area(x)
    crit = critical_pressures(P0, gas, geom)
    warnings = []
    shock = None
    exit_flow = None
    xt = geom.x_throat
    is_div = x > xt
    common = dict(P0=P0, T0=T0, Pb=Pb, gas=gas, geom=geom, crit=crit)

    def pack(regime, x_, A_, M_, P0loc, mdot, choked):
        P_, T_, rho_, V_ = _states(M_, P0loc, T0, gas)
        s_ = -R * np.log(P0loc / P0)
        Pe, Ve, Ae = P_[-1], V_[-1], A_[-1]
        thrust = mdot * Ve + (Pe - Pb) * Ae
        return NozzleSolution(regime, x_, A_, M_, P_, T_, rho_, V_, P0loc, s_, mdot, choked,
                              shock=shock, exit_flow=exit_flow, thrust=thrust, warnings=warnings,
                              model=make_model(gas, False), **common)

    if Pb <= 0:
        raise ValueError("Back pressure must be positive.")

    # 1. No flow -----------------------------------------------------------
    if Pb >= P0:
        M = np.zeros_like(x)
        if Pb > P0:
            warnings.append("Back pressure exceeds reservoir pressure: the flow would reverse. "
                            "This model only handles forward flow.")
        return pack("NO_FLOW", x, A, M, np.full_like(x, P0), 0.0, False)

    # 2. Subsonic, not choked ------------------------------------------------
    if Pb > crit.P_choke * (1.0 + 1e-12):
        Me = float(isen.mach_from_pressure_ratio(Pb / P0, g))
        A_star = geom.A_exit / float(isen.area_ratio(Me, g))  # virtual sonic area (< A_throat)
        M = isen.mach_from_area_ratio_array(A / A_star, g, False)
        mdot = float(isen.mass_flow(P0, T0, geom.A_exit, Me, gas))
        return pack("SUBSONIC", x, A, M, np.full_like(x, P0), mdot, False)

    mdot_choked = float(isen.choked_mass_flux(P0, T0, gas) * geom.A_throat)

    # Converging-only nozzle: choked, exit at M = 1, expands outside if Pb < P*
    if geom.converging_only:
        M = isen.mach_from_area_ratio_array(A / geom.A_throat, g, False)
        M[-1] = 1.0
        regime = "CHOKED_SUBSONIC"
        if Pb < crit.P_design * (1 - design_tol):
            Pe = crit.P_design
            regime, exit_flow = exit_waves(make_model(gas, False), 1.0, Pe, T0 / float(isen.T0_over_T(1.0, g)),
                                           P0, T0, Pb, design_tol)
        warnings.append("Converging-only nozzle is choked: lowering Pb further no longer "
                        "increases the mass flow or the exit velocity inside the nozzle.")
        return pack(regime, x, A, M, np.full_like(x, P0), mdot_choked, True)

    # Supersonic branch downstream of the throat (used by regimes 3-6)
    M_isen = isen.mach_from_area_ratio_array(A / geom.A_throat, g, is_div)

    # 3. Normal shock inside the diverging section --------------------------
    if Pb >= crit.P_exit_shock * (1.0 - 1e-12):
        if Pb >= crit.P_choke * (1.0 - 1e-9):
            # Exactly at P_choke: sonic throat, subsonic everywhere else
            M = isen.mach_from_area_ratio_array(A / geom.A_throat, g, False)
            return pack("CHOKED_SUBSONIC", x, A, M, np.full_like(x, P0), mdot_choked, True)

        f = lambda xs: exit_pressure_for_shock_at(xs, P0, gas, geom) - Pb
        x_lo = xt + 1e-9 * geom.L
        if abs(f(geom.L)) <= 1e-10 * Pb or f(geom.L) > 0:
            x_s = geom.L
        else:
            x_s = brentq(f, x_lo, geom.L, xtol=shock_xtol, rtol=1e-14, maxiter=500)

        As = float(geom.area(x_s))
        M1 = isen.mach_from_area_ratio(As / geom.A_throat, g, True)
        ns = shocks.normal_shock(M1, g)
        P02 = P0 * ns["P02_P01"]
        A_star2 = geom.A_throat / ns["P02_P01"]

        # Build the grid with the shock as an exact discontinuity (x_s appears twice)
        up = x < x_s
        dn = x > x_s
        x_full = np.concatenate([x[up], [x_s, x_s], x[dn]])
        A_full = geom.area(x_full)
        M_up = M_isen[up]
        M_dn = isen.mach_from_area_ratio_array(A[dn] / A_star2, g, False)
        M_full = np.concatenate([M_up, [M1, ns["M2"]], M_dn])
        P0_full = np.concatenate([np.full(up.sum() + 1, P0), np.full(dn.sum() + 1, P02)])

        shock = {"x": x_s, "A": As, "A_At": As / geom.A_throat, "M1": M1, **ns,
                 "ds": R * ns["ds_R"],
                 "P1": P0 / isen.P0_over_P(M1, g),
                 "T1": T0 / isen.T0_over_T(M1, g)}
        shock["P2"] = shock["P1"] * ns["P2_P1"]
        shock["T2"] = shock["T1"] * ns["T2_T1"]
        shock["V1"] = shock["M1"] * float(gas.speed_of_sound(shock["T1"]))
        shock["V2"] = shock["M2"] * float(gas.speed_of_sound(shock["T2"]))
        shock["rho1"] = shock["P1"] / (R * shock["T1"])
        shock["rho2"] = shock["P2"] / (R * shock["T2"])
        regime = "SHOCK_AT_EXIT" if x_s >= geom.L - 1e-9 * geom.L else "SHOCK_IN_NOZZLE"
        return pack(regime, x_full, A_full, M_full, P0_full, mdot_choked, True)

    # 4-6. Fully supersonic diverging section; adjustments happen outside ---
    Me = float(M_isen[-1])
    Pe = P0 / float(isen.P0_over_P(Me, g))
    Te = T0 / float(isen.T0_over_T(Me, g))
    regime, exit_flow = exit_waves(make_model(gas, False), Me, Pe, Te, P0, T0, Pb, design_tol)
    if exit_flow and exit_flow.get("detached"):
        warnings.append("Required exit compression is too strong for an attached oblique shock: "
                        "a Mach disk (normal shock) would form in the jet.")
    return pack(regime, x, A, M_isen, np.full_like(x, P0), mdot_choked, True)


def sweep_back_pressure(gas, P0, T0, geom, Pb_values, n=200):
    """Run the solver over many back pressures (for performance plots / investigations)."""
    out = []
    for Pb in Pb_values:
        sol = solve_cd_nozzle(gas, P0, T0, Pb, geom, n=n)
        out.append({"Pb": Pb, "regime": sol.regime, "mdot": sol.mdot, "thrust": sol.thrust,
                    "Me": sol.exit["M"], "Pe": sol.exit["P"],
                    "x_shock": sol.shock["x"] if sol.shock else np.nan,
                    "ds_shock": sol.shock["ds"] if sol.shock else 0.0})
    return out


def solve_P0_for_mass_flow(gas, T0, Pb, geom, mdot_target, **kw):
    """
    Mass-flow control mode: find the reservoir pressure P0 that delivers mdot_target
    at back pressure Pb. mdot rises monotonically with P0 (once choked it is linear
    in P0), so the root is bracketed between P0 = Pb (no flow) and a large pressure.
    Returns (P0, solution).
    """
    if mdot_target <= 0:
        return Pb, solve_cd_nozzle(gas, Pb, T0, Pb, geom, **kw)
    f = lambda P0: solve_cd_nozzle(gas, P0, T0, Pb, geom, n=60).mdot - mdot_target
    P_hi = Pb * 2.0
    while f(P_hi) < 0:
        P_hi *= 2.0
        if P_hi > 1e10:
            raise ValueError("Requested mass flow is not reachable.")
    P0 = brentq(f, Pb * (1 + 1e-9), P_hi, xtol=1e-6, rtol=1e-12)
    return P0, solve_cd_nozzle(gas, P0, T0, Pb, geom, **kw)
