"""
real_nozzle.py
--------------
One entry point, solve_nozzle(), that applies the user's modeling assumptions.
With every assumption ON you get the ideal AME 310 SSSF nozzle. Each assumption
switched OFF replaces a simplification with a physical model, as in ASTE 475
(Sutton, Rocket Propulsion Elements, ch. 3):

 1. Constant specific heats  -> OFF: thermally perfect gas, cp(T)  [tp_nozzle.py]
 2. Isentropic flow           -> OFF: real-nozzle correction factors
        discharge coefficient Cd: the boundary-layer displacement thickness blocks part
            of the flow area, so the effective area is Cd*A and mdot = Cd*mdot_ideal
        velocity coefficient zeta_v: wall friction lowers the exhaust velocity,
            Ve = zeta_v * Ve_ideal (close to, but not the same as, the AME 310 efficiency,
            which compares with an isentropic expansion to the actual exit pressure).
            The loss is spread over the diverging section; T follows from the energy
            equation, rho from continuity and P from the equation of state, so mass
            and energy are still conserved exactly while entropy rises.
 3. One-dimensional axial exit -> OFF: conical nozzle with half-angle alpha; only the
        axial momentum produces thrust: lambda = (1 + cos alpha)/2
 4. Stagnant reservoir         -> OFF: finite-area combustion chamber. Heat is added in
        a constant-area chamber (Rayleigh flow), so the nozzle-inlet stagnation pressure
        is lower than the injector-face pressure:
            P0,noz / P_inj = (1 + (g-1)/2 Mc^2)^(g/(g-1)) / (1 + g Mc^2)
        where Mc is the chamber-exit Mach number set by the contraction ratio Ac/At.
 5. Steady state               -> OFF: finite-tank blowdown (blowdown.py); this module
        is then called quasi-steadily at each instant.

Performance quantities of rocket propulsion are added here:
    c*  = P0 At / mdot      (characteristic velocity: chamber/propellant quality)
    C_F = F / (P0 At)       (thrust coefficient: nozzle quality)
    Isp = F / (mdot g0) = c* C_F / g0
"""

from dataclasses import dataclass, asdict
import numpy as np

from .cd_nozzle import NozzleGeometry, solve_cd_nozzle
from .tp_nozzle import solve_cd_nozzle_general
from .gas_models import make_model
from .exit_waves import exit_waves
from scipy.optimize import brentq
from . import isentropic as isen

SUPERSONIC_EXIT = {"OVEREXPANDED", "DESIGN", "UNDEREXPANDED"}


@dataclass
class Assumptions:
    constant_cp: bool = True
    isentropic: bool = True
    axial_exit: bool = True
    stagnant_chamber: bool = True
    steady: bool = True
    Cd: float = 0.98            # discharge coefficient (used when isentropic is OFF)
    zeta_v: float = 0.97        # velocity coefficient (used when isentropic is OFF)
    alpha_deg: float = 15.0     # cone half-angle (used when axial_exit is OFF)
    contraction: float = 3.0    # chamber contraction ratio Ac/At (used when stagnant_chamber is OFF)

    @property
    def ideal(self):
        return self.constant_cp and self.isentropic and self.axial_exit and self.stagnant_chamber and self.steady

    def summary(self):
        if self.ideal:
            return "Ideal SSSF nozzle (all AME 310 assumptions ON)"
        off = []
        if not self.constant_cp:
            off.append("cp(T)")
        if not self.isentropic:
            off.append(f"losses Cd={self.Cd:.3f}, ζv={self.zeta_v:.3f}")
        if not self.axial_exit:
            off.append(f"divergence α={self.alpha_deg:.0f}°")
        if not self.stagnant_chamber:
            off.append(f"finite chamber Ac/At={self.contraction:.1f}")
        if not self.steady:
            off.append("transient blowdown")
        return "Real-nozzle effects: " + ", ".join(off)

    def as_dict(self):
        return asdict(self)


def divergence_factor(alpha_deg):
    """lambda = (1 + cos(alpha))/2 for a conical nozzle (fraction of momentum that is axial)."""
    return 0.5 * (1.0 + np.cos(np.radians(alpha_deg)))


def rayleigh_chamber(P_inj, contraction, gamma):
    """Nozzle-inlet stagnation pressure after heat addition in a finite-area chamber."""
    Mc = isen.mach_from_area_ratio(contraction, gamma, supersonic=False)
    ratio = (1 + 0.5 * (gamma - 1) * Mc ** 2) ** (gamma / (gamma - 1)) / (1 + gamma * Mc ** 2)
    return P_inj * ratio, Mc, ratio


def _apply_velocity_loss(sol, zeta_v, design_tol):
    """Spread a velocity-coefficient loss over the diverging section (energy + mass conserved)."""
    model, R, T0, P0 = sol.model, sol.model.R, sol.T0, sol.P0
    At, Ae = sol.geom.A_throat, sol.geom.A_exit
    phi = np.clip((sol.A - At) / max(Ae - At, 1e-30), 0.0, 1.0) * (sol.x > sol.geom.x_throat)
    V = sol.V * (1.0 - (1.0 - zeta_v) * phi)
    h0 = float(model.h(T0))
    T = model.T_from_h(h0 - 0.5 * V ** 2)
    rho = sol.mdot / (V * sol.A)
    P = rho * R * T
    sol.V, sol.T, sol.rho, sol.P = V, T, rho, P
    sol.M = V / model.a(T)
    sol.s = model.entropy(T, P, T0, P0)
    sol.P0_local = model.stagnation_pressure(T, P, T0)
    Pe, Te, Me = float(P[-1]), float(T[-1]), float(sol.M[-1])
    regime, ef = exit_waves(model, Me, Pe, Te, float(sol.P0_local[-1]), T0, sol.Pb, design_tol)
    sol.regime, sol.exit_flow = regime, ef


def solve_nozzle(gas, P0_in, T0, Pb, geom: NozzleGeometry, A: Assumptions = None, n=400, design_tol=2e-3):
    """
    Solve the nozzle under the given assumptions. P0_in is the reservoir stagnation
    pressure, or the injector-face pressure when the finite-chamber model is ON.
    Returns a NozzleSolution with `info` describing the corrections applied.
    """
    A = A or Assumptions()
    info = {"assumptions": A.as_dict(), "summary": A.summary(), "notes": []}
    model = make_model(gas, not A.constant_cp)

    # 4. Finite chamber (Rayleigh loss) -> nozzle-inlet stagnation pressure
    P0 = P0_in
    geom_use = geom
    if not A.stagnant_chamber:
        g0 = float(model.gamma(T0))
        P0, Mc, ratio = rayleigh_chamber(P0_in, A.contraction, g0)
        geom_use = NozzleGeometry(A.contraction * geom.A_throat, geom.A_throat, geom.A_exit, geom.L_conv, geom.L_div)
        info.update(P_inj=P0_in, chamber_Mach=Mc, rayleigh_ratio=ratio)
        info["notes"].append(f"Finite chamber (Ac/At = {A.contraction:.2f}): heat addition at chamber Mach {Mc:.3f} "
                             f"lowers the stagnation pressure to {ratio*100:.2f}% of the injector pressure.")

    # 2a. Discharge coefficient: effective (boundary-layer displaced) flow area
    geom_eff = geom_use
    if not A.isentropic:
        c = A.Cd
        geom_eff = NozzleGeometry(c * geom_use.A_inlet, c * geom_use.A_throat, c * geom_use.A_exit,
                                  geom_use.L_conv, geom_use.L_div)

    # 1. Gas model: closed form for constant cp, numerical solver for cp(T)
    if A.constant_cp:
        sol = solve_cd_nozzle(gas, P0, T0, Pb, geom_eff, n=n, design_tol=design_tol)
    else:
        sol = solve_cd_nozzle_general(model, P0, T0, Pb, geom_eff, n=n, design_tol=design_tol)

    # 2b. Velocity coefficient (full-flowing, shock-free operation only)
    if not A.isentropic:
        info["notes"].append(f"Boundary layer: effective flow area = {A.Cd:.3f} × geometric area, so the mass flow "
                             f"is {A.Cd*100:.1f}% of the ideal value.")
        if sol.regime in SUPERSONIC_EXIT and A.zeta_v < 1.0:
            _apply_velocity_loss(sol, A.zeta_v, design_tol)
            info["notes"].append(f"Wall friction: exit velocity = {A.zeta_v:.3f} × the ideal-nozzle value. (The AME 310 "
                                 "efficiency η_KE in the feedback panel compares with an isentropic expansion to the "
                                 "actual exit pressure, so it is a little higher than ζv².)")
        elif A.zeta_v < 1.0 and sol.regime != "NO_FLOW":
            info["notes"].append("The velocity coefficient is defined for full-flowing (shock-free) nozzles; "
                                 "in this regime the inviscid internal solution is shown.")

    # 3. Divergence loss and thrust (pressure acts on the geometric exit area)
    lam = 1.0 if A.axial_exit else float(divergence_factor(A.alpha_deg))
    if not A.axial_exit:
        info["notes"].append(f"Conical nozzle α = {A.alpha_deg:.1f}°: only λ = {lam:.4f} of the exit momentum is axial.")
    Ae_geom = geom_use.A_exit
    Pe, Ve = float(sol.P[-1]), float(sol.V[-1])
    sol.thrust = lam * sol.mdot * Ve + (Pe - Pb) * Ae_geom if sol.mdot > 0 else 0.0

    # Rocket performance parameters (based on the geometric throat and nozzle-inlet P0)
    At = geom_use.A_throat
    if sol.mdot > 0:
        info["c_star"] = P0 * At / sol.mdot
        info["C_F"] = sol.thrust / (P0 * At)
    info.update(lambda_div=lam, P0_nozzle=P0, At_geom=At, Ae_geom=Ae_geom, model_label=model.label)
    sol.info = info
    return sol


def ideal_c_star(gas, T0):
    """Closed-form ideal c* for a calorically perfect gas (for validation)."""
    g, R = gas.gamma, gas.R
    return np.sqrt(R * T0 / g) * ((g + 1) / 2) ** ((g + 1) / (2 * (g - 1)))


def solve_P0_for_mass_flow_general(gas, T0, Pb, geom, mdot_target, A: Assumptions = None, n=400):
    """Mass-flow control under any assumptions: find the reservoir (or injector) pressure giving mdot_target."""
    f = lambda P0: solve_nozzle(gas, P0, T0, Pb, geom, A, n=40).mdot - mdot_target
    lo, hi = Pb * (1 + 1e-9), Pb * 2.0
    while f(hi) < 0:
        lo, hi = hi, hi * 2.0
        if hi > 1e10:
            raise ValueError("Requested mass flow is not reachable.")
    P0 = brentq(f, lo, hi, xtol=1e-6, rtol=1e-12)
    return P0, solve_nozzle(gas, P0, T0, Pb, geom, A, n=n)
