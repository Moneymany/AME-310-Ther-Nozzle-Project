"""
gas_models.py
-------------
Caloric models for the working gas. Both are ideal gases (P = rho R T); they
differ in how the specific heat behaves:

  ConstantCp         calorically perfect: cp, cv, gamma constant (AME 310 assumption)
                     h = cp T,  s0(T) = cp ln T
  ThermallyPerfect   cp = cp(T) from the Cengel Table A-2c cubic fits
                     cp = (a + bT + cT^2 + dT^3) / M   [kJ/(kg K)],  valid ~273-1800 K
                     h(T) = integral of cp dT,  s0(T) = integral of cp/T dT
                     gamma(T) = cp / (cp - R) falls as the gas heats up (vibration).

Every model offers the same interface, so the general nozzle solver works with
either one:
    h(T), T_from_h(h), s0(T), T_from_s0(s0), cp(T), gamma(T), a(T)
and the isentropic helpers for a stagnation state (P0, T0):
    T_isentropic(P, P0, T0)  from s0(T) = s0(T0) + R ln(P/P0)
    flux(P, P0, T0)          mass flux G = rho V, with V = sqrt(2 (h0 - h))
    sonic(P0, T0)            throat state where G is maximum (V = a)

For the thermally perfect model, h and s0 are integrated once on a fine 1 K grid
and then interpolated (piecewise linear). Interpolating h and its inverse on the
same knots makes T_from_h(h(T)) exact, so the energy balance closes to round-off.
The fit is used from 200 K (a mild extrapolation below 273 K, where vibrational modes
are frozen and cp is nearly flat) to its upper limit; beyond that band cp is held at
its end value and the solver reports a warning.
"""

import numpy as np
from scipy.optimize import brentq

from .gas_properties import Gas

# Cengel & Boles Table A-2c: cp = a + bT + cT^2 + dT^3  [kJ/(kmol K)], T in K
CP_POLY = {
    "Air":               (28.11, 0.1967e-2, 0.4802e-5, -1.966e-9, 273.0, 1800.0),
    "Nitrogen":          (28.90, -0.1571e-2, 0.8081e-5, -2.873e-9, 273.0, 1800.0),
    "Oxygen":            (25.48, 1.520e-2, -0.7155e-5, 1.312e-9, 273.0, 1800.0),
    "Hydrogen":          (29.11, -0.1916e-2, 0.4003e-5, -0.8704e-9, 273.0, 1800.0),
    "Carbon dioxide":    (22.26, 5.981e-2, -3.501e-5, 7.469e-9, 273.0, 1800.0),
    "Steam (ideal gas)": (32.24, 0.1923e-2, 1.055e-5, -3.595e-9, 273.0, 1800.0),
    "Methane":           (19.89, 5.024e-2, 1.269e-5, -11.01e-9, 273.0, 1500.0),
    # Monatomic gases: no rotational/vibrational modes, cp = 5/2 Ru exactly
    "Helium":            (20.786, 0.0, 0.0, 0.0, 1.0, 1e5),
    "Argon":             (20.786, 0.0, 0.0, 0.0, 1.0, 1e5),
}


class GasModel:
    """Common isentropic-flow helpers built on h(T), s0(T) and their inverses."""
    gas: Gas
    label = ""

    @property
    def R(self):
        return self.gas.R

    def a(self, T):
        T = np.asarray(T, dtype=float)
        return np.sqrt(self.gamma(T) * self.R * T)

    def T_isentropic(self, P, P0, T0):
        """Static temperature reached by isentropic expansion from (P0, T0) to P."""
        return self.T_from_s0(self.s0(T0) + self.R * np.log(np.asarray(P, dtype=float) / P0))

    def flux(self, P, P0, T0):
        """Mass flux G = rho V [kg/(s m^2)], with T and V, at static pressure P on the isentrope."""
        P = np.asarray(P, dtype=float)
        T = self.T_isentropic(P, P0, T0)
        V = np.sqrt(np.maximum(2.0 * (self.h(T0) - self.h(T)), 0.0))
        return P / (self.R * T) * V, T, V

    def sonic(self, P0, T0):
        """Throat (sonic) state for stagnation (P0, T0): returns P*, T*, G*."""
        f = lambda P: float(self.flux(P, P0, T0)[2] - self.a(self.T_isentropic(P, P0, T0)))
        Ps = brentq(f, 1e-4 * P0, P0 * (1 - 1e-12), xtol=1e-12 * P0, rtol=1e-15, maxiter=300)
        G, T, _ = self.flux(Ps, P0, T0)
        return Ps, float(T), float(G)

    def entropy(self, T, P, T0, P0):
        """s - s(T0, P0) [J/(kg K)]."""
        return self.s0(T) - self.s0(T0) - self.R * np.log(np.asarray(P, dtype=float) / P0)

    def stagnation_pressure(self, T, P, T0):
        """Local stagnation pressure: isentropic compression from (T, P) to T0."""
        return np.asarray(P, dtype=float) * np.exp((self.s0(T0) - self.s0(T)) / self.R)


class ConstantCp(GasModel):
    """Calorically perfect ideal gas (constant cp and gamma)."""
    variable_cp = False
    label = "Constant specific heats (calorically perfect)"

    def __init__(self, gas: Gas):
        self.gas = gas
        self._cp = gas.cp

    def cp(self, T):
        return np.full_like(np.asarray(T, dtype=float), self._cp)

    def gamma(self, T):
        return np.full_like(np.asarray(T, dtype=float), self.gas.gamma)

    def h(self, T):
        return self._cp * np.asarray(T, dtype=float)

    def T_from_h(self, h):
        return np.asarray(h, dtype=float) / self._cp

    def s0(self, T):
        return self._cp * np.log(np.asarray(T, dtype=float))

    def T_from_s0(self, s0):
        return np.exp(np.asarray(s0, dtype=float) / self._cp)

    def out_of_range(self, Tmin, Tmax):
        return None


class ThermallyPerfect(GasModel):
    """Thermally perfect ideal gas: cp = cp(T) (Cengel A-2c), tabulated h(T) and s0(T)."""
    variable_cp = True
    label = "Temperature-dependent cp(T) (thermally perfect)"
    T_GRID = np.arange(1.0, 6001.0, 1.0)

    def __init__(self, gas: Gas):
        self.gas = gas
        a, b, c, d, self.Tlo, self.Thi = CP_POLY[gas.name]
        self._coef = (a, b, c, d)
        T = self.T_GRID
        cp = self.cp(T)
        # Integrate h and s0 with the trapezoid rule on the 1 K grid
        self._h = np.concatenate([[cp[0] * T[0]], cp[0] * T[0] + np.cumsum(0.5 * (cp[1:] + cp[:-1]) * np.diff(T))])
        integrand = cp / T
        self._s0 = np.concatenate([[cp[0] * np.log(T[0])],
                                   cp[0] * np.log(T[0]) + np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(T))])

    def cp(self, T):
        a, b, c, d = self._coef
        # The fit is used from 200 K (mild extrapolation below 273 K, where vibration is frozen and
        # cp is nearly constant) up to its upper limit; outside that band cp is held constant.
        Tc = np.clip(np.asarray(T, dtype=float), 200.0, self.Thi)
        return (a + b * Tc + c * Tc ** 2 + d * Tc ** 3) * 1000.0 / self.gas.molar_mass

    def gamma(self, T):
        cp = self.cp(T)
        return cp / (cp - self.R)

    def h(self, T):
        return np.interp(T, self.T_GRID, self._h)

    def T_from_h(self, h):
        return np.interp(h, self._h, self.T_GRID)

    def s0(self, T):
        return np.interp(T, self.T_GRID, self._s0)

    def T_from_s0(self, s0):
        return np.interp(s0, self._s0, self.T_GRID)

    def out_of_range(self, Tmin, Tmax):
        """Warning text if the flow leaves the cp fit range."""
        if self.Tlo <= 1.0:
            return None
        lo, hi = max(self.Tlo, 200.0), self.Thi
        if Tmin < lo - 1e-9 or Tmax > hi + 1e-9:
            return (f"cp(T) fit for {self.gas.name} is valid for about {self.Tlo:.0f}-{self.Thi:.0f} K; the flow spans "
                    f"{Tmin:.0f}-{Tmax:.0f} K, so cp is held at its end value outside that range.")
        return None


_CACHE = {}


def make_model(gas: Gas, variable_cp: bool) -> GasModel:
    key = (gas.name, bool(variable_cp))
    if key not in _CACHE:
        _CACHE[key] = ThermallyPerfect(gas) if variable_cp else ConstantCp(gas)
    return _CACHE[key]
