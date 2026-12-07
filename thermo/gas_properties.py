"""
gas_properties.py
-----------------
Ideal-gas property data for the working fluids available in the Nozzle Lab.

Modeling assumption: every gas is treated as a calorically perfect ideal gas
(Pv = RT with constant cp, cv and gamma). Values are the 300 K ideal-gas
specific heats from Cengel & Boles, Thermodynamics, Tables A-1 and A-2.

R      = Ru / M                [J/(kg*K)]
cp     = gamma * R / (gamma-1) [J/(kg*K)]
cv     = R / (gamma-1)         [J/(kg*K)]
"""

from dataclasses import dataclass

R_UNIVERSAL = 8314.462  # J/(kmol*K)


@dataclass(frozen=True)
class Gas:
    """A calorically perfect ideal gas."""
    name: str
    formula: str
    molar_mass: float  # kg/kmol
    gamma: float       # cp/cv, dimensionless

    @property
    def R(self) -> float:
        """Specific gas constant, J/(kg*K)."""
        return R_UNIVERSAL / self.molar_mass

    @property
    def cp(self) -> float:
        """Constant-pressure specific heat, J/(kg*K)."""
        return self.gamma * self.R / (self.gamma - 1.0)

    @property
    def cv(self) -> float:
        """Constant-volume specific heat, J/(kg*K)."""
        return self.R / (self.gamma - 1.0)

    def speed_of_sound(self, T):
        """Speed of sound a = sqrt(gamma R T), m/s (T in K, scalar or array)."""
        return (self.gamma * self.R * T) ** 0.5


# Cengel Table A-1 (molar mass) and Table A-2a (k at 300 K)
GASES = {
    "Air":            Gas("Air", "Air", 28.97, 1.400),
    "Nitrogen":       Gas("Nitrogen", "N2", 28.013, 1.400),
    "Oxygen":         Gas("Oxygen", "O2", 31.999, 1.395),
    "Helium":         Gas("Helium", "He", 4.003, 1.667),
    "Argon":          Gas("Argon", "Ar", 39.948, 1.667),
    "Carbon dioxide": Gas("Carbon dioxide", "CO2", 44.01, 1.289),
    "Hydrogen":       Gas("Hydrogen", "H2", 2.016, 1.405),
    "Methane":        Gas("Methane", "CH4", 16.04, 1.299),
    "Steam (ideal gas)": Gas("Steam (ideal gas)", "H2O", 18.015, 1.327),
}


def get_gas(name: str) -> Gas:
    """Look up a gas by its display name."""
    if name not in GASES:
        raise KeyError(f"Unknown gas '{name}'. Options: {list(GASES)}")
    return GASES[name]
