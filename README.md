# Nozzle Virtual Lab (AME 310, Fall 2026, SSSF project)

An interactive Python/Streamlit virtual laboratory for nozzles. The thermodynamic model is the engine, the
interface is the laboratory, and the missions are the game.

## Run it

**Windows:** double-click `run_app.bat`. It installs the packages on the first run and opens the app in your browser.

**Any OS (terminal, from this folder):**
```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q          # 183 automated tests
```

## What is inside

| Page | What it does |
|---|---|
| Home | Overview, how to use the animation, modeling assumptions, governing equations |
| Free play · Module 1 | SSSF energy-balance nozzle: P1, T1, V1, P2, η_N, q, heat-source temperature, mass flow, flow on/off |
| Free play · Module 2 | Reservoir-fed converging-diverging nozzle: gas, T0, throat area, Ae/At, operate by P0 **or** mass flow, supply valve, back pressure, plus **assumption toggles** (below) |
| Mission mode | Two tracks. **AME 310** (4 missions: size a nozzle, diagnose η_N and q, converging-nozzle choke limit, steam jet power). **ASTE 475** (6 missions: perfect expansion, start a wind tunnel, place a shock, best Isp, upper-stage C_F, cold-gas blowdown). Live preview, score card, debrief, attempt history |
| Comparison mode | Two cases side by side (CD or SSSF): difference table, two animations, overlaid profiles / T-s diagrams |
| Investigations | 8 parametric studies (incl. constant cp vs cp(T), real-nozzle losses and C_F) with plots, interpretation and CSV download |
| Validation | Textbook table checks, all-gas/all-regime conservation batch, solver-tolerance and grid studies, Module 1 balances |

### Assumption toggles (Module 2 and Comparison mode)

| Assumption (ON = AME 310 ideal SSSF) | When OFF (ASTE 475-style model) |
|---|---|
| Constant specific heats | cp(T) from Cengel A-2c; general numerical solver and Rankine-Hugoniot shock solver |
| Isentropic flow | Discharge coefficient Cd and velocity coefficient ζv (mass and energy still conserved) |
| 1-D axial exit flow | Conical nozzle, divergence factor λ = (1 + cos α)/2 |
| Stagnant reservoir | Finite combustion chamber, Rayleigh stagnation-pressure loss from Ac/At |
| Steady state | Finite-tank blowdown (adiabatic or isothermal tank), time slider and histories |

Module 1 also has a constant-cp / cp(T) toggle. Every case reports c*, C_F and Isp = c*·C_F/g0.

### The particle animation
Each particle is a gas parcel moving at the **local velocity from the solver**. Particles enter at a constant rate,
so each represents the same mass: they spread out as the gas accelerates and expands. Color shows the local Mach
number, temperature, pressure or velocity. Controls: Start/Pause, Reset, Speed, Color by, Show field, plus a hover
probe. Time runs in slow motion (the factor is displayed) with one time scale for the whole nozzle. The animation
also draws the sonic throat, the normal shock, exit oblique shocks, the Mach disk, expansion fans and the jet
boundary from the computed angles.

## Code layout (model separate from the GUI)

```
thermo/        gas_properties.py   9 ideal gases (Cengel A-1/A-2)
               isentropic.py       isentropic relations, inverse Mach solvers, choked flux
               shocks.py           normal / oblique shocks, Prandtl-Meyer
               sssf_nozzle.py      Module 1 balances + illustrative polytropic path
               cd_nozzle.py        Module 2 closed-form solver, shock location (Brent), mass-flow control
               gas_models.py       constant cp and cp(T) gas models (h, s0 and inverses)
               tp_nozzle.py        general numerical nozzle + shock solver for any gas model
               exit_waves.py       oblique shocks / expansion fans outside the exit
               real_nozzle.py      assumption toggles: Cd, ζv, divergence, finite chamber; c*, C_F
               blowdown.py         transient tank blowdown (ODE, solve_ivp)
               performance.py      thrust, Isp, η_KE, P0 recovery, S_gen, exergy, regime margin
               phase_limits.py     condensation limit, equipment ratings (warnings)
validation/    conservation_checks.py
analysis/      investigations.py   6 parametric studies -> DataFrames
game/          missions.py, scoring.py
ui/            plots.py (Plotly), animation.py (canvas particle animation)
app.py         Streamlit interface
tests/         183 pytest tests
run_app.bat    Windows launcher
```

## Requirements checklist (project instructions)

| Requirement | Where |
|---|---|
| Category 3, SSSF device (nozzle) | Module 1 (energy balance) + Module 2 (supersonic with shocks) |
| Adjustable: inlet P and T, outlet P, mass flow, heat transfer, efficiency | Module 1 (all); Module 2 (P0, T0, Pb, mass-flow mode, geometry) |
| Calculated: inlet/outlet properties, heat and work transfer, energy changes, performance | Metrics, station table, energy bars, performance feedback |
| Animated device representation | Particle animation (both modules, missions, comparison) |
| Inlet/outlet displays, P and T comparisons | Station table, Module 1 bar charts, profiles |
| Energy-transfer visualization | Enthalpy/KE station bars with h0 line; Module 1 energy bars; T-s diagram |
| Performance plots | Mass flow/thrust vs Pb; investigations |
| 3.1 Main menu | Sidebar |
| 3.2 Equipment operation (start/stop, valves, conditions, mass flow, start/pause/reset) | Supply valve, flow on/off, mass-flow mode, animation controls |
| 3.3 Mission mode | 5 missions |
| 3.4 Free-play mode | Module 1 and Module 2 pages |
| 3.5 Comparison mode (P, T, mass, energy, work, efficiency, performance) | Comparison page |
| 3.6 Performance feedback; warnings for limits and invalid conditions; engineering-based scores | Feedback panels; warnings (2nd-law, condensation, vessel/material limits, unstable regime, flow reversal, choking); score cards |
| 4 Modeling assumptions | Home page + module docstrings |
| 5 Python, model separate from GUI, numerical methods | Package layout above; Brent root-finding for inverse area-Mach, shock location, mass-flow control and mission references |
| 6 Validation (mass, energy, thermodynamic relations, solver-setting stability) | Validation page + tests |

## Modeling assumptions
Steady flow; one inlet and one outlet; no shaft work; negligible ΔPE; ideal gas with constant specific heats.
Module 2: quasi-1D, adiabatic, frictionless, isentropic except across shocks (thin, adiabatic, irreversible).
Condensation limits are approximate (Clausius-Clapeyron) and used only as warnings.
