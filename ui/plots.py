"""
plots.py
--------
Plotly figures for the Nozzle Lab. Visualization only: no thermodynamics here,
every number comes from a solution object produced by the thermo package.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SHOCK_COLOR = "#d62728"
WALL_COLOR = "#333333"


# ------------------------------------------------------------- Module 2
def nozzle_mach_figure(sol, height=330):
    """Nozzle cross-section colored by local Mach number, with shocks and the exit plume."""
    geom = sol.geom
    x = sol.x
    r = np.sqrt(sol.A / np.pi) * 100.0  # cm
    r_max = float(np.max(r))
    L = geom.L * 100.0
    xc = x * 100.0

    # 2-D Mach field (uniform across each section, quasi-1D) masked outside the walls
    ny = 120
    y = np.linspace(-1.15 * r_max, 1.15 * r_max, ny)
    Z = np.tile(sol.M, (ny, 1))
    Z[np.abs(y)[:, None] > r[None, :]] = np.nan

    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=xc, y=y, z=Z, colorscale="Turbo", zmin=0,
                             zmax=max(1.0, float(np.nanmax(sol.M)) * 1.05),
                             colorbar=dict(title="Mach", len=0.9), hovertemplate="x=%{x:.1f} cm<br>M=%{z:.3f}<extra></extra>"))
    for sgn in (1, -1):
        fig.add_trace(go.Scatter(x=xc, y=sgn * r, mode="lines", line=dict(color=WALL_COLOR, width=4),
                                 hoverinfo="skip", showlegend=False))

    # Sonic line at the throat
    if sol.choked:
        rt = np.sqrt(geom.A_throat / np.pi) * 100
        fig.add_trace(go.Scatter(x=[geom.x_throat * 100] * 2, y=[-rt, rt], mode="lines",
                                 line=dict(color="white", dash="dot", width=2), name="M = 1 (throat)"))

    # Normal shock
    if sol.shock:
        xs = sol.shock["x"] * 100
        rs = np.sqrt(sol.shock["A"] / np.pi) * 100
        fig.add_trace(go.Scatter(x=[xs, xs], y=[-rs, rs], mode="lines", line=dict(color=SHOCK_COLOR, width=5),
                                 name=f"Normal shock (M1 = {sol.shock['M1']:.2f})"))

    # Exit plume: oblique shocks or Prandtl-Meyer fans drawn from the lips
    re_ = r[-1]
    ef = sol.exit_flow
    plume_len = 0.35 * L
    def jet_boundary(angle_deg):
        """Jet edge leaving the lip, turned by angle_deg (+ outward, - inward)."""
        a = np.radians(angle_deg)
        for sgn in (1, -1):
            fig.add_trace(go.Scatter(x=[L, L + 0.6 * plume_len], y=[sgn * re_, sgn * (re_ + 0.6 * plume_len * np.tan(a))],
                                     mode="lines", line=dict(color="gray", width=2), showlegend=sgn == 1,
                                     name="Jet boundary"))

    if ef and ef["type"] == "oblique_shock" and not ef.get("detached"):
        b = np.radians(ef["beta_deg"])
        dy = min(plume_len * np.tan(b), re_)
        dx = dy / np.tan(b)
        for sgn in (1, -1):
            fig.add_trace(go.Scatter(x=[L, L + dx], y=[sgn * re_, sgn * (re_ - dy)], mode="lines",
                                     line=dict(color=SHOCK_COLOR, width=3), showlegend=sgn == 1,
                                     name=f"Oblique shock (beta = {ef['beta_deg']:.1f} deg)"))
        jet_boundary(-ef["theta_deg"])
    elif ef and ef["type"] == "oblique_shock":
        fig.add_trace(go.Scatter(x=[L + 0.1 * L] * 2, y=[-0.6 * re_, 0.6 * re_], mode="lines",
                                 line=dict(color=SHOCK_COLOR, width=5), name="Mach disk (detached)"))
    elif ef and ef["type"] == "expansion_fan":
        # Characteristic angles measured from the x-axis: first wave at mu_e, last at mu_j - turning
        mus = np.radians(np.linspace(ef["mu_e_deg"], ef["mu_j_deg"] - ef["turning_deg"], 5))
        for k, mu in enumerate(mus):
            ln = min(plume_len, re_ / max(np.sin(mu), 1e-6))  # stop each wave at the centerline
            for sgn in (1, -1):
                fig.add_trace(go.Scatter(x=[L, L + ln * np.cos(mu)],
                                         y=[sgn * re_, sgn * (re_ - ln * np.sin(mu))],
                                         mode="lines", line=dict(color="#1f77b4", width=1.5, dash="dash"),
                                         showlegend=(k == 0 and sgn == 1),
                                         name=f"Expansion fan (turns {ef['turning_deg']:.1f} deg)"))
        jet_boundary(ef["turning_deg"])

    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis=dict(title="x [cm]", range=[-0.02 * L, L * 1.38]),
                      yaxis=dict(title="r [cm]", scaleanchor="x", scaleratio=1),
                      legend=dict(orientation="h", y=1.12, x=0), plot_bgcolor="#f4f4f4")
    return fig


def property_profiles_figure(sol, height=520):
    """M, P/P0, T/T0 and entropy along the nozzle."""
    xc = sol.x * 100
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.12, horizontal_spacing=0.1,
                        subplot_titles=("Mach number", "Static pressure P / P0",
                                        "Static temperature T / T0", "Entropy s - s0 [J/(kg K)]"))
    data = [(sol.M, 1, 1), (sol.P / sol.P0, 1, 2), (sol.T / sol.T0, 2, 1), (sol.s, 2, 2)]
    for y, rr, cc in data:
        fig.add_trace(go.Scatter(x=xc, y=y, mode="lines", line=dict(width=3), showlegend=False), row=rr, col=cc)
    fig.add_hline(y=1.0, line_dash="dot", line_color="gray", row=1, col=1)
    fig.add_hline(y=sol.Pb / sol.P0, line_dash="dash", line_color="green", row=1, col=2,
                  annotation_text="Pb / P0", annotation_position="bottom right")
    for rr in (1, 2):
        for cc in (1, 2):
            fig.add_vline(x=sol.geom.x_throat * 100, line_dash="dot", line_color="gray", row=rr, col=cc)
            if sol.shock:
                fig.add_vline(x=sol.shock["x"] * 100, line_color=SHOCK_COLOR, row=rr, col=cc)
    fig.update_xaxes(title_text="x [cm]", row=2)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def regime_bar_figure(sol, height=150):
    """Back-pressure ruler showing the critical pressures and the current Pb."""
    c, P0 = sol.crit, sol.P0
    fig = go.Figure()
    bands = [
        (0, c.P_design / P0, "Under-expanded", "#9ecae1"),
        (c.P_design / P0, c.P_exit_shock / P0, "Over-expanded", "#fdd0a2"),
        (c.P_exit_shock / P0, c.P_choke / P0, "Shock in nozzle", "#fcbba1"),
        (c.P_choke / P0, 1.0, "Subsonic", "#c7e9c0"),
    ]
    for lo, hi, name, col in bands:
        if hi > lo:
            fig.add_shape(type="rect", x0=lo, x1=hi, y0=0, y1=1, fillcolor=col, line_width=0)
            fig.add_annotation(x=(lo + hi) / 2, y=0.5, text=name, showarrow=False, font=dict(size=11))
    for val, lab in [(c.P_design, "P_design"), (c.P_exit_shock, "P_exit-shock"), (c.P_choke, "P_choke")]:
        fig.add_shape(type="line", x0=val / P0, x1=val / P0, y0=0, y1=1.05, line=dict(color="black", width=1))
        fig.add_annotation(x=val / P0, y=1.35, text=f"{lab}<br>{val/P0:.4f}", showarrow=False, font=dict(size=10))
    fig.add_trace(go.Scatter(x=[sol.Pb / P0], y=[0.5], mode="markers",
                             marker=dict(symbol="triangle-down", size=18, color="black"), name="Current Pb"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=35, b=30), showlegend=False,
                      xaxis=dict(title="Back pressure ratio Pb / P0", range=[0, 1.0]),
                      yaxis=dict(visible=False, range=[0, 1.6]), plot_bgcolor="white")
    return fig


def sweep_figure(rows, Pb_now, P0, height=330):
    """Mass flow and thrust versus back pressure (performance plot)."""
    pb = np.array([r["Pb"] for r in rows]) / P0
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=pb, y=[r["mdot"] for r in rows], name="Mass flow [kg/s]", line=dict(width=3)),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=pb, y=[r["thrust"] for r in rows], name="Thrust [N]",
                             line=dict(width=3, dash="dash")), secondary_y=True)
    fig.add_vline(x=Pb_now / P0, line_color="black", line_dash="dot")
    fig.update_xaxes(title_text="Pb / P0")
    fig.update_yaxes(title_text="Mass flow [kg/s]", secondary_y=False)
    fig.update_yaxes(title_text="Thrust [N]", secondary_y=True)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.15))
    return fig


# ------------------------------------------------------------- Module 1
def sssf_comparison_figure(res, height=320):
    """Inlet vs outlet pressure, temperature and velocity."""
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Pressure [kPa]", "Temperature [K]", "Velocity [m/s]"))
    for k, (a, b) in enumerate([(res.P1 / 1e3, res.P2 / 1e3), (res.T1, res.T2), (res.V1, res.V2)], start=1):
        fig.add_trace(go.Bar(x=["Inlet", "Outlet"], y=[a, b], marker_color=["#4c78a8", "#f58518"],
                             text=[f"{a:.1f}", f"{b:.1f}"], textposition="auto", showlegend=False), row=1, col=k)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def sssf_energy_figure(res, gas, height=320):
    """Energy per unit mass entering and leaving the control volume (kJ/kg)."""
    h1 = gas.cp * res.T1 / 1e3; ke1 = 0.5 * res.V1 ** 2 / 1e3; q = res.Qdot / res.mdot / 1e3
    h2 = gas.cp * res.T2 / 1e3; ke2 = 0.5 * res.V2 ** 2 / 1e3
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Enthalpy h", x=["In (h1 + V1²/2 + q)", "Out (h2 + V2²/2)"], y=[h1, h2]))
    fig.add_trace(go.Bar(name="Kinetic energy V²/2", x=["In (h1 + V1²/2 + q)", "Out (h2 + V2²/2)"], y=[ke1, ke2]))
    fig.add_trace(go.Bar(name="Heat added q", x=["In (h1 + V1²/2 + q)", "Out (h2 + V2²/2)"], y=[q, 0]))
    fig.update_layout(barmode="relative", height=height, yaxis_title="kJ/kg (relative to 0 K)",
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.15))
    return fig


def sssf_Ts_figure(res, gas, height=360):
    """T-s diagram with the P1 and P2 isobars and states 1, 2s and 2."""
    cp, R = gas.cp, gas.R
    T = np.linspace(min(res.T2, res.T2s) * 0.9, res.T1 * 1.08, 100)
    s_of = lambda TT, P: cp * np.log(TT / res.T1) - R * np.log(P / res.P1)  # s - s1
    fig = go.Figure()
    for P, name in [(res.P1, f"P1 = {res.P1/1e3:.0f} kPa"), (res.P2, f"P2 = {res.P2/1e3:.0f} kPa")]:
        fig.add_trace(go.Scatter(x=s_of(T, P), y=T, mode="lines", line=dict(dash="dot"), name=name))
    pts = {"1": (0.0, res.T1), "2s": (0.0, res.T2s), "2": (res.ds, res.T2)}
    fig.add_trace(go.Scatter(x=[0, 0], y=[res.T1, res.T2s], mode="lines", line=dict(color="gray"),
                             name="Isentropic"))
    fig.add_trace(go.Scatter(x=[0, res.ds], y=[res.T1, res.T2], mode="lines", line=dict(color="black", width=3),
                             name="Actual"))
    fig.add_trace(go.Scatter(x=[p[0] for p in pts.values()], y=[p[1] for p in pts.values()],
                             mode="markers+text", text=list(pts), textposition="middle right",
                             marker=dict(size=10, color="black"), showlegend=False))
    fig.update_layout(height=height, xaxis_title="s - s1 [J/(kg K)]", yaxis_title="T [K]",
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.15))
    return fig


# ------------------------------------------------------------- energy / stations
def energy_stations_figure(rows, height=340):
    """Stacked enthalpy and kinetic energy per unit mass at each station; h0 shown as markers."""
    names = [r["Station"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Enthalpy h = cp·T", x=names, y=[r["h [kJ/kg]"] for r in rows], marker_color="#4c78a8"))
    fig.add_trace(go.Bar(name="Kinetic energy V²/2", x=names, y=[r["V²/2 [kJ/kg]"] for r in rows], marker_color="#f58518"))
    fig.add_trace(go.Scatter(name="h0 = h + V²/2", x=names, y=[r["h0 [kJ/kg]"] for r in rows], mode="markers",
                             marker=dict(symbol="line-ew-open", size=40, color="black", line=dict(width=3))))
    fig.update_layout(barmode="stack", height=height, yaxis_title="kJ/kg (h measured from 0 K)",
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.15))
    return fig


# ------------------------------------------------------------- comparison mode
def comparison_profiles_figure(solA, solB, height=520):
    """Overlay of M, P/P0, T/T0 and entropy along x/L for two CD-nozzle cases."""
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=("Mach number", "P / P0", "T / T0", "s - s0 [J/(kg K)]"))
    for sol, name, col in [(solA, "Case A", "#1f77b4"), (solB, "Case B", "#d62728")]:
        xl = sol.x / sol.geom.L
        for k, (y, rr, cc) in enumerate([(sol.M, 1, 1), (sol.P / sol.P0, 1, 2), (sol.T / sol.T0, 2, 1), (sol.s, 2, 2)]):
            fig.add_trace(go.Scatter(x=xl, y=y, mode="lines", name=name, line=dict(color=col, width=3),
                                     showlegend=(k == 0)), row=rr, col=cc)
    fig.update_xaxes(title_text="x / L", row=2)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.1))
    return fig


# ------------------------------------------------------------- investigations
def _lines(df, x, y, color, title, ytitle, xtitle=None, height=360, log_y=False):
    fig = go.Figure()
    for key, d in df.groupby(color):
        fig.add_trace(go.Scatter(x=d[x], y=d[y], mode="lines", name=f"{color} = {key}", line=dict(width=3)))
    fig.update_layout(title=title, height=height, xaxis_title=xtitle or x, yaxis_title=ytitle,
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25))
    if log_y:
        fig.update_yaxes(type="log")
    return fig


def investigation_figures(key, df):
    """Return a list of figures for an investigation DataFrame."""
    if key.startswith("1"):
        return [_lines(df, "Pb/P0", "mdot [kg/s]", "Ae/At", "Mass flow: rises, then chokes", "kg/s"),
                _lines(df, "Pb/P0", "shock A/At", "Ae/At", "Normal-shock position inside the nozzle", "A_s / A_t"),
                _lines(df, "Pb/P0", "thrust [N]", "Ae/At", "Thrust vs back pressure", "N"),
                _lines(df, "Pb/P0", "P0 recovery", "Ae/At", "Stagnation-pressure recovery P0,exit / P0", "-")]
    if key.startswith("2"):
        figs = []
        for col, title in [("Ve [m/s]", "Exit velocity at the design point"), ("Isp [s]", "Specific impulse"),
                           ("thrust [N]", "Thrust (same P0 and throat)"), ("mdot [kg/s]", "Mass flow")]:
            d = df.sort_values(col)
            f = go.Figure(go.Bar(x=d["gas"], y=d[col], marker_color="#4c78a8", text=d[col].round(1), textposition="auto"))
            f.update_layout(title=title, height=340, yaxis_title=col, margin=dict(l=10, r=10, t=50, b=10))
            figs.append(f)
        return figs
    if key.startswith("3"):
        fig = go.Figure()
        dashes = {"P_choke/P0": "dot", "P_exit-shock/P0": "dash", "P_design/P0": "solid"}
        colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
        for i, (gname, d) in enumerate(df.groupby("gas", sort=False)):
            for col, dash in dashes.items():
                fig.add_trace(go.Scatter(x=d["Ae/At"], y=d[col], mode="lines", line=dict(dash=dash, width=3, color=colors[i % 4]),
                                         name=f"{gname}: {col}"))
        fig.update_layout(title="Regime map: critical back-pressure ratios", height=420, xaxis_title="Ae/At",
                          yaxis_title="Pb / P0", yaxis_type="log", margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=-0.3))
        return [fig, _lines(df, "Ae/At", "Me design", "gas", "Design exit Mach number", "Me")]
    if key.startswith("4"):
        return [_lines(df, "M1", "P02/P01", "gamma", "Stagnation-pressure ratio across a normal shock", "P02/P01"),
                _lines(df, "M1", "ds/R", "gamma", "Entropy rise across a normal shock", "Δs / R"),
                _lines(df, "M1", "M2", "gamma", "Downstream Mach number", "M2"),
                _lines(df, "M1", "T2/T1", "gamma", "Static temperature jump", "T2/T1")]
    if key.startswith("5"):
        return [_lines(df, "eta_N", "V2 [m/s]", "P2 [kPa]", "Exit velocity vs nozzle efficiency", "m/s"),
                _lines(df, "eta_N", "T2 [K]", "P2 [kPa]", "Exit temperature vs nozzle efficiency", "K"),
                _lines(df, "eta_N", "S_gen [W/K per kg/s]", "P2 [kPa]", "Entropy generation", "W/K per kg/s"),
                _lines(df, "eta_N", "X_dest [kW per kg/s]", "P2 [kPa]", "Exergy destroyed (T_surr·S_gen)", "kW per kg/s")]
    if key.startswith("7"):
        return [_lines(df, "T0 [K]", "c* [m/s]", "series", "Characteristic velocity c*", "m/s"),
                _lines(df, "T0 [K]", "Isp [s]", "series", "Specific impulse", "s"),
                _lines(df, "T0 [K]", "mdot [kg/s]", "series", "Mass flow", "kg/s"),
                _lines(df, "T0 [K]", "C_F", "series", "Thrust coefficient", "-")]
    if key.startswith("8"):
        return [_lines(df, "Ae/At", "C_F", "model", "Thrust coefficient vs area ratio", "C_F"),
                _lines(df, "Ae/At", "Isp [s]", "model", "Specific impulse vs area ratio", "s")]
    if key.startswith("6"):
        return [_lines(df, "T0 [K]", "mdot [kg/s]", "P0 [kPa]", "Mass flow vs T0 (∝ 1/√T0)", "kg/s"),
                _lines(df, "T0 [K]", "Ve [m/s]", "P0 [kPa]", "Exit velocity vs T0 (∝ √T0)", "m/s"),
                _lines(df, "T0 [K]", "thrust [N]", "P0 [kPa]", "Thrust vs T0 (independent of T0!)", "N"),
                _lines(df, "T0 [K]", "Isp [s]", "P0 [kPa]", "Specific impulse vs T0", "s")]
    return []



# ------------------------------------------------------------- blowdown
def blowdown_figure(res, t_now=None, height=620):
    """Time histories of a tank blowdown, with regime shading."""
    REG_COL = {"OVEREXPANDED": "rgba(253,208,162,0.35)", "DESIGN": "rgba(158,202,225,0.45)",
               "UNDEREXPANDED": "rgba(158,202,225,0.35)", "SHOCK_IN_NOZZLE": "rgba(252,187,161,0.5)",
               "SHOCK_AT_EXIT": "rgba(252,187,161,0.5)", "SUBSONIC": "rgba(199,233,192,0.5)",
               "CHOKED_SUBSONIC": "rgba(199,233,192,0.5)", "NO_FLOW": "rgba(200,200,200,0.4)"}
    fig = make_subplots(rows=3, cols=2, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Tank pressure P0 [kPa]", "Tank temperature T0 [K]", "Mass flow [kg/s]",
                                        "Thrust [N]", "Tank mass [kg]", "Normal-shock position x [cm]"))
    data = [(res.P0 / 1e3, 1, 1), (res.T0, 1, 2), (res.mdot, 2, 1), (res.thrust, 2, 2), (res.m, 3, 1),
            (res.x_shock * 100, 3, 2)]
    for y, r, c in data:
        fig.add_trace(go.Scatter(x=res.t, y=y, mode="lines", line=dict(width=3), showlegend=False), row=r, col=c)
    # regime bands
    start = 0
    for k in range(1, len(res.t) + 1):
        if k == len(res.t) or res.regime[k] != res.regime[start]:
            t0, t1 = res.t[start], res.t[min(k, len(res.t) - 1)]
            for r in (1, 2, 3):
                for c in (1, 2):
                    fig.add_vrect(x0=t0, x1=t1, fillcolor=REG_COL.get(res.regime[start], "white"), line_width=0,
                                  layer="below", row=r, col=c)
            start = k
    if t_now is not None:
        for r in (1, 2, 3):
            for c in (1, 2):
                fig.add_vline(x=t_now, line_dash="dot", line_color="black", row=r, col=c)
    fig.update_xaxes(title_text="time [s]", row=3)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10))
    return fig
