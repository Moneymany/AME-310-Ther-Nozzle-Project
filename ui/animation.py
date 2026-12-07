"""
animation.py
------------
Animated nozzle with moving gas particles (an HTML5 canvas embedded in Streamlit).

What the animation shows, and how it stays faithful to the solver:
  * Each particle is a parcel of gas carried at the LOCAL velocity V(x) from the
    thermodynamic solution (interpolated on a fine grid). Particles enter at the
    inlet at a constant rate, so each one stands for the same mass: they spread out
    where the gas speeds up and expands, and bunch up where it is slow and dense.
  * Particle color shows the local Mach number, temperature, pressure or velocity.
  * Real flow speeds are hundreds of m/s through a 30 cm nozzle, so time is shown
    in slow motion. One time scale applies to the whole nozzle, so the speed
    differences between regions are correct.
  * The normal shock, sonic throat, exit oblique shocks / expansion fans and the jet
    boundary are drawn from the computed shock position and wave angles.

Controls inside the animation: start/pause, reset, playback speed, color variable,
show/hide the background field, and a probe (hover) that reads out local properties.
No thermodynamics is computed here: the browser only interpolates solver output.
"""

import json
import numpy as np

from thermo import REGIME_LABELS
from thermo.performance import jet_state

N_GRID = 600
_trapz = getattr(np, "trapezoid", None) or np.trapz


def _clean(v):
    """Make values JSON-safe (no NaN/inf, plain Python types)."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if np.isfinite(f) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _ranges(arrs):
    M, T, P, V = arrs
    return {"M": [0.0, max(1.0, float(np.max(M)) * 1.02)],
            "T": [float(np.min(T)) * 0.98, float(np.max(T)) * 1.01 + 1e-9],
            "P": [float(np.min(P)) * 0.98 / 1e3, float(np.max(P)) * 1.01 / 1e3 + 1e-9],
            "V": [0.0, max(1.0, float(np.max(V)) * 1.02)]}


def data_from_cd_solution(sol, valve_open=True, box=None):
    """Package a Module-2 CD-nozzle solution for the animation (box: Reservoir / Chamber / Tank)."""
    info = getattr(sol, "info", {}) or {}
    if box is None:
        box = "Chamber" if "P_inj" in info else "Reservoir"
    L = sol.geom.L
    xs = np.linspace(0.0, L, N_GRID)
    look = lambda a: np.interp(xs, sol.x, a)
    r = sol.geom.radius(xs)
    M, T, P, V = look(sol.M), look(sol.T), look(sol.P), look(sol.V)

    flow = sol.regime != "NO_FLOW" and sol.mdot > 0
    e = sol.exit
    plume = {"type": "none"}
    jet = dict(e)
    if flow and sol.exit_flow:
        ef = sol.exit_flow
        jet = jet_state(sol)
        if ef["type"] == "oblique_shock" and not ef.get("detached"):
            plume = {"type": "oblique", "beta": ef["beta_deg"], "theta": ef["theta_deg"]}
        elif ef["type"] == "oblique_shock":
            plume = {"type": "mach_disk"}
        else:
            plume = {"type": "fan", "turning": ef["turning_deg"], "mu_e": ef["mu_e_deg"],
                     "mu_last": ef["mu_j_deg"] - ef["turning_deg"]}
    plume["jet"] = {k: jet[k] for k in ("M", "T", "P", "V")}

    transit = float(_trapz(1.0 / np.maximum(V, 1e-9), xs)) if flow else None
    rng = _ranges((np.append(M, jet["M"]), np.append(T, jet["T"]),
                   np.append(P, [jet["P"], sol.Pb]), np.append(V, jet["V"])))
    shock = None
    if sol.shock:
        shock = {"x": sol.shock["x"], "r": float(sol.geom.radius(sol.shock["x"])),
                 "M1": sol.shock["M1"], "M2": sol.shock["M2"]}
    return _clean({
        "mode": "cd", "L": L, "N": N_GRID, "r": r, "M": M, "T": T, "P": P, "V": V,
        "A_ratio": (r ** 2) * np.pi / sol.geom.A_throat,
        "throat_x": sol.geom.x_throat, "choked": bool(sol.choked), "flow": bool(flow),
        "valve_open": bool(valve_open), "shock": shock, "plume": plume,
        "exit": {k: e[k] for k in ("M", "T", "P", "V")}, "transit": transit, "ranges": rng,
        "regime": REGIME_LABELS[sol.regime], "regime_key": sol.regime,
        "labels": {"P0": info.get("P_inj", sol.P0), "T0": sol.T0, "Pb": sol.Pb, "gas": sol.gas.name, "box": box},
    })


def data_from_sssf(res, gas, profile, flow_on=True):
    """Package a Module-1 SSSF nozzle (endpoint states + illustrative path) for the animation."""
    L = profile["L"]
    xs = np.linspace(0.0, L, N_GRID)
    look = lambda a: np.interp(xs, profile["x"], a)
    r = look(profile["r"])
    M, T, P, V = look(profile["M"]), look(profile["T"]), look(profile["P"]), look(profile["V"])
    if not flow_on:
        V = np.zeros_like(V)
    ex = {"M": res.M2, "T": res.T2, "P": res.P2, "V": res.V2}
    transit = float(_trapz(1.0 / np.maximum(V, 1e-9), xs)) if flow_on else None
    it = int(np.argmin(r))
    return _clean({
        "mode": "sssf", "L": L, "N": N_GRID, "r": r, "M": M, "T": T, "P": P, "V": V,
        "A_ratio": r ** 2 / float(np.min(r)) ** 2,
        "throat_x": float(xs[it]), "choked": bool(np.max(M) >= 1.0 and 0 < it < N_GRID - 1),
        "flow": bool(flow_on), "valve_open": bool(flow_on), "shock": None,
        "plume": {"type": "none", "jet": ex}, "exit": ex, "transit": transit,
        "ranges": _ranges((M, T, P, V)),
        "regime": ("Supersonic exit (needs a throat)" if res.M2 > 1 else "Subsonic nozzle") if flow_on else "Flow off",
        "regime_key": "SSSF",
        "labels": {"P1": res.P1, "T1": res.T1, "V1": res.V1, "P2": res.P2, "T2": res.T2, "gas": gas.name},
    })


def animation_html(data, height=380):
    """Return the self-contained HTML/JS for the animation."""
    return _TEMPLATE.replace("__DATA__", json.dumps(data)).replace("__HEIGHT__", str(int(height)))


_TEMPLATE = r"""
<div id="wrap" style="font-family: 'Source Sans Pro', Arial, sans-serif; font-size: 14px; color:#222;">
  <div style="display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:6px;">
    <button id="play" style="padding:4px 12px; border-radius:6px; border:1px solid #999; background:#fff; cursor:pointer;">&#9208; Pause</button>
    <button id="reset" style="padding:4px 12px; border-radius:6px; border:1px solid #999; background:#fff; cursor:pointer;">&#10227; Reset</button>
    <label>Speed <input type="range" id="speed" min="0.1" max="4" step="0.1" value="1" style="vertical-align:middle;"></label>
    <span id="spv">1.0&times;</span>
    <label>Color by
      <select id="color">
        <option value="M">Mach number</option><option value="T">Temperature</option>
        <option value="P">Pressure</option><option value="V">Velocity</option>
      </select></label>
    <label><input type="checkbox" id="field" checked> Show field</label>
    <span id="note" style="color:#666;"></span>
  </div>
  <canvas id="cv" style="width:100%; border:1px solid #ddd; border-radius:8px; background:#fafafa;"></canvas>
</div>
<script>
const D = __DATA__;
const H = __HEIGHT__;
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const dpr = window.devicePixelRatio || 1;
const L = D.L, N = D.N, dxg = L / (N - 1);
const PL = 0.35 * L;                     // plume length drawn after the exit
const XEND = L + PL;
const re = D.r[N - 1];
const isCD = D.mode === 'cd';
const Xmin = isCD ? -0.16 * L : -0.03 * L, Xmax = XEND + 0.02 * L;
const rMax = Math.max(...D.r);
const Rres = isCD ? D.r[0] * 1.45 : rMax;
let W = 800, s = 1, ox = 0, cyc = 0, compact = false;

function resize() {
  W = cv.clientWidth || 800;
  compact = W < 900;
  cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const top = compact ? 46 : 34, bottom = 40;
  const Yext = 1.15 * Math.max(Rres, rMax, re * 1.6);
  s = Math.min((W - 20) / (Xmax - Xmin), (H - top - bottom) / (2 * Yext));
  ox = (W - s * (Xmax - Xmin)) / 2;
  cyc = top + (H - top - bottom) / 2;
}
const sx = x => ox + (x - Xmin) * s;
const sy = y => cyc - y * s;

function look(arr, x) {
  const t = Math.min(Math.max(x / dxg, 0), N - 1);
  const i = Math.min(Math.floor(t), N - 2), f = t - i;
  return arr[i] * (1 - f) + arr[i + 1] * f;
}

// ---- plume (after the exit plane) -------------------------------------------
const pl = D.plume, ex = D.exit, jet = pl.jet;
const rad = d => d * Math.PI / 180;
function rj(x) {                         // jet boundary radius
  const d = x - L;
  if (pl.type === 'oblique') return Math.max(re + d * Math.tan(-rad(pl.theta)), 0.15 * re);
  if (pl.type === 'fan') return re + d * Math.tan(rad(pl.turning));
  return re;
}
function lerpState(a, b, f) { return {M: a.M + (b.M - a.M) * f, T: a.T + (b.T - a.T) * f, P: a.P + (b.P - a.P) * f, V: a.V + (b.V - a.V) * f}; }
function plumeState(x, y) {
  const d = x - L, ay = Math.abs(y);
  if (pl.type === 'oblique') return d > (re - ay) / Math.tan(rad(pl.beta)) ? jet : ex;
  if (pl.type === 'mach_disk') return d > 0.1 * L ? jet : ex;
  if (pl.type === 'fan') {
    const phi = Math.atan2(re - ay, Math.max(d, 1e-12));
    const muE = rad(pl.mu_e), muL = rad(pl.mu_last);
    if (phi >= muE) return ex;
    if (phi <= muL) return jet;
    return lerpState(ex, jet, (muE - phi) / (muE - muL));
  }
  return ex;
}
function stateAt(x, y) {
  if (x <= L) return {M: look(D.M, x), T: look(D.T, x), P: look(D.P, x), V: look(D.V, x)};
  return plumeState(x, y);
}

// ---- colors (Turbo colormap, polynomial fit) --------------------------------
function turbo(t) {
  t = Math.min(Math.max(t, 0), 1);
  const r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  const g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  const b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  const c = v => Math.round(255 * Math.min(Math.max(v, 0), 1));
  return [c(r), c(g), c(b)];
}
const rgb = a => 'rgb(' + a[0] + ',' + a[1] + ',' + a[2] + ')';
function tint(a, w) { return rgb(a.map(v => Math.round(v + (255 - v) * w))); }  // blend toward white
let cvar = 'M';
const UNITS = {M: '', T: ' K', P: ' kPa', V: ' m/s'};
const NAMES = {M: 'Mach number', T: 'Temperature', P: 'Pressure', V: 'Velocity'};
function val(st) { return cvar === 'P' ? st.P / 1000 : st[cvar]; }
function colorArr(st) { const r = D.ranges[cvar]; return turbo((val(st) - r[0]) / (r[1] - r[0])); }
function colorOf(st) { return rgb(colorArr(st)); }

// ---- particles -----------------------------------------------------------------
const NP = 520;
let parts = [];
let tauX = [], tauC = [];
function buildTransit() {        // cumulative transit time along the centerline (for a steady initial fill)
  const n = 900; tauX = []; tauC = []; let c = 0, xp = 0;
  for (let k = 0; k < n; k++) {
    const x = XEND * k / (n - 1);
    if (k > 0) { const v = Math.max(stateAt(0.5 * (x + xp), 0).V, 1e-6); c += (x - xp) / v; }
    tauX.push(x); tauC.push(c); xp = x;
  }
}
function xFromTau(u) {
  const T = u * tauC[tauC.length - 1];
  let lo = 0, hi = tauC.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (tauC[m] < T) lo = m; else hi = m; }
  const f = (T - tauC[lo]) / Math.max(tauC[hi] - tauC[lo], 1e-30);
  return tauX[lo] + f * (tauX[hi] - tauX[lo]);
}
function newEta() { return (Math.random() * 2 - 1) * 0.94; }
function resetParticles() {
  parts = [];
  for (let k = 0; k < NP; k++) {
    const x = D.flow ? xFromTau(Math.random()) : Math.random() * L;
    parts.push({x: x, eta: newEta()});
  }
}
function yOf(p) { return p.eta * (p.x <= L ? look(D.r, p.x) : rj(p.x)); }

// ---- time scaling (slow motion) -------------------------------------------------
const slow = D.flow && D.transit ? D.transit / 3.0 : 0;   // real seconds per screen second at 1x
let speed = 1.0, running = true, last = null;
document.getElementById('note').textContent = D.flow
  ? 'Slow motion: 1 s on screen = ' + (slow * 1000).toPrecision(3) + ' ms of real flow (at 1×)'
  : '';

function step(dt) {
  if (!D.flow) return;
  const dtr = dt * slow * speed;
  for (const p of parts) {
    const st = stateAt(p.x, yOf(p));
    p.x += Math.max(st.V, 1e-3 * D.ranges.V[1]) * dtr;
    if (p.x > XEND) { p.x = 0; p.eta = newEta(); }
  }
}

// ---- drawing ---------------------------------------------------------------------
let mouse = null;
function fmt(v, d) { return (v === null || v === undefined) ? '-' : Number(v).toFixed(d); }
function label(text, x, y, color, align, bold) {
  ctx.font = (bold ? 'bold ' : '') + (compact ? '10.5px' : '12px') + ' Arial'; ctx.fillStyle = color || '#222';
  ctx.textAlign = align || 'left'; ctx.fillText(text, x, y);
}
function wallPath(sign) {
  ctx.beginPath();
  for (let k = 0; k < N; k += 3) { const x = k * dxg; const px = sx(x), py = sy(sign * D.r[k]); k ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
  ctx.lineTo(sx(L), sy(sign * re));
}
function draw() {
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#fafafa'; ctx.fillRect(0, 0, W, H);

  // exhaust / ambient chamber
  ctx.fillStyle = '#eef2f7'; ctx.fillRect(sx(L), 26, sx(Xmax) - sx(L), H - 60);
  if (isCD) label((compact ? 'Pb = ' : 'Exhaust  Pb = ') + fmt(D.labels.Pb / 1000, compact ? 0 : 1) + ' kPa', sx(L) + 4, H - 46, '#456');
  else label('Outlet 2:  P2 = ' + fmt(D.labels.P2 / 1000, 1) + ' kPa,  T2 = ' + fmt(D.labels.T2, 1) + ' K', sx(L) + 6, H - 46, '#456');

  // reservoir and supply valve
  if (isCD) {
    ctx.fillStyle = '#dfe5ec'; ctx.strokeStyle = '#333'; ctx.lineWidth = 3;
    ctx.fillRect(sx(Xmin), sy(Rres), sx(0) - sx(Xmin), 2 * Rres * s);
    ctx.strokeRect(sx(Xmin), sy(Rres), sx(0) - sx(Xmin), 2 * Rres * s);
    if (!compact) label(D.labels.box || 'Reservoir', sx(Xmin * 0.5), sy(0) - 18, '#333', 'center', true);
    label((compact ? '' : 'P0 = ') + fmt(D.labels.P0 / 1000, 0) + ' kPa', sx(Xmin * 0.5), sy(0) - 2, '#333', 'center');
    label((compact ? '' : 'T0 = ') + fmt(D.labels.T0, 0) + ' K', sx(Xmin * 0.5), sy(0) + 14, '#333', 'center');
    const vx = sx(Xmin * 0.5), vy = sy(-Rres) + 22;
    ctx.fillStyle = D.valve_open ? '#2ca02c' : '#d62728';
    ctx.beginPath(); ctx.moveTo(vx - 12, vy - 7); ctx.lineTo(vx + 12, vy + 7); ctx.lineTo(vx + 12, vy - 7); ctx.lineTo(vx - 12, vy + 7); ctx.closePath(); ctx.fill();
    label(compact ? (D.valve_open ? 'OPEN' : 'CLOSED') : 'valve ' + (D.valve_open ? 'OPEN' : 'CLOSED'), vx, vy + 22, D.valve_open ? '#2ca02c' : '#d62728', 'center', true);
  } else {
    label('Inlet 1:  P1 = ' + fmt(D.labels.P1 / 1000, 0) + ' kPa,  T1 = ' + fmt(D.labels.T1, 1) + ' K,  V1 = ' + fmt(D.labels.V1, 1) + ' m/s', sx(0), H - 46, '#456');
  }

  // background field inside the nozzle and in the jet
  if (document.getElementById('field').checked) {
    const cols = Math.max(80, Math.round((sx(L) - sx(0)) / 3));
    for (let k = 0; k < cols; k++) {
      const x0 = L * k / cols, x1 = L * (k + 1) / cols, r0 = look(D.r, 0.5 * (x0 + x1));
      ctx.fillStyle = tint(colorArr(stateAt(0.5 * (x0 + x1), 0)), 0.65);
      const px0 = Math.floor(sx(x0)), px1 = Math.ceil(sx(x1));
      ctx.fillRect(px0, sy(r0), px1 - px0, 2 * r0 * s);
    }
    if (D.flow) {
      const cj = 60, cm = 8;
      for (let k = 0; k < cj; k++) for (let m = -cm; m < cm; m++) {
        const x0 = L + PL * k / cj, x1 = L + PL * (k + 1) / cj, xm = 0.5 * (x0 + x1);
        const R = rj(xm), y0 = R * m / cm, y1 = R * (m + 1) / cm;
        ctx.fillStyle = tint(colorArr(stateAt(xm, 0.5 * (y0 + y1))), 0.72 + 0.26 * k / cj);
        const px0 = Math.floor(sx(x0)), px1 = Math.ceil(sx(x1)), py0 = Math.floor(sy(y1)), py1 = Math.ceil(sy(y0));
        ctx.fillRect(px0, py0, px1 - px0, py1 - py0);
      }
    }
  }

  // particles
  for (const p of parts) {
    const y = yOf(p), st = stateAt(p.x, y);
    ctx.globalAlpha = p.x > L ? Math.max(0.05, 1 - (p.x - L) / PL) : 1;
    ctx.fillStyle = D.flow ? colorOf(st) : '#999';
    ctx.beginPath(); ctx.arc(sx(p.x), sy(y), 2.4, 0, 2 * Math.PI); ctx.fill();
  }
  ctx.globalAlpha = 1;

  // walls
  ctx.strokeStyle = '#2b2b2b'; ctx.lineWidth = 4; ctx.lineJoin = 'round';
  wallPath(1); ctx.stroke(); wallPath(-1); ctx.stroke();

  // sonic throat
  if (D.flow && D.choked) {
    const rt = look(D.r, D.throat_x);
    ctx.setLineDash([4, 4]); ctx.strokeStyle = '#111'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(sx(D.throat_x), sy(rt)); ctx.lineTo(sx(D.throat_x), sy(-rt)); ctx.stroke(); ctx.setLineDash([]);
    label('M = 1', sx(D.throat_x), sy(rt) - 6, '#111', 'center');
  }
  // normal shock
  if (D.shock) {
    ctx.strokeStyle = '#d62728'; ctx.lineWidth = 5;
    ctx.beginPath(); ctx.moveTo(sx(D.shock.x), sy(D.shock.r)); ctx.lineTo(sx(D.shock.x), sy(-D.shock.r)); ctx.stroke();
    label((compact ? 'Shock ' : 'Normal shock  M ') + fmt(D.shock.M1, 2) + ' → ' + fmt(D.shock.M2, 2), sx(D.shock.x),
          compact ? sy(-D.shock.r) + 14 : sy(D.shock.r) - 8, '#d62728', 'center', true);
  }
  // exit waves
  if (D.flow) {
    ctx.lineWidth = 2;
    if (pl.type === 'oblique') {
      const b = rad(pl.beta), dx = re / Math.tan(b);
      ctx.strokeStyle = '#d62728'; ctx.lineWidth = 3;
      for (const sg of [1, -1]) { ctx.beginPath(); ctx.moveTo(sx(L), sy(sg * re)); ctx.lineTo(sx(L + Math.min(dx, PL)), sy(sg * (re - Math.min(dx, PL) * Math.tan(b)))); ctx.stroke(); }
      label('Oblique shocks  β = ' + fmt(pl.beta, 1) + '°', sx(L) + 8, sy(re) - 8, '#d62728', 'left', true);
    } else if (pl.type === 'mach_disk') {
      ctx.strokeStyle = '#d62728'; ctx.lineWidth = 5;
      ctx.beginPath(); ctx.moveTo(sx(L + 0.1 * L), sy(0.7 * re)); ctx.lineTo(sx(L + 0.1 * L), sy(-0.7 * re)); ctx.stroke();
      label('Mach disk', sx(L + 0.1 * L), sy(0.7 * re) - 8, '#d62728', 'center', true);
    } else if (pl.type === 'fan') {
      ctx.strokeStyle = '#1f77b4'; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5;
      for (let k = 0; k < 5; k++) {
        const mu = rad(pl.mu_e + (pl.mu_last - pl.mu_e) * k / 4);
        const len = Math.min(PL, re / Math.max(Math.sin(mu), 1e-6));
        for (const sg of [1, -1]) { ctx.beginPath(); ctx.moveTo(sx(L), sy(sg * re)); ctx.lineTo(sx(L + len * Math.cos(mu)), sy(sg * (re - len * Math.sin(mu)))); ctx.stroke(); }
      }
      ctx.setLineDash([]);
      label('Expansion fans  turn ' + fmt(pl.turning, 1) + '°', sx(L) + 8, sy(rj(L + PL)) - 8, '#1f77b4', 'left', true);
    }
    // jet boundary
    if (isCD && pl.type !== 'none') {
      ctx.strokeStyle = '#888'; ctx.lineWidth = 1.5;
      for (const sg of [1, -1]) { ctx.beginPath(); ctx.moveTo(sx(L), sy(sg * re)); ctx.lineTo(sx(L + 0.7 * PL), sy(sg * rj(L + 0.7 * PL))); ctx.stroke(); }
    }
  } else {
    ctx.font = 'bold 18px Arial'; ctx.fillStyle = '#d62728'; ctx.textAlign = 'center';
    ctx.fillText(isCD ? 'No flow: open the supply valve and lower Pb below P0' : 'Flow off', sx(L / 2), cyc + 6);
  }

  // header: regime and exit readout
  label(D.regime, 8, 16, '#222', 'left', true);
  if (D.flow) label('Exit:  M = ' + fmt(D.exit.M, 3) + ',  V = ' + fmt(D.exit.V, 0) + ' m/s,  P = ' + fmt(D.exit.P / 1000, 1) + ' kPa,  T = ' + fmt(D.exit.T, 0) + ' K',
                   compact ? 8 : W - 8, compact ? 32 : 16, '#222', compact ? 'left' : 'right');

  // colorbar
  const r = D.ranges[cvar], cbw = 180, cbx = W - cbw - 12, cby = H - 22;
  for (let k = 0; k < cbw; k++) { ctx.fillStyle = rgb(turbo(k / (cbw - 1))); ctx.fillRect(cbx + k, cby, 1, 10); }
  label(fmt(r[0], cvar === 'M' ? 2 : 0) + UNITS[cvar], cbx - 4, cby + 9, '#333', 'right');
  label(fmt(r[1], cvar === 'M' ? 2 : 0) + UNITS[cvar], cbx + cbw, cby - 3, '#333', 'right');
  label(NAMES[cvar], cbx, cby - 3, '#333', 'left');
  if (!compact) label('Particle color = local ' + NAMES[cvar].toLowerCase() + '. Hover over the nozzle for a probe reading.', 8, H - 10, '#666');

  // probe
  if (mouse && mouse.x >= 0 && mouse.x <= L) {
    const st = stateAt(mouse.x, 0), rr = look(D.r, mouse.x);
    ctx.strokeStyle = 'rgba(0,0,0,0.5)'; ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(sx(mouse.x), sy(rr) - 4); ctx.lineTo(sx(mouse.x), sy(-rr) + 4); ctx.stroke(); ctx.setLineDash([]);
    const lines = ['x = ' + fmt(mouse.x * 100, 1) + ' cm   A/A* = ' + fmt(look(D.A_ratio, mouse.x), 3),
                   'M = ' + fmt(st.M, 3) + '   V = ' + fmt(st.V, 1) + ' m/s',
                   'P = ' + fmt(st.P / 1000, 2) + ' kPa   T = ' + fmt(st.T, 1) + ' K'];
    const bx = Math.min(sx(mouse.x) + 10, W - 230), by = Math.max(sy(rr) - 70, 28);
    ctx.fillStyle = 'rgba(255,255,255,0.93)'; ctx.strokeStyle = '#999';
    ctx.fillRect(bx, by, 222, 56); ctx.strokeRect(bx, by, 222, 56);
    lines.forEach((t, i) => label(t, bx + 8, by + 17 + 16 * i, '#111'));
  }
}

function frame(ts) {
  if (last === null) last = ts;
  const dt = Math.min((ts - last) / 1000, 0.05); last = ts;
  if (running) step(dt);
  draw();
  requestAnimationFrame(frame);
}

// ---- controls --------------------------------------------------------------------
const playBtn = document.getElementById('play');
playBtn.onclick = () => { running = !running; playBtn.innerHTML = running ? '&#9208; Pause' : '&#9654; Start'; };
document.getElementById('reset').onclick = () => { resetParticles(); };
document.getElementById('speed').oninput = e => { speed = parseFloat(e.target.value); document.getElementById('spv').textContent = speed.toFixed(1) + '×'; };
document.getElementById('color').onchange = e => { cvar = e.target.value; };
cv.addEventListener('mousemove', e => { const b = cv.getBoundingClientRect(); mouse = {x: (e.clientX - b.left - ox) / s + Xmin}; });
cv.addEventListener('mouseleave', () => { mouse = null; });
window.addEventListener('resize', resize);

resize(); buildTransit(); resetParticles();
requestAnimationFrame(frame);
</script>
"""
