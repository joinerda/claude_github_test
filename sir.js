"use strict";

/* ------------------------------------------------------------------ *
 * SIR model
 *   dS/dt = -beta * S * I / N
 *   dI/dt =  beta * S * I / N - gamma * I
 *   dR/dt =  gamma * I
 * Integrated with classic 4th-order Runge-Kutta (RK4).
 * ------------------------------------------------------------------ */

const COLORS = {
  S: "#4f9dff",
  I: "#ff5d6c",
  R: "#35c98a",
  grid: "#2c355a",
  axis: "#5a6690",
  text: "#9aa4c2",
};

/** One RK4 integration step for the SIR system. Returns [S, I, R]. */
function rk4Step(state, beta, gamma, N, dt) {
  const deriv = ([S, I]) => {
    const infection = (beta * S * I) / N;
    const recovery = gamma * I;
    return [-infection, infection - recovery, recovery];
  };

  const add = (a, b, scale) => a.map((v, i) => v + b[i] * scale);

  const k1 = deriv(state);
  const k2 = deriv(add(state, k1, dt / 2));
  const k3 = deriv(add(state, k2, dt / 2));
  const k4 = deriv(add(state, k3, dt));

  return state.map(
    (v, i) => v + (dt / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])
  );
}

/**
 * Run the full simulation.
 * @returns {{t:number[], S:number[], I:number[], R:number[]}}
 */
function simulate({ beta, gamma, N, I0, R0init, days }) {
  const dt = 0.5; // days per step; RK4 keeps this accurate and cheap
  const steps = Math.round(days / dt);

  const S0 = Math.max(0, N - I0 - R0init);
  let state = [S0, I0, R0init];

  const out = { t: [0], S: [S0], I: [I0], R: [R0init] };

  for (let i = 1; i <= steps; i++) {
    state = rk4Step(state, beta, gamma, N, dt);
    // Guard against tiny negative excursions from rounding.
    state = state.map((v) => (v < 0 ? 0 : v));
    out.t.push(i * dt);
    out.S.push(state[0]);
    out.I.push(state[1]);
    out.R.push(state[2]);
  }
  return out;
}

/* ------------------------------- Chart ---------------------------- */

class SIRChart {
  constructor(canvas, tooltip) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.tooltip = tooltip;
    this.data = null;
    this.N = 1;
    this.pad = { top: 20, right: 20, bottom: 44, left: 70 };

    canvas.addEventListener("mousemove", (e) => this._onMove(e));
    canvas.addEventListener("mouseleave", () => this._hideTooltip());
  }

  get plot() {
    const { width, height } = this.canvas;
    const p = this.pad;
    return {
      x: p.left,
      y: p.top,
      w: width - p.left - p.right,
      h: height - p.top - p.bottom,
    };
  }

  render(data, N) {
    this.data = data;
    this.N = N;
    const ctx = this.ctx;
    const { width, height } = this.canvas;
    ctx.clearRect(0, 0, width, height);

    const pl = this.plot;
    const maxT = data.t[data.t.length - 1] || 1;
    const yMax = N;

    this._xToPx = (t) => pl.x + (t / maxT) * pl.w;
    this._yToPx = (v) => pl.y + pl.h - (v / yMax) * pl.h;

    this._drawGrid(maxT, yMax);
    this._drawSeries(data.t, data.S, COLORS.S);
    this._drawSeries(data.t, data.R, COLORS.R);
    this._drawSeries(data.t, data.I, COLORS.I);
  }

  _drawGrid(maxT, yMax) {
    const ctx = this.ctx;
    const pl = this.plot;
    ctx.font = "12px -apple-system, Segoe UI, Roboto, sans-serif";
    ctx.fillStyle = COLORS.text;
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;

    // Horizontal grid + y labels
    const yTicks = 5;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= yTicks; i++) {
      const val = (yMax / yTicks) * i;
      const y = this._yToPx(val);
      ctx.beginPath();
      ctx.moveTo(pl.x, y);
      ctx.lineTo(pl.x + pl.w, y);
      ctx.stroke();
      ctx.fillText(formatCompact(val), pl.x - 10, y);
    }

    // Vertical grid + x labels
    const xTicks = 8;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= xTicks; i++) {
      const t = (maxT / xTicks) * i;
      const x = this._xToPx(t);
      ctx.beginPath();
      ctx.moveTo(x, pl.y);
      ctx.lineTo(x, pl.y + pl.h);
      ctx.stroke();
      ctx.fillText(Math.round(t).toString(), x, pl.y + pl.h + 8);
    }

    // Axis titles
    ctx.fillStyle = COLORS.axis;
    ctx.textAlign = "center";
    ctx.fillText("Time (days)", pl.x + pl.w / 2, pl.y + pl.h + 26);
    ctx.save();
    ctx.translate(16, pl.y + pl.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("People", 0, 0);
    ctx.restore();
  }

  _drawSeries(ts, vals, color) {
    const ctx = this.ctx;
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.lineJoin = "round";
    for (let i = 0; i < ts.length; i++) {
      const x = this._xToPx(ts[i]);
      const y = this._yToPx(vals[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  _onMove(e) {
    if (!this.data) return;
    const rect = this.canvas.getBoundingClientRect();
    const scaleX = this.canvas.width / rect.width;
    const px = (e.clientX - rect.left) * scaleX;
    const pl = this.plot;
    if (px < pl.x || px > pl.x + pl.w) {
      this._hideTooltip();
      return;
    }
    const maxT = this.data.t[this.data.t.length - 1] || 1;
    const t = ((px - pl.x) / pl.w) * maxT;
    // nearest sample index
    const dt = this.data.t[1] - this.data.t[0] || 1;
    let idx = Math.round(t / dt);
    idx = Math.max(0, Math.min(this.data.t.length - 1, idx));

    const d = this.data;
    const scaleY = this.canvas.height / rect.height;
    const tipX = this._xToPx(d.t[idx]) / scaleX;
    const tipY = this._yToPx(Math.max(d.S[idx], d.I[idx], d.R[idx])) / scaleY;

    this.tooltip.hidden = false;
    this.tooltip.style.left = `${tipX}px`;
    this.tooltip.style.top = `${tipY}px`;
    this.tooltip.innerHTML =
      `<div class="tt-day">Day ${Math.round(d.t[idx])}</div>` +
      this._row(COLORS.S, "S", d.S[idx]) +
      this._row(COLORS.I, "I", d.I[idx]) +
      this._row(COLORS.R, "R", d.R[idx]);
  }

  _row(color, label, value) {
    return (
      `<div class="tt-row"><span class="swatch" style="background:${color}"></span>` +
      `${label}: ${Math.round(value).toLocaleString()}</div>`
    );
  }

  _hideTooltip() {
    this.tooltip.hidden = true;
  }
}

/* ------------------------------ Helpers --------------------------- */

function formatCompact(n) {
  if (n >= 1000000) return (n / 1000000).toFixed(n % 1000000 === 0 ? 0 : 1) + "M";
  if (n >= 1000) return (n / 1000).toFixed(n % 1000 === 0 ? 0 : 1) + "k";
  return Math.round(n).toString();
}

/* ------------------------------- App ------------------------------ */

const DEFAULTS = {
  beta: 0.3,
  gamma: 0.1,
  population: 1000,
  initialInfected: 1,
  initialRemoved: 0,
  days: 160,
};

const inputs = {};
["beta", "gamma", "population", "initialInfected", "initialRemoved", "days"].forEach(
  (id) => (inputs[id] = document.getElementById(id))
);

const chart = new SIRChart(
  document.getElementById("chart"),
  document.getElementById("tooltip")
);

function updateSliderFill(el) {
  const min = parseFloat(el.min);
  const max = parseFloat(el.max);
  const pct = ((parseFloat(el.value) - min) / (max - min)) * 100;
  el.style.setProperty("--fill", pct + "%");
}

function readParams() {
  const N = parseInt(inputs.population.value, 10);
  return {
    beta: parseFloat(inputs.beta.value),
    gamma: parseFloat(inputs.gamma.value),
    N,
    I0: parseInt(inputs.initialInfected.value, 10),
    R0init: parseInt(inputs.initialRemoved.value, 10),
    days: parseInt(inputs.days.value, 10),
  };
}

function refresh() {
  const p = readParams();

  // Keep initial compartments consistent with population.
  if (inputs.initialInfected.max != p.N) inputs.initialInfected.max = p.N;
  if (inputs.initialRemoved.max != p.N) inputs.initialRemoved.max = p.N;

  // Update readouts
  document.getElementById("beta-val").textContent = p.beta.toFixed(2);
  document.getElementById("gamma-val").textContent = p.gamma.toFixed(2);
  document.getElementById("population-val").textContent = p.N.toLocaleString();
  document.getElementById("initialInfected-val").textContent = p.I0.toLocaleString();
  document.getElementById("initialRemoved-val").textContent = p.R0init.toLocaleString();
  document.getElementById("days-val").textContent = p.days.toString();

  // Derived quantities
  const r0 = p.beta / p.gamma;
  document.getElementById("r0").textContent = r0.toFixed(2);
  document.getElementById("infPeriod").textContent = (1 / p.gamma).toFixed(1) + " days";

  Object.values(inputs).forEach(updateSliderFill);

  // Simulate + draw
  const data = simulate(p);
  chart.render(data, p.N);

  // Summary stats
  let peakI = -1;
  let peakIdx = 0;
  for (let i = 0; i < data.I.length; i++) {
    if (data.I[i] > peakI) {
      peakI = data.I[i];
      peakIdx = i;
    }
  }
  const finalR = data.R[data.R.length - 1];
  const totalInfected = finalR - p.R0init; // ever-infected during outbreak
  const attackRate = (totalInfected / p.N) * 100;

  document.getElementById("peakInfected").textContent = Math.round(peakI).toLocaleString();
  document.getElementById("peakDay").textContent = "Day " + Math.round(data.t[peakIdx]);
  document.getElementById("totalInfected").textContent = Math.round(totalInfected).toLocaleString();
  document.getElementById("attackRate").textContent = attackRate.toFixed(1) + "%";
}

// Wire up events
Object.values(inputs).forEach((el) =>
  el.addEventListener("input", refresh)
);

document.getElementById("reset").addEventListener("click", () => {
  inputs.beta.value = DEFAULTS.beta;
  inputs.gamma.value = DEFAULTS.gamma;
  inputs.population.value = DEFAULTS.population;
  inputs.initialInfected.max = DEFAULTS.population;
  inputs.initialRemoved.max = DEFAULTS.population;
  inputs.initialInfected.value = DEFAULTS.initialInfected;
  inputs.initialRemoved.value = DEFAULTS.initialRemoved;
  inputs.days.value = DEFAULTS.days;
  refresh();
});

// Redraw on resize so the canvas coordinate mapping stays crisp.
window.addEventListener("resize", () => refresh());

refresh();
