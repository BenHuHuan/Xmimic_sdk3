"""Zero-dependency real-time web telemetry cockpit for Tiangong 3 (Xmimic_sdk3).

SAFETY GUARANTEE:
  Strictly READ-ONLY HTTP server (GET endpoints only, ZERO motor/control actions).
  Uses Python stdlib `http.server` + Server-Sent Events (`/api/stream`) with an
  embedded offline dark-mode HTML5 Canvas UI — zero Node.js, Flask, or CDN deps.

Open in any browser (e.g., over wired Ethernet `http://192.168.41.1:8766` or
locally `http://127.0.0.1:8766`).
"""

from __future__ import annotations

import json
import math
import socket
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional


def _json_clean(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    return obj


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tiangong 3 Telemetry Cockpit (Read-Only)</title>
<style>
  :root {
    --bg: #0b0f17;
    --card: #121826;
    --card2: #172033;
    --border: #243047;
    --text: #e6edf7;
    --muted: #8ea0be;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
    --cyan: #38bdf8;
    --violet: #a78bfa;
    --pink: #f472b6;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 12px 16px 24px;
    background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 10px 14px; background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; margin-bottom: 12px;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--err); box-shadow: 0 0 8px var(--err); }
  .dot.live { background: var(--ok); box-shadow: 0 0 8px var(--ok); }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .pill {
    padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: var(--card2); border: 1px solid var(--border); color: var(--text);
  }
  .pill.ok { border-color: #166534; background: #052e16; color: #86efac; }
  .pill.warn { border-color: #92400e; background: #451a03; color: #fcd34d; }
  .pill.err { border-color: #991b1b; background: #450a0a; color: #fca5a5; }
  .pill.info { border-color: #075985; background: #082f49; color: #7dd3fc; }
  .btn {
    cursor: pointer; padding: 4px 10px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--card2); color: var(--text); font-size: 12px; text-decoration: none;
  }
  .btn:hover { border-color: var(--cyan); color: #fff; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 12px; }
  .grid-2 { display: grid; grid-template-columns: 1.55fr 1fr; gap: 12px; margin-bottom: 12px; }
  .grid-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  @media (max-width: 1200px) {
    .grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .grid-2, .grid-3 { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; overflow: hidden;
  }
  .card h3 {
    margin: 0 0 8px; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--muted); display: flex; justify-content: space-between; align-items: center;
  }
  .kpi { font-size: 22px; font-weight: 700; line-height: 1.15; }
  .sub { font-size: 11px; color: var(--muted); margin-top: 3px; }
  canvas { width: 100%; display: block; border-radius: 6px; background: #090d14; }
  .tabs { display: flex; gap: 5px; flex-wrap: wrap; }
  .tab {
    cursor: pointer; padding: 2px 8px; border-radius: 5px; font-size: 11px;
    background: var(--card2); border: 1px solid var(--border); color: var(--muted);
  }
  .tab.active { background: #0c4a6e; border-color: var(--cyan); color: #fff; }
  .table-wrap { max-height: 430px; overflow-y: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 4px 6px; text-align: right; border-bottom: 1px solid #1b2436; white-space: nowrap; }
  th { position: sticky; top: 0; background: var(--card); color: var(--muted); font-weight: 600; z-index: 1; }
  td:nth-child(1), th:nth-child(1), td:nth-child(2), th:nth-child(2), td:nth-child(3), th:nth-child(3) { text-align: left; }
  tr.mrow { cursor: pointer; }
  tr.mrow:hover { background: #192338; }
  tr.mrow.selected { background: #10324d; }
  .bar-bg { display: inline-block; width: 44px; height: 6px; background: #1d283d; border-radius: 3px; vertical-align: middle; margin-left: 4px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--cyan); }
  .bar-fill.curr { background: var(--violet); }
  .c-ok { color: #86efac; }
  .c-warn { color: #fcd34d; }
  .c-err { color: #fca5a5; font-weight: 700; }
  .flex-row { display: flex; gap: 10px; align-items: center; }
  .sbus-box { display: flex; gap: 12px; align-items: center; justify-content: space-around; flex-wrap: wrap; }
</style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <span id="liveDot" class="dot"></span>
      <span>Tiangong 3 Telemetry Cockpit</span>
      <span id="modePill" class="pill info">READ-ONLY</span>
      <span id="fsmPill" class="pill">FSM: --</span>
    </div>
    <div class="pills">
      <span id="powerPill" class="pill">PWR: --</span>
      <span id="estopPill" class="pill">E-STOP: --</span>
      <span id="batPill" class="pill">BAT: --</span>
      <span id="errPill" class="pill ok">ERR: 0</span>
      <span id="syncPill" class="pill mono">FRAMES: 0</span>
      <button id="pauseBtn" class="btn">Pause</button>
      <a class="btn" href="/api/download/csv" target="_blank">CSV</a>
      <a class="btn" href="/api/download/meta" target="_blank">Meta JSON</a>
    </div>
  </div>

  <div class="grid-4">
    <div class="card">
      <h3><span>IMU Attitude &amp; Tilt</span><span id="imuHz" class="mono">-- Hz</span></h3>
      <div id="imuKpi" class="kpi mono">--°</div>
      <div id="imuSub" class="sub mono">R:-- P:-- Y:-- | |a|=--</div>
    </div>
    <div class="card">
      <h3><span>Parallel → Serial Ankle</span><span id="ankleBe" class="mono">--</span></h3>
      <div id="ankleKpi" class="kpi mono">L:-- / R:--</div>
      <div id="ankleSub" class="sub mono">Roll L:-- R:--</div>
    </div>
    <div class="card">
      <h3><span>Peak Load &amp; Thermal</span><span id="cpuTemp" class="mono">x86 --°C</span></h3>
      <div id="loadKpi" class="kpi mono">-- RPM / -- A</div>
      <div id="loadSub" class="sub mono">Max Motor --°C | MOS --°C</div>
    </div>
    <div class="card">
      <h3><span>Power &amp; SLAM Pose</span><span id="odomSrc" class="mono">--</span></h3>
      <div id="pwrKpi" class="kpi mono">-- V / --%</div>
      <div id="odomSub" class="sub mono">XYZ: --, --, -- m</div>
    </div>
  </div>

  <div class="grid-3">
    <div class="card">
      <h3><span>IMU Roll / Pitch / Tilt (deg)</span><span class="mono" style="color:var(--cyan)">R · P · Tilt</span></h3>
      <canvas id="cvImu" height="145"></canvas>
    </div>
    <div class="card">
      <h3>
        <span id="selMotorTitle">Selected Motor: #54 l_knee</span>
        <span class="mono" style="color:var(--violet)">Pos · RPM · Curr</span>
      </h3>
      <canvas id="cvMotor" height="145"></canvas>
    </div>
    <div class="card">
      <h3><span>SLAM 2D Trail (m) &amp; Sync Skew (ms)</span><span id="skewBadge" class="mono">leg:-- imu:--</span></h3>
      <canvas id="cvOdom" height="145"></canvas>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h3>
        <span>31 Motors Live Kinematics &amp; Thermals (Click row to plot)</span>
        <div class="tabs" id="grpTabs">
          <span class="tab active" data-grp="all">ALL</span>
          <span class="tab" data-grp="leg">Legs</span>
          <span class="tab" data-grp="waist">Waist</span>
          <span class="tab" data-grp="arm">Arms</span>
          <span class="tab" data-grp="head">Head</span>
        </div>
      </h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>ID</th><th>Joint</th><th>Grp</th>
              <th>Pos(rad)</th><th>Pos(deg)</th><th>Vel(r/s)</th>
              <th>RPM</th><th>Curr(A)</th><th>Temp</th><th>MOS</th><th>Err</th>
            </tr>
          </thead>
          <tbody id="motorBody" class="mono"></tbody>
        </table>
      </div>
    </div>

    <div style="display:flex; flex-direction:column; gap:12px;">
      <div class="card">
        <h3><span>ROS 2 Topic Rates &amp; Hardware Timestamp Sync</span><span id="topicCnt" class="mono">--</span></h3>
        <div class="table-wrap" style="max-height:220px;">
          <table>
            <thead>
              <tr><th>Topic</th><th>Hz</th><th>Age(ms)</th><th>QoS</th><th>Count</th></tr>
            </thead>
            <tbody id="topicBody" class="mono"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h3><span>Power Board Branches &amp; SBUS Remote</span><span id="pbVer" class="mono">--</span></h3>
        <div id="pbDetails" class="mono sub" style="margin-bottom:8px; color:var(--text);">Waiting for power/sbus...</div>
        <div class="sbus-box">
          <canvas id="cvSbusL" width="96" height="96" style="width:96px;height:96px;"></canvas>
          <div id="sbusBtns" class="mono" style="font-size:11px; line-height:1.5;"></div>
          <canvas id="cvSbusR" width="96" height="96" style="width:96px;height:96px;"></canvas>
        </div>
      </div>
    </div>
  </div>

<script>
let paused = false;
let activeGrp = 'all';
let selectedSlot = 3; // default slot 3 = ID 54 l_knee
let latestSnap = null;
let historyPts = [];

document.getElementById('pauseBtn').onclick = () => {
  paused = !paused;
  document.getElementById('pauseBtn').textContent = paused ? 'Resume' : 'Pause';
};
document.querySelectorAll('#grpTabs .tab').forEach(el => {
  el.onclick = () => {
    document.querySelectorAll('#grpTabs .tab').forEach(t => t.classList.remove('active'));
    el.classList.add('active');
    activeGrp = el.dataset.grp;
    if (latestSnap) renderMotors(latestSnap);
  };
});

function fmt(v, d=2) { return (v === null || v === undefined || Number.isNaN(v)) ? '--' : Number(v).toFixed(d); }
function tempCls(t) {
  if (t === null || t === undefined) return '';
  if (t >= 75) return 'c-err';
  if (t >= 55) return 'c-warn';
  return 'c-ok';
}

function drawLines(canvasId, seriesList, yLabel) {
  const cv = document.getElementById(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 320, h = cv.height;
  if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.fillStyle = '#090d14';
  ctx.fillRect(0, 0, w, h);

  let vmin = Infinity, vmax = -Infinity;
  for (const s of seriesList) {
    for (const v of s.vals) {
      if (v !== null && v !== undefined && Number.isFinite(v)) {
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
      }
    }
  }
  if (!Number.isFinite(vmin)) { vmin = -1; vmax = 1; }
  if (Math.abs(vmax - vmin) < 1e-4) { vmin -= 1; vmax += 1; }
  const pad = (vmax - vmin) * 0.12;
  vmin -= pad; vmax += pad;

  // grid
  ctx.strokeStyle = '#1b2436'; ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = 10 + (h - 24) * (i / 3);
    ctx.beginPath(); ctx.moveTo(38, y); ctx.lineTo(w - 8, y); ctx.stroke();
    const val = vmax - (vmax - vmin) * (i / 3);
    ctx.fillStyle = '#64748b'; ctx.font = '10px monospace';
    ctx.fillText(val.toFixed(1), 3, y + 3);
  }

  for (const s of seriesList) {
    const n = s.vals.length;
    if (n < 2) continue;
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.6;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < n; i++) {
      const v = s.vals[i];
      if (v === null || v === undefined || !Number.isFinite(v)) { started = false; continue; }
      const x = 38 + (w - 46) * (i / Math.max(n - 1, 1));
      const y = 10 + (h - 24) * (1 - (v - vmin) / (vmax - vmin));
      if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
    }
    ctx.stroke();
  }

  // legend
  let lx = 44;
  ctx.font = '10px monospace';
  for (const s of seriesList) {
    const last = s.vals.length ? s.vals[s.vals.length - 1] : null;
    ctx.fillStyle = s.color;
    const txt = `${s.name}:${fmt(last, 2)}`;
    ctx.fillText(txt, lx, h - 4);
    lx += txt.length * 6.4 + 12;
  }
  ctx.restore();
}

function drawOdom(pts) {
  const cv = document.getElementById('cvOdom');
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 320, h = cv.height;
  if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext('2d');
  ctx.save(); ctx.scale(dpr, dpr);
  ctx.fillStyle = '#090d14'; ctx.fillRect(0, 0, w, h);

  const xy = pts.map(p => p.odom).filter(o => o && Number.isFinite(o[0]) && Number.isFinite(o[1]));
  if (xy.length === 0) {
    ctx.fillStyle = '#64748b'; ctx.font = '11px monospace';
    ctx.fillText('No SLAM odometry yet', 12, h / 2);
    ctx.restore(); return;
  }
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const o of xy) {
    if (o[0] < xmin) xmin = o[0]; if (o[0] > xmax) xmax = o[0];
    if (o[1] < ymin) ymin = o[1]; if (o[1] > ymax) ymax = o[1];
  }
  const cx = (xmin + xmax) / 2, cy = (ymin + ymax) / 2;
  const span = Math.max(0.5, xmax - xmin, ymax - ymin) * 1.3;
  const scale = Math.min(w - 30, h - 26) / span;

  ctx.strokeStyle = '#1b2436'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(w / 2, 8); ctx.lineTo(w / 2, h - 8); ctx.moveTo(8, h / 2); ctx.lineTo(w - 8, h / 2); ctx.stroke();

  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2;
  ctx.beginPath();
  xy.forEach((o, i) => {
    const px = w / 2 + (o[0] - cx) * scale;
    const py = h / 2 - (o[1] - cy) * scale;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();

  const last = xy[xy.length - 1];
  const lx = w / 2 + (last[0] - cx) * scale, ly = h / 2 - (last[1] - cy) * scale;
  ctx.fillStyle = '#22c55e'; ctx.beginPath(); ctx.arc(lx, ly, 4.5, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#94a3b8'; ctx.font = '10px monospace';
  ctx.fillText(`X:${fmt(last[0],3)} Y:${fmt(last[1],3)} Z:${fmt(last[2],3)} (span ${span.toFixed(2)}m)`, 8, h - 5);
  ctx.restore();
}

function drawStick(canvasId, x, y, label) {
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext('2d');
  const w = cv.width, h = cv.height, r = w * 0.42;
  ctx.fillStyle = '#090d14'; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = '#2b3952'; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(w/2, h/2, r, 0, Math.PI*2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(w/2-r, h/2); ctx.lineTo(w/2+r, h/2); ctx.moveTo(w/2, h/2-r); ctx.lineTo(w/2, h/2+r); ctx.stroke();
  const sx = Math.max(-1, Math.min(1, x || 0)), sy = Math.max(-1, Math.min(1, y || 0));
  ctx.fillStyle = '#38bdf8'; ctx.beginPath(); ctx.arc(w/2 + sx*r*0.85, h/2 - sy*r*0.85, 5, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = '#94a3b8'; ctx.font = '10px monospace'; ctx.fillText(label, 4, 11);
}

function renderMotors(snap) {
  const tbody = document.getElementById('motorBody');
  const motors = snap.motors || [];
  let html = '';
  motors.forEach((m, slotIdx) => {
    const g = m.group || '';
    if (activeGrp === 'leg' && !g.includes('leg')) return;
    if (activeGrp === 'waist' && g !== 'waist') return;
    if (activeGrp === 'arm' && !g.includes('arm')) return;
    if (activeGrp === 'head' && g !== 'head') return;
    const rpmPct = Math.min(100, Math.abs(m.rpm || 0) / 60 * 100);
    const curPct = Math.min(100, Math.abs(m.current_a || 0) / 25 * 100);
    const selCls = (slotIdx === selectedSlot) ? 'selected' : '';
    const errCls = m.error ? 'c-err' : 'c-ok';
    html += `<tr class="mrow ${selCls}" data-slot="${slotIdx}" data-id="${m.id}" data-name="${m.name}">
      <td>${m.id}</td><td>${m.name}</td><td style="color:var(--muted)">${g}</td>
      <td>${fmt(m.pos_rad,4)}</td><td>${fmt(m.pos_deg,2)}</td><td>${fmt(m.vel_rad_s,4)}</td>
      <td>${fmt(m.rpm,2)}<span class="bar-bg"><span class="bar-fill" style="width:${rpmPct}%"></span></span></td>
      <td>${fmt(m.current_a,2)}<span class="bar-bg"><span class="bar-fill curr" style="width:${curPct}%"></span></span></td>
      <td class="${tempCls(m.temp_c)}">${fmt(m.temp_c,1)}</td>
      <td class="${tempCls(m.mos_temp_c)}">${fmt(m.mos_temp_c,1)}</td>
      <td class="${errCls}">${m.error}</td>
    </tr>`;
  });
  tbody.innerHTML = html;
  tbody.querySelectorAll('tr.mrow').forEach(tr => {
    tr.onclick = () => {
      selectedSlot = Number(tr.dataset.slot);
      document.getElementById('selMotorTitle').textContent = `Selected Motor: #${tr.dataset.id} ${tr.dataset.name}`;
      renderMotors(latestSnap);
      renderCharts();
    };
  });
}

function renderCharts() {
  const pts = historyPts;
  drawLines('cvImu', [
    { name: 'Roll', color: '#38bdf8', vals: pts.map(p => p.roll) },
    { name: 'Pitch', color: '#22c55e', vals: pts.map(p => p.pitch) },
    { name: 'Tilt', color: '#f59e0b', vals: pts.map(p => p.tilt) },
  ]);
  drawLines('cvMotor', [
    { name: 'Pos(rad)', color: '#38bdf8', vals: pts.map(p => (p.pos && p.pos[selectedSlot] !== undefined) ? p.pos[selectedSlot] : null) },
    { name: 'RPM', color: '#a78bfa', vals: pts.map(p => (p.rpm && p.rpm[selectedSlot] !== undefined) ? p.rpm[selectedSlot] : null) },
    { name: 'Curr(A)', color: '#f472b6', vals: pts.map(p => (p.curr && p.curr[selectedSlot] !== undefined) ? p.curr[selectedSlot] : null) },
  ]);
  drawOdom(pts);
  if (pts.length) {
    const last = pts[pts.length - 1];
    document.getElementById('skewBadge').textContent = `leg:${fmt(last.leg_age,2)}ms imu:${fmt(last.imu_age,2)}ms`;
  }
}

function updateUI(payload) {
  if (paused) return;
  const snap = payload.snapshot;
  latestSnap = snap;
  if (payload.history) historyPts = payload.history;

  document.getElementById('liveDot').classList.add('live');
  document.getElementById('modePill').textContent = (snap.mode || 'READ_ONLY').toUpperCase();
  const lastPt = historyPts.length ? historyPts[historyPts.length - 1] : null;
  document.getElementById('fsmPill').textContent = `FSM: ${lastPt ? lastPt.fsm : 'READ_ONLY'}`;
  document.getElementById('syncPill').textContent = `FRAMES: ${snap.recorded_ticks} (${fmt(snap.elapsed_s,1)}s)`;

  const pk = snap.power_keys;
  const pwrEl = document.getElementById('powerPill');
  const esEl = document.getElementById('estopPill');
  if (pk) {
    pwrEl.textContent = pk.is_power_on ? 'PWR: ON' : 'PWR: OFF';
    pwrEl.className = 'pill ' + (pk.is_power_on ? 'ok' : 'warn');
    const es = pk.is_estop || pk.is_remote_estop;
    esEl.textContent = es ? 'E-STOP: ACTIVE!' : 'E-STOP: CLEAR';
    esEl.className = 'pill ' + (es ? 'err' : 'ok');
  }
  const bat = snap.battery;
  const batEl = document.getElementById('batPill');
  if (bat) {
    batEl.textContent = `BAT: ${fmt(bat.master_power_pct,0)}% (${fmt(bat.master_voltage_v,1)}V)`;
    batEl.className = 'pill ' + (bat.master_power_pct < 20 ? 'err' : (bat.master_power_pct < 35 ? 'warn' : 'ok'));
  }
  const nErr = (snap.motors_with_errors || []).length;
  const errEl = document.getElementById('errPill');
  errEl.textContent = `ERR: ${nErr}`;
  errEl.className = 'pill ' + (nErr > 0 ? 'err' : 'ok');

  // KPIs
  const im = snap.imu_status;
  if (im) {
    document.getElementById('imuKpi').textContent = `Tilt ${fmt(im.tilt_deg,2)}°`;
    document.getElementById('imuSub').textContent = `R:${fmt(im.euler_deg[0],2)}° P:${fmt(im.euler_deg[1],2)}° Y:${fmt(im.euler_deg[2],1)}° | |a|=${fmt(im.acc_norm_m_s2,2)}`;
  }
  const imuStat = snap.active_topics && snap.active_topics['/imu/status'];
  document.getElementById('imuHz').textContent = imuStat ? `${fmt(imuStat.hz,1)} Hz` : '-- Hz';

  const pa = snap.parallel_ankle;
  if (pa) {
    document.getElementById('ankleBe').textContent = pa.backend;
    document.getElementById('ankleKpi').textContent = `L:${fmt(pa.serial_pos_deg[0],1)}° / R:${fmt(pa.serial_pos_deg[2],1)}°`;
    document.getElementById('ankleSub').textContent = `Roll L:${fmt(pa.serial_pos_deg[1],2)}° R:${fmt(pa.serial_pos_deg[3],2)}°`;
  }

  document.getElementById('cpuTemp').textContent = snap.x86_temp_c !== null ? `x86 ${fmt(snap.x86_temp_c,1)}°C` : 'x86 --°C';
  if (lastPt) {
    document.getElementById('loadKpi').textContent = `${fmt(lastPt.max_rpm,1)} RPM / ${fmt(lastPt.max_curr,2)} A`;
    document.getElementById('loadSub').textContent = `Max Motor ${fmt(lastPt.max_temp,1)}°C | MOS ${fmt(lastPt.max_mos,1)}°C`;
  }

  if (bat || snap.power_board) {
    const bv = snap.power_board ? snap.power_board.bus_volt_v : (bat ? bat.master_voltage_v : null);
    const bp = bat ? bat.master_power_pct : null;
    document.getElementById('pwrKpi').textContent = `${fmt(bv,2)} V / ${fmt(bp,0)}%`;
  }
  if (snap.odometry) {
    document.getElementById('odomSrc').textContent = snap.odometry.source.replace('/hric/', '');
    const p = snap.odometry.pos_xyz;
    document.getElementById('odomSub').textContent = `XYZ: ${fmt(p[0],3)}, ${fmt(p[1],3)}, ${fmt(p[2],3)} m`;
  }

  renderMotors(snap);
  renderCharts();

  // Topics
  const topics = snap.active_topics || {};
  const keys = Object.keys(topics).sort();
  document.getElementById('topicCnt').textContent = `${keys.length} active / ${snap.total_discovered_topics} total`;
  let thtml = '';
  for (const k of keys) {
    const t = topics[k];
    const ageCls = t.age_ms < 50 ? 'c-ok' : (t.age_ms < 500 ? 'c-warn' : 'c-err');
    thtml += `<tr><td style="text-align:left">${k}</td><td>${fmt(t.hz,1)}</td><td class="${ageCls}">${fmt(t.age_ms,1)}</td><td>${t.qos}</td><td>${t.count}</td></tr>`;
  }
  document.getElementById('topicBody').innerHTML = thtml;

  // Power board & SBUS
  const pb = snap.power_board;
  if (pb) {
    document.getElementById('pbVer').textContent = `FW ${pb.sw_version || '--'}`;
    const bi = pb.branch_currs_a || {};
    const mt = pb.mos_temps_c || {};
    document.getElementById('pbDetails').textContent =
      `Bus ${fmt(pb.bus_volt_v,2)}V | I(A): legA=${fmt(bi.leg_a,2)} legB=${fmt(bi.leg_b,2)} armA=${fmt(bi.arm_a,2)} armB=${fmt(bi.arm_b,2)} waist=${fmt(bi.waist,2)} | MOS(C): legA=${fmt(mt.leg_a,1)} legB=${fmt(mt.leg_b,1)} waist=${fmt(mt.waist,1)}`;
  }
  const sb = snap.sbus;
  if (sb) {
    drawStick('cvSbusL', sb.sticks[0], sb.sticks[1], 'L-Stick');
    drawStick('cvSbusR', sb.sticks[2], sb.sticks[3], 'R-Stick');
    const b = sb.buttons || {};
    document.getElementById('sbusBtns').innerHTML =
      `A:${b.a} B:${b.b} C:${b.c} D:${b.d}<br>E:${b.e} F:${b.f} G:${b.g} H:${b.h}`;
  } else {
    drawStick('cvSbusL', 0, 0, 'L-Stick');
    drawStick('cvSbusR', 0, 0, 'R-Stick');
  }
}

function connectSSE() {
  const es = new EventSource('/api/stream');
  es.onmessage = ev => {
    try { updateUI(JSON.parse(ev.data)); } catch (e) {}
  };
  es.onerror = () => {
    document.getElementById('liveDot').classList.remove('live');
  };
}
connectSSE();
</script>
</body>
</html>
"""


def _guess_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.41.4", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


class TelemetryDashboardServer:
    """Optional background read-only HTTP + SSE live telemetry dashboard."""

    def __init__(
        self,
        recorder: Any,
        *,
        host: str = "0.0.0.0",
        port: int = 8766,
        stream_hz: float = 10.0,
    ) -> None:
        self.recorder = recorder
        self.host = str(host)
        self.port = int(port)
        self.stream_dt = 1.0 / max(1.0, float(stream_hz))
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_ev = threading.Event()

    def _build_payload(self, history_limit: int = 200) -> bytes:
        data = {
            "snapshot": self.recorder.snapshot_summary(),
            "history": self.recorder.get_recent_history(history_limit),
        }
        return json.dumps(_json_clean(data), separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def start(self) -> str:
        dashboard = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                # Suppress noisy per-request HTTP logs in robot terminal
                return

            def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK, filename: Optional[str] = None) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                if filename:
                    self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self._send_bytes(DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if path == "/api/snapshot":
                    self._send_bytes(dashboard._build_payload(200), "application/json; charset=utf-8")
                    return
                if path == "/api/history":
                    body = json.dumps(_json_clean(dashboard.recorder.get_recent_history(300))).encode("utf-8")
                    self._send_bytes(body, "application/json; charset=utf-8")
                    return
                if path == "/api/download/csv":
                    out_dir = getattr(dashboard.recorder, "out_dir", None)
                    csv_p = Path(out_dir) / "synced_summary.csv" if out_dir else None
                    if csv_p and csv_p.is_file():
                        self._send_bytes(csv_p.read_bytes(), "text/csv; charset=utf-8", filename="synced_summary.csv")
                    else:
                        self._send_bytes(b"CSV recording not enabled or not yet flushed.\n", "text/plain", status=HTTPStatus.NOT_FOUND)
                    return
                if path == "/api/download/meta":
                    body = json.dumps(_json_clean(dashboard.recorder.snapshot_summary()), indent=2, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(body, "application/json; charset=utf-8", filename="meta_live.json")
                    return
                if path == "/api/stream":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        while not dashboard._stop_ev.is_set():
                            chunk = b"data: " + dashboard._build_payload(200) + b"\n\n"
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            time.sleep(dashboard.stream_dt)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return
                self._send_bytes(b"Not Found\n", "text/plain", status=HTTPStatus.NOT_FOUND)

        class _ReusableHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._stop_ev.clear()
        self._server = _ReusableHTTPServer((self.host, self.port), _Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, name="xmimic-telemetry-web", daemon=True)
        self._thread.start()
        shown_host = _guess_lan_ip() if self.host in ("0.0.0.0", "") else self.host
        return f"http://{shown_host}:{self.port}"

    def stop(self) -> None:
        self._stop_ev.set()
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
