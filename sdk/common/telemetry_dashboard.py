"""Product-grade zero-dependency real-time web telemetry cockpit for Tiangong 3 (Xmimic_sdk3).

SAFETY GUARANTEE:
  Strictly READ-ONLY HTTP server (GET endpoints only, ZERO motor/control actions).
  Uses Python stdlib `http.server` + Server-Sent Events (`/api/stream`) with an
  embedded offline dark-mode cockpit UI (SVG humanoid heatmap + HiDPI Canvas charts
  + rate-aware timestamp sync diagnostics) — zero Node.js, Flask, or external CDN deps.
"""

from __future__ import annotations

import gzip
import json
import math
import socket
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse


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
<title>Tiangong 3 · Xmimic Telemetry Console</title>
<style>
  :root {
    --bg: #070a10;
    --bg-elev: #0d121c;
    --card: #111826;
    --card-hi: #162032;
    --border: rgba(148, 163, 184, 0.13);
    --border-hi: rgba(56, 189, 248, 0.42);
    --text: #eef3fb;
    --text-2: #9fb0c9;
    --text-3: #64748b;
    --cyan: #38bdf8;
    --blue: #60a5fa;
    --emerald: #22c55e;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --violet: #a78bfa;
    --radius: 12px;
    --shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    background: radial-gradient(1200px 600px at 15% -10%, rgba(56,189,248,0.08), transparent 60%),
                radial-gradient(900px 500px at 90% 0%, rgba(167,139,250,0.06), transparent 55%),
                var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 13px;
    line-height: 1.45;
    display: flex;
    overflow: hidden;
  }
  .num { font-family: ui-monospace, "JetBrains Mono", SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }

  /* Sidebar */
  .sidebar {
    width: 216px; flex-shrink: 0;
    background: rgba(13, 18, 28, 0.94);
    border-right: 1px solid var(--border);
    display: flex; flex-direction: column;
    padding: 16px 12px;
  }
  .logo {
    display: flex; align-items: center; gap: 10px;
    padding: 4px 8px 16px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
  }
  .logo-mark {
    width: 32px; height: 32px; border-radius: 9px;
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 14px; color: #fff;
    box-shadow: 0 4px 14px rgba(14,165,233,0.35);
  }
  .logo-title { font-weight: 700; font-size: 14px; letter-spacing: -0.01em; }
  .logo-sub { font-size: 11px; color: var(--text-3); }
  .nav { display: flex; flex-direction: column; gap: 4px; flex: 1; }
  .nav-item {
    display: flex; align-items: center; justify-content: space-between;
    padding: 9px 11px; border-radius: 9px; cursor: pointer;
    color: var(--text-2); font-weight: 500; transition: all 0.14s ease;
    border: 1px solid transparent;
  }
  .nav-item:hover { background: rgba(148,163,184,0.08); color: var(--text); }
  .nav-item.active {
    background: linear-gradient(90deg, rgba(56,189,248,0.16), rgba(56,189,248,0.04));
    border-color: rgba(56,189,248,0.28); color: #fff; font-weight: 600;
  }
  .nav-badge {
    font-size: 10px; padding: 1px 6px; border-radius: 999px;
    background: rgba(148,163,184,0.14); color: var(--text-2);
  }
  .nav-item.active .nav-badge { background: rgba(56,189,248,0.22); color: #bae6fd; }
  .sidebar-footer {
    border-top: 1px solid var(--border); padding-top: 12px; margin-top: 10px;
    font-size: 11px; color: var(--text-3);
  }
  .rec-box {
    display: flex; align-items: center; gap: 8px;
    padding: 8px 10px; border-radius: 8px; background: rgba(244,63,94,0.08);
    border: 1px solid rgba(244,63,94,0.22); margin-bottom: 8px; color: #fda4af;
  }
  .rec-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--rose); animation: pulse 1.4s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.35; transform: scale(0.8); } }

  /* Main Area */
  .main { flex: 1; display: flex; flex-direction: column; min-width: 0; overflow: hidden; }
  .header {
    height: 56px; flex-shrink: 0;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 0 20px; background: rgba(13, 18, 28, 0.85);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
  }
  .header-left, .header-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .live-chip {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: rgba(34,197,94,0.12); border: 1px solid rgba(34,197,94,0.3); color: #86efac;
  }
  .live-chip.off { background: rgba(244,63,94,0.12); border-color: rgba(244,63,94,0.35); color: #fda4af; }
  .live-dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; box-shadow: 0 0 8px currentColor; }
  .chip {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: var(--card); border: 1px solid var(--border); color: var(--text-2);
  }
  .chip.ok { background: rgba(34,197,94,0.1); border-color: rgba(34,197,94,0.3); color: #86efac; }
  .chip.warn { background: rgba(245,158,11,0.12); border-color: rgba(245,158,11,0.35); color: #fcd34d; }
  .chip.err { background: rgba(244,63,94,0.15); border-color: rgba(244,63,94,0.45); color: #fda4af; }
  .chip.info { background: rgba(56,189,248,0.1); border-color: rgba(56,189,248,0.3); color: #7dd3fc; }
  .btn {
    cursor: pointer; padding: 5px 11px; border-radius: 7px; font-size: 12px; font-weight: 500;
    background: var(--card); border: 1px solid var(--border); color: var(--text);
    text-decoration: none; transition: all 0.12s ease; display: inline-flex; align-items: center; gap: 5px;
  }
  .btn:hover { background: var(--card-hi); border-color: var(--border-hi); color: #fff; }
  .btn.active { background: rgba(56,189,248,0.18); border-color: var(--cyan); color: #e0f2fe; }

  .content { flex: 1; overflow-y: auto; padding: 16px 20px 28px; }
  .view { display: none; }
  .view.active { display: block; }

  /* Cards & Grids */
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }
  .hero-grid { display: grid; grid-template-columns: 310px 260px 1fr; gap: 14px; margin-bottom: 14px; }
  .row-2 { display: grid; grid-template-columns: 1.25fr 1fr; gap: 14px; margin-bottom: 14px; }
  .row-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }
  @media (max-width: 1320px) {
    .hero-grid { grid-template-columns: 280px 1fr; }
    .hero-grid > :nth-child(3) { grid-column: 1 / -1; }
  }
  @media (max-width: 1024px) {
    .sidebar { width: 64px; padding: 12px 6px; }
    .logo-text, .nav-label, .nav-badge, .sidebar-footer { display: none; }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .hero-grid, .row-2, .row-eq { grid-template-columns: 1fr; }
  }

  .card {
    background: linear-gradient(180deg, rgba(20, 28, 44, 0.9), rgba(15, 21, 34, 0.92));
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
    box-shadow: var(--shadow);
    position: relative;
    overflow: hidden;
    min-width: 0;
  }
  .card.accent-cyan::before, .card.accent-emerald::before, .card.accent-amber::before, .card.accent-violet::before {
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 2px;
  }
  .card.accent-cyan::before { background: linear-gradient(90deg, #38bdf8, transparent); }
  .card.accent-emerald::before { background: linear-gradient(90deg, #22c55e, transparent); }
  .card.accent-amber::before { background: linear-gradient(90deg, #f59e0b, transparent); }
  .card.accent-violet::before { background: linear-gradient(90deg, #a78bfa, transparent); }

  .card-hd {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    margin-bottom: 10px;
  }
  .card-title { font-size: 12px; font-weight: 600; color: var(--text-2); letter-spacing: 0.02em; }
  .card-meta { font-size: 11px; color: var(--text-3); }
  .kpi-val { font-size: 24px; font-weight: 700; letter-spacing: -0.02em; color: #fff; line-height: 1.2; }
  .kpi-sub { font-size: 11.5px; color: var(--text-2); margin-top: 5px; }

  .seg { display: inline-flex; background: rgba(7,10,16,0.7); border: 1px solid var(--border); border-radius: 7px; padding: 2px; gap: 2px; }
  .seg button {
    border: none; background: transparent; color: var(--text-2); cursor: pointer;
    padding: 3px 8px; border-radius: 5px; font-size: 11px; font-weight: 500; white-space: nowrap;
  }
  .seg button.active { background: rgba(56,189,248,0.2); color: #e0f2fe; font-weight: 600; }

  /* Humanoid SVG container */
  .body-stage {
    position: relative; display: flex; flex-direction: column; align-items: center; justify-content: center;
    background: radial-gradient(circle at 50% 45%, rgba(56,189,248,0.07), rgba(7,10,16,0.5) 70%);
    border: 1px solid rgba(148,163,184,0.09); border-radius: 10px; padding: 8px; min-height: 318px;
  }
  .joint-node { cursor: pointer; transition: r 0.12s ease; }
  .joint-node:hover { stroke: #fff; stroke-width: 2.5px; }
  .joint-node.selected { stroke: #38bdf8; stroke-width: 3px; filter: drop-shadow(0 0 6px #38bdf8); }
  .hover-tip {
    position: absolute; bottom: 8px; left: 8px; right: 8px;
    background: rgba(9, 13, 21, 0.9); border: 1px solid var(--border); border-radius: 7px;
    padding: 5px 9px; font-size: 11px; color: var(--text-2); text-align: center;
  }

  /* Canvas */
  canvas.plot { width: 100%; display: block; border-radius: 8px; background: #080c13; border: 1px solid rgba(148,163,184,0.08); }
  .quick-joints { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }
  .qbtn {
    cursor: pointer; font-size: 11px; padding: 3px 8px; border-radius: 6px;
    background: rgba(148,163,184,0.08); border: 1px solid var(--border); color: var(--text-2);
  }
  .qbtn:hover { border-color: var(--cyan); color: #fff; }
  .qbtn.active { background: rgba(56,189,248,0.18); border-color: var(--cyan); color: #e0f2fe; }

  /* Tables */
  .toolbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }
  .search {
    background: #080c13; border: 1px solid var(--border); border-radius: 7px;
    padding: 5px 10px; color: var(--text); font-size: 12px; width: 200px; outline: none;
  }
  .search:focus { border-color: var(--cyan); }
  .tbl-wrap { overflow: auto; max-height: 540px; border-radius: 8px; border: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 7px 10px; text-align: right; border-bottom: 1px solid rgba(148,163,184,0.08); white-space: nowrap; }
  th { position: sticky; top: 0; background: #0e1523; color: var(--text-3); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; z-index: 2; }
  td.l, th.l { text-align: left; }
  tbody tr { transition: background 0.1s ease; }
  tbody tr.clickable { cursor: pointer; }
  tbody tr.clickable:hover { background: rgba(56,189,248,0.07); }
  tbody tr.selected { background: rgba(56,189,248,0.14); }

  .meter { display: inline-flex; align-items: center; gap: 6px; justify-content: flex-end; }
  .meter-bar { width: 48px; height: 5px; border-radius: 99px; background: rgba(148,163,184,0.15); overflow: hidden; }
  .meter-fill { height: 100%; border-radius: 99px; }

  .tag { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 600; }
  .tag.ok { background: rgba(34,197,94,0.14); color: #86efac; }
  .tag.warn { background: rgba(245,158,11,0.15); color: #fcd34d; }
  .tag.err { background: rgba(244,63,94,0.18); color: #fda4af; }
  .tag.muted { background: rgba(148,163,184,0.12); color: var(--text-2); }

  .notice {
    padding: 10px 14px; border-radius: 10px; margin-bottom: 14px; font-size: 12.5px;
    background: rgba(56,189,248,0.08); border: 1px solid rgba(56,189,248,0.24); color: #dbeafe;
    display: flex; align-items: flex-start; gap: 10px;
  }
  .notice.warn { background: rgba(245,158,11,0.1); border-color: rgba(245,158,11,0.32); color: #fef3c7; }

  /* Power & Interlock */
  .branch-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
  .branch-card {
    background: #0a0f18; border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px;
  }
  .interlock-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; margin-top: 10px; }
  .il-item {
    padding: 10px; border-radius: 9px; text-align: center;
    background: #0a0f18; border: 1px solid var(--border);
  }
  .il-item.safe { border-color: rgba(34,197,94,0.35); background: rgba(34,197,94,0.07); }
  .il-item.danger { border-color: rgba(244,63,94,0.55); background: rgba(244,63,94,0.14); }
  .sbus-deck { display: flex; align-items: center; justify-content: space-around; flex-wrap: wrap; gap: 14px; padding: 8px 0; }
  .sw-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
  .sw-pill { padding: 6px 10px; border-radius: 7px; background: #0a0f18; border: 1px solid var(--border); text-align: center; font-size: 11.5px; }
</style>
</head>
<body>
  <aside class="sidebar">
    <div class="logo">
      <div class="logo-mark">T3</div>
      <div class="logo-text">
        <div class="logo-title">Tiangong 3</div>
        <div class="logo-sub">Xmimic Telemetry</div>
      </div>
    </div>
    <nav class="nav" id="navMenu">
      <div class="nav-item active" data-view="overview">
        <span class="nav-label" data-zh="总览驾驶舱" data-en="Overview">总览驾驶舱</span>
        <span class="nav-badge">LIVE</span>
      </div>
      <div class="nav-item" data-view="motors">
        <span class="nav-label" data-zh="31 电机全量" data-en="31 Motors">31 电机全量</span>
        <span class="nav-badge num" id="navMotorCnt">31</span>
      </div>
      <div class="nav-item" data-view="sync">
        <span class="nav-label" data-zh="时间同步与话题" data-en="Sync &amp; ROS">时间同步与话题</span>
        <span class="nav-badge num" id="navTopicCnt">--</span>
      </div>
      <div class="nav-item" data-view="power">
        <span class="nav-label" data-zh="电源与遥控" data-en="Power &amp; SBUS">电源与遥控</span>
        <span class="nav-badge num" id="navBatPct">--%</span>
      </div>
      <div class="nav-item" data-view="runs">
        <span class="nav-label" data-zh="离线回传录包" data-en="Flight Logs">离线回传录包</span>
        <span class="nav-badge num" id="navRunCnt">--</span>
      </div>
    </nav>
    <div class="sidebar-footer">
      <div class="rec-box">
        <span class="rec-dot"></span>
        <div style="min-width:0">
          <div style="font-weight:600; font-size:11.5px" data-zh="50Hz 自动同步录制" data-en="50Hz Auto Sync REC">50Hz 自动同步录制</div>
          <div id="recMeta" class="num" style="font-size:10.5px; color:#fecdd3">0 frames · 0.0s</div>
        </div>
      </div>
      <div id="distroInfo" class="num" style="padding:0 4px;">ROS 2 · Domain 0</div>
    </div>
  </aside>

  <div class="main">
    <header class="header">
      <div class="header-left">
        <span id="liveChip" class="live-chip off"><span class="live-dot"></span><span id="liveText">Connecting</span></span>
        <span id="modeChip" class="chip info">READ-ONLY</span>
        <span id="fsmChip" class="chip num">FSM: READ_ONLY</span>
        <span id="estopChip" class="chip">E-STOP: --</span>
        <span id="errChip" class="chip ok num">故障: 0</span>
      </div>
      <div class="header-right">
        <div class="seg" id="rateSeg" title="无线回传刷新率 (省带宽选 2/5 Hz)">
          <button data-hz="2">2Hz</button>
          <button class="active" data-hz="5">5Hz</button>
          <button data-hz="10">10Hz</button>
        </div>
        <span id="bwChip" class="chip num" title="实时无线下行带宽">-- KB/s</span>
        <button id="langBtn" class="btn">EN</button>
        <button id="pauseBtn" class="btn">暂停</button>
        <a class="btn" href="/api/download/csv" target="_blank">CSV</a>
        <a class="btn" href="/api/download/meta" target="_blank">Meta</a>
      </div>
    </header>

    <div class="content">
      <!-- VIEW 1: OVERVIEW -->
      <section class="view active" id="view-overview">
        <div class="kpi-grid">
          <div class="card accent-cyan">
            <div class="card-hd"><span class="card-title" data-zh="躯干 IMU 倾角与姿态" data-en="Pelvis IMU Tilt">躯干 IMU 倾角与姿态</span><span id="kpiImuHz" class="card-meta num">-- Hz</span></div>
            <div id="kpiTilt" class="kpi-val num">--°</div>
            <div id="kpiImuSub" class="kpi-sub num">Roll --° · Pitch --° · Yaw --°</div>
          </div>
          <div class="card accent-violet">
            <div class="card-hd"><span class="card-title" data-zh="31 电机峰值转速 / 电流" data-en="Peak Speed / Load">31 电机峰值转速 / 电流</span><span id="kpiLegHz" class="card-meta num">-- Hz</span></div>
            <div id="kpiLoad" class="kpi-val num">-- RPM</div>
            <div id="kpiLoadSub" class="kpi-sub num">峰值电流 -- A · 延迟 -- ms</div>
          </div>
          <div class="card accent-amber">
            <div class="card-hd"><span class="card-title" data-zh="整机热管理 (绕组 / MOS)" data-en="Thermal (Motor / MOS)">整机热管理 (绕组 / MOS)</span><span id="kpiCpu" class="card-meta num">x86 --°C</span></div>
            <div id="kpiTemp" class="kpi-val num">--°C / --°C</div>
            <div id="kpiTempSub" class="kpi-sub num">热点电机: --</div>
          </div>
          <div class="card accent-emerald">
            <div class="card-hd"><span class="card-title" data-zh="主电池与母线供电" data-en="Battery &amp; Bus">主电池与母线供电</span><span id="kpiPwrState" class="card-meta">--</span></div>
            <div id="kpiBat" class="kpi-val num">--% · --V</div>
            <div id="kpiBatSub" class="kpi-sub num">母线 -- V · 电流 -- A · 辅电 --%</div>
          </div>
        </div>

        <div class="hero-grid">
          <!-- Interactive Humanoid Joint Map -->
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="全身关节热力图" data-en="Body Joint Map">全身关节热力图</span>
              <div class="seg" id="heatSeg">
                <button class="active" data-heat="mos">MOS°C</button>
                <button data-heat="curr">电流</button>
                <button data-heat="rpm">RPM</button>
              </div>
            </div>
            <div class="body-stage">
              <svg id="robotSvg" viewBox="0 0 260 315" width="248" height="296">
                <!-- Subtle anatomical skeleton lines -->
                <g stroke="rgba(148,163,184,0.28)" stroke-width="4" stroke-linecap="round" fill="none">
                  <line x1="130" y1="36" x2="130" y2="148"/>
                  <line x1="76" y1="68" x2="184" y2="68"/>
                  <line x1="76" y1="68" x2="54" y2="122"/>
                  <line x1="54" y1="122" x2="42" y2="176"/>
                  <line x1="184" y1="68" x2="206" y2="122"/>
                  <line x1="206" y1="122" x2="218" y2="176"/>
                  <line x1="96" y1="158" x2="164" y2="158"/>
                  <line x1="96" y1="158" x2="94" y2="228"/>
                  <line x1="94" y1="228" x2="92" y2="288"/>
                  <line x1="164" y1="158" x2="166" y2="228"/>
                  <line x1="166" y1="228" x2="168" y2="288"/>
                </g>
                <rect x="108" y="64" width="44" height="54" rx="12" fill="rgba(56,189,248,0.06)" stroke="rgba(148,163,184,0.2)"/>
                <circle cx="130" cy="28" r="14" fill="rgba(56,189,248,0.07)" stroke="rgba(148,163,184,0.25)"/>
                <g id="svgJoints"></g>
              </svg>
              <div id="bodyTip" class="hover-tip num">点击任意关节查看实时波形 · 当前: #54 l_knee</div>
            </div>
          </div>

          <!-- Artificial Horizon + Dual Ankle -->
          <div class="card" style="display:flex; flex-direction:column; gap:10px;">
            <div class="card-hd" style="margin-bottom:0">
              <span class="card-title" data-zh="姿态仪 &amp; 并联踝解算" data-en="Attitude &amp; Ankles">姿态仪 &amp; 并联踝解算</span>
              <span id="ankleBeTag" class="tag muted">numpy</span>
            </div>
            <canvas id="cvHorizon" class="plot" data-h="168" style="height:168px"></canvas>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px;">
              <div class="branch-card" style="text-align:center;">
                <div style="font-size:11px; color:var(--text-3); margin-bottom:4px;">左踝串联 (L Ankle)</div>
                <canvas id="cvAnkleL" width="96" height="68" style="width:96px;height:68px;margin:0 auto;display:block;"></canvas>
                <div id="ankLText" class="num" style="font-size:11px; color:var(--cyan); margin-top:4px;">P:--° R:--°</div>
              </div>
              <div class="branch-card" style="text-align:center;">
                <div style="font-size:11px; color:var(--text-3); margin-bottom:4px;">右踝串联 (R Ankle)</div>
                <canvas id="cvAnkleR" width="96" height="68" style="width:96px;height:68px;margin:0 auto;display:block;"></canvas>
                <div id="ankRText" class="num" style="font-size:11px; color:var(--cyan); margin-top:4px;">P:--° R:--°</div>
              </div>
            </div>
          </div>

          <!-- Selected Joint Oscilloscope -->
          <div class="card" style="display:flex; flex-direction:column;">
            <div class="card-hd">
              <span id="oscTitle" class="card-title">单关节实时示波器 · #54 l_knee</span>
              <span id="oscReadout" class="card-meta num">Pos -- · RPM -- · Curr --</span>
            </div>
            <div class="quick-joints" id="quickJoints"></div>
            <canvas id="cvMotor" class="plot" data-h="236" style="height:236px"></canvas>
            <div id="oscHover" class="num" style="font-size:11px; color:var(--text-3); margin-top:6px;">悬停曲线可查看精确采样值与时间戳</div>
          </div>
        </div>

        <div class="row-2">
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="IMU 姿态与角速度实时曲线 (6 秒窗口)" data-en="IMU Attitude &amp; Gyro (6s)">IMU 姿态与角速度实时曲线 (6 秒窗口)</span>
              <span class="card-meta num">Roll · Pitch · Tilt (deg)</span>
            </div>
            <canvas id="cvImu" class="plot" data-h="175" style="height:175px"></canvas>
          </div>
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="2D SLAM 全局定位轨迹 (/hric/loc/pose)" data-en="2D SLAM Trajectory">2D SLAM 全局定位轨迹 (/hric/loc/pose)</span>
              <span id="odomMeta" class="card-meta num">-- Hz</span>
            </div>
            <canvas id="cvOdom" class="plot" data-h="175" style="height:175px"></canvas>
          </div>
        </div>
      </section>

      <!-- VIEW 2: 31 MOTORS -->
      <section class="view" id="view-motors">
        <div class="card">
          <div class="toolbar">
            <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
              <div class="seg" id="grpTabs">
                <button class="active" data-grp="all">全部 31</button>
                <button data-grp="leg">双腿 12</button>
                <button data-grp="waist">腰部 3</button>
                <button data-grp="arm">双臂 14</button>
                <button data-grp="head">头部 2</button>
              </div>
              <input id="motorSearch" class="search" placeholder="搜索关节名或 CAN ID..." />
            </div>
            <span class="card-meta" data-zh="点击任意一行可跳转总览画波形" data-en="Click any row to plot">点击任意一行可跳转总览画波形</span>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th class="l">CAN ID</th><th class="l">关节名</th><th class="l">部位</th>
                  <th>角度 (rad)</th><th>角度 (deg)</th><th>角速度 (r/s)</th>
                  <th>转速 (RPM)</th><th>电流 (A)</th><th>绕组 (°C)</th><th>MOS (°C)</th><th>状态</th>
                </tr>
              </thead>
              <tbody id="motorBody" class="num"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- VIEW 3: TIMESTAMP SYNC & ROS -->
      <section class="view" id="view-sync">
        <div id="clockBanner" class="notice">
          <div>
            <strong>时间同步机制说明：</strong>
            录制器以本机统一 50 Hz 单调时钟网格（<code>t_mono_ns</code>）对齐全部 21 路传感器，并同时保存每路原始硬件时间戳（<code>ros_stamp_ns</code>）与到达偏斜（<code>age_ms</code>）。
            <strong>为什么低频 topic 的 age_ms 看起来高？</strong> 因为 1 Hz 电池/温度节点每 1000 ms 才发一帧，帧间 <code>age_ms</code> 在 0~1000 ms 属完全正常；本页已按各 topic 实测周期归一化判定健康状态。
            <div id="clockWarnDetail" style="margin-top:4px;"></div>
          </div>
        </div>
        <div class="card">
          <div class="card-hd">
            <span class="card-title">ROS 2 底层话题频率、到达延迟与跨板时钟偏差</span>
            <span id="syncSummary" class="card-meta num">--</span>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th class="l">Topic</th><th>实测频率</th><th>发送周期</th><th>距上帧 (age)</th>
                  <th>周期归一化状态</th><th>硬件时钟差 (Δclock)</th><th>QoS</th><th>累计消息</th>
                </tr>
              </thead>
              <tbody id="topicBody" class="num"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- VIEW 4: POWER & REMOTE -->
      <section class="view" id="view-power">
        <div class="row-eq">
          <div class="card accent-emerald">
            <div class="card-hd">
              <span class="card-title">电池状态与急停安全联锁</span>
              <span id="pbFw" class="card-meta num">FW --</span>
            </div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:10px;">
              <div class="branch-card">
                <div style="font-size:11px; color:var(--text-3)">主动力电池 (Master)</div>
                <div id="batMasterVal" class="kpi-val num" style="font-size:22px; margin-top:4px;">--%</div>
                <div id="batMasterSub" class="kpi-sub num">-- V · -- A · PCB --°C</div>
                <div class="meter-bar" style="width:100%; height:7px; margin-top:8px;"><div id="batMasterBar" class="meter-fill" style="width:0%; background:var(--emerald)"></div></div>
              </div>
              <div class="branch-card">
                <div style="font-size:11px; color:var(--text-3)">控制辅电池 (Auxiliary)</div>
                <div id="batAuxVal" class="kpi-val num" style="font-size:22px; margin-top:4px;">--%</div>
                <div id="batAuxSub" class="kpi-sub num">-- V · 母线 -- V</div>
                <div class="meter-bar" style="width:100%; height:7px; margin-top:8px;"><div id="batAuxBar" class="meter-fill" style="width:0%; background:var(--cyan)"></div></div>
              </div>
            </div>
            <div class="interlock-grid" id="interlockGrid"></div>
          </div>

          <div class="card accent-cyan">
            <div class="card-hd">
              <span class="card-title">SBUS 遥控器实时通道 (/sbus_data/event)</span>
              <span id="sbusHz" class="card-meta num">-- Hz</span>
            </div>
            <div class="sbus-deck">
              <div style="text-align:center">
                <canvas id="cvSbusL" width="126" height="126" class="plot" style="width:126px;height:126px"></canvas>
                <div id="sbusLVal" class="num" style="font-size:11px; color:var(--text-2); margin-top:4px;">L: 0.00, 0.00</div>
              </div>
              <div class="sw-grid num" id="swGrid"></div>
              <div style="text-align:center">
                <canvas id="cvSbusR" width="126" height="126" class="plot" style="width:126px;height:126px"></canvas>
                <div id="sbusRVal" class="num" style="font-size:11px; color:var(--text-2); margin-top:4px;">R: 0.00, 0.00</div>
              </div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <span class="card-title">电源板 6 支路实时供电与 MOS 温度分布</span>
            <span class="card-meta num">/power/board/status</span>
          </div>
          <div class="branch-grid" id="branchGrid"></div>
        </div>
      </section>

      <!-- VIEW 5: WIRELESS FLIGHT LOG BACKHAUL -->
      <section class="view" id="view-runs">
        <div class="notice">
          <div>
            <strong>无线端侧部署 · 断网不丢数：</strong>
            所有 50 Hz 时间戳对齐数据均优先写入机载 NVMe 固态盘（压缩后约 <code>1.2 MB/min</code>，120 GB 可连续录 >1000 小时）。
            无线 Wi-Fi 实时流采用<strong>增量 Delta 推送</strong>（仅 ~25 KB/s，不抢占 PICO 90 Hz 带宽）；Wi-Fi 临时断线自动重连补帧，任务结束后可在本页直接一键无线拉取 <code>.npz</code> / <code>.csv</code>。
          </div>
        </div>
        <div class="card">
          <div class="card-hd">
            <span class="card-title">机载已录制任务列表（点击无线下载）</span>
            <button id="refreshRunsBtn" class="btn">刷新列表</button>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th class="l">录包目录</th><th>状态</th><th>同步帧数</th><th>NPZ 大小</th><th>CSV 大小</th><th class="l">一键无线下载</th>
                </tr>
              </thead>
              <tbody id="runsBody" class="num"></tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  </div>

<script>
const BODY_COORDS = [
  // slotIdx, x, y, shortLabel
  [29, 124, 24, 'H1'], [30, 136, 32, 'H2'],
  [15, 76, 68, 'LSP'], [16, 68, 78, 'LSR'], [17, 63, 95, 'LSY'], [18, 54, 122, 'LEL'], [19, 48, 146, 'LWY'], [20, 44, 162, 'LWP'], [21, 41, 176, 'LWR'],
  [22, 184, 68, 'RSP'], [23, 192, 78, 'RSR'], [24, 197, 95, 'RSY'], [25, 206, 122, 'REL'], [26, 212, 146, 'RWY'], [27, 216, 162, 'RWP'], [28, 219, 176, 'RWR'],
  [12, 130, 114, 'WY'], [13, 130, 130, 'WR'], [14, 130, 146, 'WP'],
  [0, 96, 160, 'LHP'], [1, 88, 172, 'LHR'], [2, 96, 186, 'LHY'], [3, 94, 228, 'LKN'], [4, 86, 286, 'LA1'], [5, 98, 292, 'LA2'],
  [6, 164, 160, 'RHP'], [7, 172, 172, 'RHR'], [8, 164, 186, 'RHY'], [9, 166, 228, 'RKN'], [10, 162, 292, 'RA1'], [11, 174, 286, 'RA2'],
];
const QUICK_SLOTS = [
  [3, '左膝 #54'], [9, '右膝 #64'], [0, '左髋 #51'], [4, '左踝 #55'],
  [12, '腰偏航 #33'], [15, '左肩 #11'], [18, '左肘 #14']
];

let lang = 'zh';
let paused = false;
let activeView = 'overview';
let activeGrp = 'all';
let heatMode = 'mos';
let selectedSlot = 3;
let latestSnap = null;
let historyPts = [];
let hoverFrac = null;

// Navigation
document.querySelectorAll('#navMenu .nav-item').forEach(el => {
  el.onclick = () => {
    document.querySelectorAll('#navMenu .nav-item').forEach(n => n.classList.remove('active'));
    el.classList.add('active');
    activeView = el.dataset.view;
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    document.getElementById('view-' + activeView).classList.add('active');
    if (latestSnap) renderAll();
  };
});

document.getElementById('pauseBtn').onclick = () => {
  paused = !paused;
  const b = document.getElementById('pauseBtn');
  b.textContent = paused ? (lang === 'zh' ? '继续' : 'Resume') : (lang === 'zh' ? '暂停' : 'Pause');
  b.classList.toggle('active', paused);
};
document.getElementById('langBtn').onclick = () => {
  lang = (lang === 'zh') ? 'en' : 'zh';
  document.getElementById('langBtn').textContent = (lang === 'zh') ? 'EN' : '中文';
  document.querySelectorAll('[data-zh]').forEach(el => {
    el.textContent = (lang === 'zh') ? el.dataset.zh : el.dataset.en;
  });
};
document.querySelectorAll('#heatSeg button').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('#heatSeg button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    heatMode = b.dataset.heat;
    if (latestSnap) renderHumanoid(latestSnap);
  };
});
document.querySelectorAll('#grpTabs button').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('#grpTabs button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    activeGrp = b.dataset.grp;
    if (latestSnap) renderMotorTable(latestSnap);
  };
});
document.getElementById('motorSearch').oninput = () => { if (latestSnap) renderMotorTable(latestSnap); };

// Quick joint selector pills
const qWrap = document.getElementById('quickJoints');
QUICK_SLOTS.forEach(([slot, label]) => {
  const btn = document.createElement('button');
  btn.className = 'qbtn' + (slot === selectedSlot ? ' active' : '');
  btn.textContent = label;
  btn.dataset.slot = slot;
  btn.onclick = () => selectSlot(slot);
  qWrap.appendChild(btn);
});

function selectSlot(slot) {
  selectedSlot = slot;
  document.querySelectorAll('#quickJoints .qbtn').forEach(b => b.classList.toggle('active', Number(b.dataset.slot) === slot));
  if (latestSnap) {
    renderHumanoid(latestSnap);
    renderOsc();
    renderMotorTable(latestSnap);
  }
}

// Interactive hover crosshair on motor oscilloscope
const cvMotorEl = document.getElementById('cvMotor');
cvMotorEl.addEventListener('mousemove', ev => {
  const rect = cvMotorEl.getBoundingClientRect();
  hoverFrac = Math.max(0, Math.min(1, (ev.clientX - rect.left - 44) / Math.max(1, rect.width - 54)));
  renderOsc();
});
cvMotorEl.addEventListener('mouseleave', () => { hoverFrac = null; renderOsc(); });

function fmt(v, d=2) { return (v === null || v === undefined || Number.isNaN(v)) ? '--' : Number(v).toFixed(d); }

function heatColor(m) {
  if (!m) return '#334155';
  if (m.error) return '#f43f5e';
  if (heatMode === 'mos') {
    const t = m.mos_temp_c ?? m.temp_c ?? 25;
    if (t >= 70) return '#f43f5e';
    if (t >= 52) return '#f59e0b';
    if (t >= 38) return '#38bdf8';
    return '#22c55e';
  }
  if (heatMode === 'curr') {
    const c = Math.abs(m.current_a || 0);
    if (c >= 15) return '#f43f5e';
    if (c >= 6) return '#f59e0b';
    if (c >= 1.5) return '#a78bfa';
    return '#38bdf8';
  }
  const r = Math.abs(m.rpm || 0);
  if (r >= 40) return '#f43f5e';
  if (r >= 15) return '#f59e0b';
  if (r >= 2) return '#38bdf8';
  return '#22c55e';
}

function renderHumanoid(snap) {
  const g = document.getElementById('svgJoints');
  const motors = snap.motors || [];
  let html = '';
  for (const [slot, x, y, lbl] of BODY_COORDS) {
    const m = motors[slot];
    const col = heatColor(m);
    const sel = (slot === selectedSlot);
    const r = sel ? 7.5 : 5.6;
    html += `<circle class="joint-node ${sel ? 'selected' : ''}" data-slot="${slot}" cx="${x}" cy="${y}" r="${r}" fill="${col}" stroke="rgba(7,10,16,0.85)" stroke-width="1.5"/>`;
  }
  g.innerHTML = html;
  g.querySelectorAll('.joint-node').forEach(node => {
    const slot = Number(node.dataset.slot);
    node.onclick = () => selectSlot(slot);
    node.onmouseenter = () => {
      const m = motors[slot];
      if (m) {
        document.getElementById('bodyTip').textContent =
          `#${m.id} ${m.name} · ${fmt(m.pos_deg,1)}° · ${fmt(m.rpm,2)} RPM · ${fmt(m.current_a,2)} A · MOS ${fmt(m.mos_temp_c,1)}°C`;
      }
    };
  });
  const selM = motors[selectedSlot];
  if (selM) {
    document.getElementById('bodyTip').textContent =
      `当前选中: #${selM.id} ${selM.name} · ${fmt(selM.pos_deg,1)}° · ${fmt(selM.rpm,2)} RPM · MOS ${fmt(selM.mos_temp_c,1)}°C`;
  }
}

function setupCanvas(cv) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const w = Math.max(120, Math.round(cv.clientWidth || 300));
  const h = Math.max(60, Number(cv.dataset.h) || Math.round(cv.clientHeight || 168));
  const bw = Math.round(w * dpr);
  const bh = Math.round(h * dpr);
  if (cv.width !== bw || cv.height !== bh) {
    cv.width = bw;
    cv.height = bh;
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawHorizon(im) {
  const cv = document.getElementById('cvHorizon');
  const { ctx, w, h } = setupCanvas(cv);
  const cx = w / 2, cy = h / 2, rad = Math.min(w, h) * 0.42;
  ctx.fillStyle = '#080c13'; ctx.fillRect(0, 0, w, h);

  const roll = im ? (im.euler_deg[0] * Math.PI / 180) : 0;
  const pitch = im ? im.euler_deg[1] : 0;
  const yaw = im ? im.euler_deg[2] : 0;

  ctx.save();
  ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.clip();
  ctx.translate(cx, cy);
  ctx.rotate(-roll);
  const pOff = Math.max(-rad, Math.min(rad, pitch * 2.2));
  // Sky & Ground
  const sky = ctx.createLinearGradient(0, -rad, 0, pOff);
  sky.addColorStop(0, '#0c2d4d'); sky.addColorStop(1, '#164e63');
  ctx.fillStyle = sky; ctx.fillRect(-rad * 1.6, -rad * 1.6, rad * 3.2, rad * 1.6 + pOff);
  const gnd = ctx.createLinearGradient(0, pOff, 0, rad);
  gnd.addColorStop(0, '#3b2416'); gnd.addColorStop(1, '#1a120d');
  ctx.fillStyle = gnd; ctx.fillRect(-rad * 1.6, pOff, rad * 3.2, rad * 1.6);

  // Horizon & pitch ladder
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.moveTo(-rad * 1.4, pOff); ctx.lineTo(rad * 1.4, pOff); ctx.stroke();
  ctx.strokeStyle = 'rgba(226,232,240,0.45)'; ctx.lineWidth = 1;
  for (const deg of [-20, -10, 10, 20]) {
    const y = pOff - deg * 2.2;
    const lw = (Math.abs(deg) === 10) ? 16 : 24;
    ctx.beginPath(); ctx.moveTo(-lw, y); ctx.lineTo(lw, y); ctx.stroke();
  }
  ctx.restore();

  // Outer bezel + center aircraft reticle
  ctx.strokeStyle = 'rgba(148,163,184,0.35)'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.stroke();
  ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(cx - 24, cy); ctx.lineTo(cx - 8, cy);
  ctx.moveTo(cx + 8, cy); ctx.lineTo(cx + 24, cy);
  ctx.moveTo(cx, cy - 5); ctx.lineTo(cx, cy + 5);
  ctx.stroke();

  ctx.fillStyle = '#9fb0c9'; ctx.font = '10.5px monospace';
  ctx.fillText(`YAW ${fmt(yaw,1)}°`, 8, 15);
  ctx.fillText(`TILT ${fmt(im ? im.tilt_deg : 0, 2)}°`, w - 78, 15);
}

function drawAnkleWidget(cvId, pitchDeg, rollDeg) {
  const cv = document.getElementById(cvId);
  const ctx = cv.getContext('2d');
  const w = cv.width, h = cv.height;
  ctx.fillStyle = '#070b12'; ctx.fillRect(0, 0, w, h);
  const p = (pitchDeg || 0) * Math.PI / 180;
  const r = (rollDeg || 0) * Math.PI / 180;
  // Ground reference
  ctx.strokeStyle = 'rgba(148,163,184,0.25)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(10, h - 14); ctx.lineTo(w - 10, h - 14); ctx.stroke();
  // Shank + pitched foot bar
  ctx.save();
  ctx.translate(w / 2, h - 22);
  ctx.strokeStyle = '#64748b'; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(0, -34); ctx.lineTo(0, 0); ctx.stroke();
  ctx.rotate(p);
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 4; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(-18, 0); ctx.lineTo(24, 0); ctx.stroke();
  ctx.restore();
  // Roll indicator dot
  const rx = w / 2 + Math.max(-24, Math.min(24, r * 45));
  ctx.fillStyle = '#22c55e'; ctx.beginPath(); ctx.arc(rx, 10, 3.5, 0, Math.PI * 2); ctx.fill();
}

function drawOscilloscope(canvasId, seriesList, times, showCrosshair) {
  const cv = document.getElementById(canvasId);
  const { ctx, w, h } = setupCanvas(cv);
  ctx.fillStyle = '#080c13'; ctx.fillRect(0, 0, w, h);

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
  if (Math.abs(vmax - vmin) < 0.02) { vmin -= 0.5; vmax += 0.5; }
  const pad = (vmax - vmin) * 0.14;
  vmin -= pad; vmax += pad;

  const left = 44, right = w - 10, top = 14, bot = h - 24;
  ctx.strokeStyle = 'rgba(148,163,184,0.1)'; ctx.lineWidth = 1;
  ctx.font = '10px monospace'; ctx.fillStyle = '#64748b';
  for (let i = 0; i <= 4; i++) {
    const y = top + (bot - top) * (i / 4);
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    const val = vmax - (vmax - vmin) * (i / 4);
    ctx.fillText(val.toFixed(1), 4, y + 3);
  }

  for (const s of seriesList) {
    const n = s.vals.length;
    if (n < 2) continue;
    ctx.beginPath();
    let started = false, firstX = left, lastX = left;
    for (let i = 0; i < n; i++) {
      const v = s.vals[i];
      if (v === null || v === undefined || !Number.isFinite(v)) { started = false; continue; }
      const x = left + (right - left) * (i / Math.max(n - 1, 1));
      const y = top + (bot - top) * (1 - (v - vmin) / (vmax - vmin));
      if (!started) { ctx.moveTo(x, y); firstX = x; started = true; } else { ctx.lineTo(x, y); }
      lastX = x;
    }
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.8; ctx.stroke();

    if (s.fill) {
      ctx.lineTo(lastX, bot); ctx.lineTo(firstX, bot); ctx.closePath();
      const gr = ctx.createLinearGradient(0, top, 0, bot);
      gr.addColorStop(0, s.fill); gr.addColorStop(1, 'rgba(8,12,19,0)');
      ctx.fillStyle = gr; ctx.fill();
    }
  }

  // Hover crosshair
  if (showCrosshair && hoverFrac !== null && times.length > 1) {
    const idx = Math.round(hoverFrac * (times.length - 1));
    const hx = left + (right - left) * (idx / Math.max(times.length - 1, 1));
    ctx.strokeStyle = 'rgba(226,232,240,0.4)'; ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, top); ctx.lineTo(hx, bot); ctx.stroke();
    ctx.setLineDash([]);
    const parts = seriesList.map(s => `${s.name}=${fmt(s.vals[idx], 3)}`);
    document.getElementById('oscHover').textContent = `t=${fmt(times[idx], 3)}s · ` + parts.join(' · ');
  }

  // Bottom legend
  let lx = left;
  ctx.font = '11px monospace';
  for (const s of seriesList) {
    const last = s.vals.length ? s.vals[s.vals.length - 1] : null;
    ctx.fillStyle = s.color;
    const txt = `● ${s.name}: ${fmt(last, 2)}`;
    ctx.fillText(txt, lx, h - 6);
    lx += txt.length * 6.8 + 14;
  }
}

function drawOdom(pts) {
  const cv = document.getElementById('cvOdom');
  const { ctx, w, h } = setupCanvas(cv);
  ctx.fillStyle = '#080c13'; ctx.fillRect(0, 0, w, h);
  const xy = pts.map(p => p.odom).filter(o => o && Number.isFinite(o[0]) && Number.isFinite(o[1]));
  if (!xy.length) {
    ctx.fillStyle = '#64748b'; ctx.font = '12px sans-serif';
    ctx.fillText('等待 SLAM 定位数据 (/hric/loc/pose)...', 16, h / 2);
    return;
  }
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const o of xy) {
    if (o[0] < xmin) xmin = o[0]; if (o[0] > xmax) xmax = o[0];
    if (o[1] < ymin) ymin = o[1]; if (o[1] > ymax) ymax = o[1];
  }
  const cx = (xmin + xmax) / 2, cy = (ymin + ymax) / 2;
  const span = Math.max(0.4, xmax - xmin, ymax - ymin) * 1.4;
  const scale = Math.min(w - 40, h - 36) / span;

  ctx.strokeStyle = 'rgba(148,163,184,0.1)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(w / 2, 10); ctx.lineTo(w / 2, h - 22); ctx.moveTo(12, h / 2 - 4); ctx.lineTo(w - 12, h / 2 - 4); ctx.stroke();

  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2;
  ctx.beginPath();
  xy.forEach((o, i) => {
    const px = w / 2 + (o[0] - cx) * scale;
    const py = (h / 2 - 4) - (o[1] - cy) * scale;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();

  const last = xy[xy.length - 1];
  const lx = w / 2 + (last[0] - cx) * scale, ly = (h / 2 - 4) - (last[1] - cy) * scale;
  ctx.fillStyle = 'rgba(34,197,94,0.22)'; ctx.beginPath(); ctx.arc(lx, ly, 10, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#22c55e'; ctx.beginPath(); ctx.arc(lx, ly, 4.5, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#9fb0c9'; ctx.font = '11px monospace';
  ctx.fillText(`X:${fmt(last[0],3)}m  Y:${fmt(last[1],3)}m  Z:${fmt(last[2],3)}m  (网格 ${span.toFixed(2)}m)`, 10, h - 7);
}

function drawStick(cvId, x, y, label) {
  const cv = document.getElementById(cvId);
  const ctx = cv.getContext('2d');
  const w = cv.width, h = cv.height, r = w * 0.4;
  ctx.fillStyle = '#080c13'; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(148,163,184,0.22)'; ctx.lineWidth = 1.4;
  ctx.beginPath(); ctx.arc(w/2, h/2, r, 0, Math.PI*2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(w/2-r, h/2); ctx.lineTo(w/2+r, h/2); ctx.moveTo(w/2, h/2-r); ctx.lineTo(w/2, h/2+r); ctx.stroke();
  const sx = Math.max(-1, Math.min(1, x || 0)), sy = Math.max(-1, Math.min(1, y || 0));
  ctx.fillStyle = 'rgba(56,189,248,0.25)'; ctx.beginPath(); ctx.arc(w/2 + sx*r*0.85, h/2 - sy*r*0.85, 11, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = '#38bdf8'; ctx.beginPath(); ctx.arc(w/2 + sx*r*0.85, h/2 - sy*r*0.85, 5.5, 0, Math.PI*2); ctx.fill();
}

function renderOsc() {
  const motors = (latestSnap && latestSnap.motors) || [];
  const m = motors[selectedSlot];
  if (m) {
    document.getElementById('oscTitle').textContent = `单关节实时示波器 · #${m.id} ${m.name}`;
    document.getElementById('oscReadout').textContent = `Pos ${fmt(m.pos_rad,3)} rad (${fmt(m.pos_deg,1)}°) · ${fmt(m.rpm,2)} RPM · ${fmt(m.current_a,2)} A`;
  }
  const times = historyPts.map(p => p.t);
  drawOscilloscope('cvMotor', [
    { name: 'Pos(rad)', color: '#38bdf8', fill: 'rgba(56,189,248,0.16)', vals: historyPts.map(p => p.pos ? p.pos[selectedSlot] : null) },
    { name: 'RPM', color: '#a78bfa', fill: null, vals: historyPts.map(p => p.rpm ? p.rpm[selectedSlot] : null) },
    { name: 'Curr(A)', color: '#f472b6', fill: null, vals: historyPts.map(p => p.curr ? p.curr[selectedSlot] : null) },
  ], times, true);
}

function renderMotorTable(snap) {
  const q = (document.getElementById('motorSearch').value || '').trim().toLowerCase();
  const tbody = document.getElementById('motorBody');
  const motors = snap.motors || [];
  let html = '';
  motors.forEach((m, idx) => {
    const g = m.group || '';
    if (activeGrp === 'leg' && !g.includes('leg')) return;
    if (activeGrp === 'waist' && g !== 'waist') return;
    if (activeGrp === 'arm' && !g.includes('arm')) return;
    if (activeGrp === 'head' && g !== 'head') return;
    if (q && !m.name.toLowerCase().includes(q) && !String(m.id).includes(q)) return;

    const rpmW = Math.min(100, Math.abs(m.rpm || 0) / 60 * 100);
    const curW = Math.min(100, Math.abs(m.current_a || 0) / 25 * 100);
    const tCol = (t) => t >= 70 ? '#fda4af' : (t >= 52 ? '#fcd34d' : '#86efac');
    const stTag = m.error ? `<span class="tag err">ERR ${m.error}</span>` : `<span class="tag ok">OK</span>`;
    html += `<tr class="clickable ${idx === selectedSlot ? 'selected' : ''}" data-slot="${idx}">
      <td class="l" style="color:var(--cyan); font-weight:600">#${m.id}</td>
      <td class="l" style="font-weight:600">${m.name}</td>
      <td class="l" style="color:var(--text-3)">${g}</td>
      <td>${fmt(m.pos_rad,4)}</td>
      <td>${fmt(m.pos_deg,2)}°</td>
      <td>${fmt(m.vel_rad_s,4)}</td>
      <td><div class="meter"><span>${fmt(m.rpm,2)}</span><div class="meter-bar"><div class="meter-fill" style="width:${rpmW}%;background:var(--cyan)"></div></div></div></td>
      <td><div class="meter"><span>${fmt(m.current_a,2)}</span><div class="meter-bar"><div class="meter-fill" style="width:${curW}%;background:var(--violet)"></div></div></div></td>
      <td style="color:${tCol(m.temp_c)}">${fmt(m.temp_c,1)}°</td>
      <td style="color:${tCol(m.mos_temp_c)}">${fmt(m.mos_temp_c,1)}°</td>
      <td>${stTag}</td>
    </tr>`;
  });
  tbody.innerHTML = html;
  tbody.querySelectorAll('tr.clickable').forEach(tr => {
    tr.onclick = () => {
      selectSlot(Number(tr.dataset.slot));
      document.querySelector('#navMenu .nav-item[data-view="overview"]').click();
    };
  });
}

function renderSyncView(snap) {
  const topics = snap.active_topics || {};
  const keys = Object.keys(topics).sort();
  document.getElementById('syncSummary').textContent = `${keys.length} 活跃 / ${snap.total_discovered_topics} 总发现`;

  const skewed = [];
  let html = '';
  for (const k of keys) {
    const t = topics[k];
    const h = t.health || 'ok';
    const tagCls = h === 'ok' ? 'ok' : (h === 'warn' ? 'warn' : 'err');
    const tagTxt = h === 'ok' ? '正常' : (h === 'warn' ? '偏慢' : '超时');
    const off = t.clock_offset_ms;
    let offHtml = '<span style="color:var(--text-3)">--</span>';
    if (off !== null && off !== undefined) {
      const absOff = Math.abs(off);
      if (absOff > 200) {
        skewed.push(`${k} (${(off / 1000).toFixed(2)}s)`);
        offHtml = `<span class="tag warn">${(off / 1000).toFixed(2)} s</span>`;
      } else {
        offHtml = `<span style="color:#86efac">${off.toFixed(1)} ms</span>`;
      }
    }
    html += `<tr>
      <td class="l" style="font-weight:500">${k}</td>
      <td style="color:var(--cyan)">${fmt(t.hz,1)} Hz</td>
      <td style="color:var(--text-3)">${fmt(t.period_ms,1)} ms</td>
      <td>${fmt(t.age_ms,2)} ms</td>
      <td><span class="tag ${tagCls}">${tagTxt}</span></td>
      <td>${offHtml}</td>
      <td style="color:var(--text-3)">${t.qos}</td>
      <td>${t.count}</td>
    </tr>`;
  }
  document.getElementById('topicBody').innerHTML = html;

  const banner = document.getElementById('clockBanner');
  const detail = document.getElementById('clockWarnDetail');
  if (skewed.length) {
    banner.className = 'notice warn';
    detail.innerHTML = `<strong>检测到跨板硬件时钟偏差（Jetson vs x86 未跑 PTP/NTP）：</strong> ${skewed.slice(0, 4).join('、')} —— 我们的同步器已使用本机统一单调到达时间（<code>recv_mono_ns</code>）消除该偏差，确保 50 Hz 数据帧严格同拍对齐。`;
  } else {
    banner.className = 'notice';
    detail.textContent = '全部传感器硬件时钟同步正常（偏差 < 200 ms）。';
  }
}

function renderPowerView(snap) {
  const bat = snap.battery;
  const pb = snap.power_board;
  if (bat) {
    document.getElementById('batMasterVal').textContent = `${fmt(bat.master_power_pct,0)}%`;
    document.getElementById('batMasterSub').textContent = `${fmt(bat.master_voltage_v,2)} V · ${fmt(bat.master_current_a,2)} A · PCB ${fmt(bat.master_pcb_temp_c,1)}°C`;
    const mb = document.getElementById('batMasterBar');
    mb.style.width = `${Math.max(0, Math.min(100, bat.master_power_pct || 0))}%`;
    mb.style.background = bat.master_power_pct < 20 ? '#f43f5e' : (bat.master_power_pct < 35 ? '#f59e0b' : '#22c55e');

    document.getElementById('batAuxVal').textContent = `${fmt(bat.little_power_pct,0)}%`;
    document.getElementById('batAuxSub').textContent = `${fmt(bat.little_voltage_v,2)} V · 母线 ${fmt(pb ? pb.bus_volt_v : null, 2)} V`;
    document.getElementById('batAuxBar').style.width = `${Math.max(0, Math.min(100, bat.little_power_pct || 0))}%`;
  }
  if (pb) {
    document.getElementById('pbFw').textContent = `FW ${pb.sw_version || '--'}`;
    const branches = [
      ['腿部 A (Leg A)', pb.branch_volts_v?.leg_a, pb.branch_currs_a?.leg_a, pb.mos_temps_c?.leg_a],
      ['腿部 B (Leg B)', pb.branch_volts_v?.leg_b, pb.branch_currs_a?.leg_b, pb.mos_temps_c?.leg_b],
      ['臂部 A (Arm A)', pb.branch_volts_v?.arm_a, pb.branch_currs_a?.arm_a, pb.mos_temps_c?.arm_a],
      ['臂部 B (Arm B)', pb.branch_volts_v?.arm_b, pb.branch_currs_a?.arm_b, pb.mos_temps_c?.arm_b],
      ['腰部 (Waist)', pb.branch_volts_v?.waist, pb.branch_currs_a?.waist, pb.mos_temps_c?.waist],
      ['头部 (Head)', pb.bus_volt_v, pb.branch_currs_a?.head, null],
    ];
    document.getElementById('branchGrid').innerHTML = branches.map(([name, v, c, t]) => `
      <div class="branch-card">
        <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
          <span style="font-weight:600;font-size:12px">${name}</span>
          <span class="num" style="font-size:11px;color:var(--cyan)">${fmt(v,2)} V</span>
        </div>
        <div class="num" style="font-size:16px;font-weight:700">${fmt(c,2)} A</div>
        <div class="num" style="font-size:11px;color:var(--text-3);margin-top:3px">MOS: ${t !== null && t !== undefined ? fmt(t,1) + '°C' : '--'}</div>
      </div>`).join('');
  }
  const pk = snap.power_keys;
  if (pk) {
    const items = [
      ['整机供电', pk.is_power_on ? 'ON' : 'OFF', pk.is_power_on],
      ['物理急停', pk.is_estop ? '触发!' : '正常', !pk.is_estop],
      ['遥控急停', pk.is_remote_estop ? '触发!' : '正常', !pk.is_remote_estop],
      ['电池锁止', pk.is_battery_unlock ? '解锁风险!' : '已锁紧', !pk.is_battery_unlock],
      ['关机状态', pk.is_shutting_down ? '关机中' : '运行中', !pk.is_shutting_down],
    ];
    document.getElementById('interlockGrid').innerHTML = items.map(([k, v, ok]) => `
      <div class="il-item ${ok ? 'safe' : 'danger'}">
        <div style="font-size:10.5px;color:var(--text-2)">${k}</div>
        <div style="font-weight:700;margin-top:3px;color:${ok ? '#86efac' : '#fda4af'}">${v}</div>
      </div>`).join('');
  }
  const sb = snap.sbus;
  const sbStat = snap.active_topics && snap.active_topics['/sbus_data/event'];
  document.getElementById('sbusHz').textContent = sbStat ? `${fmt(sbStat.hz,1)} Hz` : '-- Hz';
  if (sb) {
    drawStick('cvSbusL', sb.sticks[0], sb.sticks[1], 'L');
    drawStick('cvSbusR', sb.sticks[2], sb.sticks[3], 'R');
    document.getElementById('sbusLVal').textContent = `L: ${fmt(sb.sticks[0],2)}, ${fmt(sb.sticks[1],2)}`;
    document.getElementById('sbusRVal').textContent = `R: ${fmt(sb.sticks[2],2)}, ${fmt(sb.sticks[3],2)}`;
    const b = sb.buttons || {};
    document.getElementById('swGrid').innerHTML = 'abcdefgh'.split('').map(k =>
      `<div class="sw-pill"><div style="color:var(--text-3);font-size:10px">${k.toUpperCase()}</div><div style="font-weight:700;color:var(--cyan)">${b[k] ?? 0}</div></div>`
    ).join('');
  }
}

function renderAll() {
  const snap = latestSnap;
  if (!snap) return;
  const lastPt = historyPts.length ? historyPts[historyPts.length - 1] : null;

  // Sidebar & Header
  document.getElementById('liveChip').className = 'live-chip';
  document.getElementById('liveText').textContent = 'LIVE · 12 Hz';
  document.getElementById('modeChip').textContent = (snap.mode || 'READ_ONLY').toUpperCase();
  document.getElementById('fsmChip').textContent = `FSM: ${lastPt ? lastPt.fsm : 'READ_ONLY'}`;
  document.getElementById('recMeta').textContent = `${snap.recorded_ticks} frames · ${fmt(snap.elapsed_s,1)}s`;
  document.getElementById('distroInfo').textContent = `ROS 2 ${snap.ros_distro} · Domain ${snap.ros_domain_id}`;
  document.getElementById('navMotorCnt').textContent = snap.motor_count;
  document.getElementById('navTopicCnt').textContent = Object.keys(snap.active_topics || {}).length;
  document.getElementById('navBatPct').textContent = snap.battery ? `${fmt(snap.battery.master_power_pct,0)}%` : '--%';

  const pk = snap.power_keys;
  const esEl = document.getElementById('estopChip');
  if (pk) {
    const es = pk.is_estop || pk.is_remote_estop;
    esEl.textContent = es ? 'E-STOP: 触发!' : 'E-STOP: 正常';
    esEl.className = 'chip ' + (es ? 'err' : 'ok');
  }
  const nErr = (snap.motors_with_errors || []).length;
  const errEl = document.getElementById('errChip');
  errEl.textContent = `故障: ${nErr}`;
  errEl.className = 'chip num ' + (nErr > 0 ? 'err' : 'ok');

  // Overview KPIs
  const im = snap.imu_status;
  if (im) {
    document.getElementById('kpiTilt').textContent = `${fmt(im.tilt_deg, 2)}°`;
    document.getElementById('kpiImuSub').textContent = `Roll ${fmt(im.euler_deg[0],2)}° · Pitch ${fmt(im.euler_deg[1],2)}° · Yaw ${fmt(im.euler_deg[2],1)}°`;
  }
  const tImu = snap.active_topics && snap.active_topics['/imu/status'];
  const tLeg = snap.active_topics && snap.active_topics['/leg/status'];
  document.getElementById('kpiImuHz').textContent = tImu ? `${fmt(tImu.hz,1)} Hz · ${fmt(tImu.age_ms,2)}ms` : '--';
  document.getElementById('kpiLegHz').textContent = tLeg ? `${fmt(tLeg.hz,1)} Hz` : '--';

  if (lastPt) {
    document.getElementById('kpiLoad').textContent = `${fmt(lastPt.max_rpm,2)} RPM`;
    document.getElementById('kpiLoadSub').textContent = `峰值电流 ${fmt(lastPt.max_curr,2)} A · 腿部延迟 ${fmt(lastPt.leg_age,2)} ms`;
    document.getElementById('kpiTemp').textContent = `${fmt(lastPt.max_temp,1)}°C / ${fmt(lastPt.max_mos,1)}°C`;
  }
  const motors = snap.motors || [];
  if (motors.length) {
    const hottest = motors.reduce((a, b) => ((b.mos_temp_c || 0) > (a.mos_temp_c || 0) ? b : a), motors[0]);
    document.getElementById('kpiTempSub').textContent = `热点: #${hottest.id} ${hottest.name} (MOS ${fmt(hottest.mos_temp_c,1)}°C)`;
  }
  document.getElementById('kpiCpu').textContent = snap.x86_temp_c !== null ? `x86 ${fmt(snap.x86_temp_c,1)}°C` : 'x86 --°C';

  if (snap.battery) {
    const b = snap.battery;
    document.getElementById('kpiBat').textContent = `${fmt(b.master_power_pct,0)}% · ${fmt(b.master_voltage_v,1)}V`;
    document.getElementById('kpiBatSub').textContent = `母线 ${fmt(snap.power_board?.bus_volt_v,2)}V · 电流 ${fmt(b.master_current_a,2)}A · 辅电 ${fmt(b.little_power_pct,0)}%`;
  }
  document.getElementById('kpiPwrState').textContent = pk ? (pk.is_power_on ? 'PWR ON' : 'PWR OFF') : '--';

  // Active view rendering
  if (activeView === 'overview') {
    renderHumanoid(snap);
    drawHorizon(im);
    const pa = snap.parallel_ankle;
    if (pa) {
      document.getElementById('ankleBeTag').textContent = pa.backend;
      drawAnkleWidget('cvAnkleL', pa.serial_pos_deg[0], pa.serial_pos_deg[1]);
      drawAnkleWidget('cvAnkleR', pa.serial_pos_deg[2], pa.serial_pos_deg[3]);
      document.getElementById('ankLText').textContent = `P:${fmt(pa.serial_pos_deg[0],1)}° R:${fmt(pa.serial_pos_deg[1],2)}°`;
      document.getElementById('ankRText').textContent = `P:${fmt(pa.serial_pos_deg[2],1)}° R:${fmt(pa.serial_pos_deg[3],2)}°`;
    }
    renderOsc();
    const times = historyPts.map(p => p.t);
    drawOscilloscope('cvImu', [
      { name: 'Roll', color: '#38bdf8', fill: 'rgba(56,189,248,0.12)', vals: historyPts.map(p => p.roll) },
      { name: 'Pitch', color: '#22c55e', fill: 'rgba(34,197,94,0.10)', vals: historyPts.map(p => p.pitch) },
      { name: 'Tilt', color: '#f59e0b', fill: null, vals: historyPts.map(p => p.tilt) },
    ], times, false);
    const tOdom = snap.active_topics && snap.active_topics['/hric/loc/pose'];
    document.getElementById('odomMeta').textContent = tOdom ? `${fmt(tOdom.hz,1)} Hz` : '--';
    drawOdom(historyPts);
  } else if (activeView === 'motors') {
    renderMotorTable(snap);
  } else if (activeView === 'sync') {
    renderSyncView(snap);
  } else if (activeView === 'power') {
    renderPowerView(snap);
  }
}

let streamHz = 5;
let eventSource = null;
let bwBytes = 0;
let bwSince = performance.now();

function loadRuns() {
  fetch('/api/runs').then(r => r.json()).then(list => {
    document.getElementById('navRunCnt').textContent = list.length;
    const tb = document.getElementById('runsBody');
    if (!tb) return;
    if (!list.length) {
      tb.innerHTML = '<tr><td colspan="6" class="l" style="color:var(--text-3)">暂无本地录包记录</td></tr>';
      return;
    }
    tb.innerHTML = list.map(r => `<tr>
      <td class="l" style="font-weight:600">${r.name}</td>
      <td>${r.is_active ? '<span class="tag ok">录制中 LIVE</span>' : '<span class="tag muted">已完成</span>'}</td>
      <td>${r.frames ?? '--'}</td>
      <td>${r.npz_kb !== null ? (r.npz_kb > 1024 ? (r.npz_kb/1024).toFixed(2)+' MB' : r.npz_kb+' KB') : '--'}</td>
      <td>${r.csv_kb !== null ? (r.csv_kb > 1024 ? (r.csv_kb/1024).toFixed(2)+' MB' : r.csv_kb+' KB') : '--'}</td>
      <td class="l" style="display:flex;gap:6px;">
        ${r.has_npz ? `<a class="btn" href="/api/runs/${encodeURIComponent(r.name)}/npz">NPZ</a>` : ''}
        ${r.has_csv ? `<a class="btn" href="/api/runs/${encodeURIComponent(r.name)}/csv">CSV</a>` : ''}
        ${r.has_meta ? `<a class="btn" href="/api/runs/${encodeURIComponent(r.name)}/meta" target="_blank">Meta</a>` : ''}
      </td>
    </tr>`).join('');
  }).catch(() => {});
}
document.getElementById('refreshRunsBtn').onclick = loadRuns;
document.querySelectorAll('#rateSeg button').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('#rateSeg button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    streamHz = Number(b.dataset.hz) || 5;
    connectSSE();
  };
});
document.querySelector('#navMenu .nav-item[data-view="runs"]').addEventListener('click', loadRuns);

function applyPayload(payload, byteLen) {
  latestSnap = payload.snapshot;
  if (payload.history) {
    historyPts = payload.history;
  } else if (payload.delta && payload.delta.length) {
    historyPts.push(...payload.delta);
    if (historyPts.length > 260) historyPts = historyPts.slice(historyPts.length - 260);
  }
  if (byteLen) {
    bwBytes += byteLen;
    const now = performance.now();
    if (now - bwSince >= 1000) {
      const kbps = (bwBytes / 1024) / ((now - bwSince) / 1000);
      document.getElementById('bwChip').textContent = `${kbps.toFixed(1)} KB/s`;
      bwBytes = 0; bwSince = now;
    }
  }
  renderAll();
  document.getElementById('liveText').textContent = `LIVE · ${streamHz} Hz`;
}

function connectSSE() {
  if (eventSource) { try { eventSource.close(); } catch (e) {} eventSource = null; }
  fetch('/api/snapshot').then(r => r.json()).then(p => applyPayload(p, 0)).catch(() => {});
  loadRuns();
  if (location.search.includes('static=1')) return;
  const es = new EventSource(`/api/stream?hz=${streamHz}`);
  eventSource = es;
  let needsBackfill = false;
  es.onopen = () => {
    if (needsBackfill) {
      needsBackfill = false;
      fetch('/api/snapshot').then(r => r.json()).then(p => applyPayload(p, 0)).catch(() => {});
    }
  };
  es.onmessage = ev => {
    if (paused) return;
    try { applyPayload(JSON.parse(ev.data), ev.data.length); } catch (e) {}
  };
  es.onerror = () => {
    needsBackfill = true;
    document.getElementById('liveChip').className = 'live-chip off';
    document.getElementById('liveText').textContent = 'Wi-Fi 重连中...';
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
    """Optional background read-only HTTP + SSE live telemetry cockpit."""

    def __init__(
        self,
        recorder: Any,
        *,
        host: str = "0.0.0.0",
        port: int = 8766,
        stream_hz: float = 12.0,
    ) -> None:
        self.recorder = recorder
        self.host = str(host)
        self.port = int(port)
        self.stream_dt = 1.0 / max(1.0, float(stream_hz))
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_ev = threading.Event()

    def _build_payload(self, history_limit: int = 250) -> bytes:
        data = {
            "snapshot": self.recorder.snapshot_summary(),
            "history": self.recorder.get_recent_history(history_limit),
        }
        return json.dumps(_json_clean(data), separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def _build_delta_payload(self, since_seq: int) -> tuple[bytes, int]:
        """Ultra-light wireless SSE frame: snapshot + ONLY new plot points since `since_seq`."""
        delta = self.recorder.get_recent_history(limit=60, since_seq=since_seq)
        new_seq = int(delta[-1]["seq"]) if delta else since_seq
        data = {
            "snapshot": self.recorder.snapshot_summary(),
            "delta": delta,
        }
        return json.dumps(_json_clean(data), separators=(",", ":"), ensure_ascii=False).encode("utf-8"), new_seq

    def _list_runs(self) -> List[Dict[str, Any]]:
        out_dir = getattr(self.recorder, "out_dir", None)
        if not out_dir:
            return []
        cur_dir = Path(out_dir).resolve()
        base_dir = cur_dir.parent
        if not base_dir.is_dir():
            return []
        runs: List[Dict[str, Any]] = []
        for entry in sorted(base_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not entry.is_dir():
                continue
            npz_p = entry / "synced_telemetry.npz"
            csv_p = entry / "synced_summary.csv"
            meta_p = entry / "meta.json"
            if not (npz_p.is_file() or csv_p.is_file() or meta_p.is_file()):
                continue
            frames = None
            if entry.resolve() == cur_dir:
                frames = int(getattr(self.recorder, "_recorded_ticks", 0))
            elif meta_p.is_file():
                try:
                    frames = json.loads(meta_p.read_text(encoding="utf-8")).get("recorded_ticks")
                except Exception:
                    pass
            runs.append(
                {
                    "name": entry.name,
                    "is_active": entry.resolve() == cur_dir,
                    "frames": frames,
                    "has_npz": npz_p.is_file(),
                    "has_csv": csv_p.is_file(),
                    "has_meta": meta_p.is_file(),
                    "npz_kb": round(npz_p.stat().st_size / 1024.0, 1) if npz_p.is_file() else None,
                    "csv_kb": round(csv_p.stat().st_size / 1024.0, 1) if csv_p.is_file() else None,
                }
            )
        return runs[:50]

    def start(self) -> str:
        dashboard = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_bytes(
                self,
                body: bytes,
                content_type: str,
                status: int = HTTPStatus.OK,
                filename: Optional[str] = None,
                allow_gzip: bool = True,
            ) -> None:
                use_gz = (
                    allow_gzip
                    and len(body) >= 1024
                    and "gzip" in (self.headers.get("Accept-Encoding") or "").lower()
                )
                payload = gzip.compress(body, compresslevel=5) if use_gz else body
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                if use_gz:
                    self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                if filename:
                    self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)
                if path in ("/", "/index.html"):
                    self._send_bytes(DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if path == "/api/snapshot":
                    self._send_bytes(dashboard._build_payload(250), "application/json; charset=utf-8")
                    return
                if path == "/api/history":
                    body = json.dumps(_json_clean(dashboard.recorder.get_recent_history(300))).encode("utf-8")
                    self._send_bytes(body, "application/json; charset=utf-8")
                    return
                if path == "/api/runs":
                    body = json.dumps(dashboard._list_runs(), ensure_ascii=False).encode("utf-8")
                    self._send_bytes(body, "application/json; charset=utf-8")
                    return
                if path.startswith("/api/runs/"):
                    parts = path.strip("/").split("/")
                    if len(parts) == 4:
                        _, _, run_name, kind = parts
                        out_dir = getattr(dashboard.recorder, "out_dir", None)
                        if out_dir and "/" not in run_name and ".." not in run_name:
                            run_dir = (Path(out_dir).resolve().parent / run_name).resolve()
                            if run_dir.parent == Path(out_dir).resolve().parent and run_dir.is_dir():
                                fmap = {
                                    "npz": ("synced_telemetry.npz", "application/octet-stream", False),
                                    "csv": ("synced_summary.csv", "text/csv; charset=utf-8", True),
                                    "meta": ("meta.json", "application/json; charset=utf-8", True),
                                }
                                if kind in fmap:
                                    fname, ctype, gz = fmap[kind]
                                    fp = run_dir / fname
                                    if fp.is_file():
                                        self._send_bytes(fp.read_bytes(), ctype, filename=f"{run_name}_{fname}", allow_gzip=gz)
                                        return
                    self._send_bytes(b"Run file not found.\n", "text/plain", status=HTTPStatus.NOT_FOUND)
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
                    try:
                        req_hz = float(qs.get("hz", [5.0])[0])
                    except Exception:
                        req_hz = 5.0
                    dt = 1.0 / max(1.0, min(15.0, req_hz))
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    last_seq = 0
                    recent = dashboard.recorder.get_recent_history(limit=1)
                    if recent:
                        last_seq = int(recent[-1].get("seq", 0))
                    try:
                        while not dashboard._stop_ev.is_set():
                            payload, last_seq = dashboard._build_delta_payload(last_seq)
                            self.wfile.write(b"data: " + payload + b"\n\n")
                            self.wfile.flush()
                            time.sleep(dt)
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
