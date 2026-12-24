"""Swiss High-Design (International Typographic / Braun) Real-Time Web Telemetry Cockpit for Tiangong 3.

SAFETY GUARANTEE:
  Strictly READ-ONLY HTTP server (GET endpoints only, ZERO motor/control actions).
  Zero external dependencies (Python stdlib `http.server` + Delta SSE).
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
from urllib.parse import parse_qs, unquote, urlparse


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
<html lang="zh-CN" data-theme="swiss">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tiangong 3 · Swiss Telemetry</title>
<style>
  /* Swiss International / Braun High-Design Palette (Default Light Studio Paper) */
  :root, [data-theme="swiss"] {
    --bg: #f2f0ea;
    --bg-panel: #f8f7f3;
    --card: #ffffff;
    --card-hi: #f2f0ea;
    --surface: #faf9f5;
    --border: #e3e0d7;
    --border-hi: #141413;
    --text: #141413;
    --text-2: #5b5953;
    --text-3: #96938a;
    --accent: #e5481f;       /* Braun Signal Vermilion */
    --cobalt: #1b5cd6;       /* Swiss International Blue */
    --forest: #128258;       /* Instrument Emerald */
    --ochre: #c4820e;        /* Braun Ochre */
    --violet: #6d52c9;
    --err: #d92d20;
    --capsule-fill: #e7e4dc;
    --capsule-stroke: #c4c0b5;
    --capsule-hi: rgba(255,255,255,0.72);
    --radius: 4px;
  }
  /* Optional High-Contrast Charcoal Dark Mode */
  [data-theme="dark"] {
    --bg: #111214;
    --bg-panel: #151619;
    --card: #181a1e;
    --card-hi: #22252b;
    --surface: #131417;
    --border: #282b32;
    --border-hi: #e8e6df;
    --text: #f4f3ee;
    --text-2: #a5a39c;
    --text-3: #6e6c66;
    --accent: #e07a5f;
    --cobalt: #7dd3fc;
    --forest: #6ee7b7;
    --ochre: #fbbf24;
    --violet: #c4b5fd;
    --err: #f87171;
    --capsule-fill: #24272e;
    --capsule-stroke: #3c414d;
    --capsule-hi: rgba(255,255,255,0.08);
  }

  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: "Helvetica Neue", "Inter", -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans CJK SC", sans-serif;
    font-size: 12.5px;
    line-height: 1.42;
    display: flex;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }
  .num {
    font-family: "JetBrains Mono", "SFMono-Regular", ui-monospace, Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
  }
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

  /* Swiss Modular Left Rail */
  .sidebar {
    width: 204px; flex-shrink: 0;
    background: var(--bg-panel);
    border-right: 1px solid var(--border);
    display: flex; flex-direction: column;
    padding: 18px 14px 14px;
  }
  .logo {
    padding-bottom: 16px; border-bottom: 2px solid var(--text); margin-bottom: 16px;
  }
  .logo-top { display: flex; align-items: center; justify-content: space-between; }
  .logo-title { font-weight: 700; font-size: 16px; letter-spacing: -0.035em; color: var(--text); }
  .logo-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--accent); display: inline-block; }
  .logo-sub { font-size: 10px; text-transform: uppercase; letter-spacing: 0.12em; color: var(--text-3); margin-top: 3px; }

  .nav-group-label {
    font-size: 9.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.12em;
    color: var(--text-3); padding: 0 4px 8px;
  }
  .nav { display: flex; flex-direction: column; gap: 2px; flex: 1; }
  .nav-item {
    position: relative;
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 8px 8px; border-radius: var(--radius); cursor: pointer;
    color: var(--text-2); font-weight: 500; transition: background 0.1s, color 0.1s;
    user-select: none;
  }
  .nav-item-l { display: flex; align-items: center; gap: 9px; min-width: 0; }
  .nav-idx { font-size: 10px; color: var(--text-3); width: 14px; }
  .nav-item:hover { background: var(--card-hi); color: var(--text); }
  .nav-item.active {
    background: var(--text); color: var(--card); font-weight: 600;
  }
  .nav-item.active .nav-idx { color: var(--accent); }
  .nav-badge {
    font-size: 10px; padding: 1px 5px; border-radius: 2px; font-weight: 600;
    color: var(--text-3);
  }
  .nav-item.active .nav-badge { color: var(--card); opacity: 0.85; }
  .nav-badge.warn { color: var(--accent); }

  .sidebar-footer {
    border-top: 1px solid var(--border); padding-top: 12px; margin-top: 10px;
    font-size: 10.5px; color: var(--text-3);
  }
  .rec-box {
    display: flex; align-items: center; gap: 8px;
    padding: 8px 9px; border-radius: var(--radius);
    background: var(--card); border: 1px solid var(--border);
    margin-bottom: 9px;
  }
  .rec-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; background: var(--accent); animation: pulse 1.6s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.25; } }
  .kbd-hint { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; font-size: 9.5px; color: var(--text-3); }
  .kbd {
    display: inline-block; padding: 0 4px; border-radius: 2px;
    background: var(--card); border: 1px solid var(--border);
    color: var(--text-2); font-family: ui-monospace, monospace; font-size: 9.5px;
  }

  /* Main Area */
  .main { flex: 1; display: flex; flex-direction: column; min-width: 0; overflow: hidden; }
  .header {
    height: 48px; flex-shrink: 0;
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 0 20px; background: var(--bg-panel);
    border-bottom: 1px solid var(--border);
  }
  .header-left, .header-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .live-chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 8px; border-radius: 2px; font-size: 11px; font-weight: 700; letter-spacing: 0.03em;
    background: var(--card); border: 1px solid var(--border); color: var(--text);
  }
  .live-chip .live-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--forest); }
  .live-chip.off { border-color: var(--err); color: var(--err); }
  .live-chip.off .live-dot { background: var(--err); }

  .chip {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 3px 7px; border-radius: 2px; font-size: 10.5px; font-weight: 600;
    background: transparent; border: 1px solid var(--border); color: var(--text-2);
  }
  .chip.ok { color: var(--forest); border-color: rgba(18,130,88,0.28); }
  .chip.warn { color: var(--ochre); border-color: rgba(196,130,14,0.35); }
  .chip.err { color: #fff; background: var(--err); border-color: var(--err); }

  .btn {
    cursor: pointer; padding: 4px 9px; border-radius: 2px; font-size: 11px; font-weight: 600;
    background: var(--card); border: 1px solid var(--border); color: var(--text-2);
    text-decoration: none; transition: all 0.1s; display: inline-flex; align-items: center; gap: 5px;
  }
  .btn:hover { border-color: var(--border-hi); color: var(--text); }
  .btn.active { background: var(--text); border-color: var(--text); color: var(--card); }

  .alert-ribbon {
    display: none; align-items: center; justify-content: space-between; gap: 10px;
    padding: 7px 20px; font-size: 11.5px; font-weight: 600;
    border-bottom: 1px solid var(--ochre);
    background: rgba(196,130,14,0.12); color: var(--ochre);
  }
  .alert-ribbon.show { display: flex; }
  .alert-ribbon.crit { border-bottom-color: var(--err); background: var(--err); color: #fff; }

  .content { flex: 1; overflow-y: auto; padding: 14px 20px 24px; }
  .view { display: none; }
  .view.active { display: block; }

  /* Swiss Modular Grids */
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 10px; }
  .hero-grid { display: grid; grid-template-columns: 282px 244px 1fr; gap: 10px; margin-bottom: 10px; }
  .row-2 { display: grid; grid-template-columns: 1.48fr 1fr; gap: 10px; margin-bottom: 10px; }
  .row-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px; }
  @media (max-width: 1320px) {
    .hero-grid { grid-template-columns: 274px 1fr; }
    .hero-grid > :nth-child(3) { grid-column: 1 / -1; }
  }
  @media (max-width: 980px) {
    .sidebar { width: 56px; padding: 12px 6px; }
    .logo-sub, .nav-label, .nav-badge, .nav-group-label, .sidebar-footer { display: none; }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .hero-grid, .row-2, .row-eq { grid-template-columns: 1fr; }
  }

  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 13px 15px;
    position: relative;
    overflow: hidden;
    min-width: 0;
  }
  .card-hd {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    margin-bottom: 10px; padding-bottom: 7px; border-bottom: 1px solid var(--border);
  }
  .card-title {
    font-size: 10.5px; font-weight: 700; color: var(--text);
    text-transform: uppercase; letter-spacing: 0.09em;
    display: inline-flex; align-items: center; gap: 6px;
  }
  .card-title::before {
    content: ""; width: 5px; height: 5px; background: var(--accent); display: inline-block;
  }
  .card-meta { font-size: 10.5px; color: var(--text-3); }

  .kpi-card { padding: 12px 15px; }
  .kpi-card .card-hd { margin-bottom: 8px; padding-bottom: 0; border-bottom: none; }
  .kpi-card .card-title { color: var(--text-2); }
  .kpi-card .card-title::before { display: none; }
  .kpi-row { display: flex; align-items: flex-end; justify-content: space-between; gap: 8px; }
  .kpi-val { font-size: 23px; font-weight: 700; letter-spacing: -0.04em; color: var(--text); line-height: 1.1; white-space: nowrap; }
  .kpi-sub { font-size: 10.5px; color: var(--text-3); margin-top: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  canvas.spark { width: 68px; height: 26px; display: block; flex-shrink: 0; }
  .kpi-bar-wrap { width: 100%; height: 4px; background: var(--bg); margin-top: 8px; overflow: hidden; }
  .kpi-bar-fill { height: 100%; transition: width 0.25s ease; }

  .seg { display: inline-flex; background: var(--bg); border: 1px solid var(--border); border-radius: 2px; padding: 1px; gap: 1px; }
  .seg button {
    border: none; background: transparent; color: var(--text-2); cursor: pointer;
    padding: 2px 7px; border-radius: 2px; font-size: 10.5px; font-weight: 600; white-space: nowrap;
  }
  .seg button:hover { color: var(--text); }
  .seg button.active { background: var(--text); color: var(--card); }

  /* Sculpted Swiss CAD / MuJoCo Capsule Humanoid Stage */
  .body-stage {
    position: relative; display: flex; flex-direction: column; align-items: center; justify-content: space-between;
    background: var(--surface);
    border: 1px solid var(--border); border-radius: 3px; padding: 6px 8px 8px; min-height: 334px;
  }
  .joint-node { cursor: pointer; transition: r 0.1s; }
  .joint-node:hover { stroke: var(--text); stroke-width: 2px; }
  .heat-legend {
    width: 100%; display: flex; align-items: center; gap: 8px; padding: 4px 4px 0;
    font-size: 9.5px; color: var(--text-3);
  }
  .heat-bar {
    flex: 1; height: 4px; border-radius: 1px;
    background: linear-gradient(90deg, #128258 0%, #1b5cd6 38%, #c4820e 72%, #e5481f 100%);
  }
  .hover-tip {
    width: 100%; margin-top: 6px; border-top: 1px solid var(--border);
    padding: 5px 4px 0; font-size: 10.5px; color: var(--text); font-weight: 500; text-align: center;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }

  /* Canvas Plots */
  canvas.plot { width: 100%; display: block; border-radius: 2px; background: var(--surface); border: 1px solid var(--border); }
  .plot-toolbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 8px; }
  .quick-pills, .series-pills { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
  .qbtn {
    cursor: pointer; font-size: 10px; padding: 2px 7px; border-radius: 2px; font-weight: 600;
    background: var(--surface); border: 1px solid var(--border); color: var(--text-2);
  }
  .qbtn:hover { border-color: var(--border-hi); color: var(--text); }
  .qbtn.active { background: var(--text); border-color: var(--text); color: var(--card); }

  .spill {
    cursor: pointer; font-size: 10px; padding: 2px 7px; border-radius: 2px; font-weight: 600;
    border: 1px solid var(--border); background: var(--surface); color: var(--text-3);
    display: inline-flex; align-items: center; gap: 5px;
  }
  .spill:hover { border-color: var(--border-hi); color: var(--text); }
  .spill.on { color: var(--text); border-color: var(--border-hi); background: var(--card); }
  .sdot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; }
  .pill-sep { width: 1px; height: 13px; background: var(--border); margin: 0 2px; }
  .smooth-bar {
    display: flex; align-items: center; gap: 6px; padding: 4px 8px; margin-bottom: 6px;
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    font-size: 10.5px; color: var(--text-2); flex-wrap: wrap;
  }
  .smooth-bar input[type="range"] {
    width: 112px; height: 4px; accent-color: var(--accent); cursor: pointer;
  }
  .smooth-val { min-width: 58px; font-weight: 700; color: var(--text); }

  .hover-readout {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    font-size: 10.5px; color: var(--text-2); margin-top: 6px; min-height: 16px;
  }

  /* Tables */
  .toolbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }
  .search {
    background: var(--surface); border: 1px solid var(--border); border-radius: 2px;
    padding: 5px 10px; color: var(--text); font-size: 12px; width: 210px; outline: none;
  }
  .search:focus { border-color: var(--border-hi); }
  .tbl-wrap { overflow: auto; max-height: 560px; border-radius: 2px; border: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  th, td { padding: 7px 10px; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }
  th {
    position: sticky; top: 0; background: var(--bg-panel); color: var(--text-2);
    font-weight: 700; font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.08em; z-index: 2;
  }
  th.sortable { cursor: pointer; user-select: none; }
  th.sortable:hover { color: var(--accent); }
  td.l, th.l { text-align: left; }
  tbody tr.clickable { cursor: pointer; }
  tbody tr.clickable:hover { background: var(--card-hi); }
  tbody tr.selected { background: var(--bg); font-weight: 600; }

  .meter { display: inline-flex; align-items: center; gap: 6px; justify-content: flex-end; }
  .meter-bar { width: 48px; height: 4px; background: var(--bg); overflow: hidden; }
  .meter-fill { height: 100%; }

  .tag { display: inline-block; padding: 1px 6px; border-radius: 2px; font-size: 10px; font-weight: 700; border: 1px solid transparent; }
  .tag.ok { border-color: rgba(18,130,88,0.3); color: var(--forest); }
  .tag.warn { border-color: rgba(196,130,14,0.35); color: var(--ochre); }
  .tag.err { background: var(--err); color: #fff; }
  .tag.muted { border-color: var(--border); color: var(--text-3); }

  .notice {
    padding: 10px 14px; border-radius: 2px; margin-bottom: 10px; font-size: 12px;
    background: var(--card); border: 1px solid var(--border); border-left: 3px solid var(--text); color: var(--text-2);
  }
  .notice.warn { border-left-color: var(--ochre); }

  .branch-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
  .branch-card { background: var(--surface); border: 1px solid var(--border); border-radius: 2px; padding: 9px 11px; }
  .interlock-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 7px; margin-top: 8px; }
  .il-item { padding: 8px 6px; border-radius: 2px; text-align: center; background: var(--surface); border: 1px solid var(--border); }
  .il-item.safe { border-top: 2px solid var(--forest); }
  .il-item.danger { border-top: 2px solid var(--err); background: rgba(217,45,32,0.08); }
  .sbus-deck { display: flex; align-items: center; justify-content: space-around; flex-wrap: wrap; gap: 12px; padding: 6px 0; }
  .sw-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; }
  .sw-pill { padding: 5px 9px; border-radius: 2px; background: var(--surface); border: 1px solid var(--border); text-align: center; font-size: 11px; }
</style>
</head>
<body>
  <aside class="sidebar">
    <div class="logo">
      <div class="logo-top">
        <span class="logo-title">TIANGONG 3</span>
        <span class="logo-dot"></span>
      </div>
      <div class="logo-sub">XMIMIC TELEMETRY · CH</div>
    </div>
    <div class="nav-group-label" data-zh="索引" data-en="INDEX">索引</div>
    <nav class="nav" id="navMenu">
      <div class="nav-item active" data-view="overview">
        <span class="nav-item-l"><span class="nav-idx num">01</span><span class="nav-label" data-zh="总览示波" data-en="Overview">总览示波</span></span>
        <span class="nav-badge num">LIVE</span>
      </div>
      <div class="nav-item" data-view="motors">
        <span class="nav-item-l"><span class="nav-idx num">02</span><span class="nav-label" data-zh="31 电机" data-en="31 Motors">31 电机</span></span>
        <span class="nav-badge num" id="navMotorCnt">31</span>
      </div>
      <div class="nav-item" data-view="sync">
        <span class="nav-item-l"><span class="nav-idx num">03</span><span class="nav-label" data-zh="时间同步" data-en="Sync &amp; ROS">时间同步</span></span>
        <span class="nav-badge num" id="navTopicCnt">--</span>
      </div>
      <div class="nav-item" data-view="power">
        <span class="nav-item-l"><span class="nav-idx num">04</span><span class="nav-label" data-zh="电源遥控" data-en="Power &amp; SBUS">电源遥控</span></span>
        <span class="nav-badge num" id="navBatPct">--%</span>
      </div>
      <div class="nav-item" data-view="runs">
        <span class="nav-item-l"><span class="nav-idx num">05</span><span class="nav-label" data-zh="录包回传" data-en="Flight Logs">录包回传</span></span>
        <span class="nav-badge num" id="navRunCnt">--</span>
      </div>
    </nav>
    <div class="sidebar-footer">
      <div class="rec-box">
        <span class="rec-dot"></span>
        <div style="min-width:0">
          <div style="font-weight:700; font-size:10.5px; color:var(--text)" data-zh="50Hz 同步录制" data-en="50Hz Sync REC">50Hz 同步录制</div>
          <div id="recMeta" class="num" style="font-size:10px; color:var(--text-3)">0 frames · 0.0s</div>
        </div>
      </div>
      <div id="distroInfo" class="num">ROS 2 · Domain 0</div>
      <div class="kbd-hint">
        <span><span class="kbd">1-5</span> 视图</span>
        <span><span class="kbd">Space</span> 暂停</span>
        <span><span class="kbd">[ ]</span> 关节</span>
        <span><span class="kbd">N</span> 归一</span>
      </div>
    </div>
  </aside>

  <div class="main">
    <header class="header">
      <div class="header-left">
        <span id="liveChip" class="live-chip off"><span class="live-dot"></span><span id="liveText">CONNECTING</span></span>
        <span id="modeChip" class="chip num">READ-ONLY</span>
        <span id="fsmChip" class="chip num">FSM: READ_ONLY</span>
        <span id="estopChip" class="chip num">E-STOP: --</span>
        <span id="errChip" class="chip ok num">故障: 0</span>
      </div>
      <div class="header-right">
        <div class="seg" id="rateSeg" title="刷新率">
          <button data-hz="2">2Hz</button>
          <button class="active" data-hz="5">5Hz</button>
          <button data-hz="10">10Hz</button>
        </div>
        <span id="bwChip" class="chip num">-- KB/s</span>
        <button id="themeBtn" class="btn num" title="Swiss Light / Dark">DARK</button>
        <button id="langBtn" class="btn num">EN</button>
        <button id="pauseBtn" class="btn" data-zh="暂停" data-en="Pause">暂停</button>
        <a class="btn num" href="/api/download/csv" target="_blank">CSV</a>
        <a class="btn num" href="/api/download/meta" target="_blank">META</a>
      </div>
    </header>

    <div id="alertRibbon" class="alert-ribbon">
      <span id="alertText"></span>
      <span id="alertMeta" class="num" style="font-size:10.5px;"></span>
    </div>

    <div class="content">
      <!-- VIEW 1: OVERVIEW -->
      <section class="view active" id="view-overview">
        <div class="kpi-grid">
          <div class="card kpi-card">
            <div class="card-hd">
              <span class="card-title" data-zh="躯干 IMU 倾角" data-en="Pelvis IMU Tilt">躯干 IMU 倾角</span>
              <span id="kpiImuHz" class="card-meta num">-- Hz</span>
            </div>
            <div class="kpi-row">
              <div id="kpiTilt" class="kpi-val num">--°</div>
              <canvas id="cvSparkTilt" class="spark" data-h="26"></canvas>
            </div>
            <div id="kpiImuSub" class="kpi-sub num">R --° · P --° · Y --°</div>
          </div>

          <div class="card kpi-card">
            <div class="card-hd">
              <span class="card-title" data-zh="31 电机峰值负载" data-en="Peak Speed / Load">31 电机峰值负载</span>
              <span id="kpiLegHz" class="card-meta num">-- Hz</span>
            </div>
            <div class="kpi-row">
              <div id="kpiLoad" class="kpi-val num">-- RPM</div>
              <canvas id="cvSparkLoad" class="spark" data-h="26"></canvas>
            </div>
            <div id="kpiLoadSub" class="kpi-sub num">峰值 -- A · 延迟 -- ms</div>
          </div>

          <div class="card kpi-card">
            <div class="card-hd">
              <span class="card-title" data-zh="热管理 (绕组 / MOS)" data-en="Thermal (Mot / MOS)">热管理 (绕组 / MOS)</span>
              <span id="kpiCpu" class="card-meta num">x86 --°C</span>
            </div>
            <div class="kpi-row">
              <div id="kpiTemp" class="kpi-val num">--° / --°</div>
              <canvas id="cvSparkTemp" class="spark" data-h="26"></canvas>
            </div>
            <div id="kpiTempSub" class="kpi-sub num">热点: --</div>
          </div>

          <div class="card kpi-card">
            <div class="card-hd">
              <span class="card-title" data-zh="主电池与母线" data-en="Battery &amp; Bus">主电池与母线</span>
              <span id="kpiPwrState" class="card-meta num">--</span>
            </div>
            <div class="kpi-row">
              <div id="kpiBat" class="kpi-val num">--% · --V</div>
              <span id="kpiBatDelta" class="tag ok num">OK</span>
            </div>
            <div class="kpi-bar-wrap"><div id="kpiBatBar" class="kpi-bar-fill" style="width:0%; background:var(--forest)"></div></div>
            <div id="kpiBatSub" class="kpi-sub num">母线 --V · --A · 辅电 --%</div>
          </div>
        </div>

        <div class="hero-grid">
          <!-- Sculpted Swiss CAD / MuJoCo Capsule 31-DoF Humanoid -->
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="31-DoF 胶囊体架构" data-en="31-DoF Capsule Twin">31-DoF 胶囊体架构</span>
              <div class="seg" id="heatSeg">
                <button class="active" data-heat="mos">MOS°</button>
                <button data-heat="curr" data-zh="电流" data-en="Curr">电流</button>
                <button data-heat="rpm">RPM</button>
              </div>
            </div>
            <div class="body-stage">
              <svg id="robotSvg" viewBox="0 0 272 322" width="250" height="278">
                <defs>
                  <linearGradient id="capGrad" x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0%" stop-color="var(--capsule-fill)"/>
                    <stop offset="42%" stop-color="var(--card)"/>
                    <stop offset="100%" stop-color="var(--capsule-fill)"/>
                  </linearGradient>
                </defs>
                <!-- Architectural Swiss elevation scale & anatomical joint index -->
                <g stroke="var(--border)" stroke-width="1" fill="var(--text-3)" font-family="ui-monospace,monospace" font-size="7.5">
                  <line x1="16" y1="22" x2="16" y2="302"/>
                  <line x1="12" y1="22" x2="20" y2="22"/><text x="3" y="19">1.7m</text>
                  <line x1="13" y1="160" x2="19" y2="160"/><text x="3" y="157">0.9m</text>
                  <line x1="12" y1="302" x2="256" y2="302" stroke-dasharray="2 3"/><text x="3" y="311">0.0m</text>
                  <line x1="130" y1="12" x2="130" y2="304" stroke-dasharray="3 4" opacity="0.55"/>
                </g>
                <!-- Right-side quiet anatomical DoF callout labels -->
                <g fill="var(--text-3)" font-family="ui-monospace,monospace" font-size="7.5" text-anchor="end">
                  <text x="268" y="51">NECK 2</text>
                  <text x="268" y="75">SHDR 3</text>
                  <text x="268" y="131">ELB·WST</text>
                  <text x="268" y="164">HIP 3</text>
                  <text x="268" y="190">WRST 3</text>
                  <text x="268" y="232">KNEE 1</text>
                  <text x="268" y="290">ANK 2</text>
                </g>

                <!-- Sculpted MuJoCo-style Smooth Capsule Limbs (zero clutter on bones) -->
                <g stroke="var(--capsule-stroke)" stroke-linecap="round" fill="none">
                  <line x1="78" y1="74" x2="58" y2="128" stroke-width="16"/>
                  <line x1="182" y1="74" x2="202" y2="128" stroke-width="16"/>
                  <line x1="58" y1="128" x2="46" y2="182" stroke-width="13"/>
                  <line x1="202" y1="128" x2="214" y2="182" stroke-width="13"/>
                  <line x1="100" y1="164" x2="96" y2="230" stroke-width="20"/>
                  <line x1="160" y1="164" x2="164" y2="230" stroke-width="20"/>
                  <line x1="96" y1="230" x2="94" y2="288" stroke-width="16"/>
                  <line x1="164" y1="230" x2="166" y2="288" stroke-width="16"/>
                </g>
                <g stroke="url(#capGrad)" stroke-linecap="round" fill="none">
                  <line x1="78" y1="74" x2="58" y2="128" stroke-width="13.6"/>
                  <line x1="182" y1="74" x2="202" y2="128" stroke-width="13.6"/>
                  <line x1="58" y1="128" x2="46" y2="182" stroke-width="10.8"/>
                  <line x1="202" y1="128" x2="214" y2="182" stroke-width="10.8"/>
                  <line x1="100" y1="164" x2="96" y2="230" stroke-width="17.6"/>
                  <line x1="160" y1="164" x2="164" y2="230" stroke-width="17.6"/>
                  <line x1="96" y1="230" x2="94" y2="288" stroke-width="13.6"/>
                  <line x1="164" y1="230" x2="166" y2="288" stroke-width="13.6"/>
                </g>

                <!-- Sculpted Torso, Waist, Pelvis, Head & Foot Capsules -->
                <g fill="url(#capGrad)" stroke="var(--capsule-stroke)" stroke-width="1.2">
                  <!-- Neck collar -->
                  <rect x="120" y="42" width="20" height="16" rx="6"/>
                  <!-- Clean Braun Helmet Head (no googly eyes) -->
                  <rect x="114" y="14" width="32" height="30" rx="14"/>
                  <rect x="121" y="25" width="18" height="3.8" rx="1.9" fill="var(--text)" stroke="none" opacity="0.82"/>
                  <!-- Upper chest chassis -->
                  <path d="M90 62 C90 56 96 54 102 54 L158 54 C164 54 170 56 170 62 L160 114 C159 119 154 122 148 122 L112 122 C106 122 101 119 100 114 Z"/>
                  <!-- Articulated Waist Core -->
                  <rect x="108" y="123" width="44" height="20" rx="8"/>
                  <!-- Pelvis Shield -->
                  <rect x="92" y="145" width="76" height="28" rx="12"/>
                  <!-- Shoulder / Hip / Wrist spherical joint sockets -->
                  <circle cx="78" cy="74" r="10.5"/>
                  <circle cx="182" cy="74" r="10.5"/>
                  <circle cx="46" cy="184" r="9.5"/>
                  <circle cx="214" cy="184" r="9.5"/>
                  <circle cx="100" cy="162" r="11"/>
                  <circle cx="160" cy="162" r="11"/>
                  <!-- Articulated Foot Plates -->
                  <rect x="78" y="292" width="32" height="10" rx="5"/>
                  <rect x="150" y="292" width="32" height="10" rx="5"/>
                </g>
                <!-- Subtle chest CAD detail line -->
                <line x1="106" y1="84" x2="154" y2="84" stroke="var(--capsule-stroke)" stroke-width="0.9" opacity="0.65"/>
                <!-- Dynamic 31-Joint True-Anatomy Telemetry Clusters -->
                <g id="svgJoints"></g>
              </svg>
              <div class="heat-legend num">
                <span id="heatLabel" style="color:var(--text-2);font-weight:600">MOS°C</span>
                <span id="heatMin">25°</span>
                <div class="heat-bar"></div>
                <span id="heatMax">70°+</span>
              </div>
              <div id="bodyTip" class="hover-tip num">#54 l_knee · click any joint</div>
            </div>
          </div>

          <!-- Braun Watch-Dial Attitude + Dual Parallel Ankle CAD -->
          <div class="card" style="display:flex; flex-direction:column; gap:8px;">
            <div class="card-hd" style="margin-bottom:2px">
              <span class="card-title" style="white-space:nowrap" data-zh="姿态 · 并联踝" data-en="Attitude">姿态 · 并联踝</span>
              <span id="ankleBeTag" class="tag muted num" style="max-width:118px; overflow:hidden; text-overflow:ellipsis;">cpp</span>
            </div>
            <canvas id="cvHorizon" class="plot" data-h="192" style="height:192px"></canvas>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:7px;">
              <div class="branch-card" style="text-align:center; padding:6px;">
                <div style="font-size:9.5px; font-weight:700; letter-spacing:0.08em; color:var(--text-3); margin-bottom:3px;">L-ANKLE</div>
                <canvas id="cvAnkleL" class="plot" data-h="66" style="height:66px; border:none;"></canvas>
                <div id="ankLText" class="num" style="font-size:10.5px; color:var(--text); margin-top:3px;">P:--° R:--°</div>
              </div>
              <div class="branch-card" style="text-align:center; padding:6px;">
                <div style="font-size:9.5px; font-weight:700; letter-spacing:0.08em; color:var(--text-3); margin-bottom:3px;">R-ANKLE</div>
                <canvas id="cvAnkleR" class="plot" data-h="66" style="height:66px; border:none;"></canvas>
                <div id="ankRText" class="num" style="font-size:10.5px; color:var(--text); margin-top:3px;">P:--° R:--°</div>
              </div>
            </div>
          </div>

          <!-- Primary Cartesian Time-Series Multi-Signal Plotter -->
          <div class="card" style="display:flex; flex-direction:column;">
            <div class="card-hd">
              <span id="oscTitle" class="card-title">TIME-SERIES · #54 L_KNEE</span>
              <span id="oscReadout" class="card-meta num">Pos -- · RPM -- · Curr --</span>
            </div>
            <div class="plot-toolbar">
              <div class="quick-pills" id="quickJoints"></div>
              <div class="series-pills" id="seriesToggles">
                <button class="spill on" data-series="pos"><span class="sdot" id="dot-pos" style="background:#141413"></span>Pos</button>
                <button class="spill on" data-series="rpm"><span class="sdot" id="dot-rpm" style="background:#1b5cd6"></span>RPM</button>
                <button class="spill on" data-series="curr"><span class="sdot" id="dot-curr" style="background:#e5481f"></span>Curr</button>
                <span class="pill-sep"></span>
                <button class="spill on" data-series="tilt"><span class="sdot" id="dot-tilt" style="background:#128258"></span>Tilt°</button>
                <button class="spill" data-series="gyro"><span class="sdot" style="background:#6d52c9"></span>|ω|</button>
                <button class="spill" data-series="max_curr"><span class="sdot" style="background:#c4820e"></span>PeakI</button>
                <button class="spill" data-series="max_mos"><span class="sdot" style="background:#d9531e"></span>MOS°</button>
                <button class="spill" data-series="leg_age"><span class="sdot" style="background:#7a7770"></span>Age</button>
                <span class="pill-sep"></span>
                <button class="spill on" id="normToggle">Norm</button>
              </div>
            </div>
            <div class="smooth-bar num">
              <span data-zh="曲线平滑 (WandB/TB EMA):" data-en="Smooth (WandB/TB EMA):">曲线平滑 (WandB/TB EMA):</span>
              <input id="smoothSlider" type="range" min="0" max="0.98" step="0.02" value="0.60" />
              <span id="smoothVal" class="smooth-val">EMA 0.60</span>
              <button class="spill on" id="rawToggle" data-zh="叠加原始毛刺" data-en="Show Raw">叠加原始毛刺</button>
              <button class="spill on" id="despikeToggle" data-zh="去毛刺 (Hampel)" data-en="Despike (Hampel)">去毛刺 (Hampel)</button>
            </div>
            <canvas id="cvMotor" class="plot" data-h="272" style="height:272px"></canvas>
            <div class="hover-readout num">
              <span id="oscHover">X: Timestamp · Y: Value — hover curve for exact reading</span>
              <span id="oscWindowMeta" style="color:var(--text-3)">-- pts</span>
            </div>
          </div>
        </div>

        <div class="row-2">
          <!-- Secondary Synchronized Coordinate-Axis Multi-Signal Plotter -->
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="多通道时间轴对比" data-en="Multi-Channel Plot">多通道时间轴对比</span>
              <div style="display:flex; align-items:center; gap:8px;">
                <div class="seg" id="secModeSeg">
                  <button class="active" data-mode="att" data-zh="姿态" data-en="Attitude">姿态</button>
                  <button data-mode="gyro" data-zh="角速度" data-en="Gyro ω">角速度</button>
                  <button data-mode="ankle" data-zh="并联踝" data-en="Ankles">并联踝</button>
                  <button data-mode="load" data-zh="负载/延迟" data-en="Load/Sync">负载/延迟</button>
                  <button data-mode="pico" data-zh="PICO/功率" data-en="PICO/Power">PICO/功率</button>
                </div>
                <span id="secHover" class="card-meta num">Roll · Pitch · Tilt (°)</span>
              </div>
            </div>
            <canvas id="cvImu" class="plot" data-h="194" style="height:194px"></canvas>
          </div>

          <!-- 2D SLAM Trajectory -->
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="2D SLAM 轨迹" data-en="2D SLAM Path">2D SLAM 轨迹</span>
              <span id="odomMeta" class="card-meta num">-- Hz</span>
            </div>
            <canvas id="cvOdom" class="plot" data-h="194" style="height:194px"></canvas>
          </div>
        </div>
      </section>

      <!-- VIEW 2: 31 MOTORS -->
      <section class="view" id="view-motors">
        <div class="card">
          <div class="toolbar">
            <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
              <div class="seg" id="grpTabs">
                <button class="active" data-grp="all" data-zh="全部 31" data-en="All 31">全部 31</button>
                <button data-grp="leg" data-zh="双腿 12" data-en="Legs 12">双腿 12</button>
                <button data-grp="waist" data-zh="腰部 3" data-en="Waist 3">腰部 3</button>
                <button data-grp="arm" data-zh="双臂 14" data-en="Arms 14">双臂 14</button>
                <button data-grp="head" data-zh="头部 2" data-en="Head 2">头部 2</button>
              </div>
              <input id="motorSearch" class="search" placeholder="搜索关节名或 CAN ID..." />
              <button id="hotOnlyBtn" class="btn" data-zh="仅看高热/故障" data-en="Hot / Faults">仅看高热/故障</button>
            </div>
            <span class="card-meta" data-zh="点击表头排序 · 点击行跳转示波" data-en="Sort headers · Click row to plot">点击表头排序 · 点击行跳转示波</span>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th class="l sortable" data-sort="id">CAN ID ↕</th>
                  <th class="l" data-zh="关节名" data-en="Joint">关节名</th>
                  <th class="l" data-zh="部位" data-en="Group">部位</th>
                  <th class="sortable" data-sort="pos_rad" data-zh="角度 (rad) ↕" data-en="Pos (rad) ↕">角度 (rad) ↕</th>
                  <th data-zh="角度 (deg)" data-en="Pos (deg)">角度 (deg)</th>
                  <th data-zh="角速度 (r/s)" data-en="Vel (r/s)">角速度 (r/s)</th>
                  <th class="sortable" data-sort="rpm">RPM ↕</th>
                  <th class="sortable" data-sort="current_a" data-zh="电流 (A) ↕" data-en="Curr (A) ↕">电流 (A) ↕</th>
                  <th class="sortable" data-sort="temp_c" data-zh="绕组 (°C) ↕" data-en="Motor (°C) ↕">绕组 (°C) ↕</th>
                  <th class="sortable" data-sort="mos_temp_c">MOS (°C) ↕</th>
                  <th data-zh="状态" data-en="State">状态</th>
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
            <strong data-zh="时间同步机制：" data-en="Timestamp Sync:">时间同步机制：</strong>
            <span data-zh="录制器以本机统一 50 Hz 单调时钟网格（t_mono_ns）对齐全部传感器，同时保留每路原始硬件时间戳（ros_stamp_ns）与到达偏斜（age_ms），下表按实测周期归一化判定健康状态。" data-en="Recorder aligns all streams onto a unified 50 Hz monotonic grid (t_mono_ns) while preserving raw hardware timestamps (ros_stamp_ns) and arrival age.">录制器以本机统一 50 Hz 单调时钟网格（t_mono_ns）对齐全部传感器，同时保留每路原始硬件时间戳（ros_stamp_ns）与到达偏斜（age_ms），下表按实测周期归一化判定健康状态。</span>
            <div id="clockWarnDetail" style="margin-top:4px;"></div>
          </div>
        </div>
        <div class="card">
          <div class="card-hd">
            <span class="card-title" data-zh="ROS 2 话题频率与时钟同步" data-en="ROS 2 Topic Rates &amp; Clock Sync">ROS 2 话题频率与时钟同步</span>
            <span id="syncSummary" class="card-meta num">--</span>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th class="l">Topic</th>
                  <th data-zh="实测频率" data-en="Rate">实测频率</th>
                  <th data-zh="周期" data-en="Period">周期</th>
                  <th data-zh="延迟 (age)" data-en="Age">延迟 (age)</th>
                  <th data-zh="状态" data-en="Health">状态</th>
                  <th data-zh="时钟差 (Δ)" data-en="Clock Δ">时钟差 (Δ)</th>
                  <th>QoS</th>
                  <th data-zh="计数" data-en="Count">计数</th>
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
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="电池与安全联锁" data-en="Battery &amp; Interlocks">电池与安全联锁</span>
              <span id="pbFw" class="card-meta num">FW --</span>
            </div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:8px;">
              <div class="branch-card">
                <div style="font-size:10px; font-weight:700; color:var(--text-3)" data-zh="主动力电池 (MASTER)" data-en="MASTER BATTERY">主动力电池 (MASTER)</div>
                <div id="batMasterVal" class="kpi-val num" style="font-size:22px; margin-top:4px;">--%</div>
                <div id="batMasterSub" class="kpi-sub num">-- V · -- A · PCB --°C</div>
                <div class="meter-bar" style="width:100%; height:4px; margin-top:8px;"><div id="batMasterBar" class="meter-fill" style="width:0%; background:var(--forest)"></div></div>
              </div>
              <div class="branch-card">
                <div style="font-size:10px; font-weight:700; color:var(--text-3)" data-zh="控制辅电池 (AUX)" data-en="AUX BATTERY">控制辅电池 (AUX)</div>
                <div id="batAuxVal" class="kpi-val num" style="font-size:22px; margin-top:4px;">--%</div>
                <div id="batAuxSub" class="kpi-sub num">-- V · 母线 -- V</div>
                <div class="meter-bar" style="width:100%; height:4px; margin-top:8px;"><div id="batAuxBar" class="meter-fill" style="width:0%; background:var(--cobalt)"></div></div>
              </div>
            </div>
            <div class="interlock-grid" id="interlockGrid"></div>
          </div>

          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="SBUS 遥控通道" data-en="SBUS Remote">SBUS 遥控通道</span>
              <span id="sbusHz" class="card-meta num">-- Hz</span>
            </div>
            <div class="sbus-deck">
              <div style="text-align:center; width:124px;">
                <canvas id="cvSbusL" class="plot" data-h="120" style="height:120px"></canvas>
                <div id="sbusLVal" class="num" style="font-size:10.5px; color:var(--text-2); margin-top:4px;">L: 0.00, 0.00</div>
              </div>
              <div class="sw-grid num" id="swGrid"></div>
              <div style="text-align:center; width:124px;">
                <canvas id="cvSbusR" class="plot" data-h="120" style="height:120px"></canvas>
                <div id="sbusRVal" class="num" style="font-size:10.5px; color:var(--text-2); margin-top:4px;">R: 0.00, 0.00</div>
              </div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <span class="card-title" data-zh="电源板 6 支路供电与 MOS 温度" data-en="Power Board 6-Branch Bus &amp; MOS">电源板 6 支路供电与 MOS 温度</span>
            <span class="card-meta num">/power/board/status</span>
          </div>
          <div class="branch-grid" id="branchGrid"></div>
        </div>
      </section>

      <!-- VIEW 5: WIRELESS FLIGHT LOG BACKHAUL -->
      <section class="view" id="view-runs">
        <div class="notice">
          <strong data-zh="端侧断网不丢数：" data-en="Edge Recording:">端侧断网不丢数：</strong>
          <span data-zh="所有 50 Hz 同步数据优先落盘机载 NVMe（~1.2 MB/min 压缩），实时流采用增量 Delta 推送，可随时在本页下载 .npz / .csv。" data-en="All 50 Hz synchronized telemetry writes locally to onboard NVMe (~1.2 MB/min compressed). Pull .npz/.csv logs anytime below.">所有 50 Hz 同步数据优先落盘机载 NVMe（~1.2 MB/min 压缩），实时流采用增量 Delta 推送，可随时在本页下载 .npz / .csv。</span>
        </div>
        <div class="card">
          <div class="card-hd">
            <span class="card-title" data-zh="机载已录制任务列表" data-en="Onboard Recorded Flight Logs">机载已录制任务列表</span>
            <button id="refreshRunsBtn" class="btn" data-zh="刷新" data-en="Refresh">刷新</button>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th class="l" data-zh="录包目录" data-en="Run Directory">录包目录</th>
                  <th data-zh="状态" data-en="Status">状态</th>
                  <th data-zh="帧数" data-en="Frames">帧数</th>
                  <th data-zh="NPZ" data-en="NPZ">NPZ</th>
                  <th data-zh="CSV" data-en="CSV">CSV</th>
                  <th class="l" data-zh="下载" data-en="Download">下载</th>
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
// True Tiangong 3 14-hub anatomical joint clusters (31 motors grouped at real mechanical sockets)
const BODY_COORDS = [
  // Neck / Head (2 DoF inside neck collar)
  [29, 125.5, 49, 'H1'], [30, 134.5, 49, 'H2'],
  // Left Shoulder 3-DoF spherical triad (P, R, Y) + Elbow (1) + Wrist 3-DoF triad (Y, P, R)
  [15, 78, 69, 'LSP'], [16, 73.5, 77, 'LSR'], [17, 82.5, 77, 'LSY'],
  [18, 58, 128, 'LEL'],
  [19, 46, 179.5, 'LWY'], [20, 41.5, 187, 'LWP'], [21, 50.5, 187, 'LWR'],
  // Right Shoulder 3-DoF spherical triad + Elbow (1) + Wrist 3-DoF triad
  [22, 182, 69, 'RSP'], [23, 186.5, 77, 'RSR'], [24, 177.5, 77, 'RSY'],
  [25, 202, 128, 'REL'],
  [26, 214, 179.5, 'RWY'], [27, 218.5, 187, 'RWP'], [28, 209.5, 187, 'RWR'],
  // Waist 3-DoF horizontal core (Yaw, Roll, Pitch)
  [12, 120, 133, 'WY'], [13, 130, 133, 'WR'], [14, 140, 133, 'WP'],
  // Left Leg: Hip 3-DoF spherical triad + Knee (1) + Parallel Ankle (2)
  [0, 100, 157, 'LHP'], [1, 95, 165, 'LHR'], [2, 105, 165, 'LHY'],
  [3, 96, 230, 'LKN'],
  [4, 89.5, 287, 'LA1'], [5, 98.5, 287, 'LA2'],
  // Right Leg: Hip 3-DoF spherical triad + Knee (1) + Parallel Ankle (2)
  [6, 160, 157, 'RHP'], [7, 165, 165, 'RHR'], [8, 155, 165, 'RHY'],
  [9, 164, 230, 'RKN'],
  [10, 161.5, 287, 'RA1'], [11, 170.5, 287, 'RA2'],
];
const QUICK_SLOTS = [
  [3, '#54 左膝'], [9, '#64 右膝'], [0, '#51 左髋'], [4, '#55 左踝'],
  [12, '#33 腰'], [15, '#11 左肩'], [18, '#14 左肘']
];
const VIEW_ORDER = ['overview', 'motors', 'sync', 'power', 'runs'];

let theme = 'swiss';
let lang = 'zh';
let paused = false;
let activeView = 'overview';
let activeGrp = 'all';
let heatMode = 'mos';
let selectedSlot = 3;
let latestSnap = null;
let historyPts = [];
let hoverMainFrac = null;
let hoverSecFrac = null;
let showSeries = { pos: true, rpm: true, curr: true, tilt: true, gyro: false, max_curr: false, max_mos: false, leg_age: false };
let normOsc = true;
let smoothWeight = 0.60;
let showRawTrace = true;
let despikeEnabled = true;
let secMode = 'att';
let sortKey = 'id';
let sortAsc = true;
let hotOnly = false;

function P() {
  if (theme === 'dark') {
    return {
      bg: '#131417', grid: 'rgba(255,255,255,0.055)', axis: '#4b4e57', tick: '#8b8a85',
      ink: '#f4f3ee', ink2: '#a5a39c',
      cPos: '#f4f3ee', cRpm: '#7dd3fc', cCurr: '#e07a5f', cTilt: '#6ee7b7',
      cGyro: '#c4b5fd', cPeak: '#fbbf24', cMos: '#fb923c', cAge: '#94a3b8',
      sky: '#1c222b', ground: '#211d1a', reticle: '#e07a5f',
    };
  }
  return {
    bg: '#faf9f5', grid: 'rgba(20,20,19,0.065)', axis: '#9c9990', tick: '#78756d',
    ink: '#141413', ink2: '#5b5953',
    cPos: '#141413', cRpm: '#1b5cd6', cCurr: '#e5481f', cTilt: '#128258',
    cGyro: '#6d52c9', cPeak: '#c4820e', cMos: '#d9531e', cAge: '#7a7770',
    sky: '#ebeae4', ground: '#dfdcd2', reticle: '#e5481f',
  };
}

function updateSeriesDots() {
  const pal = P();
  const map = { pos: pal.cPos, rpm: pal.cRpm, curr: pal.cCurr, tilt: pal.cTilt };
  for (const [k, c] of Object.entries(map)) {
    const el = document.getElementById('dot-' + k);
    if (el) el.style.background = c;
  }
}

document.getElementById('themeBtn').onclick = () => {
  theme = (theme === 'swiss') ? 'dark' : 'swiss';
  document.documentElement.setAttribute('data-theme', theme);
  document.getElementById('themeBtn').textContent = (theme === 'swiss') ? 'DARK' : 'SWISS';
  updateSeriesDots();
  if (latestSnap) renderAll();
};

function switchView(view) {
  activeView = view;
  document.querySelectorAll('#navMenu .nav-item').forEach(n => n.classList.toggle('active', n.dataset.view === view));
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + view));
  if (view === 'runs') loadRuns();
  if (latestSnap) renderAll();
}
document.querySelectorAll('#navMenu .nav-item').forEach(el => { el.onclick = () => switchView(el.dataset.view); });

function togglePause() {
  paused = !paused;
  const b = document.getElementById('pauseBtn');
  b.textContent = paused ? (lang === 'zh' ? '继续' : 'Resume') : (lang === 'zh' ? '暂停' : 'Pause');
  b.classList.toggle('active', paused);
}
document.getElementById('pauseBtn').onclick = togglePause;

function toggleLang() {
  lang = (lang === 'zh') ? 'en' : 'zh';
  document.getElementById('langBtn').textContent = (lang === 'zh') ? 'EN' : '中文';
  document.querySelectorAll('[data-zh]').forEach(el => { el.textContent = (lang === 'zh') ? el.dataset.zh : el.dataset.en; });
  if (paused) document.getElementById('pauseBtn').textContent = (lang === 'zh') ? '继续' : 'Resume';
  if (latestSnap) renderAll();
}
document.getElementById('langBtn').onclick = toggleLang;

document.querySelectorAll('#heatSeg button').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('#heatSeg button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    heatMode = b.dataset.heat;
    const mn = document.getElementById('heatMin'), mx = document.getElementById('heatMax'), lb = document.getElementById('heatLabel');
    if (heatMode === 'mos') { lb.textContent = 'MOS°C'; mn.textContent = '25°'; mx.textContent = '70°+'; }
    else if (heatMode === 'curr') { lb.textContent = 'CURR'; mn.textContent = '0A'; mx.textContent = '15A+'; }
    else { lb.textContent = 'RPM'; mn.textContent = '0'; mx.textContent = '40+'; }
    if (latestSnap) renderHumanoid(latestSnap);
  };
});

document.querySelectorAll('#secModeSeg button').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('#secModeSeg button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    secMode = b.dataset.mode;
    renderSecondaryPlot();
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
document.getElementById('hotOnlyBtn').onclick = (e) => {
  hotOnly = !hotOnly;
  e.currentTarget.classList.toggle('active', hotOnly);
  if (latestSnap) renderMotorTable(latestSnap);
};
document.querySelectorAll('th.sortable').forEach(th => {
  th.onclick = () => {
    const k = th.dataset.sort;
    if (sortKey === k) sortAsc = !sortAsc; else { sortKey = k; sortAsc = (k === 'id'); }
    if (latestSnap) renderMotorTable(latestSnap);
  };
});

document.querySelectorAll('#seriesToggles .spill[data-series]').forEach(btn => {
  btn.onclick = () => {
    const k = btn.dataset.series;
    showSeries[k] = !showSeries[k];
    if (!Object.values(showSeries).some(Boolean)) showSeries[k] = true;
    btn.classList.toggle('on', showSeries[k]);
    renderOsc();
  };
});
document.getElementById('normToggle').onclick = (e) => {
  normOsc = !normOsc;
  e.currentTarget.classList.toggle('on', normOsc);
  renderOsc();
};

const qWrap = document.getElementById('quickJoints');
QUICK_SLOTS.forEach(([slot, label]) => {
  const btn = document.createElement('button');
  btn.className = 'qbtn num' + (slot === selectedSlot ? ' active' : '');
  btn.textContent = label;
  btn.dataset.slot = slot;
  btn.onclick = () => selectSlot(slot);
  qWrap.appendChild(btn);
});

function selectSlot(slot) {
  selectedSlot = ((slot % 31) + 31) % 31;
  document.querySelectorAll('#quickJoints .qbtn').forEach(b => b.classList.toggle('active', Number(b.dataset.slot) === selectedSlot));
  if (latestSnap) { renderHumanoid(latestSnap); renderOsc(); renderMotorTable(latestSnap); }
}

window.addEventListener('keydown', ev => {
  if (ev.target && (ev.target.tagName === 'INPUT' || ev.target.tagName === 'TEXTAREA')) return;
  if (ev.key >= '1' && ev.key <= '5') switchView(VIEW_ORDER[Number(ev.key) - 1]);
  else if (ev.key === ' ') { ev.preventDefault(); togglePause(); }
  else if (ev.key === 'l' || ev.key === 'L') toggleLang();
  else if (ev.key === 'n' || ev.key === 'N') { normOsc = !normOsc; document.getElementById('normToggle').classList.toggle('on', normOsc); renderOsc(); }
  else if (ev.key === '[') selectSlot(selectedSlot - 1);
  else if (ev.key === ']') selectSlot(selectedSlot + 1);
});

const cvMotorEl = document.getElementById('cvMotor');
cvMotorEl.addEventListener('mousemove', ev => {
  const rect = cvMotorEl.getBoundingClientRect();
  hoverMainFrac = Math.max(0, Math.min(1, (ev.clientX - rect.left - 52) / Math.max(1, rect.width - 66)));
  renderOsc();
});
cvMotorEl.addEventListener('mouseleave', () => { hoverMainFrac = null; renderOsc(); });

const cvImuEl = document.getElementById('cvImu');
cvImuEl.addEventListener('mousemove', ev => {
  const rect = cvImuEl.getBoundingClientRect();
  hoverSecFrac = Math.max(0, Math.min(1, (ev.clientX - rect.left - 52) / Math.max(1, rect.width - 66)));
  renderSecondaryPlot();
});
cvImuEl.addEventListener('mouseleave', () => { hoverSecFrac = null; renderSecondaryPlot(); });

function fmt(v, d=2) { return (v === null || v === undefined || Number.isNaN(v)) ? '--' : Number(v).toFixed(d); }

function getStartEpochMs() {
  if (!latestSnap || !latestSnap.start_iso) return null;
  const ms = Date.parse(latestSnap.start_iso);
  return Number.isFinite(ms) ? ms : null;
}

function fmtTimestamp(tRel, withTenths=false) {
  if (tRel === null || tRel === undefined || !Number.isFinite(tRel)) return '--:--';
  const base = getStartEpochMs();
  if (base !== null) {
    const d = new Date(base + tRel * 1000);
    const hh = String(d.getHours()).padStart(2, '0');
    const mm = String(d.getMinutes()).padStart(2, '0');
    const ss = String(d.getSeconds()).padStart(2, '0');
    return withTenths ? `${hh}:${mm}:${ss}.${Math.floor(d.getMilliseconds() / 100)}` : `${hh}:${mm}:${ss}`;
  }
  return `${tRel.toFixed(withTenths ? 2 : 1)}s`;
}

function heatColor(m) {
  if (!m) return '#b5b1a6';
  if (m.error) return '#d92d20';
  if (heatMode === 'mos') {
    const t = m.mos_temp_c ?? m.temp_c ?? 25;
    if (t >= 70) return '#d92d20';
    if (t >= 52) return '#c4820e';
    if (t >= 38) return '#1b5cd6';
    return '#128258';
  }
  if (heatMode === 'curr') {
    const c = Math.abs(m.current_a || 0);
    if (c >= 15) return '#d92d20';
    if (c >= 6) return '#c4820e';
    if (c >= 1.5) return '#e5481f';
    return '#1b5cd6';
  }
  const r = Math.abs(m.rpm || 0);
  if (r >= 40) return '#d92d20';
  if (r >= 15) return '#c4820e';
  if (r >= 2) return '#1b5cd6';
  return '#128258';
}

function renderHumanoid(snap) {
  const g = document.getElementById('svgJoints');
  const motors = snap.motors || [];
  const pal = P();
  let html = '';
  for (const [slot, x, y] of BODY_COORDS) {
    const m = motors[slot];
    const col = heatColor(m);
    const sel = (slot === selectedSlot);
    const isSingle = (slot === 3 || slot === 9 || slot === 18 || slot === 25);
    const r = sel ? (isSingle ? 5.8 : 4.6) : (isSingle ? 4.8 : 3.4);
    if (sel) {
      html += `<circle cx="${x}" cy="${y}" r="11" fill="none" stroke="${pal.reticle}" stroke-width="1.5"/>`;
      html += `<line x1="${x-14.5}" y1="${y}" x2="${x-11.5}" y2="${y}" stroke="${pal.reticle}" stroke-width="1.2"/>`;
      html += `<line x1="${x+11.5}" y1="${y}" x2="${x+14.5}" y2="${y}" stroke="${pal.reticle}" stroke-width="1.2"/>`;
    }
    html += `<circle class="joint-node" data-slot="${slot}" cx="${x}" cy="${y}" r="${r}" fill="${col}" stroke="${pal.bg}" stroke-width="1.2"/>`;
  }
  g.innerHTML = html;
  g.querySelectorAll('.joint-node').forEach(node => {
    const slot = Number(node.dataset.slot);
    node.onclick = () => selectSlot(slot);
    node.onmouseenter = () => {
      const m = motors[slot];
      if (m) document.getElementById('bodyTip').textContent = `#${m.id} ${m.name} · ${fmt(m.pos_deg,1)}° · ${fmt(m.rpm,1)}rpm · ${fmt(m.current_a,2)}A · ${fmt(m.mos_temp_c,0)}°C`;
    };
  });
  const selM = motors[selectedSlot];
  if (selM) document.getElementById('bodyTip').textContent = `#${selM.id} ${selM.name} · ${fmt(selM.pos_deg,1)}° · ${fmt(selM.rpm,1)}rpm · MOS ${fmt(selM.mos_temp_c,1)}°C`;
}

function setupCanvas(cv) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const w = Math.max(64, Math.round(cv.clientWidth || 120));
  const h = Math.max(28, Number(cv.dataset.h) || Math.round(cv.clientHeight || 168));
  const bw = Math.round(w * dpr), bh = Math.round(h * dpr);
  if (cv.width !== bw || cv.height !== bh) { cv.width = bw; cv.height = bh; }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawSparkline(canvasId, vals, color) {
  const cv = document.getElementById(canvasId);
  if (!cv) return;
  const { ctx, w, h } = setupCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const clean = vals.filter(v => v !== null && v !== undefined && Number.isFinite(v));
  if (clean.length < 2) return;
  let vmin = Math.min(...clean), vmax = Math.max(...clean);
  if (Math.abs(vmax - vmin) < 0.01) { vmin -= 0.5; vmax += 0.5; }
  const pad = (vmax - vmin) * 0.16;
  vmin -= pad; vmax += pad;
  const n = clean.length;
  ctx.beginPath();
  let lastX = 0, lastY = h / 2;
  clean.forEach((v, i) => {
    const x = 1 + (w - 5) * (i / Math.max(n - 1, 1));
    const y = 3 + (h - 6) * (1 - (v - vmin) / (vmax - vmin));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    lastX = x; lastY = y;
  });
  ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.stroke();
  ctx.fillStyle = color; ctx.beginPath(); ctx.arc(lastX, lastY, 2.2, 0, Math.PI * 2); ctx.fill();
}

function drawHorizon(im) {
  const cv = document.getElementById('cvHorizon');
  const { ctx, w, h } = setupCanvas(cv);
  const pal = P();
  ctx.fillStyle = pal.bg; ctx.fillRect(0, 0, w, h);

  const roll = im ? (im.euler_deg[0] * Math.PI / 180) : 0;
  const pitch = im ? im.euler_deg[1] : 0;
  const yaw = im ? im.euler_deg[2] : 0;

  // Braun-style precision heading tape
  const compH = 21;
  ctx.strokeStyle = pal.axis; ctx.globalAlpha = 0.35; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, compH); ctx.lineTo(w, compH); ctx.stroke();
  ctx.globalAlpha = 1;
  const pxPerDeg = 1.5;
  ctx.font = '600 9px ui-monospace, monospace'; ctx.textAlign = 'center';
  for (let d = -180; d <= 180; d += 15) {
    const diff = ((d - yaw + 540) % 360) - 180;
    const tx = w / 2 + diff * pxPerDeg;
    if (tx < 8 || tx > w - 8) continue;
    const major = (d % 45 === 0);
    ctx.strokeStyle = major ? pal.ink2 : pal.axis;
    ctx.beginPath(); ctx.moveTo(tx, compH); ctx.lineTo(tx, compH - (major ? 5 : 2.5)); ctx.stroke();
    if (major) {
      const lbl = d === 0 ? 'N' : (d === 90 ? 'E' : (d === -90 ? 'W' : ((d === 180 || d === -180) ? 'S' : String(d))));
      ctx.fillStyle = (lbl === 'N') ? pal.reticle : pal.tick;
      ctx.fillText(lbl, tx, 12);
    }
  }
  ctx.fillStyle = pal.reticle;
  ctx.beginPath(); ctx.moveTo(w/2, compH); ctx.lineTo(w/2 - 3.5, compH - 4.5); ctx.lineTo(w/2 + 3.5, compH - 4.5); ctx.closePath(); ctx.fill();
  ctx.textAlign = 'left';

  // Swiss Braun timepiece-inspired flat horizon dial
  const cx = w / 2, cy = compH + (h - compH) / 2 + 1;
  const rad = Math.min(w * 0.40, (h - compH) * 0.42);

  ctx.save();
  ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.clip();
  ctx.translate(cx, cy);
  ctx.rotate(-roll);
  const pOff = Math.max(-rad, Math.min(rad, pitch * 2.0));
  ctx.fillStyle = pal.sky; ctx.fillRect(-rad * 1.5, -rad * 1.5, rad * 3, rad * 1.5 + pOff);
  ctx.fillStyle = pal.ground; ctx.fillRect(-rad * 1.5, pOff, rad * 3, rad * 1.5);

  ctx.strokeStyle = pal.ink; ctx.lineWidth = 1.4;
  ctx.beginPath(); ctx.moveTo(-rad * 1.4, pOff); ctx.lineTo(rad * 1.4, pOff); ctx.stroke();
  ctx.strokeStyle = pal.axis; ctx.lineWidth = 1;
  ctx.fillStyle = pal.tick; ctx.font = '8px ui-monospace, monospace';
  for (const deg of [-20, -10, 10, 20]) {
    const y = pOff - deg * 2.0;
    const lw = (Math.abs(deg) === 10) ? 12 : 18;
    ctx.beginPath(); ctx.moveTo(-lw, y); ctx.lineTo(lw, y); ctx.stroke();
    ctx.fillText(String(Math.abs(deg)), lw + 3, y + 2.5);
  }
  ctx.restore();

  // Outer dial ring + Braun vermilion reticle
  ctx.strokeStyle = pal.ink; ctx.lineWidth = 1.25;
  ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.stroke();
  ctx.strokeStyle = pal.reticle; ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cx - 20, cy); ctx.lineTo(cx - 6, cy);
  ctx.moveTo(cx + 6, cy); ctx.lineTo(cx + 20, cy);
  ctx.moveTo(cx, cy - 4); ctx.lineTo(cx, cy + 4);
  ctx.stroke();

  ctx.fillStyle = pal.tick; ctx.font = '600 9.5px ui-monospace, monospace';
  ctx.fillText(`YAW ${fmt(yaw,1)}°`, 7, h - 6);
  ctx.textAlign = 'right';
  ctx.fillText(`TILT ${fmt(im ? im.tilt_deg : 0, 2)}°`, w - 7, h - 6);
  ctx.textAlign = 'left';
}

function drawAnkleWidget(cvId, pitchDeg, rollDeg) {
  const cv = document.getElementById(cvId);
  const { ctx, w, h } = setupCanvas(cv);
  const pal = P();
  ctx.fillStyle = pal.bg; ctx.fillRect(0, 0, w, h);
  const p = (pitchDeg || 0) * Math.PI / 180;
  const r = (rollDeg || 0) * Math.PI / 180;
  ctx.strokeStyle = pal.grid; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(8, h - 10); ctx.lineTo(w - 8, h - 10); ctx.stroke();
  ctx.strokeStyle = pal.axis; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(w/2 - 22, 9); ctx.lineTo(w/2 + 22, 9); ctx.stroke();
  const rx = w / 2 + Math.max(-20, Math.min(20, r * 40));
  ctx.fillStyle = pal.cTilt; ctx.beginPath(); ctx.arc(rx, 9, 3, 0, Math.PI * 2); ctx.fill();
  ctx.save();
  ctx.translate(w / 2, h - 18);
  ctx.strokeStyle = pal.tick; ctx.lineWidth = 3; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(0, -26); ctx.lineTo(0, 0); ctx.stroke();
  ctx.rotate(p);
  ctx.strokeStyle = pal.ink; ctx.lineWidth = 3.5;
  ctx.beginPath(); ctx.moveTo(-14, 0); ctx.lineTo(20, 0); ctx.stroke();
  ctx.fillStyle = pal.reticle; ctx.beginPath(); ctx.arc(0, 0, 2.8, 0, Math.PI * 2); ctx.fill();
  ctx.restore();
}

function medianOf(arr) {
  const s = arr.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return (s.length & 1) ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function despikeHampel(rawVals, halfWin=2, nSigma=3.5) {
  const n = rawVals.length;
  const out = rawVals.slice();
  if (n < 5) return out;
  for (let i = 0; i < n; i++) {
    const v = rawVals[i];
    if (v === null || v === undefined || !Number.isFinite(v)) continue;
    const win = [];
    const lo = Math.max(0, i - halfWin), hi = Math.min(n - 1, i + halfWin);
    for (let j = lo; j <= hi; j++) {
      const wv = rawVals[j];
      if (wv !== null && wv !== undefined && Number.isFinite(wv)) win.push(wv);
    }
    if (win.length < 3) continue;
    const med = medianOf(win);
    const devs = win.map(x => Math.abs(x - med));
    const mad = medianOf(devs);
    const scale = Math.max(1.4826 * mad, 1e-4);
    if (Math.abs(v - med) > nSigma * scale) out[i] = med;
  }
  return out;
}

function smoothSeries(rawVals, weight, despike) {
  if (!rawVals || !rawVals.length) return [];
  const src = despike ? despikeHampel(rawVals) : rawVals;
  const w = Math.max(0, Math.min(0.99, Number(weight) || 0));
  if (w <= 0) return src.slice();
  const out = new Array(src.length).fill(null);
  let acc = 0, step = 0;
  for (let i = 0; i < src.length; i++) {
    const v = src[i];
    if (v === null || v === undefined || !Number.isFinite(v)) {
      acc = 0; step = 0; out[i] = null; continue;
    }
    step += 1;
    acc = w * acc + (1 - w) * v;
    const debias = 1 - Math.pow(w, step);
    out[i] = debias > 1e-6 ? (acc / debias) : v;
  }
  return out;
}

function drawTimeSeriesChart(canvasId, seriesList, times, opts) {
  const { hoverFrac, normalize, unit, hoverTargetId } = opts;
  const cv = document.getElementById(canvasId);
  const { ctx, w, h } = setupCanvas(cv);
  const pal = P();
  ctx.fillStyle = pal.bg; ctx.fillRect(0, 0, w, h);

  const left = 52, right = w - 14, top = 22, bot = h - 30;
  const plotW = Math.max(40, right - left);
  const plotH = Math.max(30, bot - top);

  const useSmooth = (smoothWeight > 0.001) || despikeEnabled;
  const plotSeries = seriesList.map(s => {
    const smVals = useSmooth ? smoothSeries(s.vals, smoothWeight, despikeEnabled) : s.vals;
    // Scale axis to smoothed signal when raw overlay is hidden so spikes don't squash the curve!
    const scaleSrc = (useSmooth && !showRawTrace) ? smVals : s.vals;
    const clean = scaleSrc.filter(v => v !== null && v !== undefined && Number.isFinite(v));
    let smin = clean.length ? Math.min(...clean) : -1;
    let smax = clean.length ? Math.max(...clean) : 1;
    if (Math.abs(smax - smin) < 0.02) { smin -= 0.5; smax += 0.5; }
    else { const p = (smax - smin) * 0.1; smin -= p; smax += p; }
    return { ...s, smVals, smin, smax };
  });

  let vmin = Infinity, vmax = -Infinity;
  if (normalize) { vmin = 0; vmax = 1; }
  else {
    for (const s of plotSeries) { if (s.smin < vmin) vmin = s.smin; if (s.smax > vmax) vmax = s.smax; }
    if (!Number.isFinite(vmin)) { vmin = -1; vmax = 1; }
  }

  // Swiss hairline grid + explicit Y-axis numeric ticks
  ctx.font = '500 9.5px ui-monospace, monospace';
  ctx.textAlign = 'right';
  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {
    const y = top + plotH * (i / yTicks);
    ctx.strokeStyle = pal.grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    ctx.strokeStyle = pal.axis;
    ctx.beginPath(); ctx.moveTo(left - 4, y); ctx.lineTo(left, y); ctx.stroke();
    const val = vmax - (vmax - vmin) * (i / yTicks);
    ctx.fillStyle = pal.tick;
    const lbl = normalize ? `${Math.round(val * 100)}%` : (Math.abs(val) >= 100 ? val.toFixed(0) : (Math.abs(val) >= 10 ? val.toFixed(1) : val.toFixed(2)));
    ctx.fillText(lbl, left - 7, y + 3);
  }
  ctx.textAlign = 'left';

  ctx.fillStyle = pal.tick; ctx.font = '600 9px ui-monospace, monospace';
  ctx.fillText(normalize ? 'Y %NORM' : `Y ${unit || 'VAL'}`, 6, 12);

  // Explicit Bottom X-axis timestamps
  const nTimes = times.length;
  const xTicks = Math.min(5, Math.max(2, Math.floor(plotW / 110)));
  for (let i = 0; i <= xTicks; i++) {
    const frac = i / xTicks;
    const x = left + plotW * frac;
    if (i > 0 && i < xTicks) {
      ctx.strokeStyle = pal.grid; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bot); ctx.stroke();
    }
    ctx.strokeStyle = pal.axis; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, bot); ctx.lineTo(x, bot + 4); ctx.stroke();
    let tLbl = '--';
    if (nTimes > 0) tLbl = fmtTimestamp(times[Math.round(frac * (nTimes - 1))], false);
    ctx.fillStyle = pal.tick; ctx.font = '500 9.5px ui-monospace, monospace';
    ctx.textAlign = (i === 0) ? 'left' : (i === xTicks ? 'right' : 'center');
    ctx.fillText(tLbl, x, bot + 15);
  }
  ctx.textAlign = 'left';

  // Crisp Cartesian L-axis spine
  ctx.strokeStyle = pal.ink; ctx.globalAlpha = 0.55; ctx.lineWidth = 1.1;
  ctx.beginPath(); ctx.moveTo(left, top); ctx.lineTo(left, bot); ctx.lineTo(right, bot); ctx.stroke();
  ctx.globalAlpha = 1;

  if (!normalize && vmin < 0 && vmax > 0) {
    const zy = top + plotH * (1 - (0 - vmin) / (vmax - vmin));
    ctx.strokeStyle = pal.axis; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(left, zy); ctx.lineTo(right, zy); ctx.stroke();
    ctx.setLineDash([]);
  }

  // Clean inline Swiss legend along top edge
  let lx = left + 4;
  ctx.font = '600 10px ui-monospace, monospace';
  for (const s of plotSeries) {
    const arr = useSmooth ? s.smVals : s.vals;
    const last = arr.length ? arr[arr.length - 1] : null;
    const txt = `${s.name} ${fmt(last, 2)}${s.unit || ''}`;
    if (lx + txt.length * 6.3 + 16 > right) break;
    ctx.fillStyle = s.color; ctx.fillRect(lx, 7, 8, 2.5);
    ctx.fillStyle = pal.ink; ctx.fillText(txt, lx + 11, 12);
    lx += txt.length * 6.3 + 22;
  }

  function _strokeTrace(vals, lo, span, color, lineW, alpha, drawDot) {
    const n = vals.length;
    if (n < 2) return;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    let started = false, anyPt = false, lastX = left, lastY = bot;
    for (let i = 0; i < n; i++) {
      const v = vals[i];
      if (v === null || v === undefined || !Number.isFinite(v)) { started = false; continue; }
      const x = left + plotW * (i / Math.max(n - 1, 1));
      const y = Math.max(top, Math.min(bot, top + plotH * (1 - (v - lo) / span)));
      if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
      lastX = x; lastY = y; anyPt = true;
    }
    if (anyPt) {
      ctx.strokeStyle = color; ctx.lineWidth = lineW; ctx.stroke();
      if (drawDot) {
        ctx.fillStyle = color; ctx.beginPath(); ctx.arc(lastX, lastY, 2.6, 0, Math.PI * 2); ctx.fill();
      }
    }
    ctx.restore();
  }

  // WandB / TensorBoard Dual-Layer Signal Rendering:
  //   Layer 1 (underneath): Faded translucent RAW trace (shows exact spikes/glitches)
  //   Layer 2 (on top)    : Crisp solid SMOOTHED curve (Hampel despike + bias-corrected EMA)
  for (const s of plotSeries) {
    const lo = normalize ? s.smin : vmin, hi = normalize ? s.smax : vmax;
    const span = Math.max(1e-6, hi - lo);
    if (useSmooth) {
      if (showRawTrace) _strokeTrace(s.vals, lo, span, s.color, 1.05, 0.24, false);
      _strokeTrace(s.smVals, lo, span, s.color, 2.0, 1.0, true);
    } else {
      _strokeTrace(s.vals, lo, span, s.color, 1.65, 1.0, true);
    }
  }

  if (hoverFrac !== null && nTimes > 1) {
    const idx = Math.round(hoverFrac * (nTimes - 1));
    const hx = left + plotW * (idx / Math.max(nTimes - 1, 1));
    ctx.strokeStyle = pal.reticle; ctx.setLineDash([2, 3]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, top); ctx.lineTo(hx, bot); ctx.stroke();
    ctx.setLineDash([]);
    for (const s of plotSeries) {
      const lo = normalize ? s.smin : vmin, hi = normalize ? s.smax : vmax;
      const span = Math.max(1e-6, hi - lo);
      const vr = s.vals[idx];
      const vs = useSmooth ? s.smVals[idx] : vr;
      if (useSmooth && showRawTrace && vr !== null && vr !== undefined && Number.isFinite(vr)) {
        const hyR = Math.max(top, Math.min(bot, top + plotH * (1 - (vr - lo) / span)));
        ctx.save(); ctx.globalAlpha = 0.45; ctx.strokeStyle = s.color; ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.arc(hx, hyR, 3.0, 0, Math.PI * 2); ctx.stroke(); ctx.restore();
      }
      if (vs !== null && vs !== undefined && Number.isFinite(vs)) {
        const hy = Math.max(top, Math.min(bot, top + plotH * (1 - (vs - lo) / span)));
        ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(hx, hy, 3.6, 0, Math.PI * 2); ctx.fill();
      }
    }
    const parts = plotSeries.map(s => {
      if (useSmooth) return `${s.name}=${fmt(s.smVals[idx], 2)}${s.unit || ''}(raw ${fmt(s.vals[idx], 2)})`;
      return `${s.name}=${fmt(s.vals[idx], 2)}${s.unit || ''}`;
    });
    const el = document.getElementById(hoverTargetId);
    if (el) el.textContent = `${fmtTimestamp(times[idx], true)} (t=${fmt(times[idx], 2)}s) · ` + parts.join(' · ');
  } else if (hoverTargetId === 'oscHover') {
    const el = document.getElementById('oscHover');
    if (el) {
      const span = nTimes > 1 ? Math.max(0, (times[nTimes - 1] || 0) - (times[0] || 0)) : 0;
      const smTxt = useSmooth ? `EMA=${smoothWeight.toFixed(2)}${despikeEnabled ? '+Hampel' : ''}` : 'RAW';
      el.textContent = lang === 'zh'
        ? `X轴: 时间戳 (${span.toFixed(1)}s) · Y轴: ${normalize ? '归一化' : '物理刻度'} · ${smTxt} · 悬停对比平滑/原始值`
        : `X: Timestamp (${span.toFixed(1)}s) · Y: ${normalize ? 'Norm' : 'Physical'} · ${smTxt} · Hover for smooth vs raw`;
    }
  }
}

function drawOdom(pts) {
  const cv = document.getElementById('cvOdom');
  const { ctx, w, h } = setupCanvas(cv);
  const pal = P();
  ctx.fillStyle = pal.bg; ctx.fillRect(0, 0, w, h);
  const xy = pts.map(p => p.odom).filter(o => o && Number.isFinite(o[0]) && Number.isFinite(o[1]));
  if (!xy.length) {
    ctx.fillStyle = pal.tick; ctx.font = '11px ui-monospace, monospace';
    ctx.fillText(lang === 'zh' ? '等待 SLAM (/hric/loc/pose)...' : 'Waiting for SLAM (/hric/loc/pose)...', 14, h / 2);
    return;
  }
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const o of xy) {
    if (o[0] < xmin) xmin = o[0]; if (o[0] > xmax) xmax = o[0];
    if (o[1] < ymin) ymin = o[1]; if (o[1] > ymax) ymax = o[1];
  }
  const cx = (xmin + xmax) / 2, cy = (ymin + ymax) / 2;
  const span = Math.max(0.4, xmax - xmin, ymax - ymin) * 1.4;
  const left = 46, right = w - 12, top = 12, bot = h - 24;
  const scale = Math.min(right - left, bot - top) / span;
  const ox = (left + right) / 2, oy = (top + bot) / 2;

  ctx.strokeStyle = pal.grid; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(ox, top); ctx.lineTo(ox, bot); ctx.moveTo(left, oy); ctx.lineTo(right, oy); ctx.stroke();
  ctx.strokeStyle = pal.axis;
  ctx.beginPath(); ctx.moveTo(left, top); ctx.lineTo(left, bot); ctx.lineTo(right, bot); ctx.stroke();

  ctx.fillStyle = pal.tick; ctx.font = '9px ui-monospace, monospace';
  ctx.textAlign = 'right';
  ctx.fillText(`${(cy + span/2).toFixed(2)}m`, left - 5, top + 7);
  ctx.fillText(`${(cy - span/2).toFixed(2)}m`, left - 5, bot);
  ctx.textAlign = 'left';

  ctx.strokeStyle = pal.ink; ctx.lineWidth = 1.8;
  ctx.beginPath();
  xy.forEach((o, i) => {
    const px = ox + (o[0] - cx) * scale, py = oy - (o[1] - cy) * scale;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();

  const last = xy[xy.length - 1];
  const lx = ox + (last[0] - cx) * scale, ly = oy - (last[1] - cy) * scale;
  ctx.fillStyle = pal.reticle; ctx.beginPath(); ctx.arc(lx, ly, 4, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = pal.ink2; ctx.font = '600 9.5px ui-monospace, monospace';
  ctx.fillText(`X:${fmt(last[0],3)}m  Y:${fmt(last[1],3)}m  Z:${fmt(last[2],3)}m  (±${(span/2).toFixed(2)}m)`, left, h - 7);
}

function drawStick(cvId, x, y) {
  const cv = document.getElementById(cvId);
  const { ctx, w, h } = setupCanvas(cv);
  const pal = P();
  const r = Math.min(w, h) * 0.4;
  ctx.fillStyle = pal.bg; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = pal.axis; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(w/2, h/2, r, 0, Math.PI*2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(w/2-r, h/2); ctx.lineTo(w/2+r, h/2); ctx.moveTo(w/2, h/2-r); ctx.lineTo(w/2, h/2+r); ctx.stroke();
  const sx = Math.max(-1, Math.min(1, x || 0)), sy = Math.max(-1, Math.min(1, y || 0));
  ctx.fillStyle = pal.reticle; ctx.beginPath(); ctx.arc(w/2 + sx*r*0.85, h/2 - sy*r*0.85, 4.5, 0, Math.PI*2); ctx.fill();
}

function renderOsc() {
  const pal = P();
  const motors = (latestSnap && latestSnap.motors) || [];
  const m = motors[selectedSlot];
  if (m) {
    document.getElementById('oscTitle').textContent = `TIME-SERIES · #${m.id} ${m.name}`;
    document.getElementById('oscReadout').textContent = `${fmt(m.pos_rad,3)} rad (${fmt(m.pos_deg,1)}°) · ${fmt(m.rpm,2)} rpm · ${fmt(m.current_a,2)} A · MOS ${fmt(m.mos_temp_c,1)}°C`;
  }
  const times = historyPts.map(p => p.t);
  const activeSeries = [];
  if (showSeries.pos) activeSeries.push({ name: 'Pos', unit: 'r', color: pal.cPos, vals: historyPts.map(p => p.pos ? p.pos[selectedSlot] : null) });
  if (showSeries.rpm) activeSeries.push({ name: 'RPM', unit: '', color: pal.cRpm, vals: historyPts.map(p => p.rpm ? p.rpm[selectedSlot] : null) });
  if (showSeries.curr) activeSeries.push({ name: 'Curr', unit: 'A', color: pal.cCurr, vals: historyPts.map(p => p.curr ? p.curr[selectedSlot] : null) });
  if (showSeries.tilt) activeSeries.push({ name: 'Tilt', unit: '°', color: pal.cTilt, vals: historyPts.map(p => p.tilt) });
  if (showSeries.gyro) activeSeries.push({ name: '|ω|', unit: 'r/s', color: pal.cGyro, vals: historyPts.map(p => (p.wx != null ? Math.hypot(p.wx, p.wy || 0, p.wz || 0) : null)) });
  if (showSeries.max_curr) activeSeries.push({ name: 'PeakI', unit: 'A', color: pal.cPeak, vals: historyPts.map(p => p.max_curr) });
  if (showSeries.max_mos) activeSeries.push({ name: 'MOS', unit: '°C', color: pal.cMos, vals: historyPts.map(p => p.max_mos) });
  if (showSeries.leg_age) activeSeries.push({ name: 'Age', unit: 'ms', color: pal.cAge, vals: historyPts.map(p => p.leg_age) });

  const units = [...new Set(activeSeries.map(s => s.unit || 'VAL'))];
  drawTimeSeriesChart('cvMotor', activeSeries, times, {
    hoverFrac: hoverMainFrac, normalize: normOsc,
    unit: units.length === 1 ? units[0] : 'MIX', hoverTargetId: 'oscHover',
  });
  document.getElementById('oscWindowMeta').textContent = `${historyPts.length} pts`;
}

function renderSecondaryPlot() {
  const pal = P();
  const times = historyPts.map(p => p.t);
  let series = [], unit = 'deg', norm = false, hint = '';
  if (secMode === 'att') {
    series = [
      { name: 'Roll', unit: '°', color: pal.cRpm, vals: historyPts.map(p => p.roll) },
      { name: 'Pitch', unit: '°', color: pal.cTilt, vals: historyPts.map(p => p.pitch) },
      { name: 'Tilt', unit: '°', color: pal.cCurr, vals: historyPts.map(p => p.tilt) },
    ];
    unit = 'deg'; hint = 'Roll · Pitch · Tilt (°)';
  } else if (secMode === 'gyro') {
    series = [
      { name: 'ωx', unit: '', color: pal.cPos, vals: historyPts.map(p => p.wx) },
      { name: 'ωy', unit: '', color: pal.cRpm, vals: historyPts.map(p => p.wy) },
      { name: 'ωz', unit: '', color: pal.cGyro, vals: historyPts.map(p => p.wz) },
    ];
    unit = 'rad/s'; hint = 'ωx · ωy · ωz (rad/s)';
  } else if (secMode === 'ankle') {
    series = [
      { name: 'L-P', unit: '°', color: pal.cPos, vals: historyPts.map(p => p.l_ap) },
      { name: 'L-R', unit: '°', color: pal.cRpm, vals: historyPts.map(p => p.l_ar) },
      { name: 'R-P', unit: '°', color: pal.cTilt, vals: historyPts.map(p => p.r_ap) },
      { name: 'R-R', unit: '°', color: pal.cCurr, vals: historyPts.map(p => p.r_ar) },
    ];
    unit = 'deg'; hint = 'Serial L/R Pitch & Roll (°)';
  } else if (secMode === 'pico') {
    series = [
      { name: 'CtrlSkew', unit: 'ms', color: pal.cRpm, vals: historyPts.map(p => p.ctrl_skew) },
      { name: 'PicoAge', unit: 'ms', color: pal.cTilt, vals: historyPts.map(p => p.pico_age) },
      { name: 'PowerW', unit: 'W', color: pal.cCurr, vals: historyPts.map(p => p.pl_w) },
      { name: 'RefZ', unit: 'm', color: pal.cGyro, vals: historyPts.map(p => p.pico_z) },
    ];
    unit = 'MIX'; norm = true; hint = 'Ctrl Skew · PICO Age · Power (W) · Ref Pelvis Z';
  } else {
    series = [
      { name: 'PeakI', unit: 'A', color: pal.cCurr, vals: historyPts.map(p => p.max_curr) },
      { name: 'MOS', unit: '°', color: pal.cPeak, vals: historyPts.map(p => p.max_mos) },
      { name: 'LegAge', unit: 'ms', color: pal.cRpm, vals: historyPts.map(p => p.leg_age) },
      { name: 'ImuAge', unit: 'ms', color: pal.cGyro, vals: historyPts.map(p => p.imu_age) },
    ];
    unit = 'MIX'; norm = true; hint = 'Normalized Load & Sync Age';
  }
  if (hoverSecFrac === null) document.getElementById('secHover').textContent = hint;
  drawTimeSeriesChart('cvImu', series, times, { hoverFrac: hoverSecFrac, normalize: norm, unit, hoverTargetId: 'secHover' });
}

function renderMotorTable(snap) {
  const q = (document.getElementById('motorSearch').value || '').trim().toLowerCase();
  const tbody = document.getElementById('motorBody');
  const motors = (snap.motors || []).map((m, idx) => ({ ...m, _slot: idx }));
  const filtered = motors.filter(m => {
    const g = m.group || '';
    if (activeGrp === 'leg' && !g.includes('leg')) return false;
    if (activeGrp === 'waist' && g !== 'waist') return false;
    if (activeGrp === 'arm' && !g.includes('arm')) return false;
    if (activeGrp === 'head' && g !== 'head') return false;
    if (hotOnly && !m.error && (m.mos_temp_c || 0) < 45 && Math.abs(m.current_a || 0) < 5) return false;
    if (q && !m.name.toLowerCase().includes(q) && !String(m.id).includes(q)) return false;
    return true;
  });
  filtered.sort((a, b) => {
    const av = Number(a[sortKey] ?? -9999), bv = Number(b[sortKey] ?? -9999);
    return sortAsc ? (av - bv) : (bv - av);
  });

  let html = '';
  for (const m of filtered) {
    const rpmW = Math.min(100, Math.abs(m.rpm || 0) / 60 * 100);
    const curW = Math.min(100, Math.abs(m.current_a || 0) / 25 * 100);
    const tCol = (t) => t >= 70 ? 'var(--err)' : (t >= 52 ? 'var(--ochre)' : 'var(--text-2)');
    const stTag = m.error ? `<span class="tag err">ERR ${m.error}</span>` : `<span class="tag ok">OK</span>`;
    html += `<tr class="clickable ${m._slot === selectedSlot ? 'selected' : ''}" data-slot="${m._slot}">
      <td class="l" style="color:var(--text-3); font-weight:600">#${m.id}</td>
      <td class="l" style="color:var(--text); font-weight:600">${m.name}</td>
      <td class="l" style="color:var(--text-3)">${m.group || ''}</td>
      <td>${fmt(m.pos_rad,4)}</td>
      <td>${fmt(m.pos_deg,2)}°</td>
      <td>${fmt(m.vel_rad_s,4)}</td>
      <td><div class="meter"><span>${fmt(m.rpm,2)}</span><div class="meter-bar"><div class="meter-fill" style="width:${rpmW}%;background:var(--cobalt)"></div></div></div></td>
      <td><div class="meter"><span>${fmt(m.current_a,2)}</span><div class="meter-bar"><div class="meter-fill" style="width:${curW}%;background:var(--accent)"></div></div></div></td>
      <td style="color:${tCol(m.temp_c)}">${fmt(m.temp_c,1)}°</td>
      <td style="color:${tCol(m.mos_temp_c)}">${fmt(m.mos_temp_c,1)}°</td>
      <td>${stTag}</td>
    </tr>`;
  }
  if (!html) html = `<tr><td colspan="11" class="l" style="color:var(--text-3); padding:16px;">${lang === 'zh' ? '无匹配电机' : 'No matching motors'}</td></tr>`;
  tbody.innerHTML = html;
  tbody.querySelectorAll('tr.clickable').forEach(tr => { tr.onclick = () => { selectSlot(Number(tr.dataset.slot)); switchView('overview'); }; });
}

function renderSyncView(snap) {
  const topics = snap.active_topics || {};
  const keys = Object.keys(topics).sort();
  document.getElementById('syncSummary').textContent = `${keys.length} / ${snap.total_discovered_topics} topics`;
  const skewed = [];
  let html = '';
  for (const k of keys) {
    const t = topics[k];
    const h = t.health || 'ok';
    const tagCls = h === 'ok' ? 'ok' : (h === 'warn' ? 'warn' : 'err');
    const tagTxt = h === 'ok' ? (lang === 'zh' ? '正常' : 'OK') : (h === 'warn' ? (lang === 'zh' ? '偏慢' : 'SLOW') : (lang === 'zh' ? '超时' : 'STALE'));
    const off = t.clock_offset_ms;
    let offHtml = '<span style="color:var(--text-3)">--</span>';
    if (off !== null && off !== undefined) {
      if (Math.abs(off) > 200) { skewed.push(`${k} (${(off / 1000).toFixed(2)}s)`); offHtml = `<span class="tag warn">${(off / 1000).toFixed(2)} s</span>`; }
      else offHtml = `<span style="color:var(--forest)">${off.toFixed(1)} ms</span>`;
    }
    html += `<tr>
      <td class="l" style="font-weight:600;color:var(--text)">${k}</td>
      <td style="color:var(--cobalt);font-weight:600">${fmt(t.hz,1)} Hz</td>
      <td style="color:var(--text-3)">${fmt(t.period_ms,1)} ms</td>
      <td>${fmt(t.age_ms,2)} ms</td>
      <td><span class="tag ${tagCls}">${tagTxt}</span></td>
      <td>${offHtml}</td>
      <td style="color:var(--text-3)">${t.qos}</td>
      <td>${t.count}</td>
    </tr>`;
  }
  document.getElementById('topicBody').innerHTML = html;
  const banner = document.getElementById('clockBanner'), detail = document.getElementById('clockWarnDetail');
  if (skewed.length) {
    banner.className = 'notice warn';
    detail.innerHTML = (lang === 'zh')
      ? `<strong>跨板时钟偏差：</strong> ${skewed.slice(0, 4).join('、')} —— 已由 <code>recv_mono_ns</code> 消除。`
      : `<strong>Clock skew:</strong> ${skewed.slice(0, 4).join(', ')} — compensated via <code>recv_mono_ns</code>.`;
  } else {
    banner.className = 'notice';
    detail.textContent = (lang === 'zh') ? '全部传感器硬件时钟同步正常（偏差 < 200 ms）。' : 'All hardware clocks aligned (< 200 ms skew).';
  }
}

function renderPowerView(snap) {
  const bat = snap.battery, pb = snap.power_board;
  if (bat) {
    document.getElementById('batMasterVal').textContent = `${fmt(bat.master_power_pct,0)}%`;
    document.getElementById('batMasterSub').textContent = `${fmt(bat.master_voltage_v,2)} V · ${fmt(bat.master_current_a,2)} A · PCB ${fmt(bat.master_pcb_temp_c,1)}°C`;
    const mb = document.getElementById('batMasterBar');
    mb.style.width = `${Math.max(0, Math.min(100, bat.master_power_pct || 0))}%`;
    mb.style.background = bat.master_power_pct < 20 ? 'var(--err)' : (bat.master_power_pct < 35 ? 'var(--ochre)' : 'var(--forest)');
    document.getElementById('batAuxVal').textContent = `${fmt(bat.little_power_pct,0)}%`;
    document.getElementById('batAuxSub').textContent = `${fmt(bat.little_voltage_v,2)} V · Bus ${fmt(pb ? pb.bus_volt_v : null, 2)} V`;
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
        <div style="display:flex;justify-content:space-between;margin-bottom:5px;">
          <span style="font-weight:600;font-size:11.5px;color:var(--text-2)">${name}</span>
          <span class="num" style="font-size:11px;color:var(--text-3)">${fmt(v,2)} V</span>
        </div>
        <div class="num" style="font-size:17px;font-weight:700;color:var(--text)">${fmt(c,2)} A</div>
        <div class="num" style="font-size:10.5px;color:var(--text-3);margin-top:2px">MOS ${t !== null && t !== undefined ? fmt(t,1) + '°C' : '--'}</div>
      </div>`).join('');
  }
  const pk = snap.power_keys;
  if (pk) {
    const items = [
      [lang === 'zh' ? '主供电' : 'Main PWR', pk.is_power_on ? 'ON' : 'OFF', pk.is_power_on],
      [lang === 'zh' ? '物理急停' : 'HW E-Stop', pk.is_estop ? 'TRIP!' : 'OK', !pk.is_estop],
      [lang === 'zh' ? '遥控急停' : 'RF E-Stop', pk.is_remote_estop ? 'TRIP!' : 'OK', !pk.is_remote_estop],
      [lang === 'zh' ? '电池锁' : 'Bat Lock', pk.is_battery_unlock ? 'OPEN!' : 'LOCKED', !pk.is_battery_unlock],
      [lang === 'zh' ? '系统' : 'System', pk.is_shutting_down ? 'HALT' : 'RUN', !pk.is_shutting_down],
    ];
    document.getElementById('interlockGrid').innerHTML = items.map(([k, v, ok]) => `
      <div class="il-item ${ok ? 'safe' : 'danger'}">
        <div style="font-size:9.5px;font-weight:700;color:var(--text-3)">${k}</div>
        <div class="num" style="font-weight:700;margin-top:3px;color:${ok ? 'var(--forest)' : 'var(--err)'}">${v}</div>
      </div>`).join('');
  }
  const sb = snap.sbus;
  const sbStat = snap.active_topics && snap.active_topics['/sbus_data/event'];
  document.getElementById('sbusHz').textContent = sbStat ? `${fmt(sbStat.hz,1)} Hz` : '-- Hz';
  if (sb) {
    drawStick('cvSbusL', sb.sticks[0], sb.sticks[1]);
    drawStick('cvSbusR', sb.sticks[2], sb.sticks[3]);
    document.getElementById('sbusLVal').textContent = `L: ${fmt(sb.sticks[0],2)}, ${fmt(sb.sticks[1],2)}`;
    document.getElementById('sbusRVal').textContent = `R: ${fmt(sb.sticks[2],2)}, ${fmt(sb.sticks[3],2)}`;
    const b = sb.buttons || {};
    document.getElementById('swGrid').innerHTML = 'abcdefgh'.split('').map(k =>
      `<div class="sw-pill"><div style="color:var(--text-3);font-size:9.5px;font-weight:700">${k.toUpperCase()}</div><div style="font-weight:700;color:var(--text)">${b[k] ?? 0}</div></div>`
    ).join('');
  }
}

function updateAlertRibbon(snap, lastPt) {
  const alerts = []; let crit = false;
  const pk = snap.power_keys;
  if (pk && (pk.is_estop || pk.is_remote_estop)) { alerts.push('E-STOP ACTIVE'); crit = true; }
  const nErr = (snap.motors_with_errors || []).length;
  if (nErr > 0) { alerts.push(`${nErr} MOTOR FAULT(S)`); crit = true; }
  if (snap.battery && snap.battery.master_power_pct !== null && snap.battery.master_power_pct < 25) {
    const pct = Math.round(snap.battery.master_power_pct);
    alerts.push(lang === 'zh' ? `主电池低电量 (${pct}% · ${fmt(snap.battery.master_voltage_v,2)}V)` : `Low Battery (${pct}% · ${fmt(snap.battery.master_voltage_v,2)}V)`);
    if (pct < 15) crit = true;
  }
  if (lastPt && lastPt.max_mos >= 65) { alerts.push(`HIGH MOS (${fmt(lastPt.max_mos,1)}°C)`); if (lastPt.max_mos >= 75) crit = true; }
  const rib = document.getElementById('alertRibbon');
  if (alerts.length) {
    rib.className = 'alert-ribbon show' + (crit ? ' crit' : '');
    document.getElementById('alertText').textContent = '▲ ' + alerts.join('  ·  ');
    document.getElementById('alertMeta').textContent = `t=${fmt(snap.elapsed_s,1)}s`;
  } else rib.className = 'alert-ribbon';
}

function renderAll() {
  const snap = latestSnap;
  if (!snap) return;
  const pal = P();
  const lastPt = historyPts.length ? historyPts[historyPts.length - 1] : null;

  document.getElementById('liveChip').className = 'live-chip';
  document.getElementById('liveText').textContent = `LIVE · ${streamHz}Hz`;
  document.getElementById('modeChip').textContent = (snap.mode || 'READ_ONLY').toUpperCase();
  document.getElementById('fsmChip').textContent = `FSM: ${lastPt ? lastPt.fsm : 'READ_ONLY'}`;
  document.getElementById('recMeta').textContent = `${snap.recorded_ticks} frames · ${fmt(snap.elapsed_s,1)}s`;
  document.getElementById('distroInfo').textContent = `ROS 2 ${snap.ros_distro} · D${snap.ros_domain_id}`;
  document.getElementById('navMotorCnt').textContent = snap.motor_count;
  document.getElementById('navTopicCnt').textContent = Object.keys(snap.active_topics || {}).length;

  const navBat = document.getElementById('navBatPct');
  if (snap.battery) {
    navBat.textContent = `${fmt(snap.battery.master_power_pct,0)}%`;
    navBat.classList.toggle('warn', snap.battery.master_power_pct < 25);
  }
  const pk = snap.power_keys;
  const esEl = document.getElementById('estopChip');
  if (pk) {
    const es = pk.is_estop || pk.is_remote_estop;
    esEl.textContent = es ? 'E-STOP: TRIP' : 'E-STOP: OK';
    esEl.className = 'chip num ' + (es ? 'err' : 'ok');
  }
  const nErr = (snap.motors_with_errors || []).length;
  const errEl = document.getElementById('errChip');
  errEl.textContent = (lang === 'zh' ? `故障: ${nErr}` : `Faults: ${nErr}`);
  errEl.className = 'chip num ' + (nErr > 0 ? 'err' : 'ok');

  updateAlertRibbon(snap, lastPt);

  const im = snap.imu_status;
  if (im) {
    document.getElementById('kpiTilt').textContent = `${fmt(im.tilt_deg, 2)}°`;
    document.getElementById('kpiImuSub').textContent = `R ${fmt(im.euler_deg[0],2)}° · P ${fmt(im.euler_deg[1],2)}° · Y ${fmt(im.euler_deg[2],1)}°`;
  }
  const tImu = snap.active_topics && snap.active_topics['/imu/status'];
  const tLeg = snap.active_topics && snap.active_topics['/leg/status'];
  document.getElementById('kpiImuHz').textContent = tImu ? `${fmt(tImu.hz,0)}Hz · ${fmt(tImu.age_ms,1)}ms` : '--';
  document.getElementById('kpiLegHz').textContent = tLeg ? `${fmt(tLeg.hz,0)}Hz` : '--';

  if (lastPt) {
    document.getElementById('kpiLoad').textContent = `${fmt(lastPt.max_rpm,2)} RPM`;
    document.getElementById('kpiLoadSub').textContent = (lang === 'zh')
      ? `峰值 ${fmt(lastPt.max_curr,2)} A · 延迟 ${fmt(lastPt.leg_age,2)} ms`
      : `Peak ${fmt(lastPt.max_curr,2)} A · Age ${fmt(lastPt.leg_age,2)} ms`;
    document.getElementById('kpiTemp').textContent = `${fmt(lastPt.max_temp,1)}° / ${fmt(lastPt.max_mos,1)}°`;
  }
  const motors = snap.motors || [];
  if (motors.length) {
    const hottest = motors.reduce((a, b) => ((b.mos_temp_c || 0) > (a.mos_temp_c || 0) ? b : a), motors[0]);
    document.getElementById('kpiTempSub').textContent = `#${hottest.id} ${hottest.name} · MOS ${fmt(hottest.mos_temp_c,1)}°C`;
  }
  document.getElementById('kpiCpu').textContent = snap.x86_temp_c !== null ? `x86 ${fmt(snap.x86_temp_c,1)}°C` : 'x86 --°C';

  if (snap.battery) {
    const b = snap.battery;
    const pct = Math.max(0, Math.min(100, b.master_power_pct || 0));
    document.getElementById('kpiBat').textContent = `${fmt(pct,0)}% · ${fmt(b.master_voltage_v,1)}V`;
    document.getElementById('kpiBatSub').textContent = (lang === 'zh')
      ? `母线 ${fmt(snap.power_board?.bus_volt_v,2)}V · ${fmt(b.master_current_a,2)}A · 辅电 ${fmt(b.little_power_pct,0)}%`
      : `Bus ${fmt(snap.power_board?.bus_volt_v,2)}V · ${fmt(b.master_current_a,2)}A · Aux ${fmt(b.little_power_pct,0)}%`;
    const bar = document.getElementById('kpiBatBar');
    bar.style.width = `${pct}%`;
    bar.style.background = pct < 20 ? 'var(--err)' : (pct < 35 ? 'var(--ochre)' : 'var(--forest)');
    const bTag = document.getElementById('kpiBatDelta');
    bTag.textContent = pct < 20 ? 'LOW' : (pct < 35 ? 'WARN' : 'OK');
    bTag.className = 'tag num ' + (pct < 20 ? 'err' : (pct < 35 ? 'warn' : 'ok'));
  }
  document.getElementById('kpiPwrState').textContent = pk ? (pk.is_power_on ? 'PWR ON' : 'PWR OFF') : '--';

  if (activeView === 'overview') {
    const tail = historyPts.slice(-60);
    drawSparkline('cvSparkTilt', tail.map(p => p.tilt), pal.cPos);
    drawSparkline('cvSparkLoad', tail.map(p => p.max_curr), pal.cRpm);
    drawSparkline('cvSparkTemp', tail.map(p => p.max_mos), pal.cCurr);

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
    renderSecondaryPlot();
    const tOdom = snap.active_topics && snap.active_topics['/hric/loc/pose'];
    document.getElementById('odomMeta').textContent = tOdom ? `${fmt(tOdom.hz,1)} Hz` : '--';
    drawOdom(historyPts);
  } else if (activeView === 'motors') renderMotorTable(snap);
  else if (activeView === 'sync') renderSyncView(snap);
  else if (activeView === 'power') renderPowerView(snap);
}

let streamHz = 5, eventSource = null, bwBytes = 0, bwSince = performance.now();

function loadRuns() {
  fetch('/api/runs').then(r => r.json()).then(list => {
    document.getElementById('navRunCnt').textContent = list.length;
    const tb = document.getElementById('runsBody');
    if (!tb) return;
    if (!list.length) { tb.innerHTML = '<tr><td colspan="6" class="l" style="color:var(--text-3)">暂无录包</td></tr>'; return; }
    tb.innerHTML = list.map(r => `<tr>
      <td class="l" style="font-weight:600">${r.name}</td>
      <td>${r.is_active ? '<span class="tag ok">LIVE</span>' : '<span class="tag muted">DONE</span>'}</td>
      <td>${r.frames ?? '--'}</td>
      <td>${r.npz_kb !== null ? (r.npz_kb > 1024 ? (r.npz_kb/1024).toFixed(2)+' MB' : r.npz_kb+' KB') : '--'}</td>
      <td>${r.csv_kb !== null ? (r.csv_kb > 1024 ? (r.csv_kb/1024).toFixed(2)+' MB' : r.csv_kb+' KB') : '--'}</td>
      <td class="l" style="display:flex;gap:5px;">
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

function applyPayload(payload, byteLen) {
  latestSnap = payload.snapshot;
  if (payload.history) historyPts = payload.history;
  else if (payload.delta && payload.delta.length) {
    historyPts.push(...payload.delta);
    if (historyPts.length > 260) historyPts = historyPts.slice(historyPts.length - 260);
  }
  if (byteLen) {
    bwBytes += byteLen;
    const now = performance.now();
    if (now - bwSince >= 1000) {
      document.getElementById('bwChip').textContent = `${((bwBytes / 1024) / ((now - bwSince) / 1000)).toFixed(1)} KB/s`;
      bwBytes = 0; bwSince = now;
    }
  }
  renderAll();
}

function connectSSE() {
  if (eventSource) { try { eventSource.close(); } catch (e) {} eventSource = null; }
  fetch('/api/snapshot').then(r => r.json()).then(p => applyPayload(p, 0)).catch(() => {});
  loadRuns();
  if (location.search.includes('static=1')) return;
  const es = new EventSource(`/api/stream?hz=${streamHz}`);
  eventSource = es;
  let needsBackfill = false;
  es.onopen = () => { if (needsBackfill) { needsBackfill = false; fetch('/api/snapshot').then(r => r.json()).then(p => applyPayload(p, 0)).catch(() => {}); } };
  es.onmessage = ev => { if (!paused) { try { applyPayload(JSON.parse(ev.data), ev.data.length); } catch (e) {} } };
  es.onerror = () => {
    needsBackfill = true;
    document.getElementById('liveChip').className = 'live-chip off';
    document.getElementById('liveText').textContent = (lang === 'zh') ? '重连中' : 'RECONNECTING';
  };
}
updateSeriesDots();
document.getElementById('smoothSlider').oninput = (e) => {
  smoothWeight = Number(e.target.value) || 0;
  document.getElementById('smoothVal').textContent = smoothWeight > 0.001 ? `EMA ${smoothWeight.toFixed(2)}` : 'EMA OFF';
  if (latestSnap) { renderOsc(); renderSecondaryPlot(); }
};
document.getElementById('rawToggle').onclick = () => {
  showRawTrace = !showRawTrace;
  document.getElementById('rawToggle').classList.toggle('on', showRawTrace);
  if (latestSnap) { renderOsc(); renderSecondaryPlot(); }
};
document.getElementById('despikeToggle').onclick = () => {
  despikeEnabled = !despikeEnabled;
  document.getElementById('despikeToggle').classList.toggle('on', despikeEnabled);
  if (latestSnap) { renderOsc(); renderSecondaryPlot(); }
};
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


class OfflineReplayRecorder:
    """Zero-ROS-2 offline adapter serving any saved `synced_telemetry.npz` (or crash `chunks/`) in Web UI."""

    def __init__(self, run_dir: Path | str, *, max_plot_pts: int = 800) -> None:
        import numpy as np
        from common.telemetry_recorder import CHANNEL_TO_IDX, MOTOR_CATALOG, merge_telemetry_chunks

        self.out_dir = Path(run_dir).resolve()
        npz_path = self.out_dir / "synced_telemetry.npz"
        if not npz_path.is_file():
            merged = merge_telemetry_chunks(self.out_dir, cleanup_chunks=False)
            if merged is not None:
                npz_path = merged
        if not npz_path.is_file():
            raise FileNotFoundError(f"No synced_telemetry.npz or chunks/ found in {self.out_dir}")

        meta_path = self.out_dir / "meta.json"
        self._meta: Dict[str, Any] = {}
        if meta_path.is_file():
            try:
                self._meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                self._meta = {}

        with np.load(npz_path, allow_pickle=True) as z:
            t_rel = np.asarray(z["t_rel_s"], dtype=np.float64)
            n = int(t_rel.shape[0])
            self.total_frames = n
            self._recorded_ticks = n
            self.duration_s = float(t_rel[-1] - t_rel[0]) if n > 1 else 0.0

            stride = max(1, int(math.ceil(n / max(1, int(max_plot_pts)))))
            idxs = list(range(0, n, stride))
            if n > 0 and idxs[-1] != n - 1:
                idxs.append(n - 1)

            def _get(name: str, default: Any = None) -> Any:
                return z[name] if name in z.files else default

            m_pos = _get("motor_pos_rad")
            m_rpm = _get("motor_rpm")
            m_curr = _get("motor_current_a")
            m_temp = _get("motor_temp_c")
            m_mos = _get("motor_mos_temp_c")
            imu_q = _get("imu_quat_wxyz")
            imu_eul = _get("imu_euler_rad")
            imu_w = _get("imu_ang_vel_rad_s")
            ank = _get("ankle_serial_pos_rad")
            odom = _get("odom_pos_xyz")
            ch_age = _get("channel_age_ms")
            fsm_names = _get("fsm_state_name")
            fsm_ms = _get("fsm_ms")
            inf_ms = _get("policy_infer_ms")
            ctrl_skew = _get("ctrl_skew_ms")
            pico_age = _get("pico_age_ms")
            pico_z = _get("pico_ref_pelvis_z")
            pl_w = _get("pl_p_after_w")

            self._history: List[Dict[str, Any]] = []
            for seq_i, idx in enumerate(idxs, start=1):
                q = imu_q[idx] if imu_q is not None else np.array([1.0, 0.0, 0.0, 0.0])
                eul = imu_eul[idx] if imu_eul is not None else np.zeros(3)
                wn = float(np.linalg.norm(q))
                tilt_deg = 0.0
                if wn > 1e-8:
                    qn = q / wn
                    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * float(qn[1] * qn[1] + qn[2] * qn[2])))))
                curr_row = m_curr[idx] if m_curr is not None else np.full(31, np.nan)
                rpm_row = m_rpm[idx] if m_rpm is not None else np.full(31, np.nan)
                pos_row = m_pos[idx] if m_pos is not None else np.full(31, np.nan)
                temp_row = m_temp[idx] if m_temp is not None else np.full(31, np.nan)
                mos_row = m_mos[idx] if m_mos is not None else np.full(31, np.nan)
                ank_row = ank[idx] if ank is not None else np.full(4, np.nan)
                age_row = ch_age[idx] if ch_age is not None else np.full(len(CHANNEL_TO_IDX), np.nan)

                def _sf(arr: Any, i: int, d: int = 2) -> Optional[float]:
                    if arr is None:
                        return None
                    v = float(arr[i])
                    return round(v, d) if math.isfinite(v) else None

                self._history.append(
                    {
                        "seq": seq_i,
                        "t": round(float(t_rel[idx]), 3),
                        "fsm": str(fsm_names[idx]) if fsm_names is not None else "REPLAY",
                        "fsm_ms": _sf(fsm_ms, idx, 2) or 0.0,
                        "infer_ms": _sf(inf_ms, idx, 2) or 0.0,
                        "ctrl_skew": _sf(ctrl_skew, idx, 2),
                        "pico_age": _sf(pico_age, idx, 2),
                        "pico_z": _sf(pico_z, idx, 3),
                        "pl_w": _sf(pl_w, idx, 1),
                        "roll": round(math.degrees(float(eul[0])), 2),
                        "pitch": round(math.degrees(float(eul[1])), 2),
                        "yaw": round(math.degrees(float(eul[2])), 2),
                        "tilt": round(tilt_deg, 2),
                        "wx": round(float(imu_w[idx, 0]), 3) if imu_w is not None else 0.0,
                        "wy": round(float(imu_w[idx, 1]), 3) if imu_w is not None else 0.0,
                        "wz": round(float(imu_w[idx, 2]), 3) if imu_w is not None else 0.0,
                        "l_ap": round(math.degrees(float(ank_row[0])), 2) if math.isfinite(ank_row[0]) else None,
                        "l_ar": round(math.degrees(float(ank_row[1])), 2) if math.isfinite(ank_row[1]) else None,
                        "r_ap": round(math.degrees(float(ank_row[2])), 2) if math.isfinite(ank_row[2]) else None,
                        "r_ar": round(math.degrees(float(ank_row[3])), 2) if math.isfinite(ank_row[3]) else None,
                        "max_rpm": round(float(np.nanmax(np.abs(rpm_row))), 2) if np.isfinite(rpm_row).any() else 0.0,
                        "max_curr": round(float(np.nanmax(np.abs(curr_row))), 2) if np.isfinite(curr_row).any() else 0.0,
                        "max_temp": round(float(np.nanmax(temp_row)), 1) if np.isfinite(temp_row).any() else 0.0,
                        "max_mos": round(float(np.nanmax(mos_row)), 1) if np.isfinite(mos_row).any() else 0.0,
                        "odom": [round(float(x), 4) for x in odom[idx]] if odom is not None else [0.0, 0.0, 0.0],
                        "leg_age": round(float(age_row[CHANNEL_TO_IDX["/leg/status"]]), 2) if math.isfinite(age_row[CHANNEL_TO_IDX["/leg/status"]]) else None,
                        "imu_age": round(float(age_row[CHANNEL_TO_IDX["/imu/status"]]), 2) if math.isfinite(age_row[CHANNEL_TO_IDX["/imu/status"]]) else None,
                        "pos": [round(float(x), 4) if math.isfinite(x) else None for x in pos_row],
                        "rpm": [round(float(x), 2) if math.isfinite(x) else None for x in rpm_row],
                        "curr": [round(float(x), 2) if math.isfinite(x) else None for x in curr_row],
                    }
                )

            if self._meta and self._meta.get("motors"):
                self._snapshot = dict(self._meta)
                self._snapshot["mode"] = f"offline_replay ({self.out_dir.name})"
                self._snapshot["is_replay"] = True
            else:
                last_i = max(0, n - 1)
                motors = []
                for slot, (cid, name, grp) in enumerate(MOTOR_CATALOG):
                    p_v = float(m_pos[last_i, slot]) if (m_pos is not None and n > 0) else float("nan")
                    r_v = float(m_rpm[last_i, slot]) if (m_rpm is not None and n > 0) else float("nan")
                    c_v = float(m_curr[last_i, slot]) if (m_curr is not None and n > 0) else float("nan")
                    t_v = float(m_temp[last_i, slot]) if (m_temp is not None and n > 0) else float("nan")
                    mos_v = float(m_mos[last_i, slot]) if (m_mos is not None and n > 0) else float("nan")
                    if not math.isfinite(p_v) and not math.isfinite(c_v):
                        continue
                    motors.append(
                        {
                            "id": cid, "name": name, "group": grp,
                            "pos_rad": p_v, "pos_deg": math.degrees(p_v) if math.isfinite(p_v) else float("nan"),
                            "vel_rad_s": r_v * (2.0 * math.pi / 60.0) if math.isfinite(r_v) else float("nan"),
                            "rpm": r_v, "current_a": c_v, "temp_c": t_v, "mos_temp_c": mos_v, "error": 0,
                        }
                    )
                self._snapshot = {
                    "mode": f"offline_replay ({self.out_dir.name})",
                    "is_replay": True,
                    "start_iso": self._meta.get("start_iso", ""),
                    "elapsed_s": round(self.duration_s, 2),
                    "ros_distro": "offline",
                    "ros_domain_id": "-",
                    "total_discovered_topics": 0,
                    "recorded_ticks": n,
                    "dropped_ticks": 0,
                    "out_dir": str(self.out_dir),
                    "active_topics": self._meta.get("active_topics", {}),
                    "node_states": {},
                    "motor_count": len(motors),
                    "motors_with_errors": [],
                    "motors": motors,
                    "parallel_ankle": self._meta.get("parallel_ankle"),
                    "imu_status": self._meta.get("imu_status"),
                    "livox_imu": self._meta.get("livox_imu"),
                    "odometry": self._meta.get("odometry"),
                    "power_keys": self._meta.get("power_keys"),
                    "battery": self._meta.get("battery"),
                    "power_board": self._meta.get("power_board"),
                    "sbus": self._meta.get("sbus"),
                    "x86_temp_c": self._meta.get("x86_temp_c"),
                    "alarms": self._meta.get("alarms", []),
                }

    def snapshot_summary(self) -> Dict[str, Any]:
        return dict(self._snapshot)

    def get_recent_history(self, limit: int = 800, since_seq: int = 0) -> List[Dict[str, Any]]:
        if since_seq > 0:
            return [p for p in self._history if int(p.get("seq", 0)) > since_seq]
        if limit <= 0 or limit >= len(self._history):
            return list(self._history)
        return list(self._history[-limit:])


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
                    hist_lim = 800 if isinstance(dashboard.recorder, OfflineReplayRecorder) else 250
                    self._send_bytes(dashboard._build_payload(hist_lim), "application/json; charset=utf-8")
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
                        _, _, raw_run_name, kind = parts
                        run_name = unquote(raw_run_name)
                        out_dir = getattr(dashboard.recorder, "out_dir", None)
                        if out_dir and run_name and "/" not in run_name and "\\" not in run_name and ".." not in run_name:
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
                        if not math.isfinite(req_hz):
                            req_hz = 5.0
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
