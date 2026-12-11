"""Ultra-minimalist Swiss-precision real-time web telemetry cockpit for Tiangong 3 (Xmimic_sdk3).

SAFETY GUARANTEE:
  Strictly READ-ONLY HTTP server (GET endpoints only, ZERO motor/control actions).
  Uses Python stdlib `http.server` + Server-Sent Events (`/api/stream`) with an
  embedded offline dark-mode minimalist cockpit UI — explicit X-timestamp & Y-numeric
  multi-trace time-series plots, 31-DoF SVG digital twin, HiDPI attitude/ankle gauges,
  rate-aware timestamp sync diagnostics, and wireless flight-log backhaul.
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
<title>Tiangong 3 · Telemetry</title>
<style>
  :root {
    --bg: #08090b;
    --bg-panel: #0c0e12;
    --card: #0e1015;
    --card-hi: #14171e;
    --surface: #090b0f;
    --border: #1d2129;
    --border-hi: #343b48;
    --text: #f3f5f8;
    --text-2: #9099a6;
    --text-3: #596270;
    --ice: #e2e8f0;
    --cyan: #38bdf8;
    --emerald: #34d399;
    --amber: #fbbf24;
    --coral: #fb7185;
    --rose: #ef4444;
    --violet: #a78bfa;
    --radius: 6px;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 12.5px;
    line-height: 1.45;
    display: flex;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }
  .num {
    font-family: ui-monospace, "JetBrains Mono", "SFMono-Regular", Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
  }
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: #262b35; border-radius: 3px; }
  ::-webkit-scrollbar-thumb:hover { background: #3b4252; }

  /* Minimalist Hairline Sidebar */
  .sidebar {
    width: 196px; flex-shrink: 0;
    background: var(--bg-panel);
    border-right: 1px solid var(--border);
    display: flex; flex-direction: column;
    padding: 14px 10px 12px;
  }
  .logo {
    display: flex; align-items: center; gap: 10px;
    padding: 2px 6px 14px; border-bottom: 1px solid var(--border); margin-bottom: 12px;
  }
  .logo-mark {
    width: 28px; height: 28px; border-radius: 5px; flex-shrink: 0;
    border: 1px solid var(--border-hi); background: var(--surface);
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 11.5px; color: var(--text); letter-spacing: 0.02em;
  }
  .logo-title { font-weight: 600; font-size: 13.5px; letter-spacing: -0.01em; color: var(--text); }
  .logo-sub { font-size: 10.5px; color: var(--text-3); margin-top: 1px; }

  .nav-group-label {
    font-size: 9.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em;
    color: var(--text-3); padding: 0 8px 6px;
  }
  .nav { display: flex; flex-direction: column; gap: 2px; flex: 1; }
  .nav-item {
    position: relative;
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 7px 9px; border-radius: 5px; cursor: pointer;
    color: var(--text-2); font-weight: 500; transition: background 0.12s, color 0.12s;
    user-select: none;
  }
  .nav-item-l { display: flex; align-items: center; gap: 8px; min-width: 0; }
  .nav-ico { width: 14px; height: 14px; flex-shrink: 0; opacity: 0.65; }
  .nav-item:hover { background: rgba(255,255,255,0.03); color: var(--text); }
  .nav-item:hover .nav-ico { opacity: 0.95; }
  .nav-item.active {
    background: var(--card-hi); color: var(--text); font-weight: 600;
  }
  .nav-item.active::before {
    content: ""; position: absolute; left: 0; top: 6px; bottom: 6px; width: 2px;
    background: var(--text);
  }
  .nav-item.active .nav-ico { opacity: 1; color: var(--text); }
  .nav-badge {
    font-size: 10px; padding: 1px 6px; border-radius: 4px; font-weight: 500;
    background: transparent; border: 1px solid var(--border); color: var(--text-3);
  }
  .nav-item.active .nav-badge { border-color: var(--border-hi); color: var(--text-2); }
  .nav-badge.warn { border-color: rgba(239,68,68,0.45); color: #fca5a5; }

  .sidebar-footer {
    border-top: 1px solid var(--border); padding-top: 10px; margin-top: 10px;
    font-size: 10.5px; color: var(--text-3);
  }
  .rec-box {
    display: flex; align-items: center; gap: 8px;
    padding: 7px 8px; border-radius: 5px;
    background: var(--surface); border: 1px solid var(--border);
    margin-bottom: 8px; color: var(--text-2);
  }
  .rec-dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; background: var(--rose); animation: pulse 1.6s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.3; } }
  .kbd-hint { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 7px; font-size: 10px; color: var(--text-3); }
  .kbd {
    display: inline-block; padding: 0 4px; border-radius: 3px;
    background: var(--surface); border: 1px solid var(--border);
    color: var(--text-2); font-family: ui-monospace, monospace; font-size: 9.5px;
  }

  /* Main Area */
  .main { flex: 1; display: flex; flex-direction: column; min-width: 0; overflow: hidden; }
  .header {
    height: 48px; flex-shrink: 0;
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 0 18px; background: var(--bg-panel);
    border-bottom: 1px solid var(--border);
  }
  .header-left, .header-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .live-chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: 600;
    background: var(--surface); border: 1px solid var(--border); color: var(--text);
  }
  .live-chip .live-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--emerald); }
  .live-chip.off { border-color: rgba(239,68,68,0.4); color: #fca5a5; }
  .live-chip.off .live-dot { background: var(--rose); }

  .chip {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: 500;
    background: transparent; border: 1px solid var(--border); color: var(--text-2);
  }
  .chip.ok { color: var(--text-2); }
  .chip.warn { border-color: rgba(251,191,36,0.4); color: var(--amber); }
  .chip.err { border-color: rgba(239,68,68,0.45); color: #fca5a5; background: rgba(239,68,68,0.08); }
  .chip.info { color: var(--text-2); }

  .btn {
    cursor: pointer; padding: 4px 9px; border-radius: 4px; font-size: 11.5px; font-weight: 500;
    background: var(--surface); border: 1px solid var(--border); color: var(--text-2);
    text-decoration: none; transition: border-color 0.12s, color 0.12s; display: inline-flex; align-items: center; gap: 5px;
  }
  .btn:hover { border-color: var(--border-hi); color: var(--text); }
  .btn.active { border-color: var(--text-2); color: var(--text); background: var(--card-hi); }

  /* Alert ribbon */
  .alert-ribbon {
    display: none; align-items: center; justify-content: space-between; gap: 10px;
    padding: 6px 18px; font-size: 11.5px; font-weight: 500;
    border-bottom: 1px solid rgba(251,191,36,0.3);
    background: rgba(251,191,36,0.07); color: #fde68a;
  }
  .alert-ribbon.show { display: flex; }
  .alert-ribbon.crit {
    border-bottom-color: rgba(239,68,68,0.4);
    background: rgba(239,68,68,0.10); color: #fecaca;
  }

  .content { flex: 1; overflow-y: auto; padding: 14px 18px 24px; }
  .view { display: none; }
  .view.active { display: block; }

  /* Grids & Hairline Cards */
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 10px; }
  .hero-grid { display: grid; grid-template-columns: 266px 248px 1fr; gap: 10px; margin-bottom: 10px; }
  .row-2 { display: grid; grid-template-columns: 1.45fr 1fr; gap: 10px; margin-bottom: 10px; }
  .row-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px; }
  @media (max-width: 1320px) {
    .hero-grid { grid-template-columns: 260px 1fr; }
    .hero-grid > :nth-child(3) { grid-column: 1 / -1; }
  }
  @media (max-width: 980px) {
    .sidebar { width: 58px; padding: 12px 6px; }
    .logo-text, .nav-label, .nav-badge, .nav-group-label, .sidebar-footer { display: none; }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .hero-grid, .row-2, .row-eq { grid-template-columns: 1fr; }
  }

  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px 14px;
    position: relative;
    overflow: hidden;
    min-width: 0;
  }
  .card-hd {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    margin-bottom: 9px;
  }
  .card-title {
    font-size: 11px; font-weight: 600; color: var(--text-2);
    text-transform: uppercase; letter-spacing: 0.06em;
  }
  .card-meta { font-size: 10.5px; color: var(--text-3); }

  .kpi-row { display: flex; align-items: flex-end; justify-content: space-between; gap: 8px; }
  .kpi-val { font-size: 21px; font-weight: 600; letter-spacing: -0.03em; color: var(--text); line-height: 1.15; white-space: nowrap; }
  .kpi-sub { font-size: 11px; color: var(--text-3); margin-top: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  canvas.spark { width: 68px; height: 28px; display: block; flex-shrink: 0; }
  .kpi-bar-wrap { width: 100%; height: 3px; background: #1a1e26; margin-top: 8px; overflow: hidden; }
  .kpi-bar-fill { height: 100%; transition: width 0.25s ease; }

  .seg { display: inline-flex; background: var(--surface); border: 1px solid var(--border); border-radius: 4px; padding: 1px; gap: 1px; }
  .seg button {
    border: none; background: transparent; color: var(--text-3); cursor: pointer;
    padding: 2px 7px; border-radius: 3px; font-size: 10.5px; font-weight: 500; white-space: nowrap;
  }
  .seg button:hover { color: var(--text-2); }
  .seg button.active { background: var(--card-hi); color: var(--text); font-weight: 600; }

  /* Minimalist Humanoid SVG container */
  .body-stage {
    position: relative; display: flex; flex-direction: column; align-items: center; justify-content: space-between;
    background: var(--surface);
    border: 1px solid var(--border); border-radius: 5px; padding: 6px 8px 8px; min-height: 326px;
  }
  .joint-node { cursor: pointer; }
  .joint-node:hover { stroke: #fff; stroke-width: 2px; }
  .joint-node.selected { stroke: #fff; stroke-width: 2.2px; }
  .heat-legend {
    width: 100%; display: flex; align-items: center; gap: 8px; padding: 2px 4px 0;
    font-size: 10px; color: var(--text-3);
  }
  .heat-bar {
    flex: 1; height: 3px; border-radius: 2px;
    background: linear-gradient(90deg, #34d399 0%, #38bdf8 38%, #fbbf24 72%, #ef4444 100%);
  }
  .hover-tip {
    width: 100%; margin-top: 6px;
    border-top: 1px solid var(--border);
    padding: 5px 4px 0; font-size: 10.5px; color: var(--text-2); text-align: center;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }

  /* Canvas Plots */
  canvas.plot { width: 100%; display: block; border-radius: 4px; background: var(--surface); border: 1px solid var(--border); }
  .plot-toolbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 7px; }
  .quick-pills, .series-pills { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
  .qbtn {
    cursor: pointer; font-size: 10.5px; padding: 2px 7px; border-radius: 4px;
    background: transparent; border: 1px solid var(--border); color: var(--text-3);
  }
  .qbtn:hover { border-color: var(--border-hi); color: var(--text); }
  .qbtn.active { background: var(--card-hi); border-color: var(--text-2); color: var(--text); font-weight: 600; }

  .spill {
    cursor: pointer; font-size: 10.5px; padding: 2px 7px; border-radius: 4px; font-weight: 500;
    border: 1px solid var(--border); background: transparent; color: var(--text-3);
    display: inline-flex; align-items: center; gap: 5px;
  }
  .spill:hover { border-color: var(--border-hi); color: var(--text-2); }
  .spill.on { color: var(--text); border-color: var(--border-hi); background: var(--card-hi); }
  .sdot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; }
  .pill-sep { width: 1px; height: 14px; background: var(--border); margin: 0 2px; }

  .hover-readout {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    font-size: 10.5px; color: var(--text-3); margin-top: 6px; min-height: 16px;
  }

  /* Tables */
  .toolbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }
  .search {
    background: var(--surface); border: 1px solid var(--border); border-radius: 4px;
    padding: 5px 10px; color: var(--text); font-size: 12px; width: 210px; outline: none;
  }
  .search:focus { border-color: var(--border-hi); }
  .tbl-wrap { overflow: auto; max-height: 560px; border-radius: 5px; border: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  th, td { padding: 7px 10px; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }
  th {
    position: sticky; top: 0; background: var(--bg-panel); color: var(--text-3);
    font-weight: 600; font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; z-index: 2;
  }
  th.sortable { cursor: pointer; user-select: none; }
  th.sortable:hover { color: var(--text); }
  td.l, th.l { text-align: left; }
  tbody tr.clickable { cursor: pointer; }
  tbody tr.clickable:hover { background: rgba(255,255,255,0.025); }
  tbody tr.selected { background: var(--card-hi); }

  .meter { display: inline-flex; align-items: center; gap: 6px; justify-content: flex-end; }
  .meter-bar { width: 48px; height: 3px; background: #1a1e26; overflow: hidden; }
  .meter-fill { height: 100%; }

  .tag { display: inline-block; padding: 1px 6px; border-radius: 3px; font-size: 10px; font-weight: 600; border: 1px solid transparent; }
  .tag.ok { border-color: rgba(52,211,153,0.3); color: var(--emerald); }
  .tag.warn { border-color: rgba(251,191,36,0.35); color: var(--amber); }
  .tag.err { border-color: rgba(239,68,68,0.45); color: #fca5a5; background: rgba(239,68,68,0.1); }
  .tag.muted { border-color: var(--border); color: var(--text-3); }

  .notice {
    padding: 9px 12px; border-radius: 5px; margin-bottom: 10px; font-size: 12px;
    background: var(--card); border: 1px solid var(--border); color: var(--text-2);
    display: flex; align-items: flex-start; gap: 10px;
  }
  .notice.warn { border-color: rgba(251,191,36,0.38); color: #fde68a; }

  /* Power & Interlock */
  .branch-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
  .branch-card { background: var(--surface); border: 1px solid var(--border); border-radius: 5px; padding: 9px 11px; }
  .interlock-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 7px; margin-top: 8px; }
  .il-item { padding: 8px 6px; border-radius: 5px; text-align: center; background: var(--surface); border: 1px solid var(--border); }
  .il-item.safe { border-color: rgba(52,211,153,0.28); }
  .il-item.danger { border-color: rgba(239,68,68,0.5); background: rgba(239,68,68,0.09); }
  .sbus-deck { display: flex; align-items: center; justify-content: space-around; flex-wrap: wrap; gap: 12px; padding: 6px 0; }
  .sw-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; }
  .sw-pill { padding: 5px 9px; border-radius: 4px; background: var(--surface); border: 1px solid var(--border); text-align: center; font-size: 11px; }
</style>
</head>
<body>
  <aside class="sidebar">
    <div class="logo">
      <div class="logo-mark num">T3</div>
      <div class="logo-text">
        <div class="logo-title">Tiangong 3</div>
        <div class="logo-sub">Xmimic Telemetry</div>
      </div>
    </div>
    <div class="nav-group-label" data-zh="视图" data-en="VIEWS">视图</div>
    <nav class="nav" id="navMenu">
      <div class="nav-item active" data-view="overview">
        <span class="nav-item-l">
          <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
          <span class="nav-label" data-zh="总览示波" data-en="Overview">总览示波</span>
        </span>
        <span class="nav-badge num">LIVE</span>
      </div>
      <div class="nav-item" data-view="motors">
        <span class="nav-item-l">
          <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/></svg>
          <span class="nav-label" data-zh="31 电机" data-en="31 Motors">31 电机</span>
        </span>
        <span class="nav-badge num" id="navMotorCnt">31</span>
      </div>
      <div class="nav-item" data-view="sync">
        <span class="nav-item-l">
          <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/></svg>
          <span class="nav-label" data-zh="时间同步" data-en="Sync &amp; ROS">时间同步</span>
        </span>
        <span class="nav-badge num" id="navTopicCnt">--</span>
      </div>
      <div class="nav-item" data-view="power">
        <span class="nav-item-l">
          <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>
          <span class="nav-label" data-zh="电源遥控" data-en="Power &amp; SBUS">电源遥控</span>
        </span>
        <span class="nav-badge num" id="navBatPct">--%</span>
      </div>
      <div class="nav-item" data-view="runs">
        <span class="nav-item-l">
          <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
          <span class="nav-label" data-zh="录包回传" data-en="Flight Logs">录包回传</span>
        </span>
        <span class="nav-badge num" id="navRunCnt">--</span>
      </div>
    </nav>
    <div class="sidebar-footer">
      <div class="rec-box">
        <span class="rec-dot"></span>
        <div style="min-width:0">
          <div style="font-weight:600; font-size:11px; color:var(--text)" data-zh="50Hz 同步录制" data-en="50Hz Sync REC">50Hz 同步录制</div>
          <div id="recMeta" class="num" style="font-size:10px; color:var(--text-3)">0 frames · 0.0s</div>
        </div>
      </div>
      <div id="distroInfo" class="num" style="padding:0 2px;">ROS 2 · Domain 0</div>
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
        <span id="liveChip" class="live-chip off"><span class="live-dot"></span><span id="liveText">Connecting</span></span>
        <span id="modeChip" class="chip info num">READ-ONLY</span>
        <span id="fsmChip" class="chip num">FSM: READ_ONLY</span>
        <span id="estopChip" class="chip num">E-STOP: --</span>
        <span id="errChip" class="chip ok num">故障: 0</span>
      </div>
      <div class="header-right">
        <div class="seg" id="rateSeg" title="无线回传刷新率">
          <button data-hz="2">2Hz</button>
          <button class="active" data-hz="5">5Hz</button>
          <button data-hz="10">10Hz</button>
        </div>
        <span id="bwChip" class="chip num" title="实时下行带宽">-- KB/s</span>
        <button id="langBtn" class="btn">EN</button>
        <button id="pauseBtn" class="btn" data-zh="暂停" data-en="Pause">暂停</button>
        <a class="btn num" href="/api/download/csv" target="_blank">CSV</a>
        <a class="btn num" href="/api/download/meta" target="_blank">META</a>
      </div>
    </header>

    <div id="alertRibbon" class="alert-ribbon">
      <span id="alertText"></span>
      <span id="alertMeta" class="num" style="opacity:0.8; font-size:10.5px;"></span>
    </div>

    <div class="content">
      <!-- VIEW 1: OVERVIEW -->
      <section class="view active" id="view-overview">
        <div class="kpi-grid">
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="躯干 IMU 倾角" data-en="Pelvis IMU Tilt">躯干 IMU 倾角</span>
              <span id="kpiImuHz" class="card-meta num">-- Hz</span>
            </div>
            <div class="kpi-row">
              <div id="kpiTilt" class="kpi-val num">--°</div>
              <canvas id="cvSparkTilt" class="spark" data-h="28"></canvas>
            </div>
            <div id="kpiImuSub" class="kpi-sub num">Roll --° · Pitch --° · Yaw --°</div>
          </div>

          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="31 电机峰值负载" data-en="Peak Speed / Load">31 电机峰值负载</span>
              <span id="kpiLegHz" class="card-meta num">-- Hz</span>
            </div>
            <div class="kpi-row">
              <div id="kpiLoad" class="kpi-val num">-- RPM</div>
              <canvas id="cvSparkLoad" class="spark" data-h="28"></canvas>
            </div>
            <div id="kpiLoadSub" class="kpi-sub num">峰值电流 -- A · 延迟 -- ms</div>
          </div>

          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="热管理 (绕组 / MOS)" data-en="Thermal (Mot / MOS)">热管理 (绕组 / MOS)</span>
              <span id="kpiCpu" class="card-meta num">x86 --°C</span>
            </div>
            <div class="kpi-row">
              <div id="kpiTemp" class="kpi-val num">--° / --°</div>
              <canvas id="cvSparkTemp" class="spark" data-h="28"></canvas>
            </div>
            <div id="kpiTempSub" class="kpi-sub num">热点: --</div>
          </div>

          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="主电池与母线" data-en="Battery &amp; Bus">主电池与母线</span>
              <span id="kpiPwrState" class="card-meta num">--</span>
            </div>
            <div class="kpi-row">
              <div id="kpiBat" class="kpi-val num">--% · --V</div>
              <span id="kpiBatDelta" class="tag ok num">OK</span>
            </div>
            <div class="kpi-bar-wrap"><div id="kpiBatBar" class="kpi-bar-fill" style="width:0%; background:var(--emerald)"></div></div>
            <div id="kpiBatSub" class="kpi-sub num">母线 --V · --A · 辅电 --%</div>
          </div>
        </div>

        <div class="hero-grid">
          <!-- Minimalist 31-DoF Digital Twin -->
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="31 关节拓扑" data-en="31-DoF Twin">31 关节拓扑</span>
              <div class="seg" id="heatSeg">
                <button class="active" data-heat="mos">MOS°</button>
                <button data-heat="curr" data-zh="电流" data-en="Curr">电流</button>
                <button data-heat="rpm">RPM</button>
              </div>
            </div>
            <div class="body-stage">
              <svg id="robotSvg" viewBox="0 0 260 315" width="230" height="270">
                <g stroke="#2a313d" stroke-width="2.6" stroke-linecap="round" fill="none">
                  <line x1="130" y1="38" x2="130" y2="152"/>
                  <line x1="76" y1="68" x2="184" y2="68"/>
                  <line x1="76" y1="68" x2="54" y2="122"/>
                  <line x1="54" y1="122" x2="41" y2="176"/>
                  <line x1="184" y1="68" x2="206" y2="122"/>
                  <line x1="206" y1="122" x2="219" y2="176"/>
                  <line x1="96" y1="158" x2="164" y2="158"/>
                  <line x1="96" y1="158" x2="94" y2="228"/>
                  <line x1="94" y1="228" x2="92" y2="290"/>
                  <line x1="164" y1="158" x2="166" y2="228"/>
                  <line x1="166" y1="228" x2="168" y2="290"/>
                </g>
                <path d="M106 64 L154 64 L148 112 L112 112 Z" fill="rgba(255,255,255,0.02)" stroke="#2c3340" stroke-width="1"/>
                <rect x="108" y="145" width="44" height="20" rx="4" fill="rgba(255,255,255,0.02)" stroke="#2c3340" stroke-width="1"/>
                <circle cx="130" cy="27" r="13" fill="rgba(255,255,255,0.02)" stroke="#2c3340" stroke-width="1"/>
                <g id="svgJoints"></g>
              </svg>
              <div class="heat-legend num">
                <span id="heatMin">25°C</span>
                <div class="heat-bar"></div>
                <span id="heatMax">70°C+</span>
              </div>
              <div id="bodyTip" class="hover-tip num">点击关节切波形 · #54 l_knee</div>
            </div>
          </div>

          <!-- Minimalist Horizon + Dual Parallel Ankle -->
          <div class="card" style="display:flex; flex-direction:column; gap:8px;">
            <div class="card-hd" style="margin-bottom:0">
              <span class="card-title" data-zh="姿态 · 并联踝" data-en="Attitude · Ankles">姿态 · 并联踝</span>
              <span id="ankleBeTag" class="tag muted num">cpp</span>
            </div>
            <canvas id="cvHorizon" class="plot" data-h="186" style="height:186px"></canvas>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:6px;">
              <div class="branch-card" style="text-align:center; padding:6px;">
                <div style="font-size:10px; color:var(--text-3); margin-bottom:3px;">L-ANKLE</div>
                <canvas id="cvAnkleL" class="plot" data-h="64" style="height:64px; border:none;"></canvas>
                <div id="ankLText" class="num" style="font-size:10.5px; color:var(--text-2); margin-top:3px;">P:--° R:--°</div>
              </div>
              <div class="branch-card" style="text-align:center; padding:6px;">
                <div style="font-size:10px; color:var(--text-3); margin-bottom:3px;">R-ANKLE</div>
                <canvas id="cvAnkleR" class="plot" data-h="64" style="height:64px; border:none;"></canvas>
                <div id="ankRText" class="num" style="font-size:10.5px; color:var(--text-2); margin-top:3px;">P:--° R:--°</div>
              </div>
            </div>
          </div>

          <!-- Primary Coordinate-Axis Multi-Signal Time-Series Plotter -->
          <div class="card" style="display:flex; flex-direction:column;">
            <div class="card-hd">
              <span id="oscTitle" class="card-title">TIME-SERIES · #54 l_knee</span>
              <span id="oscReadout" class="card-meta num">Pos -- · RPM -- · Curr --</span>
            </div>
            <div class="plot-toolbar">
              <div class="quick-pills" id="quickJoints"></div>
              <div class="series-pills" id="seriesToggles">
                <button class="spill on" data-series="pos"><span class="sdot" style="background:#e2e8f0"></span>Pos</button>
                <button class="spill on" data-series="rpm"><span class="sdot" style="background:#38bdf8"></span>RPM</button>
                <button class="spill on" data-series="curr"><span class="sdot" style="background:#fb7185"></span>Curr</button>
                <span class="pill-sep"></span>
                <button class="spill on" data-series="tilt"><span class="sdot" style="background:#34d399"></span>Tilt°</button>
                <button class="spill" data-series="gyro"><span class="sdot" style="background:#a78bfa"></span>|ω|</button>
                <button class="spill" data-series="max_curr"><span class="sdot" style="background:#fbbf24"></span>PeakI</button>
                <button class="spill" data-series="max_mos"><span class="sdot" style="background:#fb923c"></span>MOS°</button>
                <button class="spill" data-series="leg_age"><span class="sdot" style="background:#94a3b8"></span>Age</button>
                <span class="pill-sep"></span>
                <button class="spill on" id="normToggle" title="多量纲归一化 (0-100%)，顶部与悬停始终显示真实物理数值">Norm</button>
              </div>
            </div>
            <canvas id="cvMotor" class="plot" data-h="268" style="height:268px"></canvas>
            <div class="hover-readout num">
              <span id="oscHover">X: timestamp · Y: value — hover curve for exact reading</span>
              <span id="oscWindowMeta" style="color:var(--text-3)">-- pts</span>
            </div>
          </div>
        </div>

        <div class="row-2">
          <!-- Secondary Synchronized Coordinate-Axis Multi-Signal Plotter -->
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="多通道时间轴对比图" data-en="Multi-Channel Time-Series">多通道时间轴对比图</span>
              <div style="display:flex; align-items:center; gap:8px;">
                <div class="seg" id="secModeSeg">
                  <button class="active" data-mode="att" data-zh="姿态" data-en="Attitude">姿态</button>
                  <button data-mode="gyro" data-zh="角速度" data-en="Gyro ω">角速度</button>
                  <button data-mode="ankle" data-zh="并联踝" data-en="Ankles">并联踝</button>
                  <button data-mode="load" data-zh="负载/延迟" data-en="Load/Sync">负载/延迟</button>
                </div>
                <span id="secHover" class="card-meta num">Roll · Pitch · Tilt (°)</span>
              </div>
            </div>
            <canvas id="cvImu" class="plot" data-h="192" style="height:192px"></canvas>
          </div>

          <!-- 2D SLAM Trajectory with Explicit Meter Axes -->
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="2D SLAM 轨迹 (/hric/loc/pose)" data-en="2D SLAM Trajectory">2D SLAM 轨迹 (/hric/loc/pose)</span>
              <span id="odomMeta" class="card-meta num">-- Hz</span>
            </div>
            <canvas id="cvOdom" class="plot" data-h="192" style="height:192px"></canvas>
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
              <button id="hotOnlyBtn" class="btn" data-zh="仅看高热/故障" data-en="Hot / Faults Only">仅看高热/故障</button>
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
            <span class="card-title" data-zh="ROS 2 话题频率、到达延迟与跨板时钟差" data-en="ROS 2 Topic Rates, Age &amp; Clock Skew">ROS 2 话题频率、到达延迟与跨板时钟差</span>
            <span id="syncSummary" class="card-meta num">--</span>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th class="l">Topic</th>
                  <th data-zh="实测频率" data-en="Rate">实测频率</th>
                  <th data-zh="发送周期" data-en="Period">发送周期</th>
                  <th data-zh="距上帧 (age)" data-en="Age">距上帧 (age)</th>
                  <th data-zh="归一化状态" data-en="Health">归一化状态</th>
                  <th data-zh="时钟差 (Δclock)" data-en="Clock Δ">时钟差 (Δclock)</th>
                  <th>QoS</th>
                  <th data-zh="累计消息" data-en="Count">累计消息</th>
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
              <span class="card-title" data-zh="电池与急停联锁" data-en="Battery &amp; Interlocks">电池与急停联锁</span>
              <span id="pbFw" class="card-meta num">FW --</span>
            </div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:8px;">
              <div class="branch-card">
                <div style="font-size:10.5px; color:var(--text-3)" data-zh="主动力电池 (Master)" data-en="Master Battery">主动力电池 (Master)</div>
                <div id="batMasterVal" class="kpi-val num" style="font-size:21px; margin-top:4px;">--%</div>
                <div id="batMasterSub" class="kpi-sub num">-- V · -- A · PCB --°C</div>
                <div class="meter-bar" style="width:100%; height:4px; margin-top:8px;"><div id="batMasterBar" class="meter-fill" style="width:0%; background:var(--emerald)"></div></div>
              </div>
              <div class="branch-card">
                <div style="font-size:10.5px; color:var(--text-3)" data-zh="控制辅电池 (Auxiliary)" data-en="Auxiliary Battery">控制辅电池 (Auxiliary)</div>
                <div id="batAuxVal" class="kpi-val num" style="font-size:21px; margin-top:4px;">--%</div>
                <div id="batAuxSub" class="kpi-sub num">-- V · 母线 -- V</div>
                <div class="meter-bar" style="width:100%; height:4px; margin-top:8px;"><div id="batAuxBar" class="meter-fill" style="width:0%; background:var(--cyan)"></div></div>
              </div>
            </div>
            <div class="interlock-grid" id="interlockGrid"></div>
          </div>

          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="SBUS 遥控通道 (/sbus_data/event)" data-en="SBUS Remote (/sbus_data/event)">SBUS 遥控通道 (/sbus_data/event)</span>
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
          <div>
            <strong data-zh="端侧断网不丢数：" data-en="Cable-Free Edge Recording:">端侧断网不丢数：</strong>
            <span data-zh="所有 50 Hz 同步数据均优先落盘至机载 NVMe（~1.2 MB/min 压缩），实时流采用增量 Delta 推送，任务结束后可直接在本页无线下载 .npz / .csv。" data-en="All 50 Hz synchronized telemetry writes locally to onboard NVMe (~1.2 MB/min compressed). Pull completed .npz/.csv logs anytime below.">所有 50 Hz 同步数据均优先落盘至机载 NVMe（~1.2 MB/min 压缩），实时流采用增量 Delta 推送，任务结束后可直接在本页无线下载 .npz / .csv。</span>
          </div>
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
                  <th data-zh="同步帧数" data-en="Frames">同步帧数</th>
                  <th data-zh="NPZ 大小" data-en="NPZ Size">NPZ 大小</th>
                  <th data-zh="CSV 大小" data-en="CSV Size">CSV 大小</th>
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
const BODY_COORDS = [
  [29, 124, 24, 'H1'], [30, 136, 32, 'H2'],
  [15, 76, 68, 'LSP'], [16, 68, 78, 'LSR'], [17, 63, 95, 'LSY'], [18, 54, 122, 'LEL'], [19, 48, 146, 'LWY'], [20, 44, 162, 'LWP'], [21, 41, 176, 'LWR'],
  [22, 184, 68, 'RSP'], [23, 192, 78, 'RSR'], [24, 197, 95, 'RSY'], [25, 206, 122, 'REL'], [26, 212, 146, 'RWY'], [27, 216, 162, 'RWP'], [28, 219, 176, 'RWR'],
  [12, 130, 114, 'WY'], [13, 130, 130, 'WR'], [14, 130, 146, 'WP'],
  [0, 96, 160, 'LHP'], [1, 88, 172, 'LHR'], [2, 96, 186, 'LHY'], [3, 94, 228, 'LKN'], [4, 86, 286, 'LA1'], [5, 98, 292, 'LA2'],
  [6, 164, 160, 'RHP'], [7, 172, 172, 'RHR'], [8, 164, 186, 'RHY'], [9, 166, 228, 'RKN'], [10, 162, 292, 'RA1'], [11, 174, 286, 'RA2'],
];
const QUICK_SLOTS = [
  [3, '#54 左膝'], [9, '#64 右膝'], [0, '#51 左髋'], [4, '#55 左踝'],
  [12, '#33 腰'], [15, '#11 左肩'], [18, '#14 左肘']
];
const VIEW_ORDER = ['overview', 'motors', 'sync', 'power', 'runs'];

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
let secMode = 'att';
let sortKey = 'id';
let sortAsc = true;
let hotOnly = false;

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
    const mn = document.getElementById('heatMin'), mx = document.getElementById('heatMax');
    if (heatMode === 'mos') { mn.textContent = '25°C'; mx.textContent = '70°C+'; }
    else if (heatMode === 'curr') { mn.textContent = '0 A'; mx.textContent = '15 A+'; }
    else { mn.textContent = '0 RPM'; mx.textContent = '40+'; }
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
  if (latestSnap) {
    renderHumanoid(latestSnap);
    renderOsc();
    renderMotorTable(latestSnap);
  }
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
    if (withTenths) return `${hh}:${mm}:${ss}.${Math.floor(d.getMilliseconds() / 100)}`;
    return `${hh}:${mm}:${ss}`;
  }
  return `${tRel.toFixed(withTenths ? 2 : 1)}s`;
}

function heatColor(m) {
  if (!m) return '#2d333f';
  if (m.error) return '#ef4444';
  if (heatMode === 'mos') {
    const t = m.mos_temp_c ?? m.temp_c ?? 25;
    if (t >= 70) return '#ef4444';
    if (t >= 52) return '#fbbf24';
    if (t >= 38) return '#38bdf8';
    return '#34d399';
  }
  if (heatMode === 'curr') {
    const c = Math.abs(m.current_a || 0);
    if (c >= 15) return '#ef4444';
    if (c >= 6) return '#fbbf24';
    if (c >= 1.5) return '#a78bfa';
    return '#38bdf8';
  }
  const r = Math.abs(m.rpm || 0);
  if (r >= 40) return '#ef4444';
  if (r >= 15) return '#fbbf24';
  if (r >= 2) return '#38bdf8';
  return '#34d399';
}

function renderHumanoid(snap) {
  const g = document.getElementById('svgJoints');
  const motors = snap.motors || [];
  let html = '';
  for (const [slot, x, y] of BODY_COORDS) {
    const m = motors[slot];
    const col = heatColor(m);
    const sel = (slot === selectedSlot);
    if (sel) {
      html += `<circle cx="${x}" cy="${y}" r="10.5" fill="none" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="2 2"/>`;
    }
    html += `<circle class="joint-node ${sel ? 'selected' : ''}" data-slot="${slot}" cx="${x}" cy="${y}" r="${sel ? 6.2 : 4.6}" fill="${col}" stroke="#090b0f" stroke-width="1.3"/>`;
  }
  g.innerHTML = html;
  g.querySelectorAll('.joint-node').forEach(node => {
    const slot = Number(node.dataset.slot);
    node.onclick = () => selectSlot(slot);
    node.onmouseenter = () => {
      const m = motors[slot];
      if (m) {
        document.getElementById('bodyTip').textContent =
          `#${m.id} ${m.name} · ${fmt(m.pos_deg,1)}° · ${fmt(m.rpm,1)}rpm · ${fmt(m.current_a,2)}A · ${fmt(m.mos_temp_c,0)}°C`;
      }
    };
  });
  const selM = motors[selectedSlot];
  if (selM) {
    document.getElementById('bodyTip').textContent =
      `#${selM.id} ${selM.name} · ${fmt(selM.pos_deg,1)}° · ${fmt(selM.rpm,1)}rpm · MOS ${fmt(selM.mos_temp_c,1)}°C`;
  }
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
    const x = 1 + (w - 4) * (i / Math.max(n - 1, 1));
    const y = 3 + (h - 6) * (1 - (v - vmin) / (vmax - vmin));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    lastX = x; lastY = y;
  });
  ctx.strokeStyle = color; ctx.lineWidth = 1.35; ctx.stroke();
  ctx.fillStyle = color; ctx.beginPath(); ctx.arc(lastX, lastY, 2, 0, Math.PI * 2); ctx.fill();
}

function drawHorizon(im) {
  const cv = document.getElementById('cvHorizon');
  const { ctx, w, h } = setupCanvas(cv);
  ctx.fillStyle = '#090b0f'; ctx.fillRect(0, 0, w, h);

  const roll = im ? (im.euler_deg[0] * Math.PI / 180) : 0;
  const pitch = im ? im.euler_deg[1] : 0;
  const yaw = im ? im.euler_deg[2] : 0;

  // Minimalist top heading scale
  const compH = 20;
  ctx.strokeStyle = '#1d2129'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, compH); ctx.lineTo(w, compH); ctx.stroke();
  const pxPerDeg = 1.5;
  ctx.font = '9px ui-monospace, monospace'; ctx.textAlign = 'center';
  for (let d = -180; d <= 180; d += 15) {
    const diff = ((d - yaw + 540) % 360) - 180;
    const tx = w / 2 + diff * pxPerDeg;
    if (tx < 8 || tx > w - 8) continue;
    const major = (d % 45 === 0);
    ctx.strokeStyle = major ? '#596270' : '#262b35';
    ctx.beginPath(); ctx.moveTo(tx, compH); ctx.lineTo(tx, compH - (major ? 5 : 2.5)); ctx.stroke();
    if (major) {
      const lbl = d === 0 ? 'N' : (d === 90 ? 'E' : (d === -90 ? 'W' : ((d === 180 || d === -180) ? 'S' : String(d))));
      ctx.fillStyle = (lbl === 'N') ? '#e2e8f0' : '#596270';
      ctx.fillText(lbl, tx, 11);
    }
  }
  ctx.fillStyle = '#e2e8f0';
  ctx.beginPath(); ctx.moveTo(w/2, compH); ctx.lineTo(w/2 - 3, compH - 4); ctx.lineTo(w/2 + 3, compH - 4); ctx.closePath(); ctx.fill();
  ctx.textAlign = 'left';

  // Flat minimalist attitude ring
  const cx = w / 2, cy = compH + (h - compH) / 2 + 1;
  const rad = Math.min(w * 0.40, (h - compH) * 0.42);

  ctx.save();
  ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.clip();
  ctx.translate(cx, cy);
  ctx.rotate(-roll);
  const pOff = Math.max(-rad, Math.min(rad, pitch * 2.0));
  ctx.fillStyle = '#0e131b'; ctx.fillRect(-rad * 1.5, -rad * 1.5, rad * 3, rad * 1.5 + pOff);
  ctx.fillStyle = '#141210'; ctx.fillRect(-rad * 1.5, pOff, rad * 3, rad * 1.5);

  ctx.strokeStyle = '#e2e8f0'; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(-rad * 1.4, pOff); ctx.lineTo(rad * 1.4, pOff); ctx.stroke();
  ctx.strokeStyle = 'rgba(144,153,166,0.4)'; ctx.lineWidth = 1;
  ctx.fillStyle = '#6b7280'; ctx.font = '8px ui-monospace, monospace';
  for (const deg of [-20, -10, 10, 20]) {
    const y = pOff - deg * 2.0;
    const lw = (Math.abs(deg) === 10) ? 12 : 18;
    ctx.beginPath(); ctx.moveTo(-lw, y); ctx.lineTo(lw, y); ctx.stroke();
    ctx.fillText(String(Math.abs(deg)), lw + 3, y + 2.5);
  }
  ctx.restore();

  ctx.strokeStyle = '#2d333f'; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.stroke();
  ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(cx - 20, cy); ctx.lineTo(cx - 7, cy);
  ctx.moveTo(cx + 7, cy); ctx.lineTo(cx + 20, cy);
  ctx.moveTo(cx, cy - 4); ctx.lineTo(cx, cy + 4);
  ctx.stroke();

  ctx.fillStyle = '#6b7280'; ctx.font = '9.5px ui-monospace, monospace';
  ctx.fillText(`YAW ${fmt(yaw,1)}°`, 7, h - 6);
  ctx.textAlign = 'right';
  ctx.fillText(`TILT ${fmt(im ? im.tilt_deg : 0, 2)}°`, w - 7, h - 6);
  ctx.textAlign = 'left';
}

function drawAnkleWidget(cvId, pitchDeg, rollDeg) {
  const cv = document.getElementById(cvId);
  const { ctx, w, h } = setupCanvas(cv);
  ctx.fillStyle = '#090b0f'; ctx.fillRect(0, 0, w, h);
  const p = (pitchDeg || 0) * Math.PI / 180;
  const r = (rollDeg || 0) * Math.PI / 180;
  ctx.strokeStyle = '#1d2129'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(8, h - 10); ctx.lineTo(w - 8, h - 10); ctx.stroke();
  ctx.strokeStyle = '#262b35'; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(w/2 - 22, 9); ctx.lineTo(w/2 + 22, 9); ctx.stroke();
  const rx = w / 2 + Math.max(-20, Math.min(20, r * 40));
  ctx.fillStyle = '#34d399'; ctx.beginPath(); ctx.arc(rx, 9, 2.8, 0, Math.PI * 2); ctx.fill();
  ctx.save();
  ctx.translate(w / 2, h - 18);
  ctx.strokeStyle = '#596270'; ctx.lineWidth = 2.4;
  ctx.beginPath(); ctx.moveTo(0, -26); ctx.lineTo(0, 0); ctx.stroke();
  ctx.rotate(p);
  ctx.strokeStyle = '#e2e8f0'; ctx.lineWidth = 3; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(-14, 0); ctx.lineTo(20, 0); ctx.stroke();
  ctx.fillStyle = '#38bdf8'; ctx.beginPath(); ctx.arc(0, 0, 2.4, 0, Math.PI * 2); ctx.fill();
  ctx.restore();
}

/**
 * Swiss-minimalist Cartesian Time-Series Chart:
 *   - Explicit Left Y-Axis with numeric tick marks + unit
 *   - Explicit Bottom X-Axis with real timestamps + tick marks
 *   - Crisp multi-signal overlaid traces + hover crosshair & exact readout
 */
function drawTimeSeriesChart(canvasId, seriesList, times, opts) {
  const { hoverFrac, normalize, unit, hoverTargetId } = opts;
  const cv = document.getElementById(canvasId);
  const { ctx, w, h } = setupCanvas(cv);
  ctx.fillStyle = '#090b0f'; ctx.fillRect(0, 0, w, h);

  const left = 52, right = w - 14, top = 22, bot = h - 30;
  const plotW = Math.max(40, right - left);
  const plotH = Math.max(30, bot - top);

  const plotSeries = seriesList.map(s => {
    const clean = s.vals.filter(v => v !== null && v !== undefined && Number.isFinite(v));
    let smin = clean.length ? Math.min(...clean) : -1;
    let smax = clean.length ? Math.max(...clean) : 1;
    if (Math.abs(smax - smin) < 0.02) { smin -= 0.5; smax += 0.5; }
    else { const p = (smax - smin) * 0.1; smin -= p; smax += p; }
    return { ...s, smin, smax };
  });

  let vmin = Infinity, vmax = -Infinity;
  if (normalize) {
    vmin = 0; vmax = 1;
  } else {
    for (const s of plotSeries) {
      if (s.smin < vmin) vmin = s.smin;
      if (s.smax > vmax) vmax = s.smax;
    }
    if (!Number.isFinite(vmin)) { vmin = -1; vmax = 1; }
  }

  // Subtle hairline horizontal grid + explicit Y-axis numeric ticks
  ctx.font = '9.5px ui-monospace, monospace';
  ctx.textAlign = 'right';
  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {
    const y = top + plotH * (i / yTicks);
    ctx.strokeStyle = (i === yTicks) ? '#2e3542' : 'rgba(255,255,255,0.045)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    // Left axis tick notch
    ctx.strokeStyle = '#3b4252';
    ctx.beginPath(); ctx.moveTo(left - 4, y); ctx.lineTo(left, y); ctx.stroke();

    const val = vmax - (vmax - vmin) * (i / yTicks);
    ctx.fillStyle = '#6b7280';
    const lbl = normalize ? `${Math.round(val * 100)}%` : (Math.abs(val) >= 100 ? val.toFixed(0) : (Math.abs(val) >= 10 ? val.toFixed(1) : val.toFixed(2)));
    ctx.fillText(lbl, left - 7, y + 3);
  }
  ctx.textAlign = 'left';

  // Y-axis unit caption at top-left
  ctx.fillStyle = '#596270';
  ctx.font = '9px ui-monospace, monospace';
  ctx.fillText(normalize ? 'Y: %NORM' : `Y: ${unit || 'VAL'}`, 6, 12);

  // Subtle vertical grid + explicit Bottom X-axis timestamps
  const nTimes = times.length;
  const xTicks = Math.min(5, Math.max(2, Math.floor(plotW / 110)));
  for (let i = 0; i <= xTicks; i++) {
    const frac = i / xTicks;
    const x = left + plotW * frac;
    if (i > 0 && i < xTicks) {
      ctx.strokeStyle = 'rgba(255,255,255,0.035)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bot); ctx.stroke();
    }
    ctx.strokeStyle = '#3b4252'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, bot); ctx.lineTo(x, bot + 4); ctx.stroke();

    let tLbl = '--';
    if (nTimes > 0) {
      const idx = Math.round(frac * (nTimes - 1));
      tLbl = fmtTimestamp(times[idx], false);
    }
    ctx.fillStyle = '#6b7280';
    ctx.font = '9.5px ui-monospace, monospace';
    ctx.textAlign = (i === 0) ? 'left' : (i === xTicks ? 'right' : 'center');
    ctx.fillText(tLbl, x, bot + 15);
  }
  ctx.textAlign = 'left';

  // Cartesian L-axis spines (Left Y + Bottom X)
  ctx.strokeStyle = '#343b48'; ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(left, top); ctx.lineTo(left, bot); ctx.lineTo(right, bot);
  ctx.stroke();

  // Zero dashed reference line when raw & crossing zero
  if (!normalize && vmin < 0 && vmax > 0) {
    const zy = top + plotH * (1 - (0 - vmin) / (vmax - vmin));
    ctx.strokeStyle = 'rgba(144,153,166,0.22)'; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(left, zy); ctx.lineTo(right, zy); ctx.stroke();
    ctx.setLineDash([]);
  }

  // Inline minimalist live legend along top bar (never overlaps X-axis timestamps!)
  let lx = left + 4;
  ctx.font = '10px ui-monospace, monospace';
  for (const s of plotSeries) {
    const last = s.vals.length ? s.vals[s.vals.length - 1] : null;
    const txt = `${s.name} ${fmt(last, 2)}${s.unit || ''}`;
    if (lx + txt.length * 6.2 + 16 > right) break;
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, 7, 7, 2);
    ctx.fillStyle = '#cbd5e1';
    ctx.fillText(txt, lx + 10, 12);
    lx += txt.length * 6.2 + 20;
  }

  // Draw crisp anti-aliased signal curves (no heavy area fills)
  for (const s of plotSeries) {
    const n = s.vals.length;
    if (n < 2) continue;
    const lo = normalize ? s.smin : vmin;
    const hi = normalize ? s.smax : vmax;
    const span = Math.max(1e-6, hi - lo);
    ctx.beginPath();
    let started = false, anyPt = false, lastX = left, lastY = bot;
    for (let i = 0; i < n; i++) {
      const v = s.vals[i];
      if (v === null || v === undefined || !Number.isFinite(v)) { started = false; continue; }
      const x = left + plotW * (i / Math.max(n - 1, 1));
      const y = top + plotH * (1 - (v - lo) / span);
      if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
      lastX = x; lastY = y; anyPt = true;
    }
    if (!anyPt) continue;
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.55; ctx.stroke();
    ctx.fillStyle = s.color;
    ctx.beginPath(); ctx.arc(lastX, lastY, 2.3, 0, Math.PI * 2); ctx.fill();
  }

  // Hover vertical crosshair + exact point highlight + lossless timestamp readout
  if (hoverFrac !== null && nTimes > 1) {
    const idx = Math.round(hoverFrac * (nTimes - 1));
    const hx = left + plotW * (idx / Math.max(nTimes - 1, 1));
    ctx.strokeStyle = 'rgba(243,245,248,0.4)'; ctx.setLineDash([2, 3]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, top); ctx.lineTo(hx, bot); ctx.stroke();
    ctx.setLineDash([]);

    for (const s of plotSeries) {
      const v = s.vals[idx];
      if (v === null || v === undefined || !Number.isFinite(v)) continue;
      const lo = normalize ? s.smin : vmin;
      const hi = normalize ? s.smax : vmax;
      const hy = top + plotH * (1 - (v - lo) / Math.max(1e-6, hi - lo));
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(hx, hy, 3.2, 0, Math.PI * 2); ctx.fill();
    }
    const parts = plotSeries.map(s => `${s.name}=${fmt(s.vals[idx], 2)}${s.unit || ''}`);
    const tStr = `${fmtTimestamp(times[idx], true)} (t=${fmt(times[idx], 2)}s)`;
    const el = document.getElementById(hoverTargetId);
    if (el) el.textContent = `${tStr} · ` + parts.join(' · ');
  } else if (hoverTargetId === 'oscHover') {
    const el = document.getElementById('oscHover');
    if (el) {
      const span = nTimes > 1 ? Math.max(0, (times[nTimes - 1] || 0) - (times[0] || 0)) : 0;
      el.textContent = lang === 'zh'
        ? `X轴: 时间戳 (窗口 ${span.toFixed(1)}s) · Y轴: ${normalize ? '多通道归一化 0–100%' : '物理数值'} · 悬停查看精确采样`
        : `X: Timestamp (${span.toFixed(1)}s window) · Y: ${normalize ? 'Normalized 0–100%' : 'Physical'} · Hover for exact values`;
    }
  }
}

function drawOdom(pts) {
  const cv = document.getElementById('cvOdom');
  const { ctx, w, h } = setupCanvas(cv);
  ctx.fillStyle = '#090b0f'; ctx.fillRect(0, 0, w, h);
  const xy = pts.map(p => p.odom).filter(o => o && Number.isFinite(o[0]) && Number.isFinite(o[1]));
  if (!xy.length) {
    ctx.fillStyle = '#596270'; ctx.font = '11px ui-monospace, monospace';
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
  const left = 44, right = w - 12, top = 12, bot = h - 24;
  const scale = Math.min(right - left, bot - top) / span;
  const ox = (left + right) / 2, oy = (top + bot) / 2;

  // Minimalist Cartesian grid + axes
  ctx.strokeStyle = 'rgba(255,255,255,0.045)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(ox, top); ctx.lineTo(ox, bot); ctx.moveTo(left, oy); ctx.lineTo(right, oy); ctx.stroke();
  ctx.strokeStyle = '#343b48';
  ctx.beginPath(); ctx.moveTo(left, top); ctx.lineTo(left, bot); ctx.lineTo(right, bot); ctx.stroke();

  ctx.fillStyle = '#596270'; ctx.font = '9px ui-monospace, monospace';
  ctx.textAlign = 'right';
  ctx.fillText(`${(cy + span/2).toFixed(2)}m`, left - 4, top + 7);
  ctx.fillText(`${(cy - span/2).toFixed(2)}m`, left - 4, bot);
  ctx.textAlign = 'left';

  ctx.strokeStyle = '#e2e8f0'; ctx.lineWidth = 1.6;
  ctx.beginPath();
  xy.forEach((o, i) => {
    const px = ox + (o[0] - cx) * scale;
    const py = oy - (o[1] - cy) * scale;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();

  const last = xy[xy.length - 1];
  const lx = ox + (last[0] - cx) * scale, ly = oy - (last[1] - cy) * scale;
  ctx.fillStyle = '#34d399'; ctx.beginPath(); ctx.arc(lx, ly, 3.6, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#9099a6'; ctx.font = '9.5px ui-monospace, monospace';
  ctx.fillText(`X:${fmt(last[0],3)}m  Y:${fmt(last[1],3)}m  Z:${fmt(last[2],3)}m  (±${(span/2).toFixed(2)}m)`, left, h - 7);
}

function drawStick(cvId, x, y) {
  const cv = document.getElementById(cvId);
  const { ctx, w, h } = setupCanvas(cv);
  const r = Math.min(w, h) * 0.4;
  ctx.fillStyle = '#090b0f'; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = '#262b35'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(w/2, h/2, r, 0, Math.PI*2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(w/2-r, h/2); ctx.lineTo(w/2+r, h/2); ctx.moveTo(w/2, h/2-r); ctx.lineTo(w/2, h/2+r); ctx.stroke();
  const sx = Math.max(-1, Math.min(1, x || 0)), sy = Math.max(-1, Math.min(1, y || 0));
  const px = w/2 + sx*r*0.85, py = h/2 - sy*r*0.85;
  ctx.fillStyle = '#e2e8f0'; ctx.beginPath(); ctx.arc(px, py, 4, 0, Math.PI*2); ctx.fill();
}

function renderOsc() {
  const motors = (latestSnap && latestSnap.motors) || [];
  const m = motors[selectedSlot];
  if (m) {
    document.getElementById('oscTitle').textContent = `TIME-SERIES · #${m.id} ${m.name}`;
    document.getElementById('oscReadout').textContent = `${fmt(m.pos_rad,3)} rad (${fmt(m.pos_deg,1)}°) · ${fmt(m.rpm,2)} rpm · ${fmt(m.current_a,2)} A · MOS ${fmt(m.mos_temp_c,1)}°C`;
  }
  const times = historyPts.map(p => p.t);
  const activeSeries = [];
  if (showSeries.pos) activeSeries.push({ name: 'Pos', unit: 'r', color: '#e2e8f0', vals: historyPts.map(p => p.pos ? p.pos[selectedSlot] : null) });
  if (showSeries.rpm) activeSeries.push({ name: 'RPM', unit: '', color: '#38bdf8', vals: historyPts.map(p => p.rpm ? p.rpm[selectedSlot] : null) });
  if (showSeries.curr) activeSeries.push({ name: 'Curr', unit: 'A', color: '#fb7185', vals: historyPts.map(p => p.curr ? p.curr[selectedSlot] : null) });
  if (showSeries.tilt) activeSeries.push({ name: 'Tilt', unit: '°', color: '#34d399', vals: historyPts.map(p => p.tilt) });
  if (showSeries.gyro) activeSeries.push({ name: '|ω|', unit: 'r/s', color: '#a78bfa', vals: historyPts.map(p => (p.wx != null ? Math.hypot(p.wx, p.wy || 0, p.wz || 0) : null)) });
  if (showSeries.max_curr) activeSeries.push({ name: 'PeakI', unit: 'A', color: '#fbbf24', vals: historyPts.map(p => p.max_curr) });
  if (showSeries.max_mos) activeSeries.push({ name: 'MOS', unit: '°C', color: '#fb923c', vals: historyPts.map(p => p.max_mos) });
  if (showSeries.leg_age) activeSeries.push({ name: 'Age', unit: 'ms', color: '#94a3b8', vals: historyPts.map(p => p.leg_age) });

  const units = [...new Set(activeSeries.map(s => s.unit || 'VAL'))];
  const singleUnit = units.length === 1 ? units[0] : 'MIX';
  drawTimeSeriesChart('cvMotor', activeSeries, times, {
    hoverFrac: hoverMainFrac,
    normalize: normOsc,
    unit: singleUnit,
    hoverTargetId: 'oscHover',
  });
  document.getElementById('oscWindowMeta').textContent = `${historyPts.length} pts`;
}

function renderSecondaryPlot() {
  const times = historyPts.map(p => p.t);
  let series = [], unit = '°', norm = false, hint = '';
  if (secMode === 'att') {
    series = [
      { name: 'Roll', unit: '°', color: '#38bdf8', vals: historyPts.map(p => p.roll) },
      { name: 'Pitch', unit: '°', color: '#34d399', vals: historyPts.map(p => p.pitch) },
      { name: 'Tilt', unit: '°', color: '#fbbf24', vals: historyPts.map(p => p.tilt) },
    ];
    unit = 'deg'; hint = 'Roll · Pitch · Tilt (°)';
  } else if (secMode === 'gyro') {
    series = [
      { name: 'ωx', unit: '', color: '#e2e8f0', vals: historyPts.map(p => p.wx) },
      { name: 'ωy', unit: '', color: '#38bdf8', vals: historyPts.map(p => p.wy) },
      { name: 'ωz', unit: '', color: '#a78bfa', vals: historyPts.map(p => p.wz) },
    ];
    unit = 'rad/s'; hint = 'ωx · ωy · ωz (rad/s)';
  } else if (secMode === 'ankle') {
    series = [
      { name: 'L-P', unit: '°', color: '#e2e8f0', vals: historyPts.map(p => p.l_ap) },
      { name: 'L-R', unit: '°', color: '#38bdf8', vals: historyPts.map(p => p.l_ar) },
      { name: 'R-P', unit: '°', color: '#34d399', vals: historyPts.map(p => p.r_ap) },
      { name: 'R-R', unit: '°', color: '#fbbf24', vals: historyPts.map(p => p.r_ar) },
    ];
    unit = 'deg'; hint = 'Serial L/R Pitch & Roll (°)';
  } else {
    series = [
      { name: 'PeakI', unit: 'A', color: '#fb7185', vals: historyPts.map(p => p.max_curr) },
      { name: 'MOS', unit: '°', color: '#fbbf24', vals: historyPts.map(p => p.max_mos) },
      { name: 'LegAge', unit: 'ms', color: '#38bdf8', vals: historyPts.map(p => p.leg_age) },
      { name: 'ImuAge', unit: 'ms', color: '#a78bfa', vals: historyPts.map(p => p.imu_age) },
    ];
    unit = 'MIX'; norm = true; hint = 'Normalized Load & Sync Age';
  }
  if (hoverSecFrac === null) document.getElementById('secHover').textContent = hint;
  drawTimeSeriesChart('cvImu', series, times, {
    hoverFrac: hoverSecFrac,
    normalize: norm,
    unit,
    hoverTargetId: 'secHover',
  });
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
    const tCol = (t) => t >= 70 ? '#ef4444' : (t >= 52 ? '#fbbf24' : '#9099a6');
    const stTag = m.error ? `<span class="tag err">ERR ${m.error}</span>` : `<span class="tag ok">OK</span>`;
    html += `<tr class="clickable ${m._slot === selectedSlot ? 'selected' : ''}" data-slot="${m._slot}">
      <td class="l" style="color:var(--text-2); font-weight:600">#${m.id}</td>
      <td class="l" style="color:var(--text); font-weight:500">${m.name}</td>
      <td class="l" style="color:var(--text-3)">${m.group || ''}</td>
      <td>${fmt(m.pos_rad,4)}</td>
      <td>${fmt(m.pos_deg,2)}°</td>
      <td>${fmt(m.vel_rad_s,4)}</td>
      <td><div class="meter"><span>${fmt(m.rpm,2)}</span><div class="meter-bar"><div class="meter-fill" style="width:${rpmW}%;background:#38bdf8"></div></div></div></td>
      <td><div class="meter"><span>${fmt(m.current_a,2)}</span><div class="meter-bar"><div class="meter-fill" style="width:${curW}%;background:#fb7185"></div></div></div></td>
      <td style="color:${tCol(m.temp_c)}">${fmt(m.temp_c,1)}°</td>
      <td style="color:${tCol(m.mos_temp_c)}">${fmt(m.mos_temp_c,1)}°</td>
      <td>${stTag}</td>
    </tr>`;
  }
  if (!html) html = `<tr><td colspan="11" class="l" style="color:var(--text-3); padding:16px;">${lang === 'zh' ? '无匹配电机' : 'No matching motors'}</td></tr>`;
  tbody.innerHTML = html;
  tbody.querySelectorAll('tr.clickable').forEach(tr => {
    tr.onclick = () => { selectSlot(Number(tr.dataset.slot)); switchView('overview'); };
  });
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
      if (Math.abs(off) > 200) {
        skewed.push(`${k} (${(off / 1000).toFixed(2)}s)`);
        offHtml = `<span class="tag warn">${(off / 1000).toFixed(2)} s</span>`;
      } else {
        offHtml = `<span style="color:var(--emerald)">${off.toFixed(1)} ms</span>`;
      }
    }
    html += `<tr>
      <td class="l" style="color:var(--text)">${k}</td>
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
    detail.innerHTML = (lang === 'zh')
      ? `<strong>跨板时钟偏差：</strong> ${skewed.slice(0, 4).join('、')} —— 同步器已用本机单调到达时间（<code>recv_mono_ns</code>）消除偏差。`
      : `<strong>Cross-board clock offset:</strong> ${skewed.slice(0, 4).join(', ')} — compensated via local <code>recv_mono_ns</code>.`;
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
    mb.style.background = bat.master_power_pct < 20 ? '#ef4444' : (bat.master_power_pct < 35 ? '#fbbf24' : '#34d399');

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
          <span style="font-weight:500;font-size:11.5px;color:var(--text-2)">${name}</span>
          <span class="num" style="font-size:11px;color:var(--text-3)">${fmt(v,2)} V</span>
        </div>
        <div class="num" style="font-size:16px;font-weight:600;color:var(--text)">${fmt(c,2)} A</div>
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
        <div style="font-size:10px;color:var(--text-3)">${k}</div>
        <div class="num" style="font-weight:600;margin-top:3px;color:${ok ? 'var(--emerald)' : '#fca5a5'}">${v}</div>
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
      `<div class="sw-pill"><div style="color:var(--text-3);font-size:9.5px">${k.toUpperCase()}</div><div style="font-weight:600;color:var(--text)">${b[k] ?? 0}</div></div>`
    ).join('');
  }
}

function updateAlertRibbon(snap, lastPt) {
  const alerts = []; let crit = false;
  const pk = snap.power_keys;
  if (pk && (pk.is_estop || pk.is_remote_estop)) { alerts.push(lang === 'zh' ? '急停已触发 (E-STOP ACTIVE)' : 'E-STOP ACTIVE'); crit = true; }
  const nErr = (snap.motors_with_errors || []).length;
  if (nErr > 0) { alerts.push(lang === 'zh' ? `${nErr} 台电机存在故障码` : `${nErr} motor fault(s)`); crit = true; }
  if (snap.battery && snap.battery.master_power_pct !== null && snap.battery.master_power_pct < 25) {
    const pct = Math.round(snap.battery.master_power_pct);
    alerts.push(lang === 'zh' ? `主电池低电量 (${pct}% · ${fmt(snap.battery.master_voltage_v,2)}V)` : `Low Battery (${pct}% · ${fmt(snap.battery.master_voltage_v,2)}V)`);
    if (pct < 15) crit = true;
  }
  if (lastPt && lastPt.max_mos >= 65) {
    alerts.push(lang === 'zh' ? `MOS 高温 (${fmt(lastPt.max_mos,1)}°C)` : `High MOS (${fmt(lastPt.max_mos,1)}°C)`);
    if (lastPt.max_mos >= 75) crit = true;
  }
  const rib = document.getElementById('alertRibbon');
  if (alerts.length) {
    rib.className = 'alert-ribbon show' + (crit ? ' crit' : '');
    document.getElementById('alertText').textContent = '! ' + alerts.join('  ·  ');
    document.getElementById('alertMeta').textContent = `t=${fmt(snap.elapsed_s,1)}s`;
  } else {
    rib.className = 'alert-ribbon';
  }
}

function renderAll() {
  const snap = latestSnap;
  if (!snap) return;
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
    bar.style.background = pct < 20 ? '#ef4444' : (pct < 35 ? '#fbbf24' : '#34d399');
    const bTag = document.getElementById('kpiBatDelta');
    bTag.textContent = pct < 20 ? 'LOW' : (pct < 35 ? 'WARN' : 'OK');
    bTag.className = 'tag num ' + (pct < 20 ? 'err' : (pct < 35 ? 'warn' : 'ok'));
  }
  document.getElementById('kpiPwrState').textContent = pk ? (pk.is_power_on ? 'PWR ON' : 'PWR OFF') : '--';

  if (activeView === 'overview') {
    const tail = historyPts.slice(-60);
    drawSparkline('cvSparkTilt', tail.map(p => p.tilt), '#e2e8f0');
    drawSparkline('cvSparkLoad', tail.map(p => p.max_curr), '#38bdf8');
    drawSparkline('cvSparkTemp', tail.map(p => p.max_mos), '#fbbf24');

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
  } else if (activeView === 'motors') {
    renderMotorTable(snap);
  } else if (activeView === 'sync') {
    renderSyncView(snap);
  } else if (activeView === 'power') {
    renderPowerView(snap);
  }
}

let streamHz = 5, eventSource = null, bwBytes = 0, bwSince = performance.now();

function loadRuns() {
  fetch('/api/runs').then(r => r.json()).then(list => {
    document.getElementById('navRunCnt').textContent = list.length;
    const tb = document.getElementById('runsBody');
    if (!tb) return;
    if (!list.length) { tb.innerHTML = '<tr><td colspan="6" class="l" style="color:var(--text-3)">暂无录包</td></tr>'; return; }
    tb.innerHTML = list.map(r => `<tr>
      <td class="l" style="color:var(--text)">${r.name}</td>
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
  es.onopen = () => {
    if (needsBackfill) {
      needsBackfill = false;
      fetch('/api/snapshot').then(r => r.json()).then(p => applyPayload(p, 0)).catch(() => {});
    }
  };
  es.onmessage = ev => { if (!paused) { try { applyPayload(JSON.parse(ev.data), ev.data.length); } catch (e) {} } };
  es.onerror = () => {
    needsBackfill = true;
    document.getElementById('liveChip').className = 'live-chip off';
    document.getElementById('liveText').textContent = (lang === 'zh') ? '重连中...' : 'Reconnecting';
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
