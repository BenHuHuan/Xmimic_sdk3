"""Product-grade zero-dependency real-time web telemetry cockpit for Tiangong 3 (Xmimic_sdk3).

SAFETY GUARANTEE:
  Strictly READ-ONLY HTTP server (GET endpoints only, ZERO motor/control actions).
  Uses Python stdlib `http.server` + Server-Sent Events (`/api/stream`) with an
  embedded offline dark-mode cockpit UI (SVG humanoid digital twin + HiDPI Canvas
  avionics/oscilloscopes + rate-aware timestamp sync diagnostics + wireless log
  backhaul) — zero Node.js, Flask, or external CDN deps.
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
<title>Tiangong 3 · Xmimic Telemetry Cockpit</title>
<style>
  :root {
    --bg: #05080f;
    --bg-panel: #0a101b;
    --card: rgba(15, 22, 36, 0.86);
    --card-hi: rgba(22, 32, 52, 0.94);
    --surface: #070b13;
    --border: rgba(148, 163, 184, 0.13);
    --border-top: rgba(226, 232, 240, 0.10);
    --border-hi: rgba(56, 189, 248, 0.48);
    --text: #f1f5f9;
    --text-2: #9fb1cb;
    --text-3: #64748b;
    --cyan: #38bdf8;
    --blue: #60a5fa;
    --emerald: #22c55e;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --violet: #a78bfa;
    --pink: #f472b6;
    --radius: 14px;
    --shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    background:
      radial-gradient(900px 520px at 14% -8%, rgba(56, 189, 248, 0.11), transparent 60%),
      radial-gradient(800px 480px at 88% -5%, rgba(139, 92, 246, 0.09), transparent 58%),
      radial-gradient(circle at 1px 1px, rgba(148, 163, 184, 0.065) 1px, transparent 0) 0 0 / 24px 24px,
      var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 13px;
    line-height: 1.45;
    display: flex;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }
  .num {
    font-family: ui-monospace, "JetBrains Mono", "SFMono-Regular", Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
  }
  ::-webkit-scrollbar { width: 7px; height: 7px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(148,163,184,0.22); border-radius: 99px; }
  ::-webkit-scrollbar-thumb:hover { background: rgba(148,163,184,0.38); }

  /* Sidebar */
  .sidebar {
    width: 232px; flex-shrink: 0;
    background: linear-gradient(180deg, rgba(10, 16, 27, 0.96), rgba(7, 11, 19, 0.98));
    border-right: 1px solid var(--border);
    display: flex; flex-direction: column;
    padding: 16px 12px 14px;
    z-index: 10;
  }
  .logo {
    display: flex; align-items: center; gap: 11px;
    padding: 2px 6px 15px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
  }
  .logo-mark {
    width: 36px; height: 36px; border-radius: 10px; flex-shrink: 0;
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%);
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 14px; color: #fff; letter-spacing: -0.02em;
    box-shadow: 0 6px 18px rgba(14, 165, 233, 0.34), inset 0 1px 0 rgba(255,255,255,0.28);
  }
  .logo-title { font-weight: 700; font-size: 14.5px; letter-spacing: -0.015em; color: #fff; }
  .logo-sub { font-size: 11px; color: var(--text-3); margin-top: 1px; }

  .nav-group-label {
    font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--text-3); padding: 0 10px 6px;
  }
  .nav { display: flex; flex-direction: column; gap: 4px; flex: 1; }
  .nav-item {
    position: relative;
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 9px 11px; border-radius: 10px; cursor: pointer;
    color: var(--text-2); font-weight: 500; transition: all 0.14s ease;
    border: 1px solid transparent; user-select: none;
  }
  .nav-item-l { display: flex; align-items: center; gap: 9px; min-width: 0; }
  .nav-ico { width: 16px; height: 16px; flex-shrink: 0; opacity: 0.72; transition: opacity 0.14s; }
  .nav-item:hover { background: rgba(148,163,184,0.08); color: var(--text); }
  .nav-item:hover .nav-ico { opacity: 1; }
  .nav-item.active {
    background: linear-gradient(90deg, rgba(56,189,248,0.16), rgba(99,102,241,0.05));
    border-color: rgba(56,189,248,0.28); color: #fff; font-weight: 600;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
  }
  .nav-item.active::before {
    content: ""; position: absolute; left: -1px; top: 8px; bottom: 8px; width: 3px;
    border-radius: 0 4px 4px 0; background: var(--cyan); box-shadow: 0 0 10px var(--cyan);
  }
  .nav-item.active .nav-ico { opacity: 1; color: var(--cyan); }
  .nav-badge {
    font-size: 10px; padding: 2px 7px; border-radius: 999px; font-weight: 600;
    background: rgba(148,163,184,0.13); color: var(--text-2);
  }
  .nav-item.active .nav-badge { background: rgba(56,189,248,0.22); color: #bae6fd; }
  .nav-badge.warn { background: rgba(244,63,94,0.2); color: #fda4af; }

  .sidebar-footer {
    border-top: 1px solid var(--border); padding-top: 12px; margin-top: 10px;
    font-size: 11px; color: var(--text-3);
  }
  .rec-box {
    display: flex; align-items: center; gap: 9px;
    padding: 9px 10px; border-radius: 10px;
    background: linear-gradient(135deg, rgba(244,63,94,0.11), rgba(244,63,94,0.03));
    border: 1px solid rgba(244,63,94,0.24); margin-bottom: 10px; color: #fda4af;
  }
  .rec-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; background: var(--rose); box-shadow: 0 0 10px var(--rose); animation: pulse 1.4s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.35; transform: scale(0.82); } }
  .kbd-hint {
    display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; padding: 0 2px;
    font-size: 10px; color: var(--text-3);
  }
  .kbd {
    display: inline-block; padding: 1px 5px; border-radius: 4px;
    background: rgba(148,163,184,0.12); border: 1px solid rgba(148,163,184,0.2);
    color: var(--text-2); font-family: ui-monospace, monospace; font-size: 9.5px;
  }

  /* Main Area */
  .main { flex: 1; display: flex; flex-direction: column; min-width: 0; overflow: hidden; }
  .header {
    height: 58px; flex-shrink: 0;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 0 20px; background: rgba(10, 16, 27, 0.84);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
  }
  .header-left, .header-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .live-chip {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 4px 11px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
    background: rgba(34,197,94,0.13); border: 1px solid rgba(34,197,94,0.34); color: #86efac;
    box-shadow: 0 0 16px rgba(34,197,94,0.12);
  }
  .live-chip.off { background: rgba(244,63,94,0.14); border-color: rgba(244,63,94,0.4); color: #fda4af; box-shadow: none; }
  .live-dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; box-shadow: 0 0 8px currentColor; }
  .chip {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 4px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 600;
    background: rgba(15, 22, 36, 0.85); border: 1px solid var(--border); color: var(--text-2);
  }
  .chip.ok { background: rgba(34,197,94,0.10); border-color: rgba(34,197,94,0.3); color: #86efac; }
  .chip.warn { background: rgba(245,158,11,0.13); border-color: rgba(245,158,11,0.38); color: #fcd34d; }
  .chip.err { background: rgba(244,63,94,0.16); border-color: rgba(244,63,94,0.46); color: #fda4af; }
  .chip.info { background: rgba(56,189,248,0.11); border-color: rgba(56,189,248,0.32); color: #7dd3fc; }
  .btn {
    cursor: pointer; padding: 5px 11px; border-radius: 8px; font-size: 12px; font-weight: 500;
    background: rgba(17, 25, 41, 0.9); border: 1px solid var(--border); color: var(--text);
    text-decoration: none; transition: all 0.14s ease; display: inline-flex; align-items: center; gap: 5px;
  }
  .btn:hover { background: var(--card-hi); border-color: var(--border-hi); color: #fff; }
  .btn.active { background: rgba(56,189,248,0.2); border-color: var(--cyan); color: #e0f2fe; }

  /* Alert ribbon */
  .alert-ribbon {
    display: none; align-items: center; justify-content: space-between; gap: 10px;
    padding: 8px 20px; font-size: 12px; font-weight: 600;
    border-bottom: 1px solid rgba(245,158,11,0.3);
    background: linear-gradient(90deg, rgba(245,158,11,0.16), rgba(244,63,94,0.08));
    color: #fef3c7;
  }
  .alert-ribbon.show { display: flex; }
  .alert-ribbon.crit {
    border-bottom-color: rgba(244,63,94,0.45);
    background: linear-gradient(90deg, rgba(244,63,94,0.22), rgba(244,63,94,0.08));
    color: #ffe4e6;
  }

  .content { flex: 1; overflow-y: auto; padding: 16px 20px 28px; }
  .view { display: none; animation: fadeIn 0.16s ease; }
  .view.active { display: block; }
  @keyframes fadeIn { from { opacity: 0.4; transform: translateY(3px); } to { opacity: 1; transform: translateY(0); } }

  /* Cards & Grids */
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 13px; margin-bottom: 14px; }
  .hero-grid { display: grid; grid-template-columns: 318px 276px 1fr; gap: 14px; margin-bottom: 14px; }
  .row-2 { display: grid; grid-template-columns: 1.25fr 1fr; gap: 14px; margin-bottom: 14px; }
  .row-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }
  @media (max-width: 1360px) {
    .hero-grid { grid-template-columns: 292px 1fr; }
    .hero-grid > :nth-child(3) { grid-column: 1 / -1; }
  }
  @media (max-width: 1024px) {
    .sidebar { width: 66px; padding: 12px 7px; }
    .logo-text, .nav-label, .nav-badge, .nav-group-label, .sidebar-footer { display: none; }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .hero-grid, .row-2, .row-eq { grid-template-columns: 1fr; }
  }

  .card {
    background: linear-gradient(180deg, rgba(19, 27, 44, 0.90), rgba(12, 18, 30, 0.94));
    border: 1px solid var(--border);
    border-top-color: var(--border-top);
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
  .card.accent-cyan::before { background: linear-gradient(90deg, #38bdf8, rgba(56,189,248,0.1)); }
  .card.accent-emerald::before { background: linear-gradient(90deg, #22c55e, rgba(34,197,94,0.1)); }
  .card.accent-amber::before { background: linear-gradient(90deg, #f59e0b, rgba(245,158,11,0.1)); }
  .card.accent-violet::before { background: linear-gradient(90deg, #a78bfa, rgba(167,139,250,0.1)); }

  .card-hd { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px; }
  .card-title { font-size: 12px; font-weight: 600; color: var(--text-2); letter-spacing: 0.015em; display: inline-flex; align-items: center; gap: 6px; }
  .card-meta { font-size: 11px; color: var(--text-3); }

  .kpi-row { display: flex; align-items: flex-end; justify-content: space-between; gap: 8px; }
  .kpi-val { font-size: 21.5px; font-weight: 700; letter-spacing: -0.025em; color: #fff; line-height: 1.18; white-space: nowrap; }
  .kpi-sub { font-size: 11.5px; color: var(--text-2); margin-top: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  canvas.spark { width: 74px; height: 32px; display: block; flex-shrink: 0; }
  .kpi-bar-wrap { width: 100%; height: 5px; border-radius: 99px; background: rgba(148,163,184,0.15); margin-top: 8px; overflow: hidden; }
  .kpi-bar-fill { height: 100%; border-radius: 99px; transition: width 0.25s ease; }

  .seg { display: inline-flex; background: rgba(6, 9, 15, 0.8); border: 1px solid var(--border); border-radius: 8px; padding: 2px; gap: 2px; }
  .seg button {
    border: none; background: transparent; color: var(--text-2); cursor: pointer;
    padding: 3px 8px; border-radius: 6px; font-size: 11px; font-weight: 500; white-space: nowrap;
    transition: all 0.12s ease;
  }
  .seg button:hover { color: #fff; }
  .seg button.active { background: rgba(56,189,248,0.22); color: #e0f2fe; font-weight: 600; }

  /* Humanoid SVG container */
  .body-stage {
    position: relative; display: flex; flex-direction: column; align-items: center; justify-content: space-between;
    background:
      radial-gradient(circle at 50% 42%, rgba(56,189,248,0.09), rgba(6,9,15,0.65) 72%),
      var(--surface);
    border: 1px solid rgba(148,163,184,0.10); border-radius: 11px; padding: 8px 8px 10px; min-height: 342px;
  }
  .joint-node { cursor: pointer; transition: r 0.12s ease, filter 0.12s ease; }
  .joint-node:hover { stroke: #fff; stroke-width: 2.4px; }
  .joint-node.selected { stroke: #38bdf8; stroke-width: 2.8px; filter: drop-shadow(0 0 7px #38bdf8); }
  .heat-legend {
    width: 100%; display: flex; align-items: center; gap: 8px; padding: 2px 6px 0;
    font-size: 10px; color: var(--text-3);
  }
  .heat-bar {
    flex: 1; height: 5px; border-radius: 99px;
    background: linear-gradient(90deg, #22c55e 0%, #38bdf8 35%, #f59e0b 70%, #f43f5e 100%);
  }
  .hover-tip {
    width: 100%; margin-top: 6px;
    background: rgba(8, 12, 20, 0.94); border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 9px; font-size: 11px; color: var(--text-2); text-align: center;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }

  /* Canvas */
  canvas.plot { width: 100%; display: block; border-radius: 9px; background: var(--surface); border: 1px solid rgba(148,163,184,0.09); }
  .quick-joints { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 8px; }
  .quick-pills, .series-pills { display: flex; flex-wrap: wrap; gap: 5px; }
  .qbtn {
    cursor: pointer; font-size: 11px; padding: 3px 8px; border-radius: 6px;
    background: rgba(148,163,184,0.08); border: 1px solid var(--border); color: var(--text-2);
    transition: all 0.12s ease;
  }
  .qbtn:hover { border-color: var(--cyan); color: #fff; }
  .qbtn.active { background: rgba(56,189,248,0.18); border-color: var(--cyan); color: #e0f2fe; font-weight: 600; }
  .spill {
    cursor: pointer; font-size: 10.5px; padding: 2px 8px; border-radius: 999px; font-weight: 600;
    border: 1px solid var(--border); background: rgba(15,22,36,0.7); color: var(--text-3);
    display: inline-flex; align-items: center; gap: 5px; transition: all 0.12s;
  }
  .spill.on { color: #fff; border-color: rgba(148,163,184,0.35); background: rgba(30,41,59,0.75); }
  .sdot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }

  /* Tables */
  .toolbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }
  .search {
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 11px; color: var(--text); font-size: 12px; width: 215px; outline: none;
  }
  .search:focus { border-color: var(--cyan); box-shadow: 0 0 0 2px rgba(56,189,248,0.14); }
  .tbl-wrap { overflow: auto; max-height: 550px; border-radius: 10px; border: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 8px 10px; text-align: right; border-bottom: 1px solid rgba(148,163,184,0.08); white-space: nowrap; }
  th {
    position: sticky; top: 0; background: #0c1322; color: var(--text-3);
    font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; z-index: 2;
  }
  th.sortable { cursor: pointer; user-select: none; }
  th.sortable:hover { color: var(--cyan); }
  td.l, th.l { text-align: left; }
  tbody tr { transition: background 0.1s ease; }
  tbody tr.clickable { cursor: pointer; }
  tbody tr.clickable:hover { background: rgba(56,189,248,0.08); }
  tbody tr.selected { background: rgba(56,189,248,0.15); }

  .meter { display: inline-flex; align-items: center; gap: 6px; justify-content: flex-end; }
  .meter-bar { width: 52px; height: 5px; border-radius: 99px; background: rgba(148,163,184,0.15); overflow: hidden; }
  .meter-fill { height: 100%; border-radius: 99px; }

  .tag { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 10.5px; font-weight: 600; }
  .tag.ok { background: rgba(34,197,94,0.14); color: #86efac; }
  .tag.warn { background: rgba(245,158,11,0.15); color: #fcd34d; }
  .tag.err { background: rgba(244,63,94,0.18); color: #fda4af; }
  .tag.muted { background: rgba(148,163,184,0.13); color: var(--text-2); }

  .notice {
    padding: 11px 14px; border-radius: 11px; margin-bottom: 14px; font-size: 12.5px;
    background: rgba(56,189,248,0.08); border: 1px solid rgba(56,189,248,0.24); color: #dbeafe;
    display: flex; align-items: flex-start; gap: 10px;
  }
  .notice.warn { background: rgba(245,158,11,0.10); border-color: rgba(245,158,11,0.34); color: #fef3c7; }

  /* Power & Interlock */
  .branch-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
  .branch-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
  }
  .interlock-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; margin-top: 10px; }
  .il-item {
    padding: 10px 8px; border-radius: 10px; text-align: center;
    background: var(--surface); border: 1px solid var(--border);
  }
  .il-item.safe { border-color: rgba(34,197,94,0.36); background: rgba(34,197,94,0.07); }
  .il-item.danger { border-color: rgba(244,63,94,0.55); background: rgba(244,63,94,0.14); }
  .sbus-deck { display: flex; align-items: center; justify-content: space-around; flex-wrap: wrap; gap: 14px; padding: 8px 0; }
  .sw-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
  .sw-pill { padding: 6px 10px; border-radius: 8px; background: var(--surface); border: 1px solid var(--border); text-align: center; font-size: 11.5px; }
</style>
</head>
<body>
  <aside class="sidebar">
    <div class="logo">
      <div class="logo-mark">T3</div>
      <div class="logo-text">
        <div class="logo-title">Tiangong 3</div>
        <div class="logo-sub">Xmimic Cockpit · Pro</div>
      </div>
    </div>
    <div class="nav-group-label" data-zh="监控视图" data-en="TELEMETRY">监控视图</div>
    <nav class="nav" id="navMenu">
      <div class="nav-item active" data-view="overview">
        <span class="nav-item-l">
          <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/></svg>
          <span class="nav-label" data-zh="总览驾驶舱" data-en="Cockpit">总览驾驶舱</span>
        </span>
        <span class="nav-badge">LIVE</span>
      </div>
      <div class="nav-item" data-view="motors">
        <span class="nav-item-l">
          <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
          <span class="nav-label" data-zh="31 电机全量" data-en="31 Motors">31 电机全量</span>
        </span>
        <span class="nav-badge num" id="navMotorCnt">31</span>
      </div>
      <div class="nav-item" data-view="sync">
        <span class="nav-item-l">
          <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/></svg>
          <span class="nav-label" data-zh="时间同步与话题" data-en="Sync &amp; ROS">时间同步与话题</span>
        </span>
        <span class="nav-badge num" id="navTopicCnt">--</span>
      </div>
      <div class="nav-item" data-view="power">
        <span class="nav-item-l">
          <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>
          <span class="nav-label" data-zh="电源与遥控" data-en="Power &amp; SBUS">电源与遥控</span>
        </span>
        <span class="nav-badge num" id="navBatPct">--%</span>
      </div>
      <div class="nav-item" data-view="runs">
        <span class="nav-item-l">
          <svg class="nav-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
          <span class="nav-label" data-zh="离线回传录包" data-en="Flight Logs">离线回传录包</span>
        </span>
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
      <div class="kbd-hint">
        <span><span class="kbd">1-5</span> 切页</span>
        <span><span class="kbd">Space</span> 暂停</span>
        <span><span class="kbd">[ ]</span> 切关节</span>
      </div>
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
        <button id="pauseBtn" class="btn" data-zh="暂停" data-en="Pause">暂停</button>
        <a class="btn" href="/api/download/csv" target="_blank">CSV</a>
        <a class="btn" href="/api/download/meta" target="_blank">Meta</a>
      </div>
    </header>

    <div id="alertRibbon" class="alert-ribbon">
      <span id="alertText"></span>
      <span id="alertMeta" class="num" style="opacity:0.85; font-size:11px;"></span>
    </div>

    <div class="content">
      <!-- VIEW 1: OVERVIEW -->
      <section class="view active" id="view-overview">
        <div class="kpi-grid">
          <div class="card accent-cyan">
            <div class="card-hd">
              <span class="card-title" data-zh="躯干 IMU 倾角与姿态" data-en="Pelvis IMU Tilt">躯干 IMU 倾角与姿态</span>
              <span id="kpiImuHz" class="card-meta num">-- Hz</span>
            </div>
            <div class="kpi-row">
              <div id="kpiTilt" class="kpi-val num">--°</div>
              <canvas id="cvSparkTilt" class="spark" data-h="34"></canvas>
            </div>
            <div id="kpiImuSub" class="kpi-sub num">Roll --° · Pitch --° · Yaw --°</div>
          </div>

          <div class="card accent-violet">
            <div class="card-hd">
              <span class="card-title" data-zh="31 电机峰值转速 / 电流" data-en="Peak Speed / Load">31 电机峰值转速 / 电流</span>
              <span id="kpiLegHz" class="card-meta num">-- Hz</span>
            </div>
            <div class="kpi-row">
              <div id="kpiLoad" class="kpi-val num">-- RPM</div>
              <canvas id="cvSparkLoad" class="spark" data-h="34"></canvas>
            </div>
            <div id="kpiLoadSub" class="kpi-sub num">峰值电流 -- A · 延迟 -- ms</div>
          </div>

          <div class="card accent-amber">
            <div class="card-hd">
              <span class="card-title" data-zh="整机热管理 (绕组 / MOS)" data-en="Thermal (Motor / MOS)">整机热管理 (绕组 / MOS)</span>
              <span id="kpiCpu" class="card-meta num">x86 --°C</span>
            </div>
            <div class="kpi-row">
              <div id="kpiTemp" class="kpi-val num">--°C / --°C</div>
              <canvas id="cvSparkTemp" class="spark" data-h="34"></canvas>
            </div>
            <div id="kpiTempSub" class="kpi-sub num">热点电机: --</div>
          </div>

          <div class="card accent-emerald">
            <div class="card-hd">
              <span class="card-title" data-zh="主电池与母线供电" data-en="Battery &amp; Bus">主电池与母线供电</span>
              <span id="kpiPwrState" class="card-meta">--</span>
            </div>
            <div class="kpi-row">
              <div id="kpiBat" class="kpi-val num">--% · --V</div>
              <span id="kpiBatDelta" class="tag ok num" style="margin-bottom:3px;">OK</span>
            </div>
            <div class="kpi-bar-wrap"><div id="kpiBatBar" class="kpi-bar-fill" style="width:0%; background:var(--emerald)"></div></div>
            <div id="kpiBatSub" class="kpi-sub num">母线 -- V · 电流 -- A · 辅电 --%</div>
          </div>
        </div>

        <div class="hero-grid">
          <!-- Interactive Humanoid Digital Twin -->
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="全身 31 关节热力图" data-en="31-DoF Digital Twin">全身 31 关节热力图</span>
              <div class="seg" id="heatSeg">
                <button class="active" data-heat="mos">MOS°C</button>
                <button data-heat="curr" data-zh="电流" data-en="Curr">电流</button>
                <button data-heat="rpm">RPM</button>
              </div>
            </div>
            <div class="body-stage">
              <svg id="robotSvg" viewBox="0 0 260 315" width="248" height="284">
                <defs>
                  <linearGradient id="armorGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stop-color="rgba(56,189,248,0.16)"/>
                    <stop offset="100%" stop-color="rgba(99,102,241,0.05)"/>
                  </linearGradient>
                  <radialGradient id="floorGlow" cx="50%" cy="50%" r="50%">
                    <stop offset="0%" stop-color="rgba(56,189,248,0.22)"/>
                    <stop offset="100%" stop-color="rgba(56,189,248,0)"/>
                  </radialGradient>
                </defs>
                <!-- Ground reference shadow -->
                <ellipse cx="130" cy="300" rx="68" ry="9" fill="url(#floorGlow)"/>
                <!-- Articulated skeleton links -->
                <g stroke="rgba(148,163,184,0.34)" stroke-width="5" stroke-linecap="round" fill="none">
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
                <!-- Torso & Pelvis Armor Plates -->
                <path d="M104 62 L156 62 L150 112 L110 112 Z" fill="url(#armorGrad)" stroke="rgba(148,163,184,0.28)" stroke-width="1.2"/>
                <rect x="108" y="144" width="44" height="22" rx="8" fill="rgba(56,189,248,0.08)" stroke="rgba(148,163,184,0.25)"/>
                <circle cx="130" cy="27" r="15" fill="url(#armorGrad)" stroke="rgba(148,163,184,0.32)"/>
                <rect x="119" y="23" width="22" height="5" rx="2.5" fill="rgba(56,189,248,0.45)"/>
                <g id="svgJoints"></g>
              </svg>
              <div class="heat-legend num">
                <span id="heatMin">25°C</span>
                <div class="heat-bar"></div>
                <span id="heatMax">70°C+</span>
              </div>
              <div id="bodyTip" class="hover-tip num">点击任意关节查看实时波形 · 当前: #54 l_knee</div>
            </div>
          </div>

          <!-- Avionics Artificial Horizon + Dual Parallel Ankle -->
          <div class="card" style="display:flex; flex-direction:column; gap:10px;">
            <div class="card-hd" style="margin-bottom:0">
              <span class="card-title" data-zh="姿态仪 &amp; 并联踝解算" data-en="Attitude &amp; Ankles">姿态仪 &amp; 并联踝解算</span>
              <span id="ankleBeTag" class="tag muted">numpy</span>
            </div>
            <canvas id="cvHorizon" class="plot" data-h="194" style="height:194px"></canvas>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px;">
              <div class="branch-card" style="text-align:center; padding:8px;">
                <div style="font-size:10.5px; color:var(--text-3); margin-bottom:4px;" data-zh="左踝串联 (L Ankle)" data-en="Left Ankle (Serial)">左踝串联 (L Ankle)</div>
                <canvas id="cvAnkleL" class="plot" data-h="68" style="height:68px; border:none;"></canvas>
                <div id="ankLText" class="num" style="font-size:11px; color:var(--cyan); margin-top:4px;">P:--° R:--°</div>
              </div>
              <div class="branch-card" style="text-align:center; padding:8px;">
                <div style="font-size:10.5px; color:var(--text-3); margin-bottom:4px;" data-zh="右踝串联 (R Ankle)" data-en="Right Ankle (Serial)">右踝串联 (R Ankle)</div>
                <canvas id="cvAnkleR" class="plot" data-h="68" style="height:68px; border:none;"></canvas>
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
            <div class="quick-joints">
              <div class="quick-pills" id="quickJoints"></div>
              <div class="series-pills" id="seriesToggles">
                <button class="spill on" data-series="pos"><span class="sdot" style="background:#38bdf8"></span>Pos</button>
                <button class="spill on" data-series="rpm"><span class="sdot" style="background:#a78bfa"></span>RPM</button>
                <button class="spill on" data-series="curr"><span class="sdot" style="background:#f472b6"></span>Curr</button>
                <button class="spill" id="normToggle" title="多量纲归一化显示，避免小幅位置曲线被压扁">Norm</button>
              </div>
            </div>
            <canvas id="cvMotor" class="plot" data-h="256" style="height:256px"></canvas>
            <div id="oscHover" class="num" style="font-size:11px; color:var(--text-3); margin-top:7px;" data-zh="悬停曲线可查看精确采样值与时间戳 · 快捷键 [ / ] 切换关节" data-en="Hover curve for exact value &amp; timestamp · Press [ / ] to cycle joints">悬停曲线可查看精确采样值与时间戳 · 快捷键 [ / ] 切换关节</div>
          </div>
        </div>

        <div class="row-2">
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="IMU 姿态与角速度实时曲线 (6 秒窗口)" data-en="IMU Attitude &amp; Tilt (6s Window)">IMU 姿态与角速度实时曲线 (6 秒窗口)</span>
              <span class="card-meta num">Roll · Pitch · Tilt (deg)</span>
            </div>
            <canvas id="cvImu" class="plot" data-h="178" style="height:178px"></canvas>
          </div>
          <div class="card">
            <div class="card-hd">
              <span class="card-title" data-zh="2D SLAM 全局定位轨迹 (/hric/loc/pose)" data-en="2D SLAM Global Trajectory (/hric/loc/pose)">2D SLAM 全局定位轨迹 (/hric/loc/pose)</span>
              <span id="odomMeta" class="card-meta num">-- Hz</span>
            </div>
            <canvas id="cvOdom" class="plot" data-h="178" style="height:178px"></canvas>
          </div>
        </div>
      </section>

      <!-- VIEW 2: 31 MOTORS -->
      <section class="view" id="view-motors">
        <div class="card">
          <div class="toolbar">
            <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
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
            <span class="card-meta" data-zh="点击表头可排序 · 点击任意一行跳转总览画波形" data-en="Click headers to sort · Click row to plot">点击表头可排序 · 点击任意一行跳转总览画波形</span>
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
            <strong data-zh="时间同步机制说明：" data-en="Timestamp Synchronization:">时间同步机制说明：</strong>
            <span data-zh="录制器以本机统一 50 Hz 单调时钟网格（t_mono_ns）对齐全部 21 路传感器，并同时保存每路原始硬件时间戳（ros_stamp_ns）与到达偏斜（age_ms）。低频 1 Hz 话题帧间 age_ms 在 0~1000 ms 属正常，下表按实测周期归一化判定健康状态。" data-en="Recorder aligns all 21 sensor streams onto a unified 50 Hz monotonic grid (t_mono_ns) while preserving raw hardware timestamps (ros_stamp_ns) and arrival age. Health is normalized by each topic's observed period.">录制器以本机统一 50 Hz 单调时钟网格（t_mono_ns）对齐全部 21 路传感器，并同时保存每路原始硬件时间戳（ros_stamp_ns）与到达偏斜（age_ms）。低频 1 Hz 话题帧间 age_ms 在 0~1000 ms 属正常，下表按实测周期归一化判定健康状态。</span>
            <div id="clockWarnDetail" style="margin-top:4px;"></div>
          </div>
        </div>
        <div class="card">
          <div class="card-hd">
            <span class="card-title" data-zh="ROS 2 底层话题频率、到达延迟与跨板时钟偏差" data-en="ROS 2 Topic Rates, Arrival Age &amp; Cross-Board Clock Skew">ROS 2 底层话题频率、到达延迟与跨板时钟偏差</span>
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
                  <th data-zh="周期归一化状态" data-en="Health">周期归一化状态</th>
                  <th data-zh="硬件时钟差 (Δclock)" data-en="Clock Δ">硬件时钟差 (Δclock)</th>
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
          <div class="card accent-emerald">
            <div class="card-hd">
              <span class="card-title" data-zh="电池状态与急停安全联锁" data-en="Battery &amp; Safety Interlocks">电池状态与急停安全联锁</span>
              <span id="pbFw" class="card-meta num">FW --</span>
            </div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:10px;">
              <div class="branch-card">
                <div style="font-size:11px; color:var(--text-3)" data-zh="主动力电池 (Master)" data-en="Master Battery">主动力电池 (Master)</div>
                <div id="batMasterVal" class="kpi-val num" style="font-size:23px; margin-top:4px;">--%</div>
                <div id="batMasterSub" class="kpi-sub num">-- V · -- A · PCB --°C</div>
                <div class="meter-bar" style="width:100%; height:7px; margin-top:8px;"><div id="batMasterBar" class="meter-fill" style="width:0%; background:var(--emerald)"></div></div>
              </div>
              <div class="branch-card">
                <div style="font-size:11px; color:var(--text-3)" data-zh="控制辅电池 (Auxiliary)" data-en="Auxiliary Battery">控制辅电池 (Auxiliary)</div>
                <div id="batAuxVal" class="kpi-val num" style="font-size:23px; margin-top:4px;">--%</div>
                <div id="batAuxSub" class="kpi-sub num">-- V · 母线 -- V</div>
                <div class="meter-bar" style="width:100%; height:7px; margin-top:8px;"><div id="batAuxBar" class="meter-fill" style="width:0%; background:var(--cyan)"></div></div>
              </div>
            </div>
            <div class="interlock-grid" id="interlockGrid"></div>
          </div>

          <div class="card accent-cyan">
            <div class="card-hd">
              <span class="card-title" data-zh="SBUS 遥控器实时通道 (/sbus_data/event)" data-en="SBUS Remote Channels (/sbus_data/event)">SBUS 遥控器实时通道 (/sbus_data/event)</span>
              <span id="sbusHz" class="card-meta num">-- Hz</span>
            </div>
            <div class="sbus-deck">
              <div style="text-align:center; width:132px;">
                <canvas id="cvSbusL" class="plot" data-h="126" style="height:126px"></canvas>
                <div id="sbusLVal" class="num" style="font-size:11px; color:var(--text-2); margin-top:4px;">L: 0.00, 0.00</div>
              </div>
              <div class="sw-grid num" id="swGrid"></div>
              <div style="text-align:center; width:132px;">
                <canvas id="cvSbusR" class="plot" data-h="126" style="height:126px"></canvas>
                <div id="sbusRVal" class="num" style="font-size:11px; color:var(--text-2); margin-top:4px;">R: 0.00, 0.00</div>
              </div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hd">
            <span class="card-title" data-zh="电源板 6 支路实时供电与 MOS 温度分布" data-en="Power Board 6-Branch Bus &amp; MOS Thermals">电源板 6 支路实时供电与 MOS 温度分布</span>
            <span class="card-meta num">/power/board/status</span>
          </div>
          <div class="branch-grid" id="branchGrid"></div>
        </div>
      </section>

      <!-- VIEW 5: WIRELESS FLIGHT LOG BACKHAUL -->
      <section class="view" id="view-runs">
        <div class="notice">
          <div>
            <strong data-zh="无线端侧部署 · 断网不丢数：" data-en="Cable-Free Edge Recording:">无线端侧部署 · 断网不丢数：</strong>
            <span data-zh="所有 50 Hz 时间戳对齐数据均优先写入机载 NVMe 固态盘（压缩后约 1.2 MB/min）。无线实时流采用增量 Delta 推送，断线自动重连补帧，任务结束后可在本页直接一键无线拉取 .npz / .csv。" data-en="All 50 Hz synchronized telemetry is persisted locally to onboard NVMe (~1.2 MB/min compressed). Wireless live view uses incremental Delta SSE with automatic reconnect backfill; pull completed .npz/.csv logs anytime below.">所有 50 Hz 时间戳对齐数据均优先写入机载 NVMe 固态盘（压缩后约 1.2 MB/min）。无线实时流采用增量 Delta 推送，断线自动重连补帧，任务结束后可在本页直接一键无线拉取 .npz / .csv。</span>
          </div>
        </div>
        <div class="card">
          <div class="card-hd">
            <span class="card-title" data-zh="机载已录制任务列表（点击无线下载）" data-en="Onboard Recorded Flight Logs (Wireless Download)">机载已录制任务列表（点击无线下载）</span>
            <button id="refreshRunsBtn" class="btn" data-zh="刷新列表" data-en="Refresh">刷新列表</button>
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
                  <th class="l" data-zh="一键无线下载" data-en="Download">一键无线下载</th>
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
  [3, '左膝 #54'], [9, '右膝 #64'], [0, '左髋 #51'], [4, '左踝 #55'],
  [12, '腰偏航 #33'], [15, '左肩 #11'], [18, '左肘 #14']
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
let hoverFrac = null;
let showSeries = { pos: true, rpm: true, curr: true };
let normOsc = false;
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
document.querySelectorAll('#navMenu .nav-item').forEach(el => {
  el.onclick = () => switchView(el.dataset.view);
});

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
  document.querySelectorAll('[data-zh]').forEach(el => {
    el.textContent = (lang === 'zh') ? el.dataset.zh : el.dataset.en;
  });
  if (paused) {
    document.getElementById('pauseBtn').textContent = (lang === 'zh') ? '继续' : 'Resume';
  }
  if (latestSnap) renderAll();
}
document.getElementById('langBtn').onclick = toggleLang;

document.querySelectorAll('#heatSeg button').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('#heatSeg button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    heatMode = b.dataset.heat;
    updateHeatLegend();
    if (latestSnap) renderHumanoid(latestSnap);
  };
});
function updateHeatLegend() {
  const mn = document.getElementById('heatMin');
  const mx = document.getElementById('heatMax');
  if (heatMode === 'mos') { mn.textContent = '25°C'; mx.textContent = '70°C+'; }
  else if (heatMode === 'curr') { mn.textContent = '0 A'; mx.textContent = '15 A+'; }
  else { mn.textContent = '0 RPM'; mx.textContent = '40+'; }
}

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
    if (sortKey === k) sortAsc = !sortAsc;
    else { sortKey = k; sortAsc = (k === 'id'); }
    if (latestSnap) renderMotorTable(latestSnap);
  };
});

// Series toggles + Normalize toggle
document.querySelectorAll('#seriesToggles .spill[data-series]').forEach(btn => {
  btn.onclick = () => {
    const k = btn.dataset.series;
    showSeries[k] = !showSeries[k];
    if (!showSeries.pos && !showSeries.rpm && !showSeries.curr) showSeries[k] = true;
    btn.classList.toggle('on', showSeries[k]);
    renderOsc();
  };
});
document.getElementById('normToggle').onclick = (e) => {
  normOsc = !normOsc;
  e.currentTarget.classList.toggle('on', normOsc);
  renderOsc();
};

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
  selectedSlot = ((slot % 31) + 31) % 31;
  document.querySelectorAll('#quickJoints .qbtn').forEach(b => b.classList.toggle('active', Number(b.dataset.slot) === selectedSlot));
  if (latestSnap) {
    renderHumanoid(latestSnap);
    renderOsc();
    renderMotorTable(latestSnap);
  }
}

// Keyboard shortcuts
window.addEventListener('keydown', ev => {
  if (ev.target && (ev.target.tagName === 'INPUT' || ev.target.tagName === 'TEXTAREA')) return;
  if (ev.key >= '1' && ev.key <= '5') { switchView(VIEW_ORDER[Number(ev.key) - 1]); }
  else if (ev.key === ' ') { ev.preventDefault(); togglePause(); }
  else if (ev.key === 'l' || ev.key === 'L') { toggleLang(); }
  else if (ev.key === '[') { selectSlot(selectedSlot - 1); }
  else if (ev.key === ']') { selectSlot(selectedSlot + 1); }
});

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
  for (const [slot, x, y] of BODY_COORDS) {
    const m = motors[slot];
    const col = heatColor(m);
    const sel = (slot === selectedSlot);
    if (sel) {
      html += `<circle cx="${x}" cy="${y}" r="12" fill="rgba(56,189,248,0.16)" stroke="rgba(56,189,248,0.55)" stroke-width="1.2"/>`;
    }
    html += `<circle class="joint-node ${sel ? 'selected' : ''}" data-slot="${slot}" cx="${x}" cy="${y}" r="${sel ? 7.2 : 5.4}" fill="${col}" stroke="rgba(5,8,15,0.9)" stroke-width="1.5"/>`;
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
    const prefix = (lang === 'zh') ? '选中' : 'Selected';
    document.getElementById('bodyTip').textContent =
      `${prefix}: #${selM.id} ${selM.name} · ${fmt(selM.pos_deg,1)}° · ${fmt(selM.rpm,2)} RPM · MOS ${fmt(selM.mos_temp_c,1)}°C`;
  }
}

function setupCanvas(cv) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const w = Math.max(64, Math.round(cv.clientWidth || 120));
  const h = Math.max(28, Number(cv.dataset.h) || Math.round(cv.clientHeight || 168));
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

function drawSparkline(canvasId, vals, color, fill) {
  const cv = document.getElementById(canvasId);
  if (!cv) return;
  const { ctx, w, h } = setupCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const clean = vals.filter(v => v !== null && v !== undefined && Number.isFinite(v));
  if (clean.length < 2) return;
  let vmin = Math.min(...clean), vmax = Math.max(...clean);
  if (Math.abs(vmax - vmin) < 0.01) { vmin -= 0.5; vmax += 0.5; }
  const pad = (vmax - vmin) * 0.18;
  vmin -= pad; vmax += pad;
  const n = clean.length;
  ctx.beginPath();
  let lastX = 0, lastY = h / 2;
  clean.forEach((v, i) => {
    const x = 2 + (w - 6) * (i / Math.max(n - 1, 1));
    const y = 3 + (h - 6) * (1 - (v - vmin) / (vmax - vmin));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    lastX = x; lastY = y;
  });
  ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.stroke();
  ctx.lineTo(lastX, h); ctx.lineTo(2, h); ctx.closePath();
  const gr = ctx.createLinearGradient(0, 0, 0, h);
  gr.addColorStop(0, fill); gr.addColorStop(1, 'rgba(5,8,15,0)');
  ctx.fillStyle = gr; ctx.fill();
  ctx.fillStyle = color; ctx.beginPath(); ctx.arc(lastX, lastY, 2.3, 0, Math.PI * 2); ctx.fill();
}

function drawHorizon(im) {
  const cv = document.getElementById('cvHorizon');
  const { ctx, w, h } = setupCanvas(cv);
  ctx.fillStyle = '#070b13'; ctx.fillRect(0, 0, w, h);

  const roll = im ? (im.euler_deg[0] * Math.PI / 180) : 0;
  const pitch = im ? im.euler_deg[1] : 0;
  const yaw = im ? im.euler_deg[2] : 0;

  // Top compass heading ribbon
  const compH = 22;
  ctx.fillStyle = 'rgba(15, 22, 36, 0.9)';
  ctx.fillRect(0, 0, w, compH);
  ctx.strokeStyle = 'rgba(148,163,184,0.14)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, compH); ctx.lineTo(w, compH); ctx.stroke();
  const pxPerDeg = 1.6;
  ctx.font = '9.5px ui-monospace, monospace';
  ctx.textAlign = 'center';
  for (let d = -180; d <= 180; d += 15) {
    let diff = ((d - yaw + 540) % 360) - 180;
    const tx = w / 2 + diff * pxPerDeg;
    if (tx < 8 || tx > w - 8) continue;
    const major = (d % 45 === 0);
    ctx.strokeStyle = major ? 'rgba(226,232,240,0.55)' : 'rgba(148,163,184,0.28)';
    ctx.beginPath(); ctx.moveTo(tx, compH); ctx.lineTo(tx, compH - (major ? 6 : 3)); ctx.stroke();
    if (major) {
      const lbl = d === 0 ? 'N' : (d === 90 ? 'E' : (d === -90 ? 'W' : ((d === 180 || d === -180) ? 'S' : String(d))));
      ctx.fillStyle = (lbl === 'N') ? '#38bdf8' : '#9fb1cb';
      ctx.fillText(lbl, tx, 12);
    }
  }
  ctx.fillStyle = '#f59e0b';
  ctx.beginPath(); ctx.moveTo(w/2, compH); ctx.lineTo(w/2 - 4, compH - 5); ctx.lineTo(w/2 + 4, compH - 5); ctx.closePath(); ctx.fill();
  ctx.textAlign = 'left';

  // Artificial horizon dial
  const cx = w / 2, cy = compH + (h - compH) / 2 + 2;
  const rad = Math.min(w * 0.42, (h - compH) * 0.43);

  ctx.save();
  ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.clip();
  ctx.translate(cx, cy);
  ctx.rotate(-roll);
  const pOff = Math.max(-rad, Math.min(rad, pitch * 2.2));
  const sky = ctx.createLinearGradient(0, -rad, 0, pOff);
  sky.addColorStop(0, '#0a2540'); sky.addColorStop(1, '#134e6f');
  ctx.fillStyle = sky; ctx.fillRect(-rad * 1.6, -rad * 1.6, rad * 3.2, rad * 1.6 + pOff);
  const gnd = ctx.createLinearGradient(0, pOff, 0, rad);
  gnd.addColorStop(0, '#442617'); gnd.addColorStop(1, '#1a100c');
  ctx.fillStyle = gnd; ctx.fillRect(-rad * 1.6, pOff, rad * 3.2, rad * 1.6);

  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.moveTo(-rad * 1.4, pOff); ctx.lineTo(rad * 1.4, pOff); ctx.stroke();
  ctx.strokeStyle = 'rgba(226,232,240,0.52)'; ctx.lineWidth = 1;
  ctx.fillStyle = 'rgba(226,232,240,0.65)'; ctx.font = '8.5px ui-monospace, monospace';
  for (const deg of [-20, -10, 10, 20]) {
    const y = pOff - deg * 2.2;
    const lw = (Math.abs(deg) === 10) ? 14 : 22;
    ctx.beginPath(); ctx.moveTo(-lw, y); ctx.lineTo(lw, y); ctx.stroke();
    ctx.fillText(String(Math.abs(deg)), lw + 3, y + 3);
  }
  ctx.restore();

  // Bank angle ticks around upper bezel
  ctx.save();
  ctx.translate(cx, cy);
  for (const ang of [-45, -30, -15, 0, 15, 30, 45]) {
    const r = (ang - 90) * Math.PI / 180;
    const r0 = rad + 1, r1 = rad + (ang === 0 ? 6 : 4);
    ctx.strokeStyle = ang === 0 ? '#38bdf8' : 'rgba(148,163,184,0.45)';
    ctx.lineWidth = ang === 0 ? 1.8 : 1;
    ctx.beginPath(); ctx.moveTo(Math.cos(r)*r0, Math.sin(r)*r0); ctx.lineTo(Math.cos(r)*r1, Math.sin(r)*r1); ctx.stroke();
  }
  ctx.restore();

  // Outer bezel + center reticle
  ctx.strokeStyle = 'rgba(148,163,184,0.34)'; ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.stroke();
  ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(cx - 24, cy); ctx.lineTo(cx - 8, cy);
  ctx.moveTo(cx + 8, cy); ctx.lineTo(cx + 24, cy);
  ctx.moveTo(cx, cy - 5); ctx.lineTo(cx, cy + 5);
  ctx.stroke();

  ctx.fillStyle = '#9fb1cb'; ctx.font = '10px ui-monospace, monospace';
  ctx.fillText(`YAW ${fmt(yaw,1)}°`, 8, h - 7);
  ctx.textAlign = 'right';
  ctx.fillText(`TILT ${fmt(im ? im.tilt_deg : 0, 2)}°`, w - 8, h - 7);
  ctx.textAlign = 'left';
}

function drawAnkleWidget(cvId, pitchDeg, rollDeg) {
  const cv = document.getElementById(cvId);
  const { ctx, w, h } = setupCanvas(cv);
  ctx.fillStyle = '#070b13'; ctx.fillRect(0, 0, w, h);
  const p = (pitchDeg || 0) * Math.PI / 180;
  const r = (rollDeg || 0) * Math.PI / 180;
  // Ground reference
  ctx.strokeStyle = 'rgba(148,163,184,0.22)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(10, h - 12); ctx.lineTo(w - 10, h - 12); ctx.stroke();
  // Roll level bar at top
  ctx.strokeStyle = 'rgba(148,163,184,0.2)'; ctx.lineWidth = 2; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(w/2 - 26, 10); ctx.lineTo(w/2 + 26, 10); ctx.stroke();
  const rx = w / 2 + Math.max(-24, Math.min(24, r * 45));
  ctx.fillStyle = '#22c55e'; ctx.beginPath(); ctx.arc(rx, 10, 3.6, 0, Math.PI * 2); ctx.fill();
  // Shank + ankle pivot + pitched foot
  ctx.save();
  ctx.translate(w / 2, h - 20);
  ctx.strokeStyle = '#64748b'; ctx.lineWidth = 3.2;
  ctx.beginPath(); ctx.moveTo(0, -30); ctx.lineTo(0, 0); ctx.stroke();
  ctx.rotate(p);
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 4.2; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(-17, 0); ctx.lineTo(24, 0); ctx.stroke();
  ctx.fillStyle = '#e0f2fe'; ctx.beginPath(); ctx.arc(0, 0, 3, 0, Math.PI * 2); ctx.fill();
  ctx.restore();
}

function drawOscilloscope(canvasId, seriesList, times, showCrosshair, normalize) {
  const cv = document.getElementById(canvasId);
  const { ctx, w, h } = setupCanvas(cv);
  ctx.fillStyle = '#070b13'; ctx.fillRect(0, 0, w, h);

  const left = 46, right = w - 12, top = 14, bot = h - 26;
  const plotSeries = seriesList.map(s => {
    const clean = s.vals.filter(v => v !== null && v !== undefined && Number.isFinite(v));
    let smin = clean.length ? Math.min(...clean) : -1;
    let smax = clean.length ? Math.max(...clean) : 1;
    if (Math.abs(smax - smin) < 0.02) { smin -= 0.5; smax += 0.5; }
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
    const pad = (vmax - vmin) * 0.14;
    vmin -= pad; vmax += pad;
  }

  // Grid & Y labels
  ctx.strokeStyle = 'rgba(148,163,184,0.09)'; ctx.lineWidth = 1;
  ctx.font = '10px ui-monospace, monospace'; ctx.fillStyle = '#64748b';
  for (let i = 0; i <= 4; i++) {
    const y = top + (bot - top) * (i / 4);
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    const val = vmax - (vmax - vmin) * (i / 4);
    ctx.fillText(normalize ? `${Math.round(val * 100)}%` : val.toFixed(1), 4, y + 3);
  }
  // Zero baseline when visible
  if (!normalize && vmin < 0 && vmax > 0) {
    const zy = top + (bot - top) * (1 - (0 - vmin) / (vmax - vmin));
    ctx.strokeStyle = 'rgba(148,163,184,0.22)'; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(left, zy); ctx.lineTo(right, zy); ctx.stroke();
    ctx.setLineDash([]);
  }

  for (const s of plotSeries) {
    const n = s.vals.length;
    if (n < 2) continue;
    const lo = normalize ? s.smin : vmin;
    const hi = normalize ? s.smax : vmax;
    ctx.beginPath();
    let started = false, anyPt = false, firstX = left, lastX = left, lastY = bot;
    for (let i = 0; i < n; i++) {
      const v = s.vals[i];
      if (v === null || v === undefined || !Number.isFinite(v)) { started = false; continue; }
      const x = left + (right - left) * (i / Math.max(n - 1, 1));
      const y = top + (bot - top) * (1 - (v - lo) / Math.max(1e-6, hi - lo));
      if (!started) { ctx.moveTo(x, y); firstX = x; started = true; } else { ctx.lineTo(x, y); }
      lastX = x; lastY = y; anyPt = true;
    }
    if (!anyPt) continue;
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.9; ctx.stroke();

    if (s.fill) {
      ctx.lineTo(lastX, bot); ctx.lineTo(firstX, bot); ctx.closePath();
      const gr = ctx.createLinearGradient(0, top, 0, bot);
      gr.addColorStop(0, s.fill); gr.addColorStop(1, 'rgba(7,11,19,0)');
      ctx.fillStyle = gr; ctx.fill();
    }
    // Glowing live endpoint dot
    ctx.fillStyle = s.color;
    ctx.beginPath(); ctx.arc(lastX, lastY, 3, 0, Math.PI * 2); ctx.fill();
  }

  // Hover crosshair
  if (showCrosshair && hoverFrac !== null && times.length > 1) {
    const idx = Math.round(hoverFrac * (times.length - 1));
    const hx = left + (right - left) * (idx / Math.max(times.length - 1, 1));
    ctx.strokeStyle = 'rgba(226,232,240,0.45)'; ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, top); ctx.lineTo(hx, bot); ctx.stroke();
    ctx.setLineDash([]);
    const parts = plotSeries.map(s => `${s.name}=${fmt(s.vals[idx], 3)}`);
    document.getElementById('oscHover').textContent = `t=${fmt(times[idx], 3)}s · ` + parts.join(' · ');
  }

  // Bottom legend
  let lx = left;
  ctx.font = '11px ui-monospace, monospace';
  for (const s of plotSeries) {
    const last = s.vals.length ? s.vals[s.vals.length - 1] : null;
    ctx.fillStyle = s.color;
    const txt = `● ${s.name}: ${fmt(last, 2)}`;
    ctx.fillText(txt, lx, h - 7);
    lx += txt.length * 6.9 + 14;
  }
}

function drawOdom(pts) {
  const cv = document.getElementById('cvOdom');
  const { ctx, w, h } = setupCanvas(cv);
  ctx.fillStyle = '#070b13'; ctx.fillRect(0, 0, w, h);
  const xy = pts.map(p => p.odom).filter(o => o && Number.isFinite(o[0]) && Number.isFinite(o[1]));
  if (!xy.length) {
    ctx.fillStyle = '#64748b'; ctx.font = '12px sans-serif';
    ctx.fillText(lang === 'zh' ? '等待 SLAM 定位数据 (/hric/loc/pose)...' : 'Waiting for SLAM (/hric/loc/pose)...', 16, h / 2);
    return;
  }
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const o of xy) {
    if (o[0] < xmin) xmin = o[0]; if (o[0] > xmax) xmax = o[0];
    if (o[1] < ymin) ymin = o[1]; if (o[1] > ymax) ymax = o[1];
  }
  const cx = (xmin + xmax) / 2, cy = (ymin + ymax) / 2;
  const span = Math.max(0.4, xmax - xmin, ymax - ymin) * 1.4;
  const scale = Math.min(w - 40, h - 38) / span;

  // Radar rings + crosshair
  ctx.strokeStyle = 'rgba(148,163,184,0.09)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(w / 2, 10); ctx.lineTo(w / 2, h - 22); ctx.moveTo(12, h / 2 - 4); ctx.lineTo(w - 12, h / 2 - 4); ctx.stroke();
  for (const frac of [0.22, 0.42]) {
    ctx.beginPath(); ctx.arc(w / 2, h / 2 - 4, Math.min(w, h) * frac, 0, Math.PI * 2); ctx.stroke();
  }

  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.1;
  ctx.beginPath();
  xy.forEach((o, i) => {
    const px = w / 2 + (o[0] - cx) * scale;
    const py = (h / 2 - 4) - (o[1] - cy) * scale;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();

  const last = xy[xy.length - 1];
  const lx = w / 2 + (last[0] - cx) * scale, ly = (h / 2 - 4) - (last[1] - cy) * scale;
  ctx.fillStyle = 'rgba(34,197,94,0.22)'; ctx.beginPath(); ctx.arc(lx, ly, 11, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#22c55e'; ctx.beginPath(); ctx.arc(lx, ly, 4.5, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#9fb1cb'; ctx.font = '11px ui-monospace, monospace';
  ctx.fillText(`X:${fmt(last[0],3)}m  Y:${fmt(last[1],3)}m  Z:${fmt(last[2],3)}m  (span ${span.toFixed(2)}m)`, 10, h - 7);
}

function drawStick(cvId, x, y) {
  const cv = document.getElementById(cvId);
  const { ctx, w, h } = setupCanvas(cv);
  const r = Math.min(w, h) * 0.4;
  ctx.fillStyle = '#070b13'; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(148,163,184,0.22)'; ctx.lineWidth = 1.4;
  ctx.beginPath(); ctx.arc(w/2, h/2, r, 0, Math.PI*2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(w/2-r, h/2); ctx.lineTo(w/2+r, h/2); ctx.moveTo(w/2, h/2-r); ctx.lineTo(w/2, h/2+r); ctx.stroke();
  const sx = Math.max(-1, Math.min(1, x || 0)), sy = Math.max(-1, Math.min(1, y || 0));
  const px = w/2 + sx*r*0.85, py = h/2 - sy*r*0.85;
  ctx.fillStyle = 'rgba(56,189,248,0.25)'; ctx.beginPath(); ctx.arc(px, py, 11, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = '#38bdf8'; ctx.beginPath(); ctx.arc(px, py, 5.2, 0, Math.PI*2); ctx.fill();
}

function renderOsc() {
  const motors = (latestSnap && latestSnap.motors) || [];
  const m = motors[selectedSlot];
  if (m) {
    const titlePrefix = (lang === 'zh') ? '单关节实时示波器' : 'Joint Oscilloscope';
    document.getElementById('oscTitle').textContent = `${titlePrefix} · #${m.id} ${m.name}`;
    document.getElementById('oscReadout').textContent = `Pos ${fmt(m.pos_rad,3)} rad (${fmt(m.pos_deg,1)}°) · ${fmt(m.rpm,2)} RPM · ${fmt(m.current_a,2)} A`;
  }
  const times = historyPts.map(p => p.t);
  const activeSeries = [];
  if (showSeries.pos) activeSeries.push({ name: 'Pos(rad)', color: '#38bdf8', fill: 'rgba(56,189,248,0.16)', vals: historyPts.map(p => p.pos ? p.pos[selectedSlot] : null) });
  if (showSeries.rpm) activeSeries.push({ name: 'RPM', color: '#a78bfa', fill: null, vals: historyPts.map(p => p.rpm ? p.rpm[selectedSlot] : null) });
  if (showSeries.curr) activeSeries.push({ name: 'Curr(A)', color: '#f472b6', fill: null, vals: historyPts.map(p => p.curr ? p.curr[selectedSlot] : null) });
  drawOscilloscope('cvMotor', activeSeries, times, true, normOsc);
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
    const tCol = (t) => t >= 70 ? '#fda4af' : (t >= 52 ? '#fcd34d' : '#86efac');
    const stTag = m.error ? `<span class="tag err">ERR ${m.error}</span>` : `<span class="tag ok">OK</span>`;
    html += `<tr class="clickable ${m._slot === selectedSlot ? 'selected' : ''}" data-slot="${m._slot}">
      <td class="l" style="color:var(--cyan); font-weight:600">#${m.id}</td>
      <td class="l" style="font-weight:600">${m.name}</td>
      <td class="l" style="color:var(--text-3)">${m.group || ''}</td>
      <td>${fmt(m.pos_rad,4)}</td>
      <td>${fmt(m.pos_deg,2)}°</td>
      <td>${fmt(m.vel_rad_s,4)}</td>
      <td><div class="meter"><span>${fmt(m.rpm,2)}</span><div class="meter-bar"><div class="meter-fill" style="width:${rpmW}%;background:var(--cyan)"></div></div></div></td>
      <td><div class="meter"><span>${fmt(m.current_a,2)}</span><div class="meter-bar"><div class="meter-fill" style="width:${curW}%;background:var(--violet)"></div></div></div></td>
      <td style="color:${tCol(m.temp_c)}">${fmt(m.temp_c,1)}°</td>
      <td style="color:${tCol(m.mos_temp_c)}">${fmt(m.mos_temp_c,1)}°</td>
      <td>${stTag}</td>
    </tr>`;
  }
  if (!html) {
    html = `<tr><td colspan="11" class="l" style="color:var(--text-3); padding:16px;">${lang === 'zh' ? '无匹配电机' : 'No matching motors'}</td></tr>`;
  }
  tbody.innerHTML = html;
  tbody.querySelectorAll('tr.clickable').forEach(tr => {
    tr.onclick = () => {
      selectSlot(Number(tr.dataset.slot));
      switchView('overview');
    };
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
    detail.innerHTML = (lang === 'zh')
      ? `<strong>检测到跨板硬件时钟偏差（Jetson vs x86 未跑 PTP/NTP）：</strong> ${skewed.slice(0, 4).join('、')} —— 同步器已用本机单调到达时间（<code>recv_mono_ns</code>）消除偏差，确保 50 Hz 严格同拍对齐。`
      : `<strong>Cross-board clock offset detected:</strong> ${skewed.slice(0, 4).join(', ')} — compensated via local monotonic arrival time (<code>recv_mono_ns</code>).`;
  } else {
    banner.className = 'notice';
    detail.textContent = (lang === 'zh') ? '全部传感器硬件时钟同步正常（偏差 < 200 ms）。' : 'All sensor hardware clocks aligned (< 200 ms skew).';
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
        <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
          <span style="font-weight:600;font-size:12px">${name}</span>
          <span class="num" style="font-size:11px;color:var(--cyan)">${fmt(v,2)} V</span>
        </div>
        <div class="num" style="font-size:17px;font-weight:700">${fmt(c,2)} A</div>
        <div class="num" style="font-size:11px;color:var(--text-3);margin-top:3px">MOS: ${t !== null && t !== undefined ? fmt(t,1) + '°C' : '--'}</div>
      </div>`).join('');
  }
  const pk = snap.power_keys;
  if (pk) {
    const items = [
      [lang === 'zh' ? '整机供电' : 'Main Power', pk.is_power_on ? 'ON' : 'OFF', pk.is_power_on],
      [lang === 'zh' ? '物理急停' : 'HW E-Stop', pk.is_estop ? 'TRIP!' : 'OK', !pk.is_estop],
      [lang === 'zh' ? '遥控急停' : 'RF E-Stop', pk.is_remote_estop ? 'TRIP!' : 'OK', !pk.is_remote_estop],
      [lang === 'zh' ? '电池锁止' : 'Bat Lock', pk.is_battery_unlock ? 'UNLOCK!' : 'LOCKED', !pk.is_battery_unlock],
      [lang === 'zh' ? '系统运行' : 'System', pk.is_shutting_down ? 'HALT' : 'RUN', !pk.is_shutting_down],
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
    drawStick('cvSbusL', sb.sticks[0], sb.sticks[1]);
    drawStick('cvSbusR', sb.sticks[2], sb.sticks[3]);
    document.getElementById('sbusLVal').textContent = `L: ${fmt(sb.sticks[0],2)}, ${fmt(sb.sticks[1],2)}`;
    document.getElementById('sbusRVal').textContent = `R: ${fmt(sb.sticks[2],2)}, ${fmt(sb.sticks[3],2)}`;
    const b = sb.buttons || {};
    document.getElementById('swGrid').innerHTML = 'abcdefgh'.split('').map(k =>
      `<div class="sw-pill"><div style="color:var(--text-3);font-size:10px">${k.toUpperCase()}</div><div style="font-weight:700;color:var(--cyan)">${b[k] ?? 0}</div></div>`
    ).join('');
  }
}

function updateAlertRibbon(snap, lastPt) {
  const alerts = [];
  let crit = false;
  const pk = snap.power_keys;
  if (pk && (pk.is_estop || pk.is_remote_estop)) {
    alerts.push(lang === 'zh' ? '急停已触发 (E-STOP ACTIVE)' : 'E-STOP ACTIVE');
    crit = true;
  }
  const nErr = (snap.motors_with_errors || []).length;
  if (nErr > 0) {
    alerts.push(lang === 'zh' ? `${nErr} 台电机存在故障码` : `${nErr} motor fault(s)`);
    crit = true;
  }
  if (snap.battery && snap.battery.master_power_pct !== null && snap.battery.master_power_pct < 25) {
    const pct = Math.round(snap.battery.master_power_pct);
    alerts.push(lang === 'zh'
      ? `主电池低电量预警 (${pct}% · ${fmt(snap.battery.master_voltage_v,2)}V)，请及时充电`
      : `Low Master Battery (${pct}% · ${fmt(snap.battery.master_voltage_v,2)}V)`);
    if (pct < 15) crit = true;
  }
  if (lastPt && lastPt.max_mos >= 65) {
    alerts.push(lang === 'zh' ? `电机 MOS 高温 (${fmt(lastPt.max_mos,1)}°C)` : `High MOS Temp (${fmt(lastPt.max_mos,1)}°C)`);
    if (lastPt.max_mos >= 75) crit = true;
  }
  const rib = document.getElementById('alertRibbon');
  if (alerts.length) {
    rib.className = 'alert-ribbon show' + (crit ? ' crit' : '');
    document.getElementById('alertText').textContent = '⚠ ' + alerts.join('  ·  ');
    document.getElementById('alertMeta').textContent = `elapsed ${fmt(snap.elapsed_s,1)}s`;
  } else {
    rib.className = 'alert-ribbon';
  }
}

function renderAll() {
  const snap = latestSnap;
  if (!snap) return;
  const lastPt = historyPts.length ? historyPts[historyPts.length - 1] : null;

  // Sidebar & Header
  document.getElementById('liveChip').className = 'live-chip';
  document.getElementById('liveText').textContent = `LIVE · ${streamHz} Hz`;
  document.getElementById('modeChip').textContent = (snap.mode || 'READ_ONLY').toUpperCase();
  document.getElementById('fsmChip').textContent = `FSM: ${lastPt ? lastPt.fsm : 'READ_ONLY'}`;
  document.getElementById('recMeta').textContent = `${snap.recorded_ticks} frames · ${fmt(snap.elapsed_s,1)}s`;
  document.getElementById('distroInfo').textContent = `ROS 2 ${snap.ros_distro} · Domain ${snap.ros_domain_id}`;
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
    esEl.textContent = es ? (lang === 'zh' ? 'E-STOP: 触发!' : 'E-STOP: TRIP') : (lang === 'zh' ? 'E-STOP: 正常' : 'E-STOP: OK');
    esEl.className = 'chip ' + (es ? 'err' : 'ok');
  }
  const nErr = (snap.motors_with_errors || []).length;
  const errEl = document.getElementById('errChip');
  errEl.textContent = (lang === 'zh' ? `故障: ${nErr}` : `Faults: ${nErr}`);
  errEl.className = 'chip num ' + (nErr > 0 ? 'err' : 'ok');

  updateAlertRibbon(snap, lastPt);

  // Overview KPIs + Sparklines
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
    document.getElementById('kpiLoadSub').textContent = (lang === 'zh')
      ? `峰值电流 ${fmt(lastPt.max_curr,2)} A · 腿部延迟 ${fmt(lastPt.leg_age,2)} ms`
      : `Peak ${fmt(lastPt.max_curr,2)} A · Leg age ${fmt(lastPt.leg_age,2)} ms`;
    document.getElementById('kpiTemp').textContent = `${fmt(lastPt.max_temp,1)}°C / ${fmt(lastPt.max_mos,1)}°C`;
  }
  const motors = snap.motors || [];
  if (motors.length) {
    const hottest = motors.reduce((a, b) => ((b.mos_temp_c || 0) > (a.mos_temp_c || 0) ? b : a), motors[0]);
    document.getElementById('kpiTempSub').textContent = `${lang === 'zh' ? '热点' : 'Hot'}: #${hottest.id} ${hottest.name} (MOS ${fmt(hottest.mos_temp_c,1)}°C)`;
  }
  document.getElementById('kpiCpu').textContent = snap.x86_temp_c !== null ? `x86 ${fmt(snap.x86_temp_c,1)}°C` : 'x86 --°C';

  if (snap.battery) {
    const b = snap.battery;
    const pct = Math.max(0, Math.min(100, b.master_power_pct || 0));
    document.getElementById('kpiBat').textContent = `${fmt(pct,0)}% · ${fmt(b.master_voltage_v,1)}V`;
    document.getElementById('kpiBatSub').textContent = (lang === 'zh')
      ? `母线 ${fmt(snap.power_board?.bus_volt_v,2)}V · 电流 ${fmt(b.master_current_a,2)}A · 辅电 ${fmt(b.little_power_pct,0)}%`
      : `Bus ${fmt(snap.power_board?.bus_volt_v,2)}V · ${fmt(b.master_current_a,2)}A · Aux ${fmt(b.little_power_pct,0)}%`;
    const bar = document.getElementById('kpiBatBar');
    bar.style.width = `${pct}%`;
    bar.style.background = pct < 20 ? '#f43f5e' : (pct < 35 ? '#f59e0b' : '#22c55e');
    const bTag = document.getElementById('kpiBatDelta');
    bTag.textContent = pct < 20 ? 'LOW' : (pct < 35 ? 'WARN' : 'GOOD');
    bTag.className = 'tag num ' + (pct < 20 ? 'err' : (pct < 35 ? 'warn' : 'ok'));
  }
  document.getElementById('kpiPwrState').textContent = pk ? (pk.is_power_on ? 'PWR ON' : 'PWR OFF') : '--';

  if (activeView === 'overview') {
    const tail = historyPts.slice(-60);
    drawSparkline('cvSparkTilt', tail.map(p => p.tilt), '#38bdf8', 'rgba(56,189,248,0.22)');
    drawSparkline('cvSparkLoad', tail.map(p => p.max_curr), '#a78bfa', 'rgba(167,139,250,0.22)');
    drawSparkline('cvSparkTemp', tail.map(p => p.max_mos), '#f59e0b', 'rgba(245,158,11,0.22)');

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
    ], times, false, false);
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
    document.getElementById('liveText').textContent = (lang === 'zh') ? 'Wi-Fi 重连中...' : 'Reconnecting...';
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
