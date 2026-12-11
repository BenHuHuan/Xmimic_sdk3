"""Zero-dependency ANSI TrueColor Terminal TUI Telemetry Cockpit for Tiangong 3 (Xmimic_sdk3).

SAFETY GUARANTEE:
  Strictly READ-ONLY visualization (HTTP GET / SSE client or local recorder reader).
  Works with Python 3.9+ stdlib only — zero `rich`, `textual`, or `curses` C-lib issues,
  and works seamlessly over SSH or wirelessly over Wi-Fi without local ROS 2 installed.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import select
import shutil
import signal
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# ANSI TrueColor styling + East-Asian-aware visible width helpers
# ---------------------------------------------------------------------------

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

RST = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"

def fg(r: int, g: int, b: int) -> str:
    return f"\x1b[38;2;{r};{g};{b}m"

def bg(r: int, g: int, b: int) -> str:
    return f"\x1b[48;2;{r};{g};{b}m"

C_TEXT = fg(241, 245, 249)
C_TEXT2 = fg(159, 177, 203)
C_MUTED = fg(100, 116, 139)
C_BORDER = fg(56, 72, 98)
C_CYAN = fg(56, 189, 248)
C_BLUE = fg(96, 165, 250)
C_VIOLET = fg(167, 139, 250)
C_PINK = fg(244, 114, 182)
C_GREEN = fg(34, 197, 94)
C_AMBER = fg(245, 158, 11)
C_ROSE = fg(244, 63, 94)
BG_BAR = bg(15, 23, 42)
BG_SEL = bg(23, 37, 64)
BG_WARN = bg(69, 36, 10)
BG_CRIT = bg(76, 14, 28)

SPARK_CHARS = "▁▂▃▄▅▆▇█"


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def char_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def vis_len(s: str) -> int:
    return sum(char_width(c) for c in strip_ansi(s))


def clip_ansi(s: str, max_w: int) -> str:
    """Truncate string containing ANSI codes to exact visible width `max_w`."""
    if max_w <= 0:
        return ""
    out: List[str] = []
    w = 0
    i = 0
    n = len(s)
    has_ansi = False
    while i < n:
        if s[i] == "\x1b":
            m = ANSI_RE.match(s, i)
            if m:
                out.append(m.group(0))
                has_ansi = True
                i = m.end()
                continue
        cw = char_width(s[i])
        if w + cw > max_w:
            break
        out.append(s[i])
        w += cw
        i += 1
    if has_ansi:
        out.append(RST)
    return "".join(out)


def pad_ansi(s: str, width: int, align: str = "left") -> str:
    vl = vis_len(s)
    if vl > width:
        s = clip_ansi(s, width)
        vl = vis_len(s)
    pad = max(0, width - vl)
    if align == "right":
        return (" " * pad) + s
    if align == "center":
        lpad = pad // 2
        return (" " * lpad) + s + (" " * (pad - lpad))
    return s + (" " * pad)


def fmt_num(v: Any, d: int = 2) -> str:
    if v is None:
        return "--"
    try:
        fv = float(v)
        if not math.isfinite(fv):
            return "--"
        return f"{fv:.{d}f}"
    except (TypeError, ValueError):
        return "--"


def meter_bar(frac: float, width: int, color: str) -> str:
    frac = max(0.0, min(1.0, float(frac)))
    filled = int(round(frac * width))
    empty = max(0, width - filled)
    return f"{color}{'█' * filled}{C_BORDER}{'░' * empty}{RST}"


def bipolar_bar(val: float, limit: float, half_w: int, color: str) -> str:
    """Centered bar: ────●──── for pitch/roll/sticks."""
    f = max(-1.0, min(1.0, float(val) / max(1e-6, limit)))
    total = half_w * 2 + 1
    pos = int(round((f + 1.0) * 0.5 * (total - 1)))
    chars = []
    for idx in range(total):
        if idx == pos:
            chars.append(f"{BOLD}{color}●{RST}")
        elif idx == half_w:
            chars.append(f"{C_MUTED}┼{RST}")
        else:
            chars.append(f"{C_BORDER}─{RST}")
    return "".join(chars)


def sparkline(vals: Sequence[Optional[float]], width: int, color: str) -> str:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean or width <= 0:
        return f"{C_MUTED}{'.' * max(0, width)}{RST}"
    if len(clean) > width:
        # Downsample cleanly to `width`
        step = (len(clean) - 1) / max(1, width - 1)
        sampled = [clean[int(round(i * step))] for i in range(width)]
    else:
        sampled = clean
    vmin = min(sampled)
    vmax = max(sampled)
    span = vmax - vmin
    out = []
    for v in sampled:
        if span < 1e-6:
            idx = 3
        else:
            idx = int(round((v - vmin) / span * (len(SPARK_CHARS) - 1)))
            idx = max(0, min(len(SPARK_CHARS) - 1, idx))
        out.append(SPARK_CHARS[idx])
    lead = " " * max(0, width - len(out))
    return f"{C_MUTED}{lead}{color}{''.join(out)}{RST}"


def make_box(title: str, lines: List[str], width: int, right_meta: str = "", border_color: str = C_BORDER) -> List[str]:
    inner = max(2, width - 2)
    t_str = f" {BOLD}{C_TEXT}{title}{RST} "
    r_str = f" {C_MUTED}{right_meta}{RST} " if right_meta else ""
    rem = max(0, inner - vis_len(t_str) - vis_len(r_str) - 1)
    top = f"{border_color}╭─{t_str}{border_color}{'─' * rem}{r_str}╮{RST}"
    body = [f"{border_color}│{RST}{pad_ansi(ln, inner)}{border_color}│{RST}" for ln in lines]
    bot = f"{border_color}╰{'─' * inner}╯{RST}"
    return [top] + body + [bot]


def hstack(boxes: List[List[str]], gap: int = 1) -> List[str]:
    if not boxes:
        return []
    h = max(len(b) for b in boxes)
    widths = [vis_len(b[0]) if b else 0 for b in boxes]
    sep = " " * gap
    out: List[str] = []
    for r in range(h):
        row_parts = []
        for b, w in zip(boxes, widths):
            row_parts.append(b[r] if r < len(b) else (" " * w))
        out.append(sep.join(row_parts))
    return out


def heat_color(m: Optional[Dict[str, Any]], mode: str) -> str:
    if not m:
        return C_MUTED
    if m.get("error"):
        return C_ROSE
    if mode == "mos":
        t = m.get("mos_temp_c")
        if t is None or not math.isfinite(float(t)):
            t = m.get("temp_c") or 25.0
        t = float(t)
        if t >= 70:
            return C_ROSE
        if t >= 52:
            return C_AMBER
        if t >= 38:
            return C_CYAN
        return C_GREEN
    if mode == "curr":
        c = abs(float(m.get("current_a") or 0.0))
        if c >= 15:
            return C_ROSE
        if c >= 6:
            return C_AMBER
        if c >= 1.5:
            return C_VIOLET
        return C_CYAN
    r = abs(float(m.get("rpm") or 0.0))
    if r >= 40:
        return C_ROSE
    if r >= 15:
        return C_AMBER
    if r >= 2:
        return C_CYAN
    return C_GREEN


# ---------------------------------------------------------------------------
# Remote HTTP + Delta SSE Telemetry Client (Zero ROS 2, proxy-safe)
# ---------------------------------------------------------------------------

class RemoteTelemetryClient:
    """Connects to a running TelemetryDashboardServer over Ethernet or Wi-Fi."""

    def __init__(self, base_url: str, *, stream_hz: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.stream_hz = max(1.0, min(15.0, float(stream_hz)))
        self._lock = threading.Lock()
        self._snapshot: Optional[Dict[str, Any]] = None
        self._history: List[Dict[str, Any]] = []
        self._connected = False
        self._last_err = ""
        self._last_rx_mono = 0.0
        self._bw_bytes = 0
        self._bw_since = time.monotonic()
        self._kbps = 0.0
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # Bypass any local HTTP/SOCKS proxy so LAN/hotspot robot IPs never hit 502.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def fetch_snapshot_once(self, timeout: float = 4.0) -> Optional[Dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.base_url}/api/snapshot",
            headers={"Accept-Encoding": "gzip", "User-Agent": "Xmimic-TUI/1.0"},
        )
        with self._opener.open(req, timeout=timeout) as resp:
            raw = resp.read()
            if (resp.headers.get("Content-Encoding") or "").lower() == "gzip":
                raw = gzip.decompress(raw)
        data = json.loads(raw.decode("utf-8"))
        with self._lock:
            self._snapshot = data.get("snapshot")
            self._history = list(data.get("history") or [])[-260:]
            self._connected = True
            self._last_err = ""
            self._last_rx_mono = time.monotonic()
        return self._snapshot

    def start(self) -> None:
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._loop, name="xmimic-tui-sse", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.2)

    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            try:
                self.fetch_snapshot_once(timeout=4.0)
                req = urllib.request.Request(
                    f"{self.base_url}/api/stream?hz={self.stream_hz:g}",
                    headers={"Accept": "text/event-stream", "User-Agent": "Xmimic-TUI/1.0"},
                )
                with self._opener.open(req, timeout=8.0) as resp:
                    while not self._stop_ev.is_set():
                        raw_line = resp.readline()
                        if not raw_line:
                            break
                        if not raw_line.startswith(b"data: "):
                            continue
                        payload_bytes = raw_line[6:].strip()
                        if not payload_bytes:
                            continue
                        obj = json.loads(payload_bytes.decode("utf-8"))
                        now = time.monotonic()
                        with self._lock:
                            if obj.get("snapshot"):
                                self._snapshot = obj["snapshot"]
                            delta = obj.get("delta")
                            if delta:
                                self._history.extend(delta)
                                if len(self._history) > 260:
                                    self._history = self._history[-260:]
                            self._connected = True
                            self._last_err = ""
                            self._last_rx_mono = now
                            self._bw_bytes += len(payload_bytes)
                            dt = now - self._bw_since
                            if dt >= 1.0:
                                self._kbps = (self._bw_bytes / 1024.0) / dt
                                self._bw_bytes = 0
                                self._bw_since = now
            except Exception as exc:
                with self._lock:
                    self._connected = False
                    self._last_err = str(exc)[:60]
                self._stop_ev.wait(1.2)

    def state(self) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        with self._lock:
            age = (time.monotonic() - self._last_rx_mono) if self._last_rx_mono > 0 else 999.0
            meta = {
                "connected": self._connected and age < 5.0,
                "source": self.base_url,
                "hz": self.stream_hz,
                "kbps": self._kbps,
                "err": self._last_err,
            }
            return self._snapshot, list(self._history), meta


# ---------------------------------------------------------------------------
# Pure Frame Renderer
# ---------------------------------------------------------------------------

class TelemetryTUIRenderer:
    """Renders a complete ANSI TrueColor frame from `(snapshot, history, link_meta)`."""

    HEAT_MODES = ("mos", "curr", "rpm")
    SORT_KEYS = ("id", "mos_temp_c", "current_a", "rpm")
    GRP_FILTERS = ("all", "leg", "waist", "arm", "head")

    def __init__(self) -> None:
        self.tab = 1  # 1=Cockpit, 2=31 Motors, 3=Sync/ROS, 4=Power/SBUS
        self.selected_slot = 3  # #54 l_knee
        self.heat_idx = 0
        self.sort_idx = 0
        self.grp_idx = 0
        self.scroll = 0
        self.paused = False

    @property
    def heat_mode(self) -> str:
        return self.HEAT_MODES[self.heat_idx]

    @property
    def sort_key(self) -> str:
        return self.SORT_KEYS[self.sort_idx]

    @property
    def grp_filter(self) -> str:
        return self.GRP_FILTERS[self.grp_idx]

    def handle_key(self, ch: str) -> bool:
        """Process a single keypress; return False to quit."""
        if ch in ("q", "Q", "\x03"):
            return False
        if ch in ("1", "2", "3", "4"):
            self.tab = int(ch)
            self.scroll = 0
        elif ch in ("j", "DOWN"):
            if self.tab == 2:
                self.scroll += 1
            else:
                self.selected_slot = (self.selected_slot + 1) % 31
        elif ch in ("k", "UP"):
            if self.tab == 2:
                self.scroll = max(0, self.scroll - 1)
            else:
                self.selected_slot = (self.selected_slot - 1) % 31
        elif ch in ("[", "LEFT"):
            self.selected_slot = (self.selected_slot - 1) % 31
        elif ch in ("]", "RIGHT"):
            self.selected_slot = (self.selected_slot + 1) % 31
        elif ch in ("h", "H"):
            self.heat_idx = (self.heat_idx + 1) % len(self.HEAT_MODES)
        elif ch in ("s", "S"):
            self.sort_idx = (self.sort_idx + 1) % len(self.SORT_KEYS)
        elif ch in ("g", "G"):
            self.grp_idx = (self.grp_idx + 1) % len(self.GRP_FILTERS)
            self.scroll = 0
        elif ch == " ":
            self.paused = not self.paused
        return True

    def _dot(self, motors: List[Dict[str, Any]], slot: int) -> str:
        m = motors[slot] if 0 <= slot < len(motors) else None
        col = heat_color(m, self.heat_mode)
        if slot == self.selected_slot:
            return f"{BOLD}{C_CYAN}◉{RST}"
        return f"{col}●{RST}"

    def _render_header(self, snap: Optional[Dict[str, Any]], history: List[Dict[str, Any]], meta: Dict[str, Any], width: int) -> List[str]:
        conn = bool(meta.get("connected"))
        live_tag = f"{BOLD}{C_GREEN}● LIVE {meta.get('hz', 5):g}Hz{RST}" if conn else f"{BOLD}{C_ROSE}● OFFLINE{RST}"
        if self.paused:
            live_tag = f"{BOLD}{C_AMBER}❚❚ PAUSED{RST}"
        mode = (snap.get("mode") if snap else "READ_ONLY") or "READ_ONLY"
        fsm = (history[-1].get("fsm") if history else "READ_ONLY") or "READ_ONLY"
        pk = snap.get("power_keys") if snap else None
        estop = bool(pk and (pk.get("is_estop") or pk.get("is_remote_estop")))
        estop_tag = f"{BOLD}{C_ROSE}E-STOP:TRIP{RST}" if estop else f"{C_GREEN}E-STOP:OK{RST}"
        n_err = len((snap.get("motors_with_errors") if snap else None) or [])
        err_tag = f"{BOLD}{C_ROSE}ERR:{n_err}{RST}" if n_err else f"{C_GREEN}ERR:0{RST}"

        bat_str = f"{C_MUTED}BAT:--%{RST}"
        bat = snap.get("battery") if snap else None
        if bat and bat.get("master_power_pct") is not None:
            pct = float(bat["master_power_pct"])
            bcol = C_ROSE if pct < 20 else (C_AMBER if pct < 35 else C_GREEN)
            bat_str = f"BAT {meter_bar(pct / 100.0, 6, bcol)} {BOLD}{bcol}{pct:.0f}%{RST} {C_TEXT2}{fmt_num(bat.get('master_voltage_v'), 1)}V{RST}"

        cpu_str = f"x86:{fmt_num(snap.get('x86_temp_c') if snap else None, 0)}°C"
        bw_str = f"{meta.get('kbps', 0.0):.1f}KB/s" if meta.get("kbps") else meta.get("source", "local")
        rec_ticks = snap.get("recorded_ticks", 0) if snap else 0

        left = f" {live_tag} {C_BORDER}│{RST} {BOLD}{C_CYAN}TIANGONG 3{RST} {C_MUTED}{mode.upper()}{RST} {C_BORDER}│{RST} {C_TEXT2}FSM:{fsm}{RST} {C_BORDER}│{RST} {estop_tag} {err_tag}"
        right = f"{bat_str} {C_BORDER}│{RST} {C_TEXT2}{cpu_str}{RST} {C_BORDER}│{RST} {C_ROSE}●{RST}{C_TEXT2}{rec_ticks}f{RST} {C_BORDER}│{RST} {C_CYAN}{bw_str}{RST} "
        gap = max(1, width - vis_len(left) - vis_len(right))
        bar = f"{BG_BAR}{pad_ansi(left + (' ' * gap) + right, width)}{RST}"

        out = [bar]
        # Alert ribbon if needed
        alerts: List[str] = []
        crit = False
        if estop:
            alerts.append("E-STOP ACTIVE")
            crit = True
        if n_err > 0:
            alerts.append(f"{n_err} MOTOR FAULT(S)")
            crit = True
        if bat and bat.get("master_power_pct") is not None and float(bat["master_power_pct"]) < 25.0:
            alerts.append(f"LOW MASTER BATTERY: {float(bat['master_power_pct']):.0f}% ({fmt_num(bat.get('master_voltage_v'), 2)}V)")
            if float(bat["master_power_pct"]) < 15.0:
                crit = True
        if history and (history[-1].get("max_mos") or 0) >= 65.0:
            alerts.append(f"HIGH MOS TEMP: {fmt_num(history[-1].get('max_mos'), 1)}°C")
        if not conn and meta.get("err"):
            alerts.append(f"LINK: {meta['err']}")
        if alerts:
            bgc = BG_CRIT if crit else BG_WARN
            fgc = C_ROSE if crit else C_AMBER
            out.append(f"{bgc}{BOLD}{fgc}{pad_ansi(' ⚠  ' + '   ·   '.join(alerts), width)}{RST}")
        return out

    def _render_skeleton_box(self, snap: Dict[str, Any], width: int) -> List[str]:
        m = snap.get("motors") or []
        d = lambda s: self._dot(m, s)
        sel = m[self.selected_slot] if 0 <= self.selected_slot < len(m) else None
        sel_txt = f"#{sel['id']} {sel['name']}" if sel else "--"
        sel_val = f"{fmt_num(sel.get('pos_deg'),1)}° {fmt_num(sel.get('mos_temp_c'),0)}°C" if sel else ""

        lines = [
            f"        {d(29)}─{d(30)}        {C_MUTED}HEAD{RST}",
            f"         │",
            f"    {d(15)}──┬─┴─┬──{d(22)}    {C_MUTED}SHDR{RST}",
            f"   {d(16)}   │ {d(12)} │   {d(23)}",
            f"  {d(17)}    │ {d(13)} │    {d(24)}  {C_MUTED}WAIST{RST}",
            f" {d(18)}     └─{d(14)}─┘     {d(25)} {C_MUTED}ELBOW{RST}",
            f" {d(19)}    {d(0)}───{d(6)}    {d(26)}  {C_MUTED}HIP{RST}",
            f"{d(20)}{d(21)}   {d(1)} {d(2)} {d(8)} {d(7)}   {d(27)}{d(28)} {C_MUTED}WRIST{RST}",
            f"      {d(3)}     {d(9)}       {C_MUTED}KNEE{RST}",
            f"     {d(4)}{d(5)}   {d(10)}{d(11)}      {C_MUTED}ANKLE{RST}",
            f" {C_CYAN}◉{RST} {BOLD}{C_TEXT}{sel_txt}{RST} {C_TEXT2}{sel_val}{RST}",
        ]
        return make_box("BODY 31-DoF", lines, width, right_meta=f"heat:{self.heat_mode.upper()}")

    def _render_attitude_box(self, snap: Dict[str, Any], width: int) -> List[str]:
        inner = max(18, width - 2)
        im = snap.get("imu_status") or {}
        eu = im.get("euler_deg") or [0.0, 0.0, 0.0]
        tilt = im.get("tilt_deg")
        roll, pitch, yaw = eu[0], eu[1], eu[2]
        t_imu = (snap.get("active_topics") or {}).get("/imu/status") or {}

        pa = snap.get("parallel_ankle") or {}
        sd = pa.get("serial_pos_deg") or [None, None, None, None]
        od = snap.get("odometry") or {}
        pos = od.get("pos_xyz") or [None, None, None]

        half_w = max(4, min(9, (inner - 18) // 2))
        lines = [
            f" {C_TEXT2}Tilt{RST}  {BOLD}{C_CYAN}{fmt_num(tilt, 2):>6s}°{RST}   {C_MUTED}Yaw {fmt_num(yaw, 1)}°{RST}",
            f" {C_TEXT2}Roll{RST}  {bipolar_bar(roll or 0, 30, half_w, C_CYAN)} {C_TEXT}{fmt_num(roll, 1):>5s}°{RST}",
            f" {C_TEXT2}Pitch{RST} {bipolar_bar(pitch or 0, 30, half_w, C_GREEN)} {C_TEXT}{fmt_num(pitch, 1):>5s}°{RST}",
            f" {C_BORDER}{'─' * max(4, inner - 2)}{RST}",
            f" {BOLD}{C_TEXT2}Parallel Ankle{RST} {C_MUTED}({pa.get('backend', '--')}){RST}",
            f" {C_CYAN}L{RST} P:{C_TEXT}{fmt_num(sd[0],1):>6s}°{RST} R:{C_TEXT}{fmt_num(sd[1],2):>6s}°",
            f" {C_CYAN}R{RST} P:{C_TEXT}{fmt_num(sd[2],1):>6s}°{RST} R:{C_TEXT}{fmt_num(sd[3],2):>6s}°",
            f" {C_BORDER}{'─' * max(4, inner - 2)}{RST}",
            f" {BOLD}{C_TEXT2}SLAM Pose{RST} {C_MUTED}({od.get('source', '--')}){RST}",
            f" X:{C_TEXT}{fmt_num(pos[0],2):>6s}m{RST} Y:{C_TEXT}{fmt_num(pos[1],2):>6s}m{RST}",
            f" Z:{C_TEXT}{fmt_num(pos[2],2):>6s}m{RST} {C_MUTED}IMU {fmt_num(t_imu.get('hz'),0)}Hz{RST}",
        ]
        return make_box("ATTITUDE & ANKLE", lines, width, right_meta=f"{fmt_num(t_imu.get('age_ms'),1)}ms")

    def _render_osc_box(self, snap: Dict[str, Any], history: List[Dict[str, Any]], width: int) -> List[str]:
        inner = max(24, width - 2)
        motors = snap.get("motors") or []
        m = motors[self.selected_slot] if 0 <= self.selected_slot < len(motors) else None
        sw = max(10, inner - 20)

        pos_s = [p["pos"][self.selected_slot] for p in history if p.get("pos") and len(p["pos"]) > self.selected_slot]
        rpm_s = [p["rpm"][self.selected_slot] for p in history if p.get("rpm") and len(p["rpm"]) > self.selected_slot]
        cur_s = [p["curr"][self.selected_slot] for p in history if p.get("curr") and len(p["curr"]) > self.selected_slot]
        tilt_s = [p.get("tilt") for p in history]
        mos_s = [p.get("max_mos") for p in history]

        hdr = f"#{m['id']} {m['name']} ({m.get('group','')})" if m else f"Slot {self.selected_slot}"
        t_col = heat_color(m, "mos")

        lines = [
            f" {BOLD}{C_CYAN}{hdr}{RST}  {C_TEXT2}Motor:{fmt_num(m.get('temp_c') if m else None,1)}°C  MOS:{t_col}{fmt_num(m.get('mos_temp_c') if m else None,1)}°C{RST}",
            f" {C_CYAN}Pos(r){RST} {C_TEXT}{fmt_num(m.get('pos_rad') if m else None, 3):>7s}{RST} │ {sparkline(pos_s, sw, C_CYAN)}",
            f" {C_VIOLET}RPM   {RST} {C_TEXT}{fmt_num(m.get('rpm') if m else None, 2):>7s}{RST} │ {sparkline(rpm_s, sw, C_VIOLET)}",
            f" {C_PINK}Curr A{RST} {C_TEXT}{fmt_num(m.get('current_a') if m else None, 2):>7s}{RST} │ {sparkline(cur_s, sw, C_PINK)}",
            f" {C_BORDER}{'─' * max(4, inner - 2)}{RST}",
            f" {BOLD}{C_TEXT2}System Trends (6s){RST}",
            f" {C_GREEN}Tilt °{RST} {C_TEXT}{fmt_num(tilt_s[-1] if tilt_s else None, 2):>7s}{RST} │ {sparkline(tilt_s, sw, C_GREEN)}",
            f" {C_AMBER}MaxMOS{RST} {C_TEXT}{fmt_num(mos_s[-1] if mos_s else None, 1):>7s}{RST} │ {sparkline(mos_s, sw, C_AMBER)}",
            f" {C_BORDER}{'─' * max(4, inner - 2)}{RST}",
            f" {C_TEXT2}Angle:{RST} {C_TEXT}{fmt_num(m.get('pos_deg') if m else None, 2)}°{RST}  {C_TEXT2}Vel:{RST} {C_TEXT}{fmt_num(m.get('vel_rad_s') if m else None, 3)} r/s{RST}  {C_TEXT2}Err:{RST} {C_GREEN if not (m and m.get('error')) else C_ROSE}{m.get('error', 0) if m else 0}{RST}",
            f" {C_MUTED}Tip: [j/k] or [[/]] cycles all 31 joints · [h] heatmap mode{RST}",
        ]
        return make_box("JOINT OSCILLOSCOPE", lines, width, right_meta=f"{len(history)} pts")

    def _render_overview_bottom(self, snap: Dict[str, Any], width: int, max_rows: int) -> List[str]:
        motors = snap.get("motors") or []
        if not motors:
            return make_box("MOTOR MATRIX", [" Waiting for /leg/status, /arm/status, /waist/status ..."], width)
        # Left box: Top thermal & current hotspots; Right box: Compact 31-motor group summary + active topics
        left_w = max(44, int(width * 0.56))
        right_w = max(30, width - left_w - 1)

        by_mos = sorted(enumerate(motors), key=lambda kv: float(kv[1].get("mos_temp_c") or 0.0), reverse=True)
        n_show = max(4, min(10, max_rows - 3))
        l_lines = [
            f" {C_MUTED}{'ID':>3s} {'Joint':15s} {'Pos(°)':>7s} {'RPM':>6s} {'Curr(A)':>7s} {'MOS':>5s}  {'Load'}{RST}"
        ]
        for idx, m in by_mos[:n_show]:
            tcol = heat_color(m, "mos")
            ccol = heat_color(m, "curr")
            cur_bar = meter_bar(abs(float(m.get("current_a") or 0.0)) / 20.0, 8, ccol)
            mark = f"{C_CYAN}▸{RST}" if idx == self.selected_slot else " "
            row = (
                f"{mark}{C_CYAN}{m['id']:3d}{RST} {C_TEXT}{m['name'][:15]:15s}{RST} "
                f"{fmt_num(m.get('pos_deg'),1):>7s} {fmt_num(m.get('rpm'),1):>6s} "
                f"{ccol}{fmt_num(m.get('current_a'),2):>7s}{RST} {tcol}{fmt_num(m.get('mos_temp_c'),0):>4s}°{RST}  {cur_bar}"
            )
            l_lines.append(row)

        # Right box: Group thermal/load summary + key topics
        groups = [
            ("Legs (12)", [m for m in motors if "leg" in (m.get("group") or "")]),
            ("Waist (3)", [m for m in motors if (m.get("group") or "") == "waist"]),
            ("Arms (14)", [m for m in motors if "arm" in (m.get("group") or "")]),
            ("Head (2)", [m for m in motors if (m.get("group") or "") == "head"]),
        ]
        r_lines = [f" {C_MUTED}{'Group':10s} {'MaxMOS':>7s} {'MaxA':>6s} {'MaxRPM':>7s} {'Err':>3s}{RST}"]
        for gname, gm in groups:
            if not gm:
                continue
            max_mos = max(float(x.get("mos_temp_c") or 0.0) for x in gm)
            max_a = max(abs(float(x.get("current_a") or 0.0)) for x in gm)
            max_r = max(abs(float(x.get("rpm") or 0.0)) for x in gm)
            errs = sum(1 for x in gm if x.get("error"))
            tc = C_ROSE if max_mos >= 70 else (C_AMBER if max_mos >= 52 else C_GREEN)
            ec = C_ROSE if errs else C_GREEN
            r_lines.append(f" {C_TEXT}{gname:10s}{RST} {tc}{max_mos:6.1f}°{RST} {C_VIOLET}{max_a:5.1f}A{RST} {C_CYAN}{max_r:7.1f}{RST} {ec}{errs:3d}{RST}")

        r_lines.append(f" {C_BORDER}{'─' * max(4, right_w - 4)}{RST}")
        topics = snap.get("active_topics") or {}
        r_lines.append(f" {BOLD}{C_TEXT2}Key ROS 2 Topics{RST} {C_MUTED}({len(topics)}/{snap.get('total_discovered_topics', 0)}){RST}")
        for tp in ("/imu/status", "/leg/status", "/arm/status", "/hric/loc/pose", "/battery/status"):
            st = topics.get(tp)
            if not st:
                continue
            h = st.get("health", "ok")
            hc = C_GREEN if h == "ok" else (C_AMBER if h == "warn" else C_ROSE)
            r_lines.append(f" {C_TEXT2}{tp[:17]:17s}{RST} {C_CYAN}{fmt_num(st.get('hz'),0):>4s}Hz{RST} {hc}{fmt_num(st.get('age_ms'),1):>6s}ms{RST}")

        # Equalize box heights
        th = max(len(l_lines), len(r_lines))
        while len(l_lines) < th:
            l_lines.append("")
        while len(r_lines) < th:
            r_lines.append("")
        return hstack([
            make_box("TOP HOTTEST MOTORS", l_lines, left_w, right_meta="by MOS°C"),
            make_box("GROUP HEALTH & ROS 2", r_lines, right_w),
        ])

    def _render_motors_tab(self, snap: Dict[str, Any], width: int, max_rows: int) -> List[str]:
        motors = [(idx, m) for idx, m in enumerate(snap.get("motors") or [])]
        gf = self.grp_filter
        if gf == "leg":
            motors = [(i, m) for i, m in motors if "leg" in (m.get("group") or "")]
        elif gf == "waist":
            motors = [(i, m) for i, m in motors if (m.get("group") or "") == "waist"]
        elif gf == "arm":
            motors = [(i, m) for i, m in motors if "arm" in (m.get("group") or "")]
        elif gf == "head":
            motors = [(i, m) for i, m in motors if (m.get("group") or "") == "head"]

        sk = self.sort_key
        rev = sk != "id"
        motors.sort(key=lambda kv: abs(float(kv[1].get(sk) or 0.0)) if sk in ("current_a", "rpm") else float(kv[1].get(sk) or 0.0), reverse=rev)

        vis_rows = max(6, max_rows - 4)
        self.scroll = max(0, min(self.scroll, max(0, len(motors) - vis_rows)))
        sliced = motors[self.scroll : self.scroll + vis_rows]

        lines = [
            f" {C_MUTED}{'ID':>4s}  {'Joint':17s} {'Group':10s} {'Pos(rad)':>9s} {'Pos(°)':>8s} {'Vel(r/s)':>8s} {'RPM':>8s} {'Curr(A)':>8s} {'Motor':>6s} {'MOS':>6s} {'Err':>4s}{RST}"
        ]
        for idx, m in sliced:
            tcol = heat_color(m, "mos")
            ccol = heat_color(m, "curr")
            ecol = C_ROSE if m.get("error") else C_GREEN
            row_bg = BG_SEL if idx == self.selected_slot else ""
            mark = f"{C_CYAN}▸{RST}" if idx == self.selected_slot else " "
            line = (
                f"{row_bg}{mark}{C_CYAN}#{m['id']:<3d}{RST}{row_bg} {C_TEXT}{m['name'][:17]:17s}{RST}{row_bg} "
                f"{C_MUTED}{(m.get('group') or '')[:10]:10s}{RST}{row_bg} "
                f"{fmt_num(m.get('pos_rad'),4):>9s} {fmt_num(m.get('pos_deg'),2):>7s}° "
                f"{fmt_num(m.get('vel_rad_s'),3):>8s} {C_CYAN}{fmt_num(m.get('rpm'),2):>8s}{RST}{row_bg} "
                f"{ccol}{fmt_num(m.get('current_a'),2):>8s}{RST}{row_bg} "
                f"{tcol}{fmt_num(m.get('temp_c'),1):>5s}° {fmt_num(m.get('mos_temp_c'),1):>5s}°{RST}{row_bg} "
                f"{ecol}{int(m.get('error') or 0):4d}{RST}"
            )
            lines.append(line)
        meta = f"grp:{gf.upper()} · sort:{sk} · {self.scroll + 1}-{self.scroll + len(sliced)}/{len(motors)}"
        return make_box("ALL 31 MOTORS (LIVE)", lines, width, right_meta=meta)

    def _render_sync_tab(self, snap: Dict[str, Any], width: int, max_rows: int) -> List[str]:
        topics = snap.get("active_topics") or {}
        keys = sorted(topics.keys())
        vis_rows = max(6, max_rows - 4)
        lines = [
            f" {C_MUTED}{'Topic':30s} {'Rate':>9s} {'Period':>9s} {'Age':>9s} {'Health':>8s} {'ΔClock':>10s} {'QoS':>12s} {'Count':>8s}{RST}"
        ]
        for k in keys[:vis_rows]:
            t = topics[k]
            h = t.get("health", "ok")
            hc = C_GREEN if h == "ok" else (C_AMBER if h == "warn" else C_ROSE)
            off = t.get("clock_offset_ms")
            if off is None:
                off_s = f"{C_MUTED}{'--':>10s}{RST}"
            elif abs(float(off)) > 200.0:
                off_s = f"{C_AMBER}{float(off)/1000.0:+8.2f} s{RST}"
            else:
                off_s = f"{C_GREEN}{float(off):+7.1f} ms{RST}"
            lines.append(
                f" {C_TEXT}{k[:30]:30s}{RST} {C_CYAN}{fmt_num(t.get('hz'),1):>6s} Hz{RST} "
                f"{C_MUTED}{fmt_num(t.get('period_ms'),1):>6s} ms{RST} "
                f"{fmt_num(t.get('age_ms'),2):>6s} ms "
                f"{hc}{h.upper():>8s}{RST} {off_s} "
                f"{C_MUTED}{(t.get('qos') or '')[:12]:>12s}{RST} {int(t.get('count') or 0):8d}"
            )
        return make_box("ROS 2 SYNC, PERIOD-NORMALIZED HEALTH & CLOCK SKEW", lines, width, right_meta=f"{len(keys)}/{snap.get('total_discovered_topics', 0)} active")

    def _render_power_tab(self, snap: Dict[str, Any], width: int, max_rows: int) -> List[str]:
        left_w = max(44, width // 2)
        right_w = max(36, width - left_w - 1)

        bat = snap.get("battery") or {}
        pb = snap.get("power_board") or {}
        pk = snap.get("power_keys") or {}
        mp = float(bat.get("master_power_pct") or 0.0)
        ap = float(bat.get("little_power_pct") or 0.0)
        mc = C_ROSE if mp < 20 else (C_AMBER if mp < 35 else C_GREEN)

        l_lines = [
            f" {BOLD}{C_TEXT}Master Battery{RST}  {meter_bar(mp/100.0, 16, mc)} {BOLD}{mc}{mp:3.0f}%{RST}",
            f"   {C_TEXT2}Volt:{RST} {C_TEXT}{fmt_num(bat.get('master_voltage_v'),2)}V{RST}   {C_TEXT2}Curr:{RST} {C_TEXT}{fmt_num(bat.get('master_current_a'),2)}A{RST}   {C_TEXT2}PCB:{RST} {C_TEXT}{fmt_num(bat.get('master_pcb_temp_c'),1)}°C{RST}",
            f" {BOLD}{C_TEXT}Aux Battery   {RST}  {meter_bar(ap/100.0, 16, C_CYAN)} {BOLD}{C_CYAN}{ap:3.0f}%{RST}",
            f"   {C_TEXT2}Volt:{RST} {C_TEXT}{fmt_num(bat.get('little_voltage_v'),2)}V{RST}   {C_TEXT2}Bus:{RST} {C_TEXT}{fmt_num(pb.get('bus_volt_v'),2)}V{RST}   {C_MUTED}FW:{pb.get('sw_version','--')}{RST}",
            "",
            f" {BOLD}{C_TEXT2}Safety Interlocks{RST}",
        ]
        if pk:
            ils = [
                ("PWR", "ON" if pk.get("is_power_on") else "OFF", bool(pk.get("is_power_on"))),
                ("HW-ESTOP", "TRIP" if pk.get("is_estop") else "OK", not pk.get("is_estop")),
                ("RF-ESTOP", "TRIP" if pk.get("is_remote_estop") else "OK", not pk.get("is_remote_estop")),
                ("BAT-LOCK", "OPEN" if pk.get("is_battery_unlock") else "LOCK", not pk.get("is_battery_unlock")),
            ]
            l_lines.append("  " + "  ".join(f"{C_MUTED}{k}:{RST}{BOLD}{C_GREEN if ok else C_ROSE}{v}{RST}" for k, v, ok in ils))
        else:
            l_lines.append(f"  {C_MUTED}Waiting for /power/keys/status...{RST}")

        # 6 power board branches
        l_lines.append("")
        l_lines.append(f" {BOLD}{C_TEXT2}Power Board 6-Branch Bus{RST}")
        bv = pb.get("branch_volts_v") or {}
        bc = pb.get("branch_currs_a") or {}
        bm = pb.get("mos_temps_c") or {}
        for label, key in (("Leg A", "leg_a"), ("Leg B", "leg_b"), ("Arm A", "arm_a"), ("Arm B", "arm_b"), ("Waist", "waist"), ("Head ", "head")):
            v = pb.get("bus_volt_v") if key == "head" else bv.get(key)
            c = bc.get(key)
            t = bm.get(key)
            l_lines.append(
                f"  {C_TEXT}{label}{RST}  {C_CYAN}{fmt_num(v,2):>6s}V{RST}  {C_VIOLET}{fmt_num(c,2):>6s}A{RST}  "
                f"{meter_bar(abs(float(c or 0))/15.0, 10, C_VIOLET)}  MOS:{fmt_num(t,1):>4s}°C"
            )

        # Right box: SBUS Remote
        sb = snap.get("sbus") or {}
        st = sb.get("sticks") or [0.0, 0.0, 0.0, 0.0]
        btns = sb.get("buttons") or {}
        sb_stat = (snap.get("active_topics") or {}).get("/sbus_data/event") or {}
        hw = max(5, min(10, (right_w - 22) // 2))
        r_lines = [
            f" {C_TEXT2}L-Stick X{RST} {bipolar_bar(st[0], 1.0, hw, C_CYAN)} {fmt_num(st[0],2):>5s}",
            f" {C_TEXT2}L-Stick Y{RST} {bipolar_bar(st[1], 1.0, hw, C_CYAN)} {fmt_num(st[1],2):>5s}",
            f" {C_TEXT2}R-Stick X{RST} {bipolar_bar(st[2], 1.0, hw, C_VIOLET)} {fmt_num(st[2],2):>5s}",
            f" {C_TEXT2}R-Stick Y{RST} {bipolar_bar(st[3], 1.0, hw, C_VIOLET)} {fmt_num(st[3],2):>5s}",
            "",
            f" {BOLD}{C_TEXT2}Switches (A-H){RST}",
            "  " + "  ".join(f"{C_MUTED}{k.upper()}:{RST}{BOLD}{C_CYAN}{btns.get(k, 0)}{RST}" for k in "abcd"),
            "  " + "  ".join(f"{C_MUTED}{k.upper()}:{RST}{BOLD}{C_CYAN}{btns.get(k, 0)}{RST}" for k in "efgh"),
        ]
        th = max(len(l_lines), len(r_lines))
        while len(l_lines) < th:
            l_lines.append("")
        while len(r_lines) < th:
            r_lines.append("")
        return hstack([
            make_box("POWER, INTERLOCKS & BUS", l_lines, left_w),
            make_box("SBUS REMOTE", r_lines, right_w, right_meta=f"{fmt_num(sb_stat.get('hz'),1)}Hz"),
        ])

    def _render_footer(self, width: int) -> str:
        tabs = [
            (1, "Cockpit"),
            (2, "31 Motors"),
            (3, "Sync/ROS"),
            (4, "Power/SBUS"),
        ]
        t_parts = []
        for idx, name in tabs:
            if idx == self.tab:
                t_parts.append(f"{BG_SEL}{BOLD}{C_CYAN}[{idx}:{name}]{RST}{BG_BAR}")
            else:
                t_parts.append(f"{C_MUTED}[{idx}:{name}]{RST}{BG_BAR}")
        keys = f" {C_MUTED}[j/k]Joint  [h]Heat:{self.heat_mode.upper()}  [s]Sort:{self.sort_key}  [g]Grp:{self.grp_filter.upper()}  [Space]Pause  [q]Quit{RST}"
        line = f" {' '.join(t_parts)} {C_BORDER}│{RST}{keys}"
        return f"{BG_BAR}{pad_ansi(line, width)}{RST}"

    def render(
        self,
        snap: Optional[Dict[str, Any]],
        history: List[Dict[str, Any]],
        meta: Dict[str, Any],
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> str:
        ts = shutil.get_terminal_size((132, 36))
        w = max(84, int(width or ts.columns))
        h = max(24, int(height or ts.lines))

        out: List[str] = []
        out.extend(self._render_header(snap, history, meta, w))

        if snap is None:
            wait_box = make_box(
                "CONNECTING",
                [
                    "",
                    f"  {C_CYAN}Waiting for live telemetry from {meta.get('source', 'local recorder')}...{RST}",
                    f"  {C_MUTED}{meta.get('err') or 'Establishing HTTP/SSE connection (strictly READ-ONLY)'}{RST}",
                    "",
                ],
                w,
            )
            out.extend(wait_box)
        else:
            avail_h = max(12, h - len(out) - 1)
            if self.tab == 1:
                c1 = 29
                c2 = 34 if w >= 116 else 28
                c3 = max(28, w - c1 - c2 - 2)
                top_row = hstack([
                    self._render_skeleton_box(snap, c1),
                    self._render_attitude_box(snap, c2),
                    self._render_osc_box(snap, history, c3),
                ])
                out.extend(top_row)
                rem_h = max(6, avail_h - len(top_row))
                out.extend(self._render_overview_bottom(snap, w, rem_h))
            elif self.tab == 2:
                out.extend(self._render_motors_tab(snap, w, avail_h))
            elif self.tab == 3:
                out.extend(self._render_sync_tab(snap, w, avail_h))
            elif self.tab == 4:
                out.extend(self._render_power_tab(snap, w, avail_h))

        # Pad to bottom so footer anchors cleanly at last row
        while len(out) < h - 1:
            out.append("")
        out = out[: h - 1]
        out.append(self._render_footer(w))
        return "\n".join(line + "\x1b[K" for line in out)


# ---------------------------------------------------------------------------
# Interactive Terminal Loop (Alt-Screen, Raw Stdin, Clean Restore)
# ---------------------------------------------------------------------------

def _read_key_nonblocking(fd: int) -> Optional[str]:
    r, _, _ = select.select([fd], [], [], 0.0)
    if not r:
        return None
    b = os.read(fd, 1)
    if not b:
        return None
    if b == b"\x1b":
        # Check for arrow key escape sequence
        r2, _, _ = select.select([fd], [], [], 0.015)
        if r2:
            seq = os.read(fd, 2)
            if seq == b"[A":
                return "UP"
            if seq == b"[B":
                return "DOWN"
            if seq == b"[C":
                return "RIGHT"
            if seq == b"[D":
                return "LEFT"
        return "\x1b"
    return b.decode("utf-8", errors="ignore")


def run_tui_loop(
    data_provider: Callable[[], Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]],
    *,
    refresh_hz: float = 5.0,
    initial_tab: int = 1,
    once: bool = False,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> int:
    """Run the interactive ANSI TUI loop (or print a single frame if `once=True`)."""
    renderer = TelemetryTUIRenderer()
    renderer.tab = max(1, min(4, int(initial_tab)))

    if once:
        snap, hist, meta = data_provider()
        sys.stdout.write(renderer.render(snap, hist, meta, width=width, height=height) + "\n")
        sys.stdout.flush()
        return 0

    is_tty = sys.stdin.isatty() and sys.stdout.isatty()
    old_termios = None
    fd = sys.stdin.fileno() if is_tty else -1

    stop_flag = False
    def _on_sig(_sig: int, _frm: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    prev_sigint = signal.signal(signal.SIGINT, _on_sig)
    prev_sigterm = signal.signal(signal.SIGTERM, _on_sig)

    try:
        if is_tty:
            import termios
            import tty
            old_termios = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
            sys.stdout.flush()

        dt = 1.0 / max(1.0, float(refresh_hz))
        last_draw = 0.0
        cached: Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]] = (None, [], {})

        while not stop_flag:
            key_hit = False
            if is_tty:
                while True:
                    k = _read_key_nonblocking(fd)
                    if k is None:
                        break
                    if not renderer.handle_key(k):
                        stop_flag = True
                        break
                    key_hit = True
                if stop_flag:
                    break

            now = time.monotonic()
            if key_hit or (now - last_draw >= dt):
                if not renderer.paused or cached[0] is None:
                    cached = data_provider()
                frame = renderer.render(cached[0], cached[1], cached[2], width=width, height=height)
                if is_tty:
                    sys.stdout.write("\x1b[H" + frame + "\x1b[J")
                else:
                    sys.stdout.write("\x1b[2J\x1b[H" + frame + "\n")
                sys.stdout.flush()
                last_draw = now
            time.sleep(0.02)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if is_tty:
            if old_termios is not None:
                import termios
                termios.tcsetattr(fd, termios.TCSADRAIN, old_termios)
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
    return 0
