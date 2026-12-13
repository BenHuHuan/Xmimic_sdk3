"""Zero-dependency Claude-Code-inspired Dark High-Contrast Terminal TUI for Tiangong 3 (Xmimic_sdk3).

Design language:
  - Warm-charcoal dark base with crisp high-contrast ivory typography & terracotta (`#e07a5f`) accents.
  - MuJoCo-style articulated capsule-sphere 31-DoF mannequin (pure circles/capsules, zero stick-figure lines).
  - High-resolution Unicode Braille (2x4 sub-pixel) multi-trace coordinate plotter with
    explicit Y-axis numeric ticks on the left and X-axis real timestamps along the bottom.
  - Clean airy Claude-Code-style framing (`╭─╮` header banner + `❯` section cues + prompt footer)
    with ZERO information loss across all 4 tabs:
      1:Cockpit  2:31 Motors  3:Sync/ROS  4:Power/SBUS

SAFETY GUARANTEE:
  Strictly READ-ONLY visualization (HTTP GET / SSE client or local recorder reader).
  Python 3.9+ stdlib only — zero external deps, works over SSH or Wi-Fi.
"""

from __future__ import annotations

import datetime as _dt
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
# Claude-Code Dark High-Contrast TrueColor Palette + Width Helpers
# ---------------------------------------------------------------------------

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

RST = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"


def fg(r: int, g: int, b: int) -> str:
    return f"\x1b[38;2;{r};{g};{b}m"


def bg(r: int, g: int, b: int) -> str:
    return f"\x1b[48;2;{r};{g};{b}m"


# Warm-charcoal dark high-contrast palette (Claude Code inspired)
C_TEXT = fg(246, 245, 240)       # Crisp warm ivory primary
C_TEXT2 = fg(188, 185, 178)      # High-contrast warm stone secondary
C_MUTED = fg(118, 116, 110)      # Calm dim metadata / ticks
C_RULE = fg(56, 58, 64)          # Subtle charcoal hairlines
C_AXIS = fg(108, 108, 104)       # Crisp coordinate axis spine

C_CLAY = fg(224, 122, 95)        # Signature warm terracotta accent
C_CLAY_HI = fg(242, 152, 124)    # Bright terracotta highlight
C_ICE = fg(244, 243, 238)        # Trace 1: Warm ivory
C_SKY = fg(125, 211, 252)        # Trace 2: Crisp sky
C_MINT = fg(110, 231, 183)       # Trace 3 / OK: Fresh sage mint
C_HONEY = fg(251, 191, 36)       # Trace 4 / Warn: Warm honey
C_LAV = fg(196, 181, 253)        # Trace 5: Soft lavender
C_ERR = fg(248, 113, 113)        # Critical / Fault / E-STOP

# Compatibility aliases
C_BORDER = C_RULE
C_CYAN = C_SKY
C_CORAL = C_CLAY
C_AMBER = C_HONEY
C_VIOLET = C_LAV
C_ROSE = C_ERR
C_GREEN = C_MINT
C_BLUE = C_SKY
C_PINK = C_CLAY

BG_CANVAS = bg(17, 18, 20)
BG_BAR = bg(24, 25, 29)
BG_SEL = bg(44, 34, 31)          # Subtle warm terracotta-tinted selection
BG_WARN = bg(58, 40, 14)
BG_CRIT = bg(68, 20, 24)

_BRAILLE_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def char_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def vis_len(s: str) -> int:
    return sum(char_width(c) for c in strip_ansi(s))


def clip_ansi(s: str, max_w: int) -> str:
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


def fmt_axis_val(v: float) -> str:
    av = abs(v)
    if av >= 100.0:
        return f"{v:.0f}"
    if av >= 10.0:
        return f"{v:.1f}"
    return f"{v:.2f}"


def fmt_timestamp(t_rel: Optional[float], start_epoch: Optional[float]) -> str:
    if t_rel is None or not math.isfinite(float(t_rel)):
        return "--:--"
    if start_epoch is not None:
        try:
            return _dt.datetime.fromtimestamp(start_epoch + float(t_rel)).strftime("%H:%M:%S")
        except Exception:
            pass
    return f"{float(t_rel):.1f}s"


def _parse_start_epoch(snap: Optional[Dict[str, Any]]) -> Optional[float]:
    if not snap:
        return None
    raw = snap.get("start_iso")
    if not raw or not isinstance(raw, str):
        return None
    try:
        return _dt.datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def meter_bar(frac: float, width: int, color: str) -> str:
    frac = max(0.0, min(1.0, float(frac)))
    filled = int(round(frac * width))
    empty = max(0, width - filled)
    return f"{color}{'━' * filled}{C_RULE}{'─' * empty}{RST}"


def bipolar_bar(val: float, limit: float, half_w: int, color: str) -> str:
    f = max(-1.0, min(1.0, float(val) / max(1e-6, limit)))
    total = half_w * 2 + 1
    pos = int(round((f + 1.0) * 0.5 * (total - 1)))
    chars = []
    for idx in range(total):
        if idx == pos:
            chars.append(f"{BOLD}{color}●{RST}")
        elif idx == half_w:
            chars.append(f"{C_MUTED}│{RST}")
        else:
            chars.append(f"{C_RULE}·{RST}")
    return "".join(chars)


def make_claude_section(title: str, lines: List[str], width: int, right_meta: str = "") -> List[str]:
    """Claude-Code-style open section: terracotta prompt glyph `❯`, crisp title, quiet rule."""
    t_str = f"{C_CLAY}❯{RST} {BOLD}{C_TEXT}{title}{RST}"
    r_str = f" {C_MUTED}{right_meta}{RST}" if right_meta else ""
    rem = max(1, width - vis_len(t_str) - vis_len(r_str) - 1)
    top = pad_ansi(f"{t_str} {C_RULE}{'─' * rem}{RST}{r_str}", width)
    body = [pad_ansi(ln, width) for ln in lines]
    return [top] + body


def hstack_open(cols: List[List[str]], widths: List[int], gap: int = 3) -> List[str]:
    """Join columns cleanly with airy negative space (no harsh box walls)."""
    if not cols:
        return []
    h = max(len(c) for c in cols)
    sep = " " * gap
    out: List[str] = []
    for r in range(h):
        parts = [pad_ansi(c[r] if r < len(c) else "", w) for c, w in zip(cols, widths)]
        out.append(sep.join(parts))
    return out


def render_braille_chart(
    series_list: List[Dict[str, Any]],
    times: Sequence[Optional[float]],
    width: int,
    height: int,
    *,
    normalize: bool = True,
    unit: str = "",
    start_epoch: Optional[float] = None,
    use_braille: bool = True,
) -> List[str]:
    """Render a multi-series 2x4 Unicode Braille coordinate chart (Y-left values, X-bottom timestamps)."""
    height = max(5, int(height))
    plot_rows = max(3, height - 2)
    y_lbl_w = 7
    plot_cols = max(12, width - y_lbl_w - 2)
    px_w = plot_cols * 2
    px_h = plot_rows * 4

    prepared = []
    gmin = float("inf")
    gmax = float("-inf")
    for s in series_list:
        vals = s.get("vals") or []
        clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        if clean:
            lo, hi = min(clean), max(clean)
            if abs(hi - lo) < 1e-4:
                lo -= 0.5
                hi += 0.5
            else:
                pad = (hi - lo) * 0.10
                lo -= pad
                hi += pad
            gmin = min(gmin, lo)
            gmax = max(gmax, hi)
        else:
            lo, hi = -1.0, 1.0
        prepared.append({**s, "lo": lo, "hi": hi, "has_data": bool(clean)})

    if not math.isfinite(gmin) or not math.isfinite(gmax):
        gmin, gmax = -1.0, 1.0

    bits = [[0] * plot_cols for _ in range(plot_rows)]
    colors: List[List[str]] = [[""] * plot_cols for _ in range(plot_rows)]

    def _set_px(px: int, py: int, col: str) -> None:
        if 0 <= px < px_w and 0 <= py < px_h:
            cx, rx = px // 2, px % 2
            cy, ry = py // 4, py % 4
            bits[cy][cx] |= _BRAILLE_BITS[ry][rx]
            colors[cy][cx] = col

    def _draw_line(x0: int, y0: int, x1: int, y1: int, col: str) -> None:
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        while True:
            _set_px(x0, y0, col)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    for s in reversed(prepared):
        vals = s.get("vals") or []
        n = len(vals)
        if n == 0 or not s["has_data"]:
            continue
        lo = s["lo"] if normalize else gmin
        hi = s["hi"] if normalize else gmax
        span = max(1e-6, hi - lo)
        col = s["color"]
        prev: Optional[Tuple[int, int]] = None
        for i, raw_v in enumerate(vals):
            if raw_v is None or not math.isfinite(float(raw_v)):
                prev = None
                continue
            fv = float(raw_v)
            px = int(round((i / max(1, n - 1)) * (px_w - 1))) if n > 1 else (px_w - 1)
            norm = max(0.0, min(1.0, (fv - lo) / span))
            py = int(round((1.0 - norm) * (px_h - 1)))
            if prev is not None:
                _draw_line(prev[0], prev[1], px, py, col)
            else:
                _set_px(px, py, col)
            prev = (px, py)

    mid_row = plot_rows // 2
    zero_row: Optional[int] = None
    if (not normalize) and gmin < 0.0 < gmax:
        z_frac = 1.0 - (0.0 - gmin) / (gmax - gmin)
        zero_row = max(0, min(plot_rows - 1, int(round(z_frac * (plot_rows - 1)))))

    out: List[str] = []
    for r in range(plot_rows):
        if r == 0:
            yl = "100%" if normalize else (fmt_axis_val(gmax) + (unit if len(unit) <= 2 else ""))
        elif r == mid_row:
            yl = "50%" if normalize else fmt_axis_val(0.5 * (gmax + gmin))
        elif r == plot_rows - 1:
            yl = "0%" if normalize else fmt_axis_val(gmin)
        else:
            yl = ""
        y_txt = f"{C_MUTED}{yl:>{y_lbl_w}s}{RST}"
        tick = "┤" if r in (0, mid_row, plot_rows - 1) else "│"

        row_chars: List[str] = []
        last_col = ""
        for c in range(plot_cols):
            b = bits[r][c]
            if b:
                cc = colors[r][c]
                ch = chr(0x2800 + b) if use_braille else ("•" if (b & 0x36) else ("·" if (b & 0x09) else "."))
                if cc != last_col:
                    row_chars.append(cc)
                    last_col = cc
                row_chars.append(ch)
            else:
                if zero_row is not None and r == zero_row:
                    bg_ch = "┈"
                    bg_col = C_AXIS
                elif r == mid_row:
                    bg_ch = "·" if (c % 3 == 0) else " "
                    bg_col = C_RULE
                else:
                    bg_ch = " "
                    bg_col = ""
                if bg_col != last_col:
                    row_chars.append(bg_col if bg_col else RST)
                    last_col = bg_col
                row_chars.append(bg_ch)
        if last_col:
            row_chars.append(RST)
        out.append(pad_ansi(f"{y_txt} {C_AXIS}{tick}{RST}{''.join(row_chars)}", width))

    mid_x = plot_cols // 2
    axis_chars = ["─"] * plot_cols
    axis_chars[0] = "┴"
    if 0 < mid_x < plot_cols - 1:
        axis_chars[mid_x] = "┴"
    if plot_cols > 1:
        axis_chars[-1] = "┴"
    u_tag = ("%NORM" if normalize else (unit or "VAL"))[:y_lbl_w]
    out.append(pad_ansi(f"{C_MUTED}{u_tag:>{y_lbl_w}s}{RST} {C_AXIS}└{''.join(axis_chars)}{RST}", width))

    valid_t = [float(t) for t in times if t is not None and math.isfinite(float(t))]
    if valid_t:
        t0, tm, t1 = valid_t[0], valid_t[len(valid_t) // 2], valid_t[-1]
        l_lbl = fmt_timestamp(t0, start_epoch)
        m_lbl = fmt_timestamp(tm, start_epoch)
        r_lbl = fmt_timestamp(t1, start_epoch)
        x_meta = f"Δ{max(0.0, t1 - t0):.1f}s"
    else:
        l_lbl, m_lbl, r_lbl, x_meta = "t=0.0s", "--", "now", "TIME"

    lbl_buf = [" "] * plot_cols

    def _put(pos: int, txt: str) -> None:
        for i, ch in enumerate(txt):
            idx = pos + i
            if 0 <= idx < plot_cols:
                lbl_buf[idx] = ch

    _put(0, l_lbl)
    if plot_cols >= len(l_lbl) + len(m_lbl) + len(r_lbl) + 4:
        _put(max(len(l_lbl) + 1, mid_x - len(m_lbl) // 2), m_lbl)
    _put(max(0, plot_cols - len(r_lbl)), r_lbl)
    out.append(pad_ansi(f"{C_MUTED}{x_meta:>{y_lbl_w}s}  {''.join(lbl_buf)}{RST}", width))
    return out


def heat_color(m: Optional[Dict[str, Any]], mode: str) -> str:
    if not m:
        return C_RULE
    if m.get("error"):
        return C_ERR
    if mode == "mos":
        t = m.get("mos_temp_c")
        if t is None or not math.isfinite(float(t)):
            t = m.get("temp_c") or 25.0
        t = float(t)
        if t >= 70:
            return C_ERR
        if t >= 52:
            return C_HONEY
        if t >= 38:
            return C_SKY
        return C_MINT
    if mode == "curr":
        c = abs(float(m.get("current_a") or 0.0))
        if c >= 15:
            return C_ERR
        if c >= 6:
            return C_HONEY
        if c >= 1.5:
            return C_CLAY
        return C_SKY
    r = abs(float(m.get("rpm") or 0.0))
    if r >= 40:
        return C_ERR
    if r >= 15:
        return C_HONEY
    if r >= 2:
        return C_SKY
    return C_MINT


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
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def fetch_snapshot_once(self, timeout: float = 4.0) -> Optional[Dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.base_url}/api/snapshot",
            headers={"Accept-Encoding": "gzip", "User-Agent": "Xmimic-TUI/3.0"},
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
                    headers={"Accept": "text/event-stream", "User-Agent": "Xmimic-TUI/3.0"},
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
# Claude-Code Dark High-Contrast Frame Renderer
# ---------------------------------------------------------------------------

class TelemetryTUIRenderer:
    """Renders a Claude-Code-inspired dark high-contrast frame with MuJoCo capsule mannequin."""

    HEAT_MODES = ("mos", "curr", "rpm")
    SORT_KEYS = ("id", "mos_temp_c", "current_a", "rpm")
    GRP_FILTERS = ("all", "leg", "waist", "arm", "head")
    CHART_PRESETS = ("JOINT+BODY", "ATTITUDE", "ANKLES", "LOAD+SYNC")

    def __init__(self) -> None:
        self.tab = 1
        self.selected_slot = 3  # #54 l_knee
        self.heat_idx = 0
        self.sort_idx = 0
        self.grp_idx = 0
        self.chart_idx = 0
        self.norm_chart = True
        self.use_braille = True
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

    @property
    def chart_preset(self) -> str:
        return self.CHART_PRESETS[self.chart_idx]

    def handle_key(self, ch: str) -> bool:
        if ch in ("q", "Q", "\x03"):
            return False
        if ch in ("1", "2", "3", "4"):
            self.tab = int(ch)
            self.scroll = 0
        elif ch in ("c", "C", "\t"):
            self.chart_idx = (self.chart_idx + 1) % len(self.CHART_PRESETS)
        elif ch in ("n", "N"):
            self.norm_chart = not self.norm_chart
        elif ch in ("b", "B"):
            self.use_braille = not self.use_braille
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

    def _joint_node(self, motors: List[Dict[str, Any]], slots: Tuple[int, ...]) -> str:
        """Render a single clean anatomical skeleton node aggregating its 1-3 motor DoFs."""
        if self.selected_slot in slots:
            return f"{BOLD}{C_CLAY_HI}◎{RST}"
        valid = [motors[i] for i in slots if 0 <= i < len(motors)]
        if not valid:
            return f"{C_RULE}●{RST}"
        # Pick worst/most-active motor in this joint hub for lossless fault/heat visibility
        def _score(m: Dict[str, Any]) -> Tuple[int, float]:
            err = 1 if m.get("error") else 0
            if self.heat_mode == "mos":
                return (err, float(m.get("mos_temp_c") or m.get("temp_c") or 0.0))
            if self.heat_mode == "curr":
                return (err, abs(float(m.get("current_a") or 0.0)))
            return (err, abs(float(m.get("rpm") or 0.0)))
        worst = max(valid, key=_score)
        return f"{heat_color(worst, self.heat_mode)}●{RST}"

    def _render_header(self, snap: Optional[Dict[str, Any]], history: List[Dict[str, Any]], meta: Dict[str, Any], width: int) -> List[str]:
        """Claude-Code signature compact rounded top banner card."""
        conn = bool(meta.get("connected"))
        live_tag = f"{C_MINT}●{RST} {C_TEXT}live {meta.get('hz', 5):g}Hz{RST}" if conn else f"{C_ERR}● offline{RST}"
        if self.paused:
            live_tag = f"{C_HONEY}❚❚ paused{RST}"
        mode = (snap.get("mode") if snap else "readonly") or "readonly"
        fsm = (history[-1].get("fsm") if history else "READ_ONLY") or "READ_ONLY"
        pk = snap.get("power_keys") if snap else None
        estop = bool(pk and (pk.get("is_estop") or pk.get("is_remote_estop")))
        estop_tag = f"{BOLD}{C_ERR}E-STOP TRIP{RST}" if estop else f"{C_MINT}E-STOP OK{RST}"
        n_err = len((snap.get("motors_with_errors") if snap else None) or [])
        err_tag = f"{BOLD}{C_ERR}{n_err} err{RST}" if n_err else f"{C_MUTED}0 err{RST}"

        bat_str = f"{C_MUTED}bat --%{RST}"
        bat = snap.get("battery") if snap else None
        if bat and bat.get("master_power_pct") is not None:
            pct = float(bat["master_power_pct"])
            bcol = C_ERR if pct < 20 else (C_HONEY if pct < 35 else C_TEXT)
            bat_str = f"{C_MUTED}bat{RST} {BOLD}{bcol}{pct:.0f}%{RST} {C_MUTED}{fmt_num(bat.get('master_voltage_v'), 1)}V{RST}"

        cpu_str = f"{C_MUTED}x86{RST} {C_TEXT2}{fmt_num(snap.get('x86_temp_c') if snap else None, 0)}°{RST}"
        bw_str = f"{meta.get('kbps', 0.0):.1f}KB/s" if meta.get("kbps") else meta.get("source", "local")
        rec_ticks = snap.get("recorded_ticks", 0) if snap else 0

        inner = max(20, width - 2)
        left = f" {C_CLAY}◆{RST} {BOLD}{C_TEXT}Tiangong 3{RST} {C_MUTED}·{RST} {live_tag} {C_MUTED}·{RST} {C_TEXT2}{fsm}{RST} {C_MUTED}({mode}){RST} {C_MUTED}·{RST} {estop_tag} {C_MUTED}·{RST} {err_tag}"
        right = f"{bat_str} {C_MUTED}·{RST} {cpu_str} {C_MUTED}·{RST} {C_CLAY}●{RST} {C_TEXT2}{rec_ticks}f{RST} {C_MUTED}·{RST} {C_MUTED}{bw_str}{RST} "
        gap = max(1, inner - vis_len(left) - vis_len(right))
        row = pad_ansi(left + (" " * gap) + right, inner)

        top = f"{C_RULE}╭{'─' * inner}╮{RST}"
        mid = f"{C_RULE}│{RST}{row}{C_RULE}│{RST}"
        bot = f"{C_RULE}╰{'─' * inner}╯{RST}"
        out = [top, mid, bot]

        alerts: List[str] = []
        crit = False
        if estop:
            alerts.append("E-STOP ACTIVE")
            crit = True
        if n_err > 0:
            alerts.append(f"{n_err} MOTOR FAULT(S)")
            crit = True
        if bat and bat.get("master_power_pct") is not None and float(bat["master_power_pct"]) < 25.0:
            alerts.append(f"LOW BATTERY {float(bat['master_power_pct']):.0f}% ({fmt_num(bat.get('master_voltage_v'), 2)}V)")
            if float(bat["master_power_pct"]) < 15.0:
                crit = True
        if history and (history[-1].get("max_mos") or 0) >= 65.0:
            alerts.append(f"HIGH MOS {fmt_num(history[-1].get('max_mos'), 1)}°C")
        if not conn and meta.get("err"):
            alerts.append(f"LINK {meta['err']}")
        if alerts:
            bgc = BG_CRIT if crit else BG_WARN
            fgc = C_ERR if crit else C_HONEY
            out.append(f"{bgc}{BOLD}{fgc}{pad_ansi('  ▲ ' + '  ·  '.join(alerts), width)}{RST}")
        return out

    def _build_chart_spec(
        self,
        snap: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], str, bool]:
        slot = self.selected_slot
        preset = self.chart_preset

        if preset == "JOINT+BODY":
            pos_s = [p["pos"][slot] if (p.get("pos") and len(p["pos"]) > slot) else None for p in history]
            rpm_s = [p["rpm"][slot] if (p.get("rpm") and len(p["rpm"]) > slot) else None for p in history]
            cur_s = [p["curr"][slot] if (p.get("curr") and len(p["curr"]) > slot) else None for p in history]
            tlt_s = [p.get("tilt") for p in history]
            return (
                [
                    {"name": "Pos", "unit": "r", "color": C_ICE, "vals": pos_s},
                    {"name": "RPM", "unit": "", "color": C_SKY, "vals": rpm_s},
                    {"name": "Curr", "unit": "A", "color": C_CLAY, "vals": cur_s},
                    {"name": "Tilt", "unit": "°", "color": C_MINT, "vals": tlt_s},
                ],
                "MIX",
                self.norm_chart,
            )

        if preset == "ATTITUDE":
            roll_s = [p.get("roll") for p in history]
            pitch_s = [p.get("pitch") for p in history]
            tilt_s = [p.get("tilt") for p in history]
            wmag_s = [
                round(math.sqrt((p.get("wx") or 0.0) ** 2 + (p.get("wy") or 0.0) ** 2 + (p.get("wz") or 0.0) ** 2), 3)
                if p.get("wx") is not None else None
                for p in history
            ]
            return (
                [
                    {"name": "Roll", "unit": "°", "color": C_SKY, "vals": roll_s},
                    {"name": "Pitch", "unit": "°", "color": C_MINT, "vals": pitch_s},
                    {"name": "Tilt", "unit": "°", "color": C_CLAY, "vals": tilt_s},
                    {"name": "|ω|", "unit": "r/s", "color": C_LAV, "vals": wmag_s},
                ],
                "°",
                self.norm_chart,
            )

        if preset == "ANKLES":
            return (
                [
                    {"name": "L-P", "unit": "°", "color": C_ICE, "vals": [p.get("l_ap") for p in history]},
                    {"name": "L-R", "unit": "°", "color": C_SKY, "vals": [p.get("l_ar") for p in history]},
                    {"name": "R-P", "unit": "°", "color": C_MINT, "vals": [p.get("r_ap") for p in history]},
                    {"name": "R-R", "unit": "°", "color": C_CLAY, "vals": [p.get("r_ar") for p in history]},
                ],
                "°",
                self.norm_chart,
            )

        return (
            [
                {"name": "MaxI", "unit": "A", "color": C_CLAY, "vals": [p.get("max_curr") for p in history]},
                {"name": "MOS", "unit": "°", "color": C_HONEY, "vals": [p.get("max_mos") for p in history]},
                {"name": "LegAge", "unit": "ms", "color": C_SKY, "vals": [p.get("leg_age") for p in history]},
                {"name": "ImuAge", "unit": "ms", "color": C_LAV, "vals": [p.get("imu_age") for p in history]},
            ],
            "MIX",
            self.norm_chart,
        )

    def _render_left_column(self, snap: Dict[str, Any], width: int) -> List[str]:
        """Clean 14-joint connected humanoid skeleton (aggregating all 31 DoFs) + attitude/ankles/SLAM."""
        m = snap.get("motors") or []
        j = lambda *slots: self._joint_node(m, slots)
        b = C_RULE  # quiet hairline bone connectors
        sel = m[self.selected_slot] if 0 <= self.selected_slot < len(m) else None
        sel_txt = f"#{sel['id']} {sel['name']}" if sel else f"Slot {self.selected_slot}"

        im = snap.get("imu_status") or {}
        eu = im.get("euler_deg") or [0.0, 0.0, 0.0]
        tilt = im.get("tilt_deg")
        roll, pitch, yaw = eu[0], eu[1], eu[2]
        t_imu = (snap.get("active_topics") or {}).get("/imu/status") or {}
        pa = snap.get("parallel_ankle") or {}
        sd = pa.get("serial_pos_deg") or [None, None, None, None]
        od = snap.get("odometry") or {}
        pos = od.get("pos_xyz") or [None, None, None]

        # Clean bilateral 14-joint connected skeleton (1 node per anatomical joint, 0 creepy dot clusters!)
        mannequin = [
            f"        {j(29,30)}         {C_MUTED}HEAD{RST}",
            f"        {b}│{RST}",
            f"   {j(15,16,17)}{b}────┼────{RST}{j(22,23,24)}    {C_MUTED}SHDR{RST}",
            f"  {b}╱     │     ╲{RST}",
            f" {j(18)}      {j(12,13,14)}      {j(25)}  {C_MUTED}ELB·WST{RST}",
            f" {b}│     ╱ ╲     │{RST}",
            f" {j(19,20,21)}    {j(0,1,2)}   {j(6,7,8)}    {j(26,27,28)}  {C_MUTED}WRST·HIP{RST}",
            f"      {b}│   │{RST}",
            f"      {j(3)}   {j(9)}       {C_MUTED}KNEE{RST}",
            f"      {b}│   │{RST}",
            f"      {j(4,5)}   {j(10,11)}       {C_MUTED}ANKLE{RST}",
            f"{C_MUTED}{self.heat_mode.upper()}{RST} {C_CLAY_HI}◎{RST} {BOLD}{C_TEXT}{sel_txt[:16]}{RST}",
        ]
        out = make_claude_section("31-DOF SKELETON", mannequin, width, right_meta=self.heat_mode)

        half_w = max(3, min(6, (width - 14) // 2))
        att = [
            f"{C_MUTED}Tilt{RST}  {BOLD}{C_TEXT}{fmt_num(tilt,2):>5s}°{RST}  {C_MUTED}yaw {fmt_num(yaw,0)}°{RST}",
            f"{C_MUTED}Roll{RST}  {bipolar_bar(roll or 0, 30, half_w, C_SKY)} {C_TEXT2}{fmt_num(roll,1):>4s}°{RST}",
            f"{C_MUTED}Ptch{RST}  {bipolar_bar(pitch or 0, 30, half_w, C_MINT)} {C_TEXT2}{fmt_num(pitch,1):>4s}°{RST}",
            f"{C_MUTED}L-Ank{RST} {C_TEXT2}P {fmt_num(sd[0],1):>5s}° R {fmt_num(sd[1],1):>4s}°{RST}",
            f"{C_MUTED}R-Ank{RST} {C_TEXT2}P {fmt_num(sd[2],1):>5s}° R {fmt_num(sd[3],1):>4s}°{RST}",
            f"{C_MUTED}SLAM{RST}  {C_TEXT2}{fmt_num(pos[0],2)},{fmt_num(pos[1],2)},{fmt_num(pos[2],2)}m{RST}",
        ]
        out.append("")
        out.extend(make_claude_section("IMU · ANKLE", att, width, right_meta=f"{fmt_num(t_imu.get('hz'),0)}Hz"))
        return out

    def _render_right_column(
        self,
        snap: Dict[str, Any],
        history: List[Dict[str, Any]],
        width: int,
        avail_h: int,
    ) -> List[str]:
        motors = snap.get("motors") or []
        m = motors[self.selected_slot] if 0 <= self.selected_slot < len(motors) else None
        series_list, unit, use_norm = self._build_chart_spec(snap, history)
        times = [p.get("t") for p in history]
        start_epoch = _parse_start_epoch(snap)

        leg_parts = []
        for s in series_list:
            vals = [v for v in (s.get("vals") or []) if v is not None and math.isfinite(float(v))]
            last_v = vals[-1] if vals else None
            leg_parts.append(f"{s['color']}●{RST} {C_MUTED}{s['name']}{RST} {BOLD}{C_TEXT}{fmt_num(last_v, 2)}{s.get('unit','')}{RST}")
        legend_line = "   ".join(leg_parts)

        if m:
            t_col = heat_color(m, "mos")
            e_col = C_ERR if m.get("error") else C_MINT
            j_line = (
                f"{C_CLAY}❯{RST} {BOLD}{C_TEXT}#{m['id']} {m['name']}{RST}  "
                f"{C_TEXT2}{fmt_num(m.get('pos_rad'),3)}r ({fmt_num(m.get('pos_deg'),1)}°) · "
                f"{fmt_num(m.get('vel_rad_s'),2)}r/s · {fmt_num(m.get('rpm'),1)}rpm · {fmt_num(m.get('current_a'),2)}A{RST}  "
                f"{C_MUTED}mot {fmt_num(m.get('temp_c'),0)}°{RST} {t_col}mos {fmt_num(m.get('mos_temp_c'),0)}°{RST} {e_col}err:{m.get('error',0)}{RST}"
            )
        else:
            j_line = f"{C_MUTED}No live motor telemetry (motor power off / standby){RST}"

        bottom_rows = min(7, max(5, avail_h // 3))
        chart_h = max(7, avail_h - bottom_rows - 4)

        chart_lines = [legend_line]
        chart_lines.extend(
            render_braille_chart(
                series_list,
                times,
                width,
                chart_h,
                normalize=use_norm,
                unit=unit,
                start_epoch=start_epoch,
                use_braille=self.use_braille,
            )
        )
        chart_lines.append(j_line)

        mode_tag = f"{self.chart_preset} · {'NORM' if use_norm else 'RAW'}"
        out = make_claude_section("TIME-SERIES", chart_lines, width, right_meta=mode_tag)

        out.append("")
        rem = max(4, avail_h - len(out))
        l_w = max(24, int(width * 0.54))
        r_w = max(18, width - l_w - 3)
        if l_w + r_w + 3 > width:
            l_w = max(16, width - r_w - 3)

        if motors:
            by_mos = sorted(enumerate(motors), key=lambda kv: float(kv[1].get("mos_temp_c") or 0.0), reverse=True)
            m_lines = [f"{C_MUTED}{'ID':>3s} {'Joint':14s} {'Pos°':>6s} {'RPM':>5s} {'Curr':>6s} {'MOS':>5s}{RST}"]
            for idx, mo in by_mos[: max(2, rem - 1)]:
                mark = f"{C_CLAY}❯{RST}" if idx == self.selected_slot else " "
                tc = heat_color(mo, "mos")
                cc = heat_color(mo, "curr")
                m_lines.append(
                    f"{mark}{C_MUTED}{mo['id']:2d}{RST} {C_TEXT}{mo['name'][:14]:14s}{RST} "
                    f"{C_TEXT2}{fmt_num(mo.get('pos_deg'),1):>6s}{RST} {C_TEXT2}{fmt_num(mo.get('rpm'),1):>5s}{RST} "
                    f"{cc}{fmt_num(mo.get('current_a'),2):>6s}{RST} {tc}{fmt_num(mo.get('mos_temp_c'),0):>4s}°{RST}"
                )
        else:
            m_lines = [f"{C_MUTED}Waiting for /leg/status, /arm/status, /waist/status ...{RST}"]

        topics = snap.get("active_topics") or {}
        tp_w = max(14, r_w - 15)
        r_lines = [f"{C_MUTED}{'ROS 2 Topic':{tp_w}s} {'Rate':>6s} {'Age':>7s}{RST}"]
        key_topics = ("/imu/status", "/leg/status", "/arm/status", "/hric/loc/pose", "/power/battery/status")
        shown = 0
        for tp in key_topics:
            st = topics.get(tp)
            if not st:
                continue
            h = st.get("health", "ok")
            hc = C_MINT if h == "ok" else (C_HONEY if h == "warn" else C_ERR)
            r_lines.append(f"{C_TEXT2}{tp[:tp_w]:{tp_w}s}{RST} {C_TEXT}{fmt_num(st.get('hz'),0):>4s}Hz{RST} {hc}{fmt_num(st.get('age_ms'),1):>5s}ms{RST}")
            shown += 1
        if shown == 0:
            for tp in sorted(topics.keys())[: max(2, rem - 1)]:
                st = topics[tp]
                r_lines.append(f"{C_TEXT2}{tp[:tp_w]:{tp_w}s}{RST} {C_TEXT}{fmt_num(st.get('hz'),0):>4s}Hz{RST} {C_MUTED}{fmt_num(st.get('age_ms'),1):>5s}ms{RST}")

        left_sec = make_claude_section("HOTTEST MOTORS", m_lines, l_w, right_meta="MOS°C")
        right_sec = make_claude_section("ROS 2 SYNC", r_lines, r_w, right_meta=f"{len(topics)}/{snap.get('total_discovered_topics', 0)}")
        out.extend(hstack_open([left_sec, right_sec], [l_w, r_w], gap=3))
        return out

    def _render_motors_tab(self, snap: Dict[str, Any], width: int, max_rows: int) -> List[str]:
        motors = [(idx, m) for idx, m in enumerate(snap.get("motors") or [])]
        grp = self.grp_filter
        if grp == "leg":
            motors = [(i, m) for i, m in motors if "leg" in (m.get("group") or "")]
        elif grp == "waist":
            motors = [(i, m) for i, m in motors if (m.get("group") or "") == "waist"]
        elif grp == "arm":
            motors = [(i, m) for i, m in motors if "arm" in (m.get("group") or "")]
        elif grp == "head":
            motors = [(i, m) for i, m in motors if (m.get("group") or "") == "head"]

        sk = self.sort_key
        motors.sort(key=lambda kv: float(kv[1].get(sk) or 0.0), reverse=(sk != "id"))

        vis_n = max(6, max_rows - 3)
        max_sc = max(0, len(motors) - vis_n)
        self.scroll = max(0, min(self.scroll, max_sc))
        window = motors[self.scroll : self.scroll + vis_n]

        lines = [
            f"  {C_MUTED}{'ID':>3s}  {'Joint':18s} {'Grp':7s} {'Pos(r)':>8s} {'Pos(°)':>7s} {'Vel':>7s} {'RPM':>7s} {'Curr(A)':>8s} {'Mot°':>6s} {'MOS°':>6s}  {'State'}{RST}"
        ]
        for idx, m in window:
            tc = heat_color(m, "mos")
            cc = heat_color(m, "curr")
            st = f"{C_ERR}ERR:{m['error']}{RST}" if m.get("error") else f"{C_MINT}OK{RST}"
            sel = idx == self.selected_slot
            row = (
                f"{C_CLAY if sel else ' '}{'❯' if sel else ' '} "
                f"{C_MUTED}{m['id']:3d}{RST}  {BOLD if sel else ''}{C_TEXT}{m['name'][:18]:18s}{RST} "
                f"{C_MUTED}{(m.get('group') or '')[:7]:7s}{RST} "
                f"{fmt_num(m.get('pos_rad'),3):>8s} {fmt_num(m.get('pos_deg'),1):>7s} "
                f"{fmt_num(m.get('vel_rad_s'),3):>7s} {C_SKY}{fmt_num(m.get('rpm'),2):>7s}{RST} "
                f"{cc}{fmt_num(m.get('current_a'),2):>8s}{RST} "
                f"{fmt_num(m.get('temp_c'),1):>5s}° {tc}{fmt_num(m.get('mos_temp_c'),1):>5s}°{RST}  {st}"
            )
            lines.append(f"{BG_SEL}{pad_ansi(row, width)}{RST}" if sel else row)
        if not window:
            lines.append(f"  {C_MUTED}No motors in group '{grp}'{RST}")
        return make_claude_section("31 MOTORS", lines, width, right_meta=f"{len(motors)} · grp:{grp} · sort:{sk}")

    def _render_sync_tab(self, snap: Dict[str, Any], width: int, max_rows: int) -> List[str]:
        topics = snap.get("active_topics") or {}
        keys = sorted(topics.keys())
        lines = [
            f"  {C_MUTED}{'ROS 2 Topic':32s} {'Rate':>8s} {'Period':>8s} {'Age':>8s} {'Status':>7s} {'Clock Δ':>10s} {'QoS':>10s} {'Count':>8s}{RST}"
        ]
        skewed = []
        for k in keys[: max(6, max_rows - 4)]:
            t = topics[k]
            h = t.get("health", "ok")
            hc = C_MINT if h == "ok" else (C_HONEY if h == "warn" else C_ERR)
            ht = "OK" if h == "ok" else ("SLOW" if h == "warn" else "STALE")
            off = t.get("clock_offset_ms")
            if off is None:
                off_s = f"{C_MUTED}{'--':>10s}{RST}"
            elif abs(float(off)) > 200.0:
                skewed.append(f"{k} ({float(off)/1000.0:.2f}s)")
                off_s = f"{C_HONEY}{float(off)/1000.0:>8.2f}s{RST}"
            else:
                off_s = f"{C_MINT}{float(off):>8.1f}ms{RST}"
            lines.append(
                f"  {C_TEXT}{k[:32]:32s}{RST} {C_SKY}{fmt_num(t.get('hz'),1):>6s}Hz{RST} "
                f"{C_MUTED}{fmt_num(t.get('period_ms'),1):>6s}ms{RST} {fmt_num(t.get('age_ms'),2):>6s}ms "
                f"{hc}{ht:>7s}{RST} {off_s} {C_MUTED}{str(t.get('qos') or '')[:10]:>10s}{RST} {C_TEXT2}{int(t.get('count') or 0):>8d}{RST}"
            )
        lines.append("")
        if skewed:
            lines.append(f"  {C_HONEY}▲ Cross-board clock skew ({', '.join(skewed[:3])}) compensated via local recv_mono_ns{RST}")
        else:
            lines.append(f"  {C_MINT}✓ All hardware clocks aligned (< 200ms skew) · 50Hz monotonic sync grid active{RST}")
        return make_claude_section("TIMESTAMP SYNC & ROS 2", lines, width, right_meta=f"{len(keys)}/{snap.get('total_discovered_topics', 0)}")

    def _render_power_tab(self, snap: Dict[str, Any], width: int, max_rows: int) -> List[str]:
        l_w = max(36, int(width * 0.58))
        r_w = max(22, width - l_w - 3)
        if l_w + r_w + 3 > width:
            l_w = max(24, width - r_w - 3)
        bat = snap.get("battery") or {}
        pb = snap.get("power_board") or {}
        pk = snap.get("power_keys") or {}
        sb = snap.get("sbus") or {}

        mpct = float(bat.get("master_power_pct") or 0.0)
        apct = float(bat.get("little_power_pct") or 0.0)
        mcol = C_ERR if mpct < 20 else (C_HONEY if mpct < 35 else C_MINT)

        l_lines = [
            f"  {C_MUTED}Master{RST} {meter_bar(mpct/100.0, 14, mcol)} {BOLD}{mcol}{mpct:4.0f}%{RST}  {C_TEXT}{fmt_num(bat.get('master_voltage_v'),2)}V{RST} {C_TEXT2}{fmt_num(bat.get('master_current_a'),2)}A  PCB {fmt_num(bat.get('master_pcb_temp_c'),1)}°{RST}",
            f"  {C_MUTED}Aux   {RST} {meter_bar(apct/100.0, 14, C_SKY)} {BOLD}{C_SKY}{apct:4.0f}%{RST}  {C_TEXT}{fmt_num(bat.get('little_voltage_v'),2)}V{RST} {C_TEXT2}Bus {fmt_num(pb.get('bus_volt_v'),2)}V  FW {pb.get('sw_version','--')}{RST}",
            "",
            f"  {C_MUTED}Safety Interlocks{RST}",
        ]
        il = [
            ("PWR", "ON" if pk.get("is_power_on") else "OFF", bool(pk.get("is_power_on"))),
            ("HW-ESTOP", "TRIP" if pk.get("is_estop") else "OK", not pk.get("is_estop")),
            ("RF-ESTOP", "TRIP" if pk.get("is_remote_estop") else "OK", not pk.get("is_remote_estop")),
            ("LOCK", "OPEN" if pk.get("is_battery_unlock") else "LOCK", not pk.get("is_battery_unlock")),
            ("SYS", "HALT" if pk.get("is_shutting_down") else "RUN", not pk.get("is_shutting_down")),
        ]
        l_lines.append("  " + "  ".join(f"{C_MUTED}{k}:{RST}{BOLD}{C_MINT if ok else C_ERR}{v}{RST}" for k, v, ok in il))
        l_lines.append("")
        l_lines.append(f"  {C_MUTED}{'Branch':10s} {'Volt':>8s} {'Curr':>8s} {'MOS':>8s}{RST}")
        bv = pb.get("branch_volts_v") or {}
        bc = pb.get("branch_currs_a") or {}
        bt = pb.get("mos_temps_c") or {}
        for label, key in [("Leg A", "leg_a"), ("Leg B", "leg_b"), ("Arm A", "arm_a"), ("Arm B", "arm_b"), ("Waist", "waist"), ("Head", "head")]:
            v = bv.get(key, pb.get("bus_volt_v") if key == "head" else None)
            c = bc.get(key)
            t = bt.get(key)
            l_lines.append(f"  {C_TEXT}{label:10s}{RST} {C_SKY}{fmt_num(v,2):>7s}V{RST} {C_TEXT2}{fmt_num(c,2):>7s}A{RST} {C_MUTED}{fmt_num(t,1)+'°' if t is not None else '--':>8s}{RST}")

        st = sb.get("sticks") or [0.0, 0.0, 0.0, 0.0]
        btns = sb.get("buttons") or {}
        sb_stat = (snap.get("active_topics") or {}).get("/sbus_data/event") or {}
        hw = max(4, min(9, (r_w - 20) // 2))
        r_lines = [
            f"  {C_MUTED}L-X{RST} {bipolar_bar(st[0], 1.0, hw, C_SKY)} {C_TEXT}{fmt_num(st[0],2):>5s}{RST}",
            f"  {C_MUTED}L-Y{RST} {bipolar_bar(st[1], 1.0, hw, C_SKY)} {C_TEXT}{fmt_num(st[1],2):>5s}{RST}",
            f"  {C_MUTED}R-X{RST} {bipolar_bar(st[2], 1.0, hw, C_CLAY)} {C_TEXT}{fmt_num(st[2],2):>5s}{RST}",
            f"  {C_MUTED}R-Y{RST} {bipolar_bar(st[3], 1.0, hw, C_CLAY)} {C_TEXT}{fmt_num(st[3],2):>5s}{RST}",
            "",
            f"  {C_MUTED}Switches A-H{RST}",
            "  " + "  ".join(f"{C_MUTED}{k.upper()}:{RST}{C_TEXT}{btns.get(k, 0)}{RST}" for k in "abcd"),
            "  " + "  ".join(f"{C_MUTED}{k.upper()}:{RST}{C_TEXT}{btns.get(k, 0)}{RST}" for k in "efgh"),
        ]
        left_sec = make_claude_section("POWER & INTERLOCKS", l_lines, l_w)
        right_sec = make_claude_section("SBUS REMOTE", r_lines, r_w, right_meta=f"{fmt_num(sb_stat.get('hz'),1)}Hz")
        return hstack_open([left_sec, right_sec], [l_w, r_w], gap=3)

    def _render_footer(self, width: int) -> str:
        tabs = [(1, "Cockpit"), (2, "Motors"), (3, "Sync"), (4, "Power")]
        t_parts = []
        for idx, name in tabs:
            if idx == self.tab:
                t_parts.append(f"{BG_SEL}{BOLD}{C_CLAY_HI} {idx}:{name} {RST}{BG_BAR}")
            else:
                t_parts.append(f"{C_MUTED} {idx}:{name} {RST}{BG_BAR}")
        keys = f" {C_MUTED}[c]{self.chart_preset}  [n]{'NORM' if self.norm_chart else 'RAW'}  [j/k]joint  [h]{self.heat_mode}  [b]braille  [space]pause  [q]quit{RST}"
        line = f" {C_CLAY}❯{RST} {''.join(t_parts)} {C_RULE}│{RST}{keys}"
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
        w = max(72, int(width or ts.columns))
        h = max(22, int(height or ts.lines))

        out: List[str] = []
        out.extend(self._render_header(snap, history, meta, w))

        if snap is None:
            out.append("")
            out.extend(
                make_claude_section(
                    "CONNECTING",
                    [
                        "",
                        f"  {C_TEXT}Waiting for telemetry from {meta.get('source', 'local recorder')} ...{RST}",
                        f"  {C_MUTED}{meta.get('err') or 'Establishing read-only HTTP/SSE stream'}{RST}",
                    ],
                    w,
                )
            )
        else:
            avail_h = max(12, h - len(out) - 1)
            if self.tab == 1:
                left_w = 26 if w >= 112 else (24 if w >= 92 else 22)
                right_w = max(36, w - left_w - 3)
                l_col = self._render_left_column(snap, left_w)
                r_col = self._render_right_column(snap, history, right_w, avail_h)
                out.extend(hstack_open([l_col, r_col], [left_w, right_w], gap=3))
            elif self.tab == 2:
                out.extend(self._render_motors_tab(snap, w, avail_h))
            elif self.tab == 3:
                out.extend(self._render_sync_tab(snap, w, avail_h))
            elif self.tab == 4:
                out.extend(self._render_power_tab(snap, w, avail_h))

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
        return "ESC"
    return b.decode("utf-8", errors="ignore")


def run_tui_loop(
    get_state: Callable[[], Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]],
    *,
    refresh_hz: float = 8.0,
    initial_tab: int = 1,
    once: bool = False,
    duration_s: float = 0.0,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> int:
    """Run the interactive full-screen ANSI Terminal TUI (or one-shot snapshot print)."""
    renderer = TelemetryTUIRenderer()
    renderer.tab = max(1, min(4, int(initial_tab)))

    if once or not sys.stdin.isatty() or not sys.stdout.isatty():
        snap, hist, meta = get_state()
        sys.stdout.write(renderer.render(snap, hist, meta, width=width, height=height) + "\n")
        sys.stdout.flush()
        return 0

    import termios
    import tty

    fd = sys.stdin.fileno()
    old_term = termios.tcgetattr(fd)
    stop_flag = False

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    old_int = signal.signal(signal.SIGINT, _on_sig)
    old_term_sig = signal.signal(signal.SIGTERM, _on_sig)

    t0 = time.monotonic()
    dt = 1.0 / max(1.0, min(20.0, float(refresh_hz)))
    cached: Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]] = (None, [], {})

    try:
        tty.setcbreak(fd)
        sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J")
        sys.stdout.flush()

        while not stop_flag:
            if duration_s > 0 and (time.monotonic() - t0) >= duration_s:
                break
            key = _read_key_nonblocking(fd)
            if key is not None:
                if not renderer.handle_key(key):
                    break
            if not renderer.paused or cached[0] is None:
                cached = get_state()
            frame = renderer.render(cached[0], cached[1], cached[2], width=width, height=height)
            sys.stdout.write("\x1b[H" + frame)
            sys.stdout.flush()
            time.sleep(dt)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_term)
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term_sig)
        sys.stdout.write("\x1b[?25h\x1b[?1049l\x1b[0m")
        sys.stdout.flush()
    return 0


def run_terminal_tui(
    get_state: Callable[[], Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]],
    *,
    refresh_hz: float = 8.0,
    duration_s: float = 0.0,
    one_shot: bool = False,
) -> int:
    """Alias for `run_tui_loop`."""
    return run_tui_loop(get_state, refresh_hz=refresh_hz, duration_s=duration_s, once=one_shot)


def run_remote_tui(
    url: str,
    *,
    stream_hz: float = 5.0,
    refresh_hz: float = 8.0,
    duration_s: float = 0.0,
    one_shot: bool = False,
) -> None:
    client = RemoteTelemetryClient(url, stream_hz=stream_hz)
    if one_shot:
        try:
            client.fetch_snapshot_once(timeout=4.0)
        except Exception:
            pass
        run_terminal_tui(client.state, one_shot=True)
        return

    client.start()
    try:
        run_terminal_tui(client.state, refresh_hz=refresh_hz, duration_s=duration_s, one_shot=False)
    finally:
        client.stop()
