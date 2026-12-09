#!/usr/bin/env python3
"""
Elder MACD-Histogram Divergence Scanner + Hound of the Baskervilles tracker
==========================================================================
Reference: Alexander Elder, "The New Trading for a Living" (ch. 23 divergences
& Hound of the Baskervilles, ch. 53-54 profit targets, Nic's stop, cuffing).

Rules implemented
-----------------
* MACD-Histogram 12-26-9. A divergence needs a zero-line crossing between the two
  extremes (each extreme lives in its own negative/positive region).
* Signal on the FIRST uptick (downtick) after the second extreme.
* Grade A: second extreme 20-40 bars after the first, and <= half its size.
* Triple divergence (3 price extremes + 3 histogram extremes). Elder: a regular
  divergence must first ABORT; the third extreme only has to be shallower than
  the FIRST.  Flagged "TRIPLE" and allowed even when it is not a Grade-A regular.
* Nic's stop: a tick beyond the SECOND-most-extreme recent swing, NOT beyond the
  extreme where the crowd's stops cluster.
* Hound of the Baskervilles: when a divergence ABORTS (price breaks the extreme
  the divergence was supposed to hold) Elder makes his one stop-and-reverse
  exception.  This version tracks every divergence as a *setup* through a state
  machine and, on abort, reverses into the new trend with its own stop/target.
* Money management (ch. 54): move the stop only in the trade's direction,
  "cuff" the trade to breakeven, then protect a third of the open profit.

Everything is processed bar-by-bar exactly once (state remembers the last bar
processed per symbol), so results do not depend on how often the script runs.

Usage
-----
  python elder_divergence_scanner.py                 # scan watchlists
  python elder_divergence_scanner.py --tickers AAPL,SPY --confirm
  python elder_divergence_scanner.py --status
  python elder_divergence_scanner.py --close AAPL [--price 123.4]
  python elder_divergence_scanner.py --dry-run       # no state is written
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# ════════════════════════════ CONFIG ════════════════════════════
FAST, SLOW, SIGNAL = 12, 26, 9
MIN_DIST, MAX_DIST = 20, 40          # Grade A: bars between the two extremes
MAX_RATIO = 0.5                      # Grade A: 2nd extreme <= half of the 1st
MIN_RALLY = 1                        # positive bars required between extremes
MAX_BETWEEN = 100
TRIPLE = True                        # detect triple divergences

ENTRY_WINDOW = 5                     # bars after the signal bar the entry order stays valid
CATCHUP_BARS = 6                     # first run on a symbol: replay this many bars (signals up to 5 bars old)
MAX_HOLD = 25                        # time exit (next open) after this many bars
ATR_LEN = 14
MIN_RISK_ATR = 0.5                   # Nic's stop is never tighter than this

TARGET_R = 2.0                       # regular divergence trade
CUFF_R = 1.0                         # profit (in R, on closes) that moves the stop to breakeven
PROTECT_FRAC = 1 / 3                 # then protect this share of the best open profit

HOUND = True                         # enable the Hound of the Baskervilles reversal
HOUND_WINDOW = 30                    # bars after the signal during which an abort counts
HOUND_REQUIRE_ENTRY = False          # True: only reverse if the original trade was actually entered
HOUND_MIN_ATR, HOUND_MAX_ATR = 0.75, 3.0   # clamp on the reverse trade's stop distance
HOUND_TARGET_R = 3.0                 # "new powerful trend": bigger target than a regular trade

STATE_FILE = Path("div_state.json")
POS_FILE = Path("div_positions.json")
CHUNK = 60
NY = ZoneInfo("America/New_York")
US_INDICES = {"^GSPC", "^DJI", "^IXIC", "^RUT", "^NDX", "^VIX"}

MARKETS = ["etfs", "stocks", "crypto", "forex", "indices"]
ICON = {"etfs": "📊", "stocks": "📈", "crypto": "🪙", "forex": "💱", "indices": "🌍"}

ETFS = ["SPY", "QQQ", "DIA", "IWM", "MDY", "EFA", "EEM", "FXI", "EWZ", "EWJ", "EWG", "EWH", "SMH", "XLK", "XLF",
        "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB"]


# ════════════════════════════ HELPERS ════════════════════════════
def market_of(t: str) -> str:
    if t in ETFS: return "etfs"
    if t.endswith("-USD"): return "crypto"
    if t.startswith("^"): return "indices"
    return "forex" if t.endswith("=X") else "stocks"


def fp(t: str, x: float) -> str:
    m = market_of(t)
    if m == "forex": return f"{x:.3f}" if "JPY" in t else f"{x:.5f}"
    if m == "crypto": return f"${x:,.2f}" if x >= 10 else f"${x:.4f}"
    return f"{x:,.2f}" if m == "indices" else f"${x:,.2f}"


def tick_size(t: str, price: float) -> float:
    m = market_of(t)
    if m == "forex": return 0.01 if "JPY" in t else 0.0001
    if m == "crypto": return 0.01 if price >= 10 else 0.0001
    return 0.01 if price >= 1 else 0.001


def avoid_round(stop: float, tick: float, sgn: int) -> float:
    """Round to tick and dodge 'round' levels where the crowd's stops sit. sgn=+1 long, -1 short."""
    stop = round(stop / tick) * tick
    if round(stop / tick) % 50 == 0:
        stop -= sgn * 6 * tick
    return stop


def clean(t) -> str:
    s = str(t).strip().upper()
    return s if s.endswith("=X") else s.replace(".", "-")


def side_name(s: int) -> str:
    return "BUY" if s > 0 else "SHORT"


# ════════════════════════════ TELEGRAM ════════════════════════════
def creds(market: str | None):
    m = market.upper() if market else None
    tok = ((os.getenv(f"DIV_{m}_TELEGRAM_BOT_TOKEN") if m else None) or os.getenv("DIV_TELEGRAM_BOT_TOKEN")
           or os.getenv("TELEGRAM_BOT_TOKEN"))
    chat = ((os.getenv(f"DIV_{m}_TELEGRAM_CHAT_ID") if m else None) or os.getenv("DIV_TELEGRAM_CHAT_ID")
            or os.getenv("TELEGRAM_CHAT_ID"))
    return tok, chat


def send_telegram(text: str, market: str | None = None, dry: bool = False) -> None:
    tok, chat = creds(market)
    if dry or not tok or not chat:
        print(f"[{'dry-run' if dry else 'no telegram creds'}] {text.replace(chr(10), ' | ')}")
        return
    try:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": text[:4000]}, timeout=15)
        if not r.ok:
            print(f"[telegram error] {r.status_code} {r.text}")
    except Exception as exc:
        print(f"[telegram error] {exc}")
    time.sleep(0.5)


# ════════════════════════════ WATCHLISTS ════════════════════════════
def read_list(path: Path) -> list[str]:
    try:
        data = json.loads(path.read_text())
        items = list(data.keys()) if isinstance(data, dict) else list(data)
        return [clean(x) for x in items if str(x).strip()]
    except Exception as exc:
        print(f"[warn] Could not load {path.name}: {exc}")
        return []


def load_watchlists() -> list[str]:
    base = Path(__file__).parent / "watchlists"
    out = list(ETFS)
    for name in ("stocks", "crypto", "forex", "indices"):
        out += read_list(base / f"{name}.json")
    return list(dict.fromkeys(out))


# ════════════════════════════ DATA ════════════════════════════
def bar_complete(d, t: str, now_utc: datetime) -> bool:
    """Is the daily bar dated `d` (a date) finished?  US cash markets finish at 16:00 ET
    (we allow 15 min); 24h markets and foreign indices finish at the UTC date roll."""
    if market_of(t) in ("stocks", "etfs") or t in US_INDICES:
        et = now_utc.astimezone(NY)
        if d < et.date(): return True
        return d == et.date() and et.weekday() < 5 and (et.hour, et.minute) >= (16, 15)
    return d < now_utc.date()


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None: idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def drop_forming(df: pd.DataFrame, t: str, now_utc: datetime) -> pd.DataFrame:
    while len(df) and not bar_complete(df.index[-1].date(), t, now_utc):
        df = df.iloc[:-1]
    return df


def download(tickers: list[str], now_utc: datetime, interval: str = "1d", period: str = "2y"):
    import yfinance as yf
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), CHUNK):
        batch = tickers[i:i + CHUNK]
        raw = None
        for _ in range(2):
            try:
                raw = yf.download(batch, period=period, interval=interval, group_by="ticker",
                                  auto_adjust=True, progress=False, threads=True)
                break
            except Exception as exc:
                print(f"[warn] batch failed: {exc}")
                time.sleep(3)
        if raw is None or raw.empty: continue
        for t in batch:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if t not in raw.columns.get_level_values(0): continue
                    sub = raw[t]
                else:
                    sub = raw
                sub = sub.dropna(subset=["Open", "High", "Low", "Close"])
                sub = drop_forming(normalise(sub), t, now_utc)
                if len(sub) > 60: out[t] = sub
            except Exception as exc:
                print(f"[warn] {t}: {exc}")
    return out


# ════════════════════════════ INDICATORS & DETECTION ════════════════════════════
def macd_hist(close: pd.Series) -> pd.Series:
    macd = close.ewm(span=FAST, adjust=False).mean() - close.ewm(span=SLOW, adjust=False).mean()
    return macd - macd.ewm(span=SIGNAL, adjust=False).mean()


def atr_series(df: pd.DataFrame) -> np.ndarray:
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / ATR_LEN, adjust=False, min_periods=ATR_LEN).mean().to_numpy()


@dataclass
class Event:
    kind: str            # "regular" | "triple"
    bar: int             # bar on which the signal fires (first uptick)
    prev_bar: int
    cur_bar: int
    dist: int
    ratio: float
    grade_a: bool
    triple: bool


def detect_signals(h: np.ndarray, px: np.ndarray) -> list[Event]:
    """Bullish divergences on histogram `h` with price extremes `px` (use -h/-highs for bearish).
    Causal: an event at bar i uses only data up to i."""
    events: list[Event] = []
    cur = prev = prev2 = None
    up_run = up_bars = 0
    for i in range(len(h)):
        if np.isnan(h[i]): continue
        hp = h[i - 1] if i > 0 else np.nan
        if h[i] > 0: up_run += 1

        if h[i] < 0 and not (hp < 0):                       # a new negative region begins
            up_bars, up_run = up_run, 0
            cur = {"val": h[i], "bar": i, "px": px[i], "ok": not np.isnan(hp)}
        elif h[i] < 0 and cur is not None:
            if h[i] < cur["val"]: cur["val"], cur["bar"] = h[i], i
            cur["px"] = min(cur["px"], px[i])

        # first uptick after the region's trough (may be the bar that crosses zero)
        if cur is not None and h[i] > hp and hp == cur["val"] and cur["bar"] == i - 1 and cur["ok"] \
                and prev is not None and prev["ok"] and up_bars >= MIN_RALLY:
            regular = cur["val"] > prev["val"] and cur["px"] < prev["px"] and cur["bar"] - prev["bar"] <= MAX_BETWEEN
            triple = bool(TRIPLE and prev2 is not None and prev2["ok"]
                          and prev["val"] > prev2["val"] and prev["px"] < prev2["px"]    # 1st divergence ...
                          and cur["px"] < prev["px"] and cur["val"] > prev2["val"]       # ... aborted; 3rd shallower than 1st
                          and cur["val"] / prev2["val"] <= MAX_RATIO                    # keep the 'half the size' quality bar
                          and cur["bar"] - prev2["bar"] <= 2 * MAX_BETWEEN)
            dist = cur["bar"] - prev["bar"]
            ratio = cur["val"] / prev["val"]
            grade_a = regular and MIN_DIST <= dist <= MAX_DIST and ratio <= MAX_RATIO
            if grade_a:
                events.append(Event("triple" if triple else "regular", i, prev["bar"], cur["bar"], dist, ratio, True, triple))
            elif triple:
                events.append(Event("triple", i, prev["bar"], cur["bar"], dist, cur["val"] / prev2["val"], False, True))

        if h[i] >= 0 and hp < 0 and cur is not None:         # region ended
            prev2, prev = prev, dict(cur)
    return events


# ════════════════════════════ STATE ════════════════════════════
def _read(path: Path, default):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def _write(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def load_state() -> tuple[dict, dict]:
    st = _read(STATE_FILE, {})
    pos = _read(POS_FILE, {})
    if not isinstance(st, dict): st = {}
    if not isinstance(pos, dict): pos = {}
    if st.get("v") != 2:                                     # migrate the v1 files (alerted/pending + old positions)
        new_pos = {}
        for sym, p in pos.items():
            if "side" in p: new_pos[sym] = p; continue
            side = 1 if p.get("bullish") else -1
            risk = abs(p["entry"] - p["stop"]) or 1e-9
            new_pos[sym] = {"sym": sym, "side": side, "kind": "regular", "entry": p["entry"], "stop": p["stop"],
                            "init_stop": p["stop"], "risk": risk, "target": p["target"], "entry_date": "?",
                            "bars_held": p.get("days_held", 0), "mfe": 0.0, "setup": None,
                            "exit_next_open": None, "triple": False}
        pos = new_pos
        st = {"v": 2, "last_bar": {}, "setups": {}, "closed": []}
    st.setdefault("last_bar", {}); st.setdefault("setups", {}); st.setdefault("closed", [])
    return st, pos


def save_state(st: dict, pos: dict) -> None:
    _write(STATE_FILE, st)
    _write(POS_FILE, pos)


# ════════════════════════════ ENGINE ════════════════════════════
@dataclass
class Alert:
    market: str
    text: str
    kind: str            # signal | entry | hound | exit | info
    bar: int
    sym: str
    key: str | None = None


class Bars:
    """Thin wrapper so engine code reads cleanly."""
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.O, self.H, self.L, self.C = (df[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
        self.dates = [d.strftime("%Y-%m-%d") for d in df.index]
        self.atr = atr_series(df)

    # price travelled in direction `sd` up to x / against `sd` down to x
    def hit_fav(self, sd, k, x): return self.H[k] >= x if sd > 0 else self.L[k] <= x
    def hit_adv(self, sd, k, x): return self.L[k] <= x if sd > 0 else self.H[k] >= x
    def fill_fav(self, sd, k, x): return max(self.O[k], x) if sd > 0 else min(self.O[k], x)
    def fill_adv(self, sd, k, x): return min(self.O[k], x) if sd > 0 else max(self.O[k], x)


def nic_stop(b: Bars, sym: str, sd: int, ev: Event, k: int, trigger: float, level: float, atr: float) -> float:
    """Nic's stop: one tick beyond the SECOND-most-extreme swing in the divergence area, so we are
    out before the crowd's stops (beyond `level`) are run. Never tighter than MIN_RISK_ATR and
    never beyond the crowd's level."""
    tick = tick_size(sym, level)
    lo = ev.prev_bar
    ext = b.L if sd > 0 else b.H
    swings = []
    for j in range(max(lo, 1), k):                           # local extremes, signal bar excluded
        if sd > 0 and ext[j] < ext[j - 1] and ext[j] < ext[j + 1]: swings.append(ext[j])
        if sd < 0 and ext[j] > ext[j - 1] and ext[j] > ext[j + 1]: swings.append(ext[j])
    swings = [x for x in swings if (x > level if sd > 0 else x < level)]   # drop the crowd's extreme itself
    raw = (min(swings) if sd > 0 else max(swings)) if swings else level
    nic = raw - sd * tick
    if not np.isnan(atr):
        nic = min(nic, trigger - MIN_RISK_ATR * atr) if sd > 0 else max(nic, trigger + MIN_RISK_ATR * atr)
    nic = avoid_round(nic, tick, sd)
    return max(nic, level - tick) if sd > 0 else min(nic, level + tick)


def new_setup(sym: str, sd: int, ev: Event, b: Bars, k: int) -> dict:
    tick = tick_size(sym, b.C[k])
    trigger = b.H[k] + tick if sd > 0 else b.L[k] - tick
    seg = slice(ev.prev_bar, k + 1)
    level = float(b.L[seg].min() if sd > 0 else b.H[seg].max())    # the crowd's stop level = the hound level
    atr = float(b.atr[k]) if not np.isnan(b.atr[k]) else float("nan")
    nic = nic_stop(b, sym, sd, ev, k, trigger, level, atr)
    return {"sym": sym, "side": sd, "sig_date": b.dates[k], "trigger": trigger, "nic": nic, "level": level,
            "tick": tick, "atr": None if np.isnan(atr) else atr, "age": 0, "reg": "armed", "entered": False,
            "pend": False, "hound": False, "hpend": False, "triple": ev.triple, "dist": ev.dist, "ratio": ev.ratio,
            "grade_a": ev.grade_a}


def hound_trigger(s: dict) -> float:
    return s["level"] - s["side"] * s["tick"]


def open_position(sym, pos, kind, sd, fill, stop, target, date, setup_key, triple=False) -> dict:
    risk = abs(fill - stop)
    p = {"sym": sym, "side": sd, "kind": kind, "entry": fill, "stop": stop, "init_stop": stop, "risk": risk,
         "target": target, "entry_date": date, "bars_held": 0, "mfe": 0.0, "setup": setup_key,
         "exit_next_open": None, "triple": triple}
    pos[sym] = p
    return p


def close_position(st, pos, alerts, sym, p, price, reason, b: Bars, k):
    sd, entry, risk = p["side"], p["entry"], p["risk"]
    pl = sd * (price / entry - 1) * 100
    r = sd * (price - entry) / risk if risk > 0 else 0.0
    won = pl > 0
    head = {"target": "🎯 TARGET HIT", "time": "⏱ TIME EXIT", "manual": "✋ CLOSED", "stop": "🚪 STOP HIT"}[reason]
    if reason == "stop" and won: head = "🛡 PROTECTIVE STOP HIT"
    tag = "HOUND REVERSAL" if p["kind"] == "hound" else "DIVERGENCE"
    alerts.append(Alert(market_of(sym),
                        f"{head} · {sym} ({tag} {'LONG' if sd > 0 else 'SHORT'})\n"
                        f"Exit {fp(sym, price)} on {b.dates[k]} | {'PROFIT 🟢' if won else 'LOSS 🔴'} {pl:+.2f}% ({r:+.2f}R)\n"
                        f"Entry {fp(sym, entry)} | Held {p['bars_held']} bars",
                        "exit", k, sym))
    st["closed"].append({"sym": sym, "kind": p["kind"], "side": sd, "entry": entry, "exit": price,
                         "entry_date": p["entry_date"], "exit_date": b.dates[k], "reason": reason,
                         "pl_pct": round(pl, 3), "r": round(r, 3)})
    st["closed"] = st["closed"][-200:]
    s = st["setups"].get(p.get("setup")) if p.get("setup") else None
    if s is not None and p["kind"] == "regular":
        s["reg"] = {"stop": "stopped", "target": "target", "time": "time", "manual": "time"}[reason]
        if p["mfe"] >= CUFF_R * risk:                        # the divergence delivered a move: it did not abort
            s["reg"] = "target"
    pos.pop(sym, None)


def step_position(st, pos, alerts, sym, p, b: Bars, k, entry_bar=False, check_stop=True):
    """Advance an open position through bar k (stop is evaluated BEFORE it is moved)."""
    sd = p["side"]
    if p.get("exit_next_open") and not entry_bar:
        close_position(st, pos, alerts, sym, p, float(b.O[k]), p["exit_next_open"], b, k)
        return
    if check_stop:
        if b.hit_adv(sd, k, p["stop"]):                      # worst case first: stop before target
            close_position(st, pos, alerts, sym, p, float(b.fill_adv(sd, k, p["stop"])), "stop", b, k)
            return
        if b.hit_fav(sd, k, p["target"]):
            close_position(st, pos, alerts, sym, p, float(b.fill_fav(sd, k, p["target"])), "target", b, k)
            return
    p["bars_held"] += 1
    p["mfe"] = max(p["mfe"], sd * (float(b.C[k]) - p["entry"]))
    if p["mfe"] >= CUFF_R * p["risk"]:                       # "cuff" the trade, then protect a third of the profit
        tick = tick_size(sym, p["entry"])
        cand = p["entry"] + sd * max(tick, PROTECT_FRAC * p["mfe"])
        if (cand > p["stop"]) if sd > 0 else (cand < p["stop"]):   # only ever move the stop with the trade
            p["stop"] = cand
    if p["bars_held"] >= MAX_HOLD:
        p["exit_next_open"] = "time"


def arm_text(sym, s) -> str:
    sd = s["side"]
    tag = "TRIPLE DIVERGENCE" if s["triple"] else "DIVERGENCE"
    grade = " [GRADE A]" if s["grade_a"] else ""
    extra = (f"Bars {s['dist']} | Ratio {s['ratio']:.2f}" if s["grade_a"]
             else f"3rd extreme vs 1st: {s['ratio']:.2f}")
    txt = (f"⚪ {'BULLISH' if sd > 0 else 'BEARISH'} {tag}{grade} · {sym}\n"
           f"First {'uptick' if sd > 0 else 'downtick'} on {s['sig_date']}. {extra}\n"
           f"Order: {side_name(sd)} STOP at {fp(sym, s['trigger'])} (valid {ENTRY_WINDOW} bars)\n"
           f"Nic's stop: {fp(sym, s['nic'])}")
    if HOUND:
        txt += (f"\n🐕 Hound level: {fp(sym, s['level'])} – if price {'breaks below' if sd > 0 else 'breaks above'} "
                f"it the divergence has ABORTED → stop-and-reverse {'SHORT' if sd > 0 else 'BUY'}")
    return txt


def fire_hound(st, pos, alerts, sym, key, s, b: Bars, k, fill: float):
    """The divergence aborted: reverse into the new trend (Elder's one stop-and-reverse exception)."""
    sd = s["side"]
    hs = -sd                                                 # side of the reverse trade
    s["hound"] = True
    entered_note = "Original trade was stopped out." if s["reg"] == "stopped" else (
        "Original order never triggered." if not s["entered"] else "Original trade closed.")
    atr = s.get("atr") or (float(b.atr[k]) if not np.isnan(b.atr[k]) else None)
    stop_raw = s["trigger"]                                  # failed signal bar's trigger: above it the abort failed
    risk = abs(stop_raw - fill)
    if atr:
        risk = min(max(risk, HOUND_MIN_ATR * atr), HOUND_MAX_ATR * atr)
    if risk <= 0: risk = max(s["tick"] * 10, 1e-9)
    stop = avoid_round(fill - hs * risk, s["tick"], hs)
    risk = abs(fill - stop)
    target = fill + hs * HOUND_TARGET_R * risk
    head = f"🐕 HOUND OF THE BASKERVILLES · {sym}\n{'Bullish' if sd > 0 else 'Bearish'} divergence of {s['sig_date']} ABORTED " \
           f"(price {'broke below' if sd > 0 else 'broke above'} {fp(sym, s['level'])}). {entered_note}\n"
    if sym in pos:
        alerts.append(Alert(market_of(sym), head + f"Already in a {pos[sym]['kind']} trade – no reversal taken. "
                            f"Would have been {side_name(hs)} at {fp(sym, fill)}.", "hound", k, sym, key))
        return
    open_position(sym, pos, "hound", hs, fill, stop, target, b.dates[k], key, s["triple"])
    alerts.append(Alert(market_of(sym), head +
                        f"↩️ REVERSE: {side_name(hs)} {sym} at {fp(sym, fill)}\n"
                        f"Stop: {fp(sym, stop)} ({risk / fill * 100:.2f}% risk)\n"
                        f"Target ({HOUND_TARGET_R:g}R): {fp(sym, target)}\n"
                        f"Hound trades are rare – keep the size normal, stops tight.",
                        "hound", k, sym, key))
    p = pos[sym]
    step_position(st, pos, alerts, sym, p, b, k, entry_bar=True, check_stop=False)   # count the entry bar, skip intrabar ambiguity


def process_bar(st, pos, alerts, sym, b: Bars, k, sig_bull, sig_bear, confirm: bool):
    mkt = market_of(sym)

    # 1. open position first (stop before anything else)
    if sym in pos:
        step_position(st, pos, alerts, sym, pos[sym], b, k)

    # 2. setups of this symbol, oldest first
    keys = sorted((x for x, s in st["setups"].items() if s["sym"] == sym), key=lambda x: st["setups"][x]["sig_date"])
    for key in keys:
        s = st["setups"][key]
        s["age"] += 1
        sd = s["side"]

        # 2a. regular entry
        if s["reg"] == "armed":
            if s["age"] > ENTRY_WINDOW:
                s["reg"] = "expired"
            elif sym not in pos:
                fill = None
                if s["pend"]:                                # confirmed on the previous close → open fill
                    fill = float(b.O[k]); s["pend"] = False
                elif b.hit_fav(sd, k, s["trigger"]):
                    beyond = (b.C[k] >= s["trigger"]) if sd > 0 else (b.C[k] <= s["trigger"])
                    if not confirm:
                        fill = float(b.fill_fav(sd, k, s["trigger"]))
                    elif beyond:
                        s["pend"] = True
                        alerts.append(Alert(mkt, f"⏳ {side_name(sd)} CONFIRMED · {sym}\nClosed beyond {fp(sym, s['trigger'])} on "
                                            f"{b.dates[k]}. Enter at next open, stop {fp(sym, s['nic'])}.", "entry", k, sym, key))
                if fill is not None and abs(fill - s["nic"]) > 0 and (fill > s["nic"] if sd > 0 else fill < s["nic"]):
                    risk = abs(fill - s["nic"])
                    target = fill + sd * TARGET_R * risk
                    p = open_position(sym, pos, "regular", sd, fill, s["nic"], target, b.dates[k], key, s["triple"])
                    s["reg"], s["entered"] = "open", True
                    tag = "TRIPLE " if s["triple"] else ""
                    alerts.append(Alert(mkt, f"{'🟢 BUY' if sd > 0 else '🔴 SHORT'} {sym} · {tag}DIVERGENCE TRIGGERED\n"
                                        f"Entry {fp(sym, fill)} on {b.dates[k]}\nStop {fp(sym, s['nic'])} (Nic's) | "
                                        f"Target {fp(sym, target)} ({TARGET_R:g}R)\nRisk {risk / fill * 100:.2f}%",
                                        "entry", k, sym, key))
                    step_position(st, pos, alerts, sym, p, b, k, entry_bar=True)   # same-bar stop/target check
            elif sym in pos and s["age"] <= ENTRY_WINDOW and not s.get("blocked"):
                s["blocked"] = True
                alerts.append(Alert(mkt, f"ℹ️ {side_name(sd)} signal on {sym} ({s['sig_date']}) ignored – already in a "
                                    f"{pos[sym]['kind']} trade.", "info", k, sym, key))

        # 2b. Hound of the Baskervilles: did the divergence abort?
        watch = (HOUND and not s["hound"] and s["reg"] != "target" and s["age"] <= HOUND_WINDOW
                 and not (HOUND_REQUIRE_ENTRY and not s["entered"])
                 and not (sym in pos and pos[sym].get("setup") == key))     # original trade must be out first
        if watch:
            ht = hound_trigger(s)
            if s["hpend"]:
                s["hpend"] = False
                fire_hound(st, pos, alerts, sym, key, s, b, k, float(b.O[k]))
            elif b.hit_adv(sd, k, ht):
                beyond = (b.C[k] <= ht) if sd > 0 else (b.C[k] >= ht)
                if not confirm:
                    fire_hound(st, pos, alerts, sym, key, s, b, k, float(b.fill_adv(sd, k, ht)))
                elif beyond:
                    s["hpend"] = True
                    alerts.append(Alert(mkt, f"🐕 HOUND CONFIRMED · {sym}\n{s['sig_date']} divergence aborted – closed beyond "
                                        f"{fp(sym, ht)}. {side_name(-sd)} at next open.", "hound", k, sym, key))

    # 3. new divergence signals on this bar
    for sd, sigs in ((1, sig_bull), (-1, sig_bear)):
        ev = sigs.get(k)
        if ev is None: continue
        key = f"{'bull' if sd > 0 else 'bear'}|{sym}|{b.dates[k]}"
        if key in st["setups"]: continue
        s = new_setup(sym, sd, ev, b, k)
        if (s["nic"] >= s["trigger"]) if sd > 0 else (s["nic"] <= s["trigger"]): continue
        st["setups"][key] = s
        alerts.append(Alert(mkt, arm_text(sym, s), "signal", k, sym, key))

    # 4. prune finished setups
    for key in keys + [x for x in st["setups"] if x not in keys and st["setups"][x]["sym"] == sym]:
        s = st["setups"].get(key)
        if s is None: continue
        in_trade = sym in pos and pos[sym].get("setup") == key
        if not in_trade and (s["age"] > max(HOUND_WINDOW, ENTRY_WINDOW) or s["reg"] == "target" or s["hound"]
                             or (not HOUND and s["reg"] in ("stopped", "expired", "time"))):
            del st["setups"][key]


def process_symbol(sym: str, df: pd.DataFrame, st: dict, pos: dict, confirm: bool) -> list[Alert]:
    b = Bars(df)
    n = len(df)
    last_s = st["last_bar"].get(sym)
    first_run = last_s is None
    if first_run:
        start = max(1, n - (1 if sym in pos else CATCHUP_BARS))
    else:
        start = max(1, int(np.searchsorted(np.array(b.dates), last_s, side="right")))
    if start >= n:
        return []
    h = macd_hist(df["Close"]).to_numpy()
    sig_bull = {e.bar: e for e in detect_signals(h, b.L)}
    sig_bear = {e.bar: e for e in detect_signals(-h, -b.H)}
    alerts: list[Alert] = []
    for k in range(start, n):
        process_bar(st, pos, alerts, sym, b, k, sig_bull, sig_bear, confirm)
    st["last_bar"][sym] = b.dates[n - 1]
    if first_run:                                            # catch-up: keep only what is still actionable
        def alive(a: Alert) -> bool:
            if a.bar == n - 1 or a.kind == "info": return a.bar == n - 1
            if a.kind == "signal": return a.key in st["setups"] and st["setups"][a.key]["reg"] == "armed"
            want = "regular" if a.kind == "entry" else "hound"
            return sym in pos and pos[sym].get("setup") == a.key and pos[sym]["kind"] == want
            return False
        alerts = [a for a in alerts if alive(a)]
    return alerts


# ════════════════════════════ RUN ════════════════════════════
def scan(tickers: list[str], confirm: bool, st: dict, pos: dict, now_utc: datetime):
    data = download(tickers, now_utc)
    alerts: list[Alert] = []
    stats = {m: {"requested": 0, "scanned": 0, "alerts": 0} for m in MARKETS}
    for t in tickers: stats[market_of(t)]["requested"] += 1
    for t, df in data.items():
        try:
            got = process_symbol(t, df, st, pos, confirm)
        except Exception as exc:
            print(f"[warn] {t}: {type(exc).__name__}: {exc}")
            continue
        stats[market_of(t)]["scanned"] += 1
        stats[market_of(t)]["alerts"] += len(got)
        alerts += got
    for sym, p in pos.items():
        if sym in tickers and sym not in data:
            alerts.append(Alert(market_of(sym), f"⚠️ No data for open {p['kind']} position {sym} – check it manually.",
                                "info", -1, sym))
    return alerts, stats


def status_text(st: dict, pos: dict) -> str:
    lines = [f"Open positions: {len(pos)}"]
    for sym, p in pos.items():
        lines.append(f"  {sym} {'LONG' if p['side'] > 0 else 'SHORT'} [{p['kind']}] entry {fp(sym, p['entry'])} "
                     f"stop {fp(sym, p['stop'])} target {fp(sym, p['target'])} held {p['bars_held']}")
    lines.append(f"Watched setups: {len(st['setups'])}")
    for key, s in st["setups"].items():
        lines.append(f"  {key} reg={s['reg']} age={s['age']} trigger {fp(s['sym'], s['trigger'])} "
                     f"hound level {fp(s['sym'], s['level'])}{' TRIPLE' if s['triple'] else ''}")
    closed = st["closed"][-10:]
    if closed:
        lines.append("Last closed trades:")
        for c in closed:
            lines.append(f"  {c['sym']} {c['kind']} {c['entry_date']}→{c['exit_date']} {c['reason']} {c['pl_pct']:+.2f}% ({c['r']:+.2f}R)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Elder MACD divergence scanner with Hound of the Baskervilles tracking")
    ap.add_argument("--tickers", help="comma separated; default = watchlists")
    ap.add_argument("--confirm", action="store_true", help="require a CLOSE beyond the trigger; enter at next open")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--close", metavar="SYM", help="manually close a tracked position")
    ap.add_argument("--price", type=float, help="exit price for --close")
    ap.add_argument("--dry-run", action="store_true", help="print alerts, do not send or save anything")
    args = ap.parse_args()

    st, pos = load_state()
    if args.status:
        print(status_text(st, pos)); return
    if args.close:
        sym = clean(args.close)
        if sym not in pos: print(f"{sym} is not an open position"); return
        p = pos.pop(sym)
        price = args.price or p["entry"]
        pl = p["side"] * (price / p["entry"] - 1) * 100
        st["closed"].append({"sym": sym, "kind": p["kind"], "side": p["side"], "entry": p["entry"], "exit": price,
                             "entry_date": p["entry_date"], "exit_date": "manual", "reason": "manual",
                             "pl_pct": round(pl, 3), "r": round(p["side"] * (price - p["entry"]) / p["risk"], 3)})
        save_state(st, pos)
        print(f"Closed {sym} at {price} ({pl:+.2f}%)"); return

    tickers = [clean(t) for t in args.tickers.split(",")] if args.tickers else load_watchlists()
    if not tickers: tickers = ["AAPL", "MSFT", "NVDA", "SPY"]
    now_utc = datetime.now(timezone.utc)
    counts = {m: sum(1 for t in tickers if market_of(t) == m) for m in MARKETS}
    send_telegram("🔄 Elder Divergence Scan Started\nTickers: %d (%s)\nOpen positions: %d | Watched setups: %d\nEntry: %s | Hound: %s"
                  % (len(tickers), ", ".join(f"{m} {c}" for m, c in counts.items()), len(pos), len(st["setups"]),
                     "close-confirmed" if args.confirm else "stop order", "on" if HOUND else "off"), dry=args.dry_run)

    alerts, stats = scan(tickers, args.confirm, st, pos, now_utc)

    for m in MARKETS:
        chunk = ""
        for a in (x for x in alerts if x.market == m):
            if len(chunk) + len(a.text) > 3800:
                send_telegram(chunk, m, args.dry_run); chunk = ""
            chunk += a.text + "\n\n"
        if chunk: send_telegram(chunk, m, args.dry_run)

    if not args.dry_run:
        save_state(st, pos)

    for m in MARKETS:
        s = stats[m]
        if not s["requested"]: continue
        low = "\n⚠️ Many tickers returned no data." if s["scanned"] < 0.7 * s["requested"] else ""
        send_telegram(f"✅ {ICON[m]} {m.upper()} Scan Complete\nScanned {s['scanned']} of {s['requested']} tickers.\n"
                      f"{s['alerts']} alert(s).{low}", m, args.dry_run)
    print("Done. " + ", ".join(f"{m}: {stats[m]['scanned']}/{stats[m]['requested']}, {stats[m]['alerts']} alert(s)"
                               for m in MARKETS if stats[m]["requested"]))


if __name__ == "__main__":
    main()
