#!/usr/bin/env python3
"""
Elder MACD-Histogram Divergence Scanner (Chapter 23) - Live Tracker
===================================================================
Scans all 5 markets. Tracks open positions, moves stops (Nic's Stop), 
and sends exit alerts with P&L.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ════════════════════════════ CONFIG ════════════════════════════
FAST, SLOW, SIGNAL = 12, 26, 9
MIN_DIST, MAX_DIST = 20, 40
MAX_RATIO = 0.5
MIN_RALLY = 1
MAX_BETWEEN = 100
HOUND_WINDOW = 30

STATE_FILE = Path("div_state.json")
POS_FILE = Path("div_positions.json")
CHUNK = 60
BAR_LENGTH = {"1d": "1D"}

MARKETS = ["etfs", "stocks", "crypto", "forex", "indices"]
ICON = {"etfs": "📊", "stocks": "📈", "crypto": "🪙", "forex": "💱", "indices": "🌍"}

ETFS = ["SPY", "QQQ", "DIA", "IWM", "MDY", "EFA", "EEM", "FXI", "EWZ", "EWJ", "EWG", "EWH", "SMH", "XLK", "XLF", "XLE", "XLV",
        "XLY", "XLP", "XLI", "XLU", "XLB"]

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
    stop = round(stop / tick) * tick
    if round(stop / tick) % 50 == 0:
        stop -= sgn * 6 * tick
    return stop

def clean(t) -> str:
    return str(t).strip().upper().replace(".", "-") if not str(t).strip().upper().endswith("=X") else str(t).strip().upper()

# ════════════════════════════ TELEGRAM ════════════════════════════
def creds(market: str | None) -> tuple[str | None, str | None]:
    m = market.upper() if market else None
    tok = ((os.getenv(f"DIV_{m}_TELEGRAM_BOT_TOKEN") if m else None) or os.getenv("DIV_TELEGRAM_BOT_TOKEN")
           or os.getenv("TELEGRAM_BOT_TOKEN"))
    chat = ((os.getenv(f"DIV_{m}_TELEGRAM_CHAT_ID") if m else None) or os.getenv("DIV_TELEGRAM_CHAT_ID")
            or os.getenv("TELEGRAM_CHAT_ID"))
    return tok, chat

def send_telegram(text: str, market: str | None = None) -> None:
    tok, chat = creds(market)
    if not tok or not chat:
        print(f"[no telegram creds] {text.replace(chr(10), ' | ')}")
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
    stocks = read_list(base / "stocks.json")
    forex = read_list(base / "forex.json")
    crypto = read_list(base / "crypto.json")
    indices = read_list(base / "indices.json")
    return list(dict.fromkeys(ETFS + stocks + crypto + forex + indices))

# ════════════════════════════ DATA ════════════════════════════
def drop_forming(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    if df.empty: return df
    ts = df.index[-1]
    now = pd.Timestamp.now(tz=ts.tz) if getattr(ts, "tzinfo", None) else pd.Timestamp.now()
    return df.iloc[:-1] if ts + pd.Timedelta(BAR_LENGTH[interval]) > now else df

def download(tickers: list[str], interval: str = "1d", period: str = "2y") -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), CHUNK):
        batch = tickers[i:i + CHUNK]
        raw = None
        for attempt in range(2):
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
                sub = sub.dropna(subset=["Close", "High", "Low"])
                sub = drop_forming(sub, interval)
                if len(sub) > 50: out[t] = sub
            except Exception as exc:
                print(f"[warn] {t}: {exc}")
    return out

# ════════════════════════════ INDICATORS & DETECTION ════════════════════════════
def macd_hist(close: pd.Series) -> pd.Series:
    ema_f = close.ewm(span=FAST, adjust=False).mean()
    ema_s = close.ewm(span=SLOW, adjust=False).mean()
    macd = ema_f - ema_s
    return macd - macd.ewm(span=SIGNAL, adjust=False).mean()

@dataclass
class Event:
    kind: str
    bar: int
    grade_a: bool = False
    prev_bar: int = -1
    cur_bar: int = -1
    prev_val: float = np.nan
    cur_val: float = np.nan
    prev_px: float = np.nan
    cur_px: float = np.nan
    dist: int = 0
    ratio: float = np.nan

def detect_divergence(h: np.ndarray, px: np.ndarray) -> list[Event]:
    events: list[Event] = []
    cur = prev = None
    up_run = up_bars = 0
    level = None
    level_bar = -1

    for i in range(len(h)):
        if np.isnan(h[i]): continue
        hp = h[i - 1] if i > 0 else np.nan

        if level is not None:
            if px[i] < level:
                events.append(Event("hound", i))
                level = None
            elif i - level_bar > HOUND_WINDOW:
                level = None

        if h[i] > 0: up_run += 1

        neg_start = h[i] < 0 and not (hp < 0)
        neg_end = h[i] >= 0 and hp < 0

        if neg_start:
            up_bars, up_run = up_run, 0
            cur = {"val": h[i], "bar": i, "px": px[i], "ok": not np.isnan(hp), "start": i}
        elif h[i] < 0 and cur is not None:
            if h[i] < cur["val"]:
                cur["val"], cur["bar"] = h[i], i
            cur["px"] = min(cur["px"], px[i])

        tick = h[i] < 0 and h[i] > hp
        if tick and cur is not None and hp == cur["val"] and cur["bar"] == i - 1:
            if (cur["ok"] and prev is not None and prev["ok"]
                    and cur["val"] > prev["val"]
                    and cur["px"] < prev["px"]
                    and up_bars >= MIN_RALLY
                    and cur["bar"] - prev["bar"] <= MAX_BETWEEN):
                dist = cur["bar"] - prev["bar"]
                ratio = cur["val"] / prev["val"]
                grade_a = MIN_DIST <= dist <= MAX_DIST and ratio <= MAX_RATIO
                
                if grade_a:
                    events.append(Event("signal", i, True, prev["bar"], cur["bar"],
                                        prev["val"], cur["val"], prev["px"], cur["px"],
                                        dist, ratio))
                    level, level_bar = cur["px"], i

        if neg_end and cur is not None:
            prev = dict(cur)
    return events

# ════════════════════════════ STATE & TRACKING ════════════════════════════
def load_state() -> dict:
    try: 
        data = json.loads(STATE_FILE.read_text())
        return data if isinstance(data, dict) else {"alerted": [], "pending": {}}
    except: 
        return {"alerted": [], "pending": {}}

def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=1))

def load_pos() -> dict:
    try: return json.loads(POS_FILE.read_text())
    except: return {}

def save_pos(pos: dict) -> None:
    POS_FILE.write_text(json.dumps(pos, indent=1))

def manage_positions(data: dict, positions: dict) -> list[str]:
    """Check open divergence trades for Stops or Targets."""
    exits = []
    to_remove = []
    
    for sym, p in positions.items():
        if sym not in data: continue
        df = data[sym]
        current_low = float(df["Low"].iloc[-1])
        current_high = float(df["High"].iloc[-1])
        current_close = float(df["Close"].iloc[-1])
        
        p["days_held"] = p.get("days_held", 0) + 1
        entry = p["entry"]
        stop = p["stop"]
        target = p["target"]
        bullish = p["bullish"]
        
        hit_stop = (current_low <= stop) if bullish else (current_high >= stop)
        hit_target = (current_high >= target) if bullish else (current_low <= target)
        
        if hit_stop:
            to_remove.append(sym)
            pl = ((stop / entry) - 1) * 100 if bullish else ((entry / stop) - 1) * 100
            exits.append(f"🚪 STOP HIT · {sym}\nExit: {fp(sym, stop)} | Result: LOSS 🔴 {pl:+.2f}%\nHeld: {p['days_held']} days")
        elif hit_target:
            to_remove.append(sym)
            pl = ((target / entry) - 1) * 100 if bullish else ((entry / target) - 1) * 100
            exits.append(f"🎯 TARGET HIT · {sym}\nExit: {fp(sym, target)} | Result: PROFIT 🟢 {pl:+.2f}%\nHeld: {p['days_held']} days")
            
    for sym in to_remove:
        del positions[sym]
        
    return exits

# ════════════════════════════ SCANNER ════════════════════════════
def scan_divergence(tickers: list[str], confirm: bool, state: dict, positions: dict):
    data = download(tickers, "1d", "2y")
    alerts: dict[str, list[str]] = {m: [] for m in MARKETS}
    stats = {m: {"requested": 0, "scanned": 0, "signals": 0} for m in MARKETS}

    # 1. Manage existing positions
    exit_msgs = manage_positions(data, positions)
    for msg in exit_msgs:
        t = msg.split("· ")[1].split("\n")[0]
        alerts[market_of(t)].append(msg)

    # Prune old pending setups
    today = pd.Timestamp.now().normalize()
    for sym in list(state["pending"].keys()):
        if (today - pd.Timestamp(state["pending"][sym]["date"])).days > 14:
            del state["pending"][sym]

    for t, df in data.items():
        mkt = market_of(t)
        stats[mkt]["requested"] += 1
        stats[mkt]["scanned"] += 1
        last = len(df) - 1
        
        h = macd_hist(df["Close"]).to_numpy()
        lows, highs = df["Low"].to_numpy(), df["High"].to_numpy()
        
        bull_events = detect_divergence(h, lows)
        bear_events = detect_divergence(-h, -highs)
        
        for events, bullish in [(bull_events, True), (bear_events, False)]:
            for ev in events:
                if last - ev.bar > 5: continue 
                
                key = f"{'bull' if bullish else 'bear'}_{ev.kind}|{t}|{ev.bar}"
                trigger_px = (df["High"].iloc[ev.bar] + tick_size(t, df["High"].iloc[ev.bar])) if bullish else (df["Low"].iloc[ev.bar] - tick_size(t, df["Low"].iloc[ev.bar]))
                
                breakout = (df["High"].iloc[last] >= trigger_px) if bullish else (df["Low"].iloc[last] <= trigger_px)
                confirmed_close = (df["Close"].iloc[last] >= trigger_px) if bullish else (df["Close"].iloc[last] <= trigger_px)
                
                if ev.kind == "hound":
                    if key in state["alerted"]: continue
                    direction = "SHORT" if bullish else "BUY"
                    alerts[mkt].append(f"🟠 HOUND OF THE BASKERVILLES: Grade A Divergence ABORTED\n{t} | Look for {direction} opportunity.")
                    state["alerted"].append(key)
                    stats[mkt]["signals"] += 1
                    continue
                    
                if ev.kind == "signal" and t not in positions:
                    if key in state["alerted"]: continue
                    
                    if breakout and (confirmed_close or not confirm):
                        start, end = min(ev.prev_bar, ev.cur_bar), ev.cur_bar
                        nic_raw = df["Low"].iloc[start:end+1].min() if bullish else df["High"].iloc[start:end+1].max()
                        nic = avoid_round(nic_raw - tick_size(t, nic_raw), tick_size(t, nic_raw), 1) if bullish else avoid_round(nic_raw + tick_size(t, nic_raw), tick_size(t, nic_raw), -1)
                        
                        # Target: For Divergence, the target is usually the opposite swing or a set R:R.
                        # We will use a 2R target (2x the distance from entry to stop).
                        risk = abs(trigger_px - nic)
                        target = trigger_px + (risk * 2) if bullish else trigger_px - (risk * 2)
                        
                        msg = (f"{'🟢 BUY' if bullish else '🔴 SHORT'} {t} [GRADE A]\n"
                               f"MACD-H Divergence CONFIRMED!\n"
                               f"Entry: {fp(t, trigger_px)} (Closed beyond trigger)\n"
                               f"Stop Loss: {fp(t, nic)}\n"
                               f"Target (2R): {fp(t, target)}\n"
                               f"Bars: {ev.dist} | Ratio: {ev.ratio:.2f}\n\n"
                               f"📈 Trade is now being tracked.")
                        alerts[mkt].append(msg)
                        state["alerted"].append(key)
                        if t in state["pending"]: del state["pending"][t]
                        stats[mkt]["signals"] += 1
                        
                        positions[t] = {
                            "entry": trigger_px,
                            "stop": nic,
                            "target": target,
                            "bullish": bullish,
                            "days_held": 0
                        }
                        
                    elif breakout and confirm and not confirmed_close:
                        if t not in state["pending"] or state["pending"][t]["key"] != key:
                            direction = "BUY" if bullish else "SHORT"
                            msg = (f"⏳ PENDING {direction} {t} [GRADE A]\n"
                                   f"Broke trigger {fp(t, trigger_px)}, but closed inside.\n"
                                   f"Waiting for next bar to CLOSE beyond trigger.")
                            alerts[mkt].append(msg)
                            state["pending"][t] = {"key": key, "date": str(df.index[last].date()), "trigger": trigger_px, "bullish": bullish}
                            stats[mkt]["signals"] += 1

    return alerts, stats

# ════════════════════════════ MAIN ════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="Elder MACD Divergence Scanner (Strict Grade A)")
    ap.add_argument("--tickers")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    
    tickers = [clean(t) for t in args.tickers.split(",")] if args.tickers else load_watchlists()
    if not tickers: tickers = ["AAPL", "MSFT", "NVDA", "SPY"]
    
    n_st = sum(1 for t in tickers if market_of(t) == "stocks")
    n_fx = sum(1 for t in tickers if market_of(t) == "forex")
    n_cr = sum(1 for t in tickers if market_of(t) == "crypto")
    n_in = sum(1 for t in tickers if market_of(t) == "indices")
    n_et = sum(1 for t in tickers if market_of(t) == "etfs")
    
    state = load_state()
    positions = load_pos()
    
    send_telegram(f"🔄 Elder Divergence Scan Started\n"
                  f"Tickers: {len(tickers)} (etfs {n_et}, stocks {n_st}, crypto {n_cr}, forex {n_fx}, indices {n_in})\n"
                  f"Tracking: {len(positions)} open position(s)\n"
                  f"Confirmation: {'Require CLOSE' if args.confirm else 'Tick Breakout'}")
    print(f"Scan started. Tracking {len(positions)} positions...")
    
    alerts, stats = scan_divergence(tickers, args.confirm, state, positions)
    
    for m in MARKETS: # Send alerts per market
        chunk = ""
        for a in alerts[m]:
            if len(chunk) + len(a) > 3800:
                send_telegram(chunk, m)
                chunk = ""
            chunk += a + "\n\n"
        if chunk: send_telegram(chunk, m)
        
    save_state(state)
    save_pos(positions)
    
    for m in MARKETS:
        s = stats[m]
        if not s["requested"]: continue
        low = "\n⚠️ Many tickers returned no data." if s["scanned"] < 0.7 * s["requested"] else ""
        send_telegram(f"✅ {ICON[m]} {m.upper()} Scan Complete\nScanned {s['scanned']} of {s['requested']} tickers.\nFound {s['signals']} alert(s).{low}", m)
        
    print("Done. " + ", ".join(f"{m}: {stats[m]['scanned']}/{stats[m]['requested']} scanned, {stats[m]['signals']} alert(s)" for m in MARKETS if stats[m]['requested'] > 0))

if __name__ == "__main__":
    main()
