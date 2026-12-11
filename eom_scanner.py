#!/usr/bin/env python3
"""
Connors End-of-Month Scanner + Exit Tracker
===========================================
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# ════════════════════════════ CONFIG ════════════════════════════
SMA_TREND = 200
MIN_AVG_VOL = 250_000
VOL_LEN = 50
ENTRY_DAYS = range(24, 31)
MIN_DOWN = 1
HOLD_DAYS = 5
COOLDOWN_DAYS = 7
MAX_LIST = 30

STATE_FILE = Path("eom_state.json")
POS_FILE = Path("eom_positions.json")
NY = ZoneInfo("America/New_York")
CHUNK = 60
MAX_SENT = 5000

BASE = {22: (0.36, 52.17), 23: (0.45, 53.61), 24: (0.84, 57.94), 25: (1.23, 61.03), 26: (0.81, 57.32),
        27: (0.79, 57.56), 28: (0.69, 56.52), 29: (0.69, 56.83), 30: (0.79, 56.05), 31: (0.18, 49.51)}
DOWN1 = {22: (0.52, 54.10), 24: (0.89, 58.34), 25: (1.42, 62.77), 26: (0.99, 58.76), 27: (0.94, 58.78),
         28: (0.82, 58.08), 29: (0.55, 56.13), 30: (1.18, 59.52), 31: (0.68, 52.23)}
DOWN2 = {22: (0.77, 55.58), 23: (0.81, 56.55), 24: (1.09, 59.65), 25: (1.53, 63.53), 26: (1.22, 60.65),
         27: (1.11, 59.63), 28: (0.97, 59.00), 29: (0.63, 56.66), 30: (1.24, 59.16), 31: (1.16, 54.11)}
BASELINE_ALL = 0.25

def clean(t) -> str:
    s = str(t).strip().upper()
    return s if s.endswith("=X") else s.replace(".", "-")

def fp(sym: str, x: float) -> str:
    return f"{x:,.2f}" if sym.startswith("^") else f"${x:,.2f}"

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
    out = []
    for name in ("stocks", "indices"):
        out += read_list(base / f"{name}.json")
    return list(dict.fromkeys(out))

def creds():
    tok = os.getenv("EOM_TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("EOM_TELEGRAM_CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")
    return tok, chat

def send_telegram(text: str, dry: bool = False) -> None:
    tok, chat = creds()
    if dry or not tok or not chat:
        print(f"[{'dry-run' if dry else 'no telegram creds'}]\n{text}\n")
        return
    try:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": text[:4000]}, timeout=15)
        if not r.ok:
            print(f"[telegram error] {r.status_code} {r.text}")
    except Exception as exc:
        print(f"[telegram error] {exc}")
    time.sleep(0.5)

def parse_days(s: str) -> range:
    a, _, b = s.partition("-")
    return range(int(a), int(b or a) + 1)

def bar_complete(d: date, sym: str, now_utc: datetime) -> bool:
    et = now_utc.astimezone(NY)
    if d < et.date(): return True
    return d == et.date() and et.weekday() < 5 and (et.hour, et.minute) >= (16, 15)

def normalise(df: pd.DataFrame) -> pd.DataFrame:
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None: idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()

def download(symbols: list[str], now_utc: datetime, keep_forming: bool = False) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    print(f"Downloading {len(symbols)} symbols...")
    for i in range(0, len(symbols), CHUNK):
        batch = symbols[i:i + CHUNK]
        raw = None
        for _ in range(2):
            try:
                raw = yf.download(batch, period="2y", interval="1d", group_by="ticker",
                                  auto_adjust=True, progress=False, threads=True)
                break
            except Exception as exc:
                print(f"[warn] batch failed: {exc}")
                time.sleep(3)
        if raw is None or raw.empty: continue
        for s in batch:
            try:
                sub = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
                if isinstance(raw.columns, pd.MultiIndex) and s not in raw.columns.get_level_values(0): continue
                sub = normalise(sub.dropna(subset=["Close"]))
                if not keep_forming:
                    while len(sub) and not bar_complete(sub.index[-1].date(), s, now_utc):
                        sub = sub.iloc[:-1]
                if len(sub) > SMA_TREND + 5: out[s] = sub
            except Exception as exc:
                print(f"[warn] {s}: {exc}")
    return out

# ════════════════════════════ LOGIC ════════════════════════════
def evaluate(sym: str, df: pd.DataFrame, min_down: int) -> dict | None:
    if len(df) < SMA_TREND + 5: return None
    close = df["Close"].astype(float)
    c = float(close.iloc[-1])
    sma = float(close.rolling(SMA_TREND).mean().iloc[-1])
    if not c > sma: return None
    if not sym.startswith("^"):
        vol = df["Volume"].astype(float).iloc[-VOL_LEN - 1:-1].mean() if "Volume" in df else float("nan")
        if not vol >= MIN_AVG_VOL: return None
    else:
        vol = float("nan")
    n_down = 0
    arr = close.to_numpy()
    for i in range(len(arr) - 1, 0, -1):
        if arr[i] < arr[i - 1]: n_down += 1
        else: break
        if n_down >= 5: break
    if n_down < min_down: return None
    return {"sym": sym, "close": c, "n_down": n_down, "drop": (c / arr[-1 - n_down] - 1) * 100,
            "above_sma": (c / sma - 1) * 100, "vol": vol, "turbo": n_down >= 2}

def stats_line(day: int) -> str:
    parts = []
    if day in BASE: parts.append(f"all above 200-SMA {BASE[day][0]:+.2f}% ({BASE[day][1]:.0f}% up)")
    if day in DOWN1: parts.append(f"1+ down close {DOWN1[day][0]:+.2f}% ({DOWN1[day][1]:.0f}% up)")
    if day in DOWN2: parts.append(f"2+ down closes {DOWN2[day][0]:+.2f}% ({DOWN2[day][1]:.0f}% up)")
    if not parts: return ""
    return f"Book, day {day}, 5-day return (baseline +{BASELINE_ALL:.2f}%):\n  " + "\n  ".join(parts)

# ════════════════════════════ EXIT TRACKING (FIXED) ════════════════════════════
def track_exits(data: dict, positions: dict, asof: date | None) -> list[str]:
    exits = []
    to_remove = []
    trades_file = Path("eom_trades.json")
    trades = load_json(trades_file, []) if trades_file.exists() else []
    
    for sym, p in positions.items():
        if sym not in data: continue
        df = data[sym]
        
        if asof is not None:
            df = df[df.index.date <= asof]
            if len(df) == 0: continue
        
        entry_date = pd.Timestamp(p["entry_date"])
        bars_held = len(df[df.index > entry_date])
        
        if bars_held >= HOLD_DAYS:
            cur_close = float(df["Close"].iloc[-1])
            entry = p["entry"]
            pl = (cur_close / entry - 1) * 100
            status = "PROFIT 🟢" if pl > 0 else "LOSS 🔴"
            
            exits.append(f"⏰ TIME EXIT · {sym}\nEntry: {fp(sym, entry)}\nExit: {fp(sym, cur_close)}\nResult: {status} {pl:+.2f}%")
            
            trades.append({
                "sym": sym, "entry_date": str(entry_date.date()), "entry": entry,
                "exit_date": str(df.index[-1].date()), "exit": cur_close, "pl_pct": pl
            })
            
            to_remove.append(sym)
            
    for sym in to_remove:
        del positions[sym]
        
    if trades:
        trades_file.write_text(json.dumps(trades, indent=1))
        
    return exits

# ════════════════════════════ SCAN ════════════════════════════
def scan(data: dict[str, pd.DataFrame], state: dict, days, min_down: int, asof: date | None, force: bool, positions: dict):
    frames = {}
    for sym, df in data.items():
        if asof is not None: df = df[df.index.date <= asof]
        if len(df): frames[sym] = df
    if not frames: return None, [], 0
    ref = pd.Series([df.index[-1] for df in frames.values()]).mode().iloc[0].date()
    if ref.day not in days and not force:
        return ref, [], len(frames)
    sent = set(state["sent"])
    out = []
    for sym, df in frames.items():
        if df.index[-1].date() != ref: continue
        
        # FIX #4: Prevent re-entry on existing positions
        if sym in positions: continue
        
        key = f"{sym}|{ref}"
        if key in sent: continue
        last = state["last_alert"].get(sym)
        if last and 0 <= (ref - date.fromisoformat(last)).days <= COOLDOWN_DAYS: continue
        setup = evaluate(sym, df, min_down)
        if setup: out.append(setup)
    return ref, out, len(frames)

def build_messages(setups: list[dict], d: date, preclose: bool, min_down: int) -> list[str]:
    head = (f"📅 END-OF-MONTH SETUPS · {d:%a %d %b %Y} (day {d.day})\n"
            f"{stats_line(d.day)}\n"
            f"Rules: above 200-SMA, avg vol ≥ {MIN_AVG_VOL:,}, {min_down}+ down close(s). "
            f"Hold {HOLD_DAYS} trading days.\n")
    head += ("⏱ Pre-close scan: price is live, place MOC orders.\n" if preclose else
             "ℹ️ The book buys the signal day's close; after the close the nearest fill is the next open.\n")
    msgs, cur = [], head + "\n"
    for title, group in (("🔥 TURBO · 2+ down closes", [s for s in setups if s["turbo"]]),
                         ("• STANDARD · 1 down close", [s for s in setups if not s["turbo"]])):
        if not group: continue
        group.sort(key=lambda s: s["drop"])
        block = f"{title} — {len(group)}\n"
        for s in group[:MAX_LIST]:
            block += f"{s['sym']}  {fp(s['sym'], s['close'])}  {s['n_down']}↓ {s['drop']:+.1f}%  (+{s['above_sma']:.0f}% vs 200-SMA)\n"
        if len(group) > MAX_LIST: block += f"…and {len(group) - MAX_LIST} more\n"
        if len(cur) + len(block) > 3800:
            msgs.append(cur); cur = ""
        cur += block + "\n"
    msgs.append(cur)
    return msgs

# ════════════════════════════ STATE ════════════════════════════
def load_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default

def save_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    tmp.replace(path)

# ════════════════════════════ MAIN ════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="Connors End-of-Month scanner (with exit tracking)")
    ap.add_argument("--tickers", help="comma separated; default = watchlists (stocks, indices)")
    ap.add_argument("--min-down", type=int, default=MIN_DOWN, choices=[1, 2], help="consecutive down closes required")
    ap.add_argument("--days", help="calendar-day window, e.g. 24-30 (default) or 23-31")
    ap.add_argument("--date", help="evaluate as of YYYY-MM-DD")
    ap.add_argument("--force", action="store_true", help="scan even outside the day window")
    ap.add_argument("--preclose", action="store_true", help="include today's forming bar (run ~15:45 ET)")
    ap.add_argument("--dry-run", action="store_true", help="print only; do not send or save state")
    args = ap.parse_args()

    tickers = [clean(t) for t in args.tickers.split(",")] if args.tickers else load_watchlists()
    if not tickers:
        print("No tickers found."); return
    days = parse_days(args.days) if args.days else ENTRY_DAYS
    asof = date.fromisoformat(args.date) if args.date else None
    now = datetime.now(timezone.utc)

    # 1. Load state
    state = load_json(STATE_FILE, {"last_alert": {}, "sent": []})
    positions = load_json(POS_FILE, {})

    # 2. Download data (including open positions)
    fetch = list(set(tickers) | set(positions.keys()))
    data = download(fetch, now, keep_forming=args.preclose)

    # 3. Check Exits First
    exit_msgs = track_exits(data, positions, asof)
    for msg in exit_msgs:
        send_telegram(msg, args.dry_run)
        
    # FIX #1: Save positions immediately after exits, before any early return
    if not args.dry_run:
        save_json(POS_FILE, positions)

    # 4. Scan for new setups
    ref, setups, n = scan(data, state, days, args.min_down, asof, args.force, positions)

    if ref is None:
        print("No data."); return
    if ref.day not in days and not args.force:
        print(f"{ref}: day {ref.day} is outside the {days.start}-{days.stop - 1} window. Nothing to do.")
        return

    print(f"{ref}: scanned {n} tickers, {len(setups)} setup(s).")

    if setups:
        for m in build_messages(setups, ref, args.preclose, args.min_down):
            send_telegram(m, args.dry_run)
            
        if not args.dry_run:
            for s in setups:
                # FIX #2: Note that this is the signal close, not the fill
                positions[s["sym"]] = {
                    "entry": s["close"],
                    "entry_date": str(ref),
                    "days_held": 0,
                    "note": "Entry is signal close; real fill may be next open"
                }
                state["sent"].append(f"{s['sym']}|{ref}")
                state["last_alert"][s["sym"]] = str(ref)
    else:
        send_telegram(f"📅 End-of-Month scan {ref:%d %b} (day {ref.day}): no new setups "
                      f"({n} tickers checked).", args.dry_run)

    # 5. Save state
    if not args.dry_run:
        # FIX #3: Trim the sent list to prevent unbounded growth
        state["sent"] = state["sent"][-MAX_SENT:]
        save_json(STATE_FILE, state)
        save_json(POS_FILE, positions)

if __name__ == "__main__":
    main()
