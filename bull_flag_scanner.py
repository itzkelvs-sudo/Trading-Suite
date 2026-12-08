#!/usr/bin/env python3
"""
Bull Flag Scanner & Trade Manager (End-of-Day Only)
===================================================
Runs once per day after the close. Uses completed daily bars only.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ════════════════════════════ CONFIG ════════════════════════════
POLE_MIN_PCT = 0.15        # pole must rise at least this much
POLE_MIN_BARS = 3          # ...over at least this many bars
POLE_MAX_BARS = 15         # pole search window
FLAG_MIN_BARS = 3
FLAG_MAX_BARS = 10
MAX_RETRACE = 0.50         # flag low may give back at most this share of the pole
VOL_MULT = 1.5             # breakout volume vs 20-day average
TARGET_POLE_FRAC = 1.0     # target = entry + pole x this
MAX_HOLD_DAYS = 20         # time exit
BE_AT = 0.05               # +5% close -> stop to break-even
TRAIL_AT, TRAIL_PCT = 0.10, 0.05   # +10% close -> trail 5% below high
COOLDOWN_DAYS = 10         # no new signal on a ticker within this many days
STATE_FILE = Path("bull_flag_state.json")
POS_FILE = Path("bull_flag_positions.json")
ET = "America/New_York"

# ════════════════════════════ THE UNIVERSE ════════════════════════════
ETFS = ["SPY", "QQQ", "DIA", "IWM", "SMH"]

def get_market(sym: str) -> str:
    if sym in ETFS: return "etfs"
    if sym.endswith("-USD"): return "crypto"
    if sym.startswith("^"): return "indices"
    return "forex" if sym.endswith("=X") else "stocks"

def fp(t: str, x: float) -> str:
    m = get_market(t)
    if m == "forex": return f"{x:.3f}" if "JPY" in t else f"{x:.5f}"
    if m == "crypto": return f"${x:,.2f}" if x >= 10 else f"${x:.4f}"
    return f"{x:,.2f}" if m == "indices" else f"${x:,.2f}"

# ════════════════════════════ WATCHLIST LOADER ════════════════════════════
def clean(t) -> str:
    t = str(t).strip().upper()
    return t if t.endswith("=X") else t.replace(".", "-")

def read_list(path: Path) -> list[str]:
    try:
        data = json.loads(path.read_text())
        items = list(data.keys()) if isinstance(data, dict) else list(data)
        return [clean(x) for x in items if str(x).strip()]
    except Exception as exc:
        print(f"[warn] Could not load {path.name}: {exc}")
        return []

def load_all_watchlists() -> list[str]:
    base = Path(__file__).parent / "watchlists"
    lists = [read_list(base / f"{n}.json") for n in ("stocks", "crypto", "forex", "indices")]
    return list(dict.fromkeys(ETFS + [t for lst in lists for t in lst]))

# ════════════════════════════ TELEGRAM ════════════════════════════
def creds() -> tuple[str | None, str | None]:
    tok = os.getenv("BULL_TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("BULL_TELEGRAM_CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")
    return tok, chat

def send_telegram(text: str, dry: bool = False) -> None:
    tok, chat = creds()
    if dry or not tok or not chat:
        print(f"[{'dry run' if dry else 'no telegram creds'}] {text.replace(chr(10), ' | ')}")
        return
    try:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": text[:4000]}, timeout=15)
        if not r.ok:
            print(f"[telegram error] {r.status_code} {r.text}")
    except Exception as exc:
        print(f"[telegram error] {exc}")

# ════════════════════════════ DATA & STATE ════════════════════════════
def download(symbols: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    now_et = pd.Timestamp.now(tz=ET)
    
    for i in range(0, len(symbols), 60):
        batch = symbols[i:i + 60]
        try:
            raw = yf.download(batch, period="1y", interval="1d", group_by="ticker",
                              auto_adjust=True, progress=False, threads=True)
        except Exception as exc:
            print(f"[warn] download batch failed: {exc}")
            continue
            
        for s in batch:
            try:
                sub = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
                sub = sub.dropna(subset=["Close", "High", "Low"]).copy()
                sub["Volume"] = sub["Volume"].fillna(0)
                sub.index = pd.DatetimeIndex(sub.index).tz_localize(None).normalize()
                
                # Drop today's bar if the market hasn't closed yet
                if len(sub) > 0:
                    last_date = sub.index[-1]
                    close_time = pd.Timestamp(last_date).tz_localize(ET) + pd.Timedelta(hours=16, minutes=15)
                    if now_et < close_time:
                        sub = sub.iloc[:-1]
                        
                if len(sub) > 50:
                    out[s] = sub
            except Exception:
                continue
    return out

def load_json(path: Path, default):
    try: return json.loads(path.read_text())
    except Exception: return default

def save_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=1, sort_keys=isinstance(data, dict)))

# ════════════════════════════ PATTERN ════════════════════════════
def find_flag(df: pd.DataFrame) -> dict | None:
    n = len(df)
    if n < 50: return None
    
    c, h, l = (df[x].values.astype(float) for x in ("Close", "High", "Low"))
    v = df["Volume"].fillna(0).values.astype(float)
    b, i = n - 1, n - 2
    avg20 = float(np.mean(v[b - 20:b]))
    has_vol = avg20 > 0
    
    for fl in range(FLAG_MIN_BARS, FLAG_MAX_BARS + 1):
        fs = i - fl + 1
        pe = fs - 1
        ps = pe - POLE_MAX_BARS + 1
        if ps < 0: break
        
        hi_idx = ps + int(np.argmax(h[ps:pe + 1]))
        lo_idx = ps + int(np.argmin(l[ps:pe + 1]))
        
        if hi_idx < pe - 1: continue
        if hi_idx - lo_idx < POLE_MIN_BARS: continue
        
        pole_high, pole_low = float(h[hi_idx]), float(l[lo_idx])
        if pole_high / pole_low - 1 < POLE_MIN_PCT: continue
        
        f_high, f_low = float(np.max(h[fs:i + 1])), float(np.min(l[fs:i + 1]))
        if f_high > pole_high * 1.005: continue
        
        height = pole_high - pole_low
        retrace = (pole_high - f_low) / height
        if retrace > MAX_RETRACE: continue
        
        if has_vol and float(np.mean(v[fs:i + 1])) >= float(np.mean(v[lo_idx:hi_idx + 1])):
            continue
            
        close = float(c[b])
        if close <= f_high: continue
        
        vol_ratio = None
        if has_vol:
            vol_ratio = float(v[b]) / avg20
            if vol_ratio < VOL_MULT: continue
            
        return {"bar": df.index[b].strftime("%Y-%m-%d"), "close": close, "flag_high": f_high, "flag_low": f_low,
                "pole_height": height, "pole_pct": (pole_high / pole_low - 1) * 100, "flag_len": fl,
                "retrace": retrace * 100, "vol_ratio": vol_ratio}
    return None

# ════════════════════════════ TRADE LOGIC ════════════════════════════
def advance(sym: str, p: dict, df: pd.DataFrame) -> tuple[list[str], bool, dict | None]:
    msgs = []
    dates = df.index.strftime("%Y-%m-%d")
    p.setdefault("status", "open")
    
    for k in range(int(np.searchsorted(dates, p["last_bar"], side="right")), len(df)):
        d = dates[k]
        o, h, l, c = (float(df[x].iloc[k]) for x in ("Open", "High", "Low", "Close"))

        if p["status"] == "pending":
            if o <= p["stop"]:
                msgs.append(f"❎ ENTRY CANCELLED · {sym}\nOpened at {fp(sym, o)}, at or below the stop {fp(sym, p['stop'])}.")
                return msgs, True, None
            p.update(status="open", entry=o, entry_bar=d, highest_close=o, days_held=0,
                     target=o + p["pole_height"] * TARGET_POLE_FRAC)
            msgs.append(f"✅ ENTRY FILLED · {sym}\nEntry: {fp(sym, o)} (open {d})\n"
                        f"Stop: {fp(sym, p['stop'])} | Target: {fp(sym, p['target'])}")
                        
        elif p.get("time_exit"):
            pl = (o / p["entry"] - 1) * 100
            status = "PROFIT 🟢" if pl > 0 else "LOSS 🔴"
            msgs.append(f"⏰ TIME EXIT · {sym}\nEntry: {fp(sym, p['entry'])}\nExit: {fp(sym, o)}\nResult: {status} {pl:+.2f}%")
            return msgs, True, {"sym": sym, "pl_pct": pl}

        # Check Exits
        if l <= p["stop"]:
            px = min(o, p["stop"])
            pl = (px / p["entry"] - 1) * 100
            status = "PROFIT 🟢" if pl > 0 else "LOSS 🔴"
            msgs.append(f"🚪 STOP HIT · {sym}\nEntry: {fp(sym, p['entry'])}\nExit: {fp(sym, px)}\nResult: {status} {pl:+.2f}%")
            return msgs, True, {"sym": sym, "pl_pct": pl}
            
        if h >= p["target"]:
            px = max(o, p["target"])
            pl = (px / p["entry"] - 1) * 100
            msgs.append(f"🎯 TARGET HIT · {sym}\nEntry: {fp(sym, p['entry'])}\nExit: {fp(sym, px)}\nResult: PROFIT 🟢 {pl:+.2f}%")
            return msgs, True, {"sym": sym, "pl_pct": pl}

        p["days_held"] += 1
        p["last_bar"] = d
        p["highest_close"] = max(p["highest_close"], c)
        
        hc, entry, new = p["highest_close"], p["entry"], p["stop"]
        if hc >= entry * (1 + TRAIL_AT):
            new = max(new, hc * (1 - TRAIL_PCT))
        elif hc >= entry * (1 + BE_AT):
            new = max(new, entry)
        p["stop"] = round(new, 6)
        
        if p["days_held"] >= MAX_HOLD_DAYS:
            p["time_exit"] = True
            msgs.append(f"⏰ TIME EXIT DUE · {sym}\nHeld {p['days_held']} days: sell at the next open.")
            
    return msgs, False, None

# ════════════════════════════ MAIN ════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", help="Comma separated list to override universe")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    state = load_json(STATE_FILE, {})
    state.setdefault("sent", [])
    state.setdefault("last_signal", {})
    state.setdefault("closed", [])
    positions = load_json(POS_FILE, {})

    if args.status:
        print(f"{len(positions)} open/pending | {len(state['closed'])} closed trades")
        for sym, p in sorted(positions.items()):
            if p.get("status") == "pending":
                print(f"{sym:8} PENDING stop {fp(sym, p['stop'])}")
            else:
                print(f"{sym:8} entry {fp(sym, p['entry'])} stop {fp(sym, p['stop'])} day {p.get('days_held', 0)}")
        return

    tickers = [clean(t) for t in args.tickers.split(",")] if args.tickers else load_all_watchlists()
    if not tickers:
        print("No tickers found.")
        return

    send_telegram(f"🔄 Bull Flag Scan Started (End-of-Day)\nTickers: {len(tickers)}", args.dry_run)

    data = download(sorted(set(tickers) | set(positions)))
    
    events = []
    sent_set = set(state["sent"])
    
    # 1. Manage positions
    for sym in list(positions):
        if sym in data:
            msgs, done, trade = advance(sym, positions[sym], data[sym])
            events.extend(msgs)
            if trade:
                state["closed"].append(trade)
            if done:
                del positions[sym]
                
    # 2. Scan for new flags
    for t in tickers:
        if t in positions or t not in data: continue
        s = find_flag(data[t])
        if not s: continue
        
        prev = state["last_signal"].get(t)
        if prev and (pd.Timestamp(s["bar"]) - pd.Timestamp(prev)).days < COOLDOWN_DAYS:
            continue
            
        key = f"{t}|{s['bar']}"
        if key in sent_set: continue
        
        sent_set.add(key)
        state["last_signal"][t] = s["bar"]
        
        positions[t] = {"status": "pending", "signal_bar": s["bar"], "last_bar": s["bar"],
                        "flag_high": s["flag_high"], "stop": round(s["flag_low"], 6), "pole_height": round(s["pole_height"], 6)}
        
        mkt = get_market(t).upper()
        events.append(f"🚀 BULL FLAG BREAKOUT · {mkt}\n\n{t} closed above the flag on {s['bar']}.\n"
                      f"Buy: next session's open.\nStop: {fp(t, s['flag_low'])}\n"
                      f"Pole: +{s['pole_pct']:.1f}% | Flag: {s['flag_len']} bars, {s['retrace']:.0f}% retrace")
                      
    # Send events
    for msg in events:
        send_telegram(msg, args.dry_run)
        
    state["sent"] = list(sent_set)[-3000:]
    
    if not args.dry_run:
        save_json(STATE_FILE, state)
        save_json(POS_FILE, positions)
        
    send_telegram(f"✅ Bull Flag Scan Complete\n\nScanned: {len(data)} tickers\nFound: {len([e for e in events if 'BREAKOUT' in e])} new\nOpen: {len(positions)}", args.dry_run)
    print(f"Done. {len(events)} event(s), {len(positions)} open.")

if __name__ == "__main__":
    main()
