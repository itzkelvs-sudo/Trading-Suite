#!/usr/bin/env python3
"""
2prdRSI scanner - Watchlist & Exit Tracker (Matching CumRSI/Double7 Logic)
==========================================================================
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# Force the environment variables to look for the standard names
BOT_TOKEN = os.getenv("BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")

COOLDOWN_DAYS = 5
WATCH_MAX_AGE = 5
RSI_SMOOTHING = "wilder"
RSI_LEVEL = 2
NOTIFY_SETUPS = True
LOW_BARS = 7
SEND_START_MESSAGE = True
CHUNK = 100

# ════════════════════════════ WATCHLIST LOADING ════════════════════════════
def clean_symbol(s):
    s = str(s).strip().upper()
    return s if s.endswith("=X") else s.replace(".", "-")

def load_watchlists():
    base = Path(__file__).parent / "watchlists"
    tickers = []
    try:
        stocks = json.loads((base / "stocks.json").read_text())
        items = list(stocks.keys()) if isinstance(stocks, dict) else list(stocks)
        tickers.extend([clean_symbol(x) for x in items if str(x).strip()])
    except Exception as exc:
        print(f"[warn] Could not load stocks.json: {exc}")
    try:
        forex = json.loads((base / "forex.json").read_text())
        tickers.extend([clean_symbol(x) for x in forex if str(x).strip()])
    except Exception as exc:
        print(f"[warn] Could not load forex.json: {exc}")
    return list(dict.fromkeys(tickers))

# ════════════════════════════ MARKET LABELS / PRICE FORMAT ════════════════════════════
def is_forex(symbol):
    return symbol.endswith("=X")

def tag(symbol):
    return "💱 FOREX" if is_forex(symbol) else "📈 STOCK"

def fmt(symbol, x):
    if is_forex(symbol):
        return f"{x:.3f}" if "JPY" in symbol else f"{x:.5f}"
    return f"${x:,.2f}"

# ════════════════════════════ TELEGRAM ════════════════════════════
def send_telegram(message: str) -> None:
    if not BOT_TOKEN or not CHAT_ID:
        print("[no telegram creds] " + message.replace("\n", " | "))
        return
    for attempt in range(2):
        try:
            r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                              data={"chat_id": CHAT_ID, "text": message[:4000]}, timeout=30)
            if r.status_code == 429:
                time.sleep(int(r.json().get("parameters", {}).get("retry_after", 5)) + 1)
                continue
            if not r.ok:
                print(f"[telegram error] {r.status_code} {r.text}")
            break
        except Exception as exc:
            print(f"[telegram error] {exc}")
            break
    time.sleep(0.3)

# ════════════════════════════ STATE ════════════════════════════
def load_json(filename):
    try:
        with open(filename, "r") as f:
            return json.load(f)
    except Exception:
        return {}

def save_json(filename, data):
    with open(filename, "w") as f:
        json.dump(data, f, indent=4)

def now_utc():
    return datetime.now(timezone.utc)

def in_cooldown(symbol, cooldowns):
    if symbol not in cooldowns:
        return False
    last = datetime.fromisoformat(cooldowns[symbol])
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    return (now_utc() - last).days < COOLDOWN_DAYS

# ════════════════════════════ DATA (batched) ════════════════════════════
def completed(df):
    if df.empty:
        return df
    ts = df.index[-1]
    now = pd.Timestamp.now(tz=ts.tz) if getattr(ts, "tzinfo", None) else pd.Timestamp.now()
    return df.iloc[:-1] if ts + pd.Timedelta("1D") > now else df

def download_all(symbols):
    out = {}
    for i in range(0, len(symbols), CHUNK):
        batch = symbols[i:i + CHUNK]
        raw = None
        for attempt in range(2):
            try:
                raw = yf.download(batch, period="1y", interval="1d", group_by="ticker",
                                  auto_adjust=True, progress=False, threads=True)
                break
            except Exception as exc:
                print(f"[warn] batch {i // CHUNK + 1} attempt {attempt + 1} failed: {exc}")
                time.sleep(3)
        if raw is None or raw.empty:
            continue
        for s in batch:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if s not in raw.columns.get_level_values(0):
                        continue
                    sub = raw[s]
                else:
                    sub = raw
                sub = completed(sub.dropna(subset=["Close", "Low", "High"]))
                if len(sub):
                    out[s] = sub
            except Exception as exc:
                print(f"[warn] {s}: {exc}")
    return out

# ════════════════════════════ INDICATORS ════════════════════════════
def calculate_rsi(close, period=2):
    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    if RSI_SMOOTHING == "simple":
        avg_gain, avg_loss = gain.rolling(period).mean(), loss.rolling(period).mean()
    else:
        avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
    return (100 - 100 / (1 + rs)).fillna(50)

def prepare(df):
    df = df.copy()
    df["SMA200"] = df["Close"].rolling(200).mean()
    df["RSI2"] = calculate_rsi(df["Close"])
    df["LOW7"] = df["Low"].rolling(LOW_BARS).min()
    return df

def is_setup(df, k):
    r = df.iloc[k]
    if pd.isna(r["SMA200"]) or pd.isna(r["LOW7"]):
        return False
    return bool(r["Close"] > r["SMA200"] and r["Low"] <= r["LOW7"] and r["RSI2"] < RSI_LEVEL)

def check_watch(df, setup_day):
    days = [d.strftime("%Y-%m-%d") for d in df.index]
    ks = days.index(setup_day) if setup_day in days else None
    if ks is None:
        ks = next((i for i, d in enumerate(days) if d >= setup_day), None)
        if ks is None:
            return "keep", setup_day
    if not is_setup(df, ks):
        return "drop", "setup bar no longer meets the current rules"
    for k in range(ks + 1, len(df)):
        if is_setup(df, k):
            ks = k
            continue
        r, p = df.iloc[k], df.iloc[k - 1]
        if not pd.isna(r["SMA200"]) and r["Close"] <= r["SMA200"]:
            return "drop", "fell below the 200-day SMA"
        if k - ks > WATCH_MAX_AGE:
            return "drop", "setup expired"
        if r["RSI2"] > p["RSI2"] and r["Close"] > p["Close"]:
            return "confirm", k
    return "keep", days[ks]

# ════════════════════════════ EXIT TRACKING ════════════════════════════
def track_exits(data: dict, positions: dict) -> list[str]:
    exits = []
    to_remove = []
    trades_file = Path("2prd_rsi_trades.json")
    trades = load_json(trades_file) if trades_file.exists() else []
    
    for sym, p in positions.items():
        if sym not in data: continue
        df = data[sym]
        current_high = float(df["High"].iloc[-1])
        
        entry = p["entry"]
        t1 = p["target1"]
        
        p["days_held"] = p.get("days_held", 0) + 1
        
        if current_high >= t1:
            to_remove.append(sym)
            pl = ((t1 / entry) - 1) * 100
            exits.append(f"🎯 TARGET 1 HIT · {tag(sym)}\n\n"
                         f"{sym}\n"
                         f"Entry: {fmt(sym, entry)}\n"
                         f"Exit: {fmt(sym, t1)}\n"
                         f"Result: PROFIT 🟢 {pl:+.2f}%\n"
                         f"Held: {p['days_held']} days")
                         
            trades.append({
                "sym": sym, "entry": entry, "exit": t1, "pl_pct": pl,
                "days_held": p['days_held']
            })
                         
    for sym in to_remove:
        del positions[sym]
        
    if trades:
        trades_file.write_text(json.dumps(trades, indent=1))
        
    return exits

# ════════════════════════════ MAIN ════════════════════════════
def main():
    t0 = time.time()
    cooldowns = load_json("cooldowns.json")
    watchlist = load_json("watchlist.json")
    positions = load_json("active_positions.json")
    
    signals_found, signal_tickers = 0, []
    
    symbols = load_watchlists()
    if not symbols:
        print("No symbols found in watchlists. Exiting.")
        send_telegram("⚠️ No symbols found in watchlists folder.")
        return

    if SEND_START_MESSAGE:
        n_st = sum(1 for s in symbols if not is_forex(s))
        n_fx = sum(1 for s in symbols if is_forex(s))
        send_telegram(f"🚀 2prdRSI Scan Started\n\n"
                      f"Tickers: {len(symbols)} (stocks {n_st}, forex {n_fx})\n"
                      f"Active Positions: {len(positions)}")

    data = download_all(symbols)
    print(f"downloaded {len(data)}/{len(symbols)} symbols in {time.time() - t0:.0f}s")

    # ---- 1. Check Exits First
    exit_msgs = track_exits(data, positions)
    for msg in exit_msgs:
        send_telegram(msg)

    # ---- 2. Scan for Setups
    for symbol in symbols:
        try:
            df = data.get(symbol)
            if df is None or len(df) < 220:
                continue
            df = prepare(df)
            k = len(df) - 1
            latest, previous = df.iloc[k], df.iloc[k - 1]
            day = df.index[k].strftime("%Y-%m-%d")

            # Stage 2 (Confirmation)
            if symbol in watchlist and not in_cooldown(symbol, cooldowns):
                w = watchlist[symbol]
                verdict, info = check_watch(df, w.get("bar") or w["date"][:10])
                if verdict == "drop":
                    print(f"  drop {symbol}: {info}")
                    del watchlist[symbol]
                elif verdict == "keep":
                    w["bar"] = info
                else:
                    kk = info
                    row = df.iloc[kk]
                    close_price = float(row["Close"])
                    entry_limit = close_price * 0.998
                    target5 = float(df["High"].iloc[max(0, kk - 4):kk + 1].max())
                    target7 = float(df["High"].iloc[max(0, kk - 6):kk + 1].max())
                    
                    send_telegram(f"🚀 ENTRY CONFIRMED · {tag(symbol)}\n\n"
                                  f"{symbol}\n\n"
                                  f"RSI(2): {df.iloc[kk-1]['RSI2']:.2f} → {row['RSI2']:.2f}\n\n"
                                  f"Current Price: {fmt(symbol, close_price)}\n"
                                  f"Entry Limit: {fmt(symbol, entry_limit)}\n"
                                  f"Target 1: {fmt(symbol, target5)}\n"
                                  f"Target 2: {fmt(symbol, target7)}\n\n"
                                  f"📈 Trade is now being tracked.")
                                  
                    cooldowns[symbol] = now_utc().isoformat()
                    del watchlist[symbol]
                    signals_found += 1
                    signal_tickers.append(symbol)
                    
                    positions[symbol] = {
                        "entry": entry_limit,
                        "target1": target5,
                        "target2": target7,
                        "days_held": 0
                    }
                    continue

            # Stage 1 (Setup)
            if symbol not in watchlist and not in_cooldown(symbol, cooldowns) and is_setup(df, k):
                watchlist[symbol] = {"date": now_utc().isoformat(), "bar": day}
                if NOTIFY_SETUPS:
                    send_telegram(f"🟡 SETUP DETECTED · {tag(symbol)}\n\n"
                                  f"{symbol}\n\n"
                                  f"RSI(2): {latest['RSI2']:.2f}\n\n"
                                  f"Price: {fmt(symbol, float(latest['Close']))}\n\n"
                                  f"✅ Above 200 SMA\n"
                                  f"✅ Double-7 Low\n\n"
                                  f"Waiting for reversal confirmation.")
        except Exception as exc:
            print(f"{symbol} error: {exc}")

    save_json("cooldowns.json", cooldowns)
    save_json("watchlist.json", watchlist)
    save_json("active_positions.json", positions)

    tickers = ", ".join(signal_tickers)
    send_telegram(f"✅ 2prdRSI Scan Complete\n\n"
                  f"Markets Scanned: {len(data)} of {len(symbols)}\n"
                  f"(stocks {sum(1 for x in data if not is_forex(x))}, forex {sum(1 for x in data if is_forex(x))})\n\n"
                  f"Watchlist Size: {len(watchlist)}\n"
                  f"Active Trades: {len(positions)}\n"
                  f"Confirmed Entries: {signals_found}" + (f"\n\nSignals:\n{tickers}" if signals_found else ""))
    print(f"Scan complete in {time.time() - t0:.0f}s.")

if __name__ == "__main__":
    main()
