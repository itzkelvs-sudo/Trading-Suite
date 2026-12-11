#!/usr/bin/env python3
"""
Connors CUMULATIVE RSI scanner (X = 2, Y = 50) -> Telegram
==========================================================
Reads all universes from the watchlists folder (stocks, forex, crypto, indices).
Includes Position Tracking and Exit Alerts based on Connors' rules.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ════════════════════════════ CONFIG ════════════════════════════
X_DAYS, Y_LEVEL = 2, 50
RSI_N, EXIT_RSI, SMA_N = 2, 65, 200
MIN_VOLUME, MIN_PRICE, VOL_WINDOW = 250_000, 5.0, 50
TOP_N = 15
STOP_PCT = 50.0
LIMIT_PCTS = (3, 5)
CONNORS_LIMITS = {3: "+1.17%, ~20% fill", 5: "+1.97%, ~10% fill"}
MARKETS = ["etfs", "stocks", "crypto", "forex", "indices"]
ICON = {"etfs": "📊", "stocks": "📈", "crypto": "🪙", "forex": "💱", "indices": "🌍"}
STATE_FILE = Path("cumrsi_state.json")
POS_FILE = Path("cumrsi_positions.json")

ETFS = ["SPY", "QQQ", "DIA", "IWM", "MDY", "EFA", "EEM", "FXI", "EWZ", "EWJ", "EWG", "EWH", "SMH", "XLK", "XLF", "XLE", "XLV",
        "XLY", "XLP", "XLI", "XLU", "XLB"]

def market_of(sym: str) -> str:
    if sym in ETFS: return "etfs"
    if sym.endswith("-USD") or sym in ["BTC-USD", "ETH-USD"]: return "crypto"
    if sym.startswith("^"): return "indices"
    return "forex" if sym.endswith("=X") else "stocks"

def load_watchlists() -> dict[str, list[str]]:
    base = Path(__file__).parent / "watchlists"
    files = {"stocks": "stocks.json", "forex": "forex.json", "crypto": "crypto.json", "indices": "indices.json"}
    out = {"stocks": [], "forex": [], "crypto": [], "indices": []}
    for key, filename in files.items():
        try:
            data = json.loads((base / filename).read_text())
            items = list(data.keys()) if isinstance(data, dict) else list(data)
            out[key] = [str(x).strip().upper() for x in items if str(x).strip()]
        except Exception as exc:
            print(f"[warn] Could not load {filename}: {exc}")
    return out

# ════════════════════════════ STATE MANAGEMENT ════════════════════════════
def load_json(path: Path) -> dict:
    try: return json.loads(path.read_text())
    except: return {}

def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1, sort_keys=True))

# ════════════════════════════ TELEGRAM ════════════════════════════
def creds(market: str | None) -> tuple[str | None, str | None]:
    m = market.upper() if market else None
    tok = ((os.getenv(f"CUMRSI_{m}_TELEGRAM_BOT_TOKEN") if m else None) or os.getenv("CUMRSI_TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN"))
    chat = ((os.getenv(f"CUMRSI_{m}_TELEGRAM_CHAT_ID") if m else None) or os.getenv("CUMRSI_TELEGRAM_CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID"))
    return tok, chat

def send(market: str | None, text: str) -> None:
    tok, chat = creds(market)
    if not tok or not chat:
        print("[no telegram creds] " + text.replace("\n", " | "))
        return
    for _ in range(2):
        try:
            r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", data={"chat_id": chat, "text": text[:4000]}, timeout=20)
            if r.status_code == 429:
                time.sleep(int(r.json().get("parameters", {}).get("retry_after", 5)) + 1)
                continue
            if not r.ok: print(f"[telegram error] {r.status_code} {r.text}")
            break
        except Exception as exc:
            print(f"[telegram error] {exc}")
            break
    time.sleep(0.4)

# ════════════════════════════ DATA ════════════════════════════
def completed(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty: return df
    ts = df.index[-1]
    now = pd.Timestamp.now(tz=ts.tz) if getattr(ts, "tzinfo", None) else pd.Timestamp.now()
    return df.iloc[:-1] if ts + pd.Timedelta("1D") > now else df

def download(symbols: list[str], period: str = "2y", chunk: int = 80) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(symbols), chunk):
        batch = symbols[i:i + chunk]
        raw = None
        for attempt in range(2):
            try:
                raw = yf.download(batch, period=period, interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=True)
                break
            except Exception as exc:
                print(f"[warn] batch failed: {exc}")
                time.sleep(3)
        if raw is None or raw.empty: continue
        for s in batch:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if s not in raw.columns.get_level_values(0): continue
                    sub = raw[s]
                else:
                    sub = raw
                sub = completed(sub.dropna(subset=["Close"]))
                if len(sub): out[s] = sub
            except Exception as exc: print(f"[warn] {s}: {exc}")
    return out

def fmt(sym: str, x: float) -> str:
    m = market_of(sym)
    if m == "forex": return f"{x:.3f}" if "JPY" in sym else f"{x:.5f}"
    if m == "crypto": return f"${x:,.2f}" if x >= 10 else f"${x:.4f}"
    return f"${x:,.2f}"

# ════════════════════════════ INDICATORS ════════════════════════════
def rsi_parts(close: pd.Series, n: int = RSI_N):
    d = close.diff()
    au = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    ad = (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    rsi = (100 - 100 / (1 + au / ad)).fillna(50)
    return rsi, au, ad

def exit_trigger(close: float, au: float, ad: float, n: int = RSI_N, level: float = EXIT_RSI) -> float:
    k = level / (100 - level)
    a = 1 / n
    need = (k * (1 - a) * ad - (1 - a) * au) / a
    return close + max(need, 0.0)

def stars_for(cum: float, y: float) -> int:
    levels = [y] + [t for t in (35, 10) if t < y]
    return sum(cum < t for t in levels)

# ════════════════════════════ MAIN LOGIC ════════════════════════════
def main() -> None:
    ap = argparse.ArgumentParser(description="Connors cumulative RSI scanner with Position Tracking")
    ap.add_argument("--x", type=int, default=X_DAYS)
    ap.add_argument("--y", type=float, default=Y_LEVEL)
    ap.add_argument("--y-stocks", type=float)
    ap.add_argument("--markets", default=",".join(MARKETS))
    ap.add_argument("--tickers")
    ap.add_argument("--limit-entry", action="store_true", help="Include a 1%% lower limit order price in setup alerts")
    ap.add_argument("--no-stock-filters", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    markets = {m.strip().lower() for m in a.markets.split(",")}
    
    if a.tickers:
        universe = [t.strip().upper() for t in a.tickers.split(",") if t.strip()]
    else:
        custom_lists = load_watchlists()
        universe = ETFS + custom_lists["stocks"] + custom_lists["crypto"] + custom_lists["forex"] + custom_lists["indices"]
        
    universe = list(dict.fromkeys(s for s in universe if market_of(s) in markets))
    
    state = load_json(STATE_FILE)
    positions = load_json(POS_FILE)
    
    fetch_symbols = list(set(universe + list(positions.keys())))
    data = download(fetch_symbols)
    print(f"downloaded {len(data)}/{len(fetch_symbols)} symbols")

    # ── 1. CHECK EXITS (AND SAVE TRADES) ──
    exits = 0
    trades_file = Path("cumrsi_trades.json")
    trades = load_json(trades_file) if trades_file.exists() else []
    
    for sym in list(positions.keys()):
        df = data.get(sym)
        if df is None: continue
        close = df["Close"]
        rsi, _, _ = rsi_parts(close)
        rsi_now = float(rsi.iloc[-1])
        
        if rsi_now > EXIT_RSI:
            entry_price = positions[sym]["entry_price"]
            entry_date = positions[sym]["entry_date"]
            cur_price = float(close.iloc[-1])
            pl = (cur_price / entry_price - 1) * 100
            
            msg = (f"🚪 EXIT TRIGGERED · {ICON[market_of(sym)]} {market_of(sym).upper()}\n\n"
                   f"{sym} has closed with RSI(2) above {EXIT_RSI}.\n"
                   f"Entry: {fmt(sym, entry_price)} on {entry_date}\n"
                   f"Exit: {fmt(sym, cur_price)}\n"
                   f"Profit/Loss: {pl:+.2f}%")
            send(market_of(sym), msg)
            
            # Save trade history
            trades.append({
                "sym": sym, "entry_date": entry_date, "entry": entry_price,
                "exit_date": str(df.index[-1].date()), "exit": cur_price, "pl_pct": pl
            })
            
            del positions[sym]
            exits += 1

    # ── 2. SCAN FOR NEW SETUPS ──
    found: dict[str, list[dict]] = {m: [] for m in MARKETS}
    new_state = {}
    upgraded = set()
    
    for sym, df in data.items():
        if sym in positions: continue
        
        y = a.y_stocks if (a.y_stocks is not None and market_of(sym) == "stocks") else a.y
        res = None
        
        if len(df) >= SMA_N + a.x + 5:
            close = df["Close"]
            c = float(close.iloc[-1])
            
            skip = False
            if market_of(sym) == "stocks" and not a.no_stock_filters:
                vol = float(df["Volume"].tail(VOL_WINDOW).mean()) if "Volume" in df else 0.0
                if c <= MIN_PRICE or vol < MIN_VOLUME: skip = True
            
            if not skip:
                sma = float(close.rolling(SMA_N).mean().iloc[-1])
                rsi, au, ad = rsi_parts(close)
                cum = rsi.rolling(a.x).sum()
                now = float(cum.iloc[-1])
                
                if c > sma and now < y:
                    trig = exit_trigger(c, float(au.iloc[-1]), float(ad.iloc[-1]))
                    res = {"sym": sym, "signal": True, "market": market_of(sym), "close": c, "cum": now,
                           "prev_cum": float(cum.iloc[-2]), "parts": [float(rsi.iloc[-1 - i]) for i in reversed(range(a.x))],
                           "rsi": float(rsi.iloc[-1]), "sma_pct": (c / sma - 1) * 100, "trigger": trig,
                           "trig_pct": (trig / c - 1) * 100, "stars": stars_for(now, y), "bar": df.index[-1]}
        
        if not res: continue
        
        prev = state.get(sym)
        new_state[sym] = {"stars": res["stars"], "bar": f"{res['bar']:%Y-%m-%d}"}
        
        if prev is not None:
            if res["stars"] <= prev["stars"]:
                new_state[sym] = prev if res["stars"] < prev["stars"] else new_state[sym]
                continue
            upgraded.add(sym)
            
        found[res["market"]].append(res)

    # ── 3. SEND NEW SETUP ALERTS ──
    n_alerts = 0
    for m in MARKETS:
        items = sorted(found[m], key=lambda s: s["cum"])
        if not items: continue
        
        yy = a.y_stocks if (a.y_stocks is not None and m == "stocks") else a.y
        header = (f"{ICON[m]} {m.upper()} · CUMULATIVE RSI (X={a.x}, Y={yy:g}) · {len(items)} signal(s)\n"
                  f"Sum of the last {a.x} days of RSI(2) below {yy:g}. Exit when RSI(2) closes above {EXIT_RSI}.\n")
                  
        blocks = []
        for s in items:
            sym, c = s["sym"], s["close"]
            f = lambda v: fmt(sym, v)
            comp = " + ".join(f"{p:.1f}" for p in s["parts"])
            head = (f"{sym}  {f(c)}  |  cum RSI({a.x}d) {s['cum']:.1f} = {comp}  {'★' * s['stars']}{'  ⬆ DEEPER' if sym in upgraded else ''}")
            
            lines = [head, f"ENTRY: buy on the close {f(c)}."]
            if a.limit_entry:
                lim = c * 0.99
                lines.append(f"LIMIT ORDER: {f(lim)} (-1%) for tomorrow.")
            lines.append(f"EXIT: when RSI(2) closes above {EXIT_RSI} (target: {f(s['trigger'])}).")
            
            blocks.append("\n".join(lines))
            
            positions[sym] = {"entry_date": f"{s['bar']:%Y-%m-%d}", "entry_price": c, "market": m}
            n_alerts += 1

        send(m, header + "\n\n" + "\n\n".join(blocks))

    # ── 4. SAVE ALL ──
    save_json(STATE_FILE, new_state)
    save_json(POS_FILE, positions)
    if trades:
        trades_file.write_text(json.dumps(trades, indent=1))
    
    if a.verbose or exits > 0:
        send(None, f"✅ Scan Complete: {n_alerts} new setup(s), {exits} exit(s).")

if __name__ == "__main__":
    main()
