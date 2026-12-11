#!/usr/bin/env python3
"""
Connors CUMULATIVE RSI scanner (X = 2, Y = 50) -> Telegram   [two-stage, setup ALWAYS precedes entry]
=======================================================================================================
  1. SETUP DETECTED   : above 200-SMA and cumulative RSI(2) over X days < Y.  Goes on the watchlist.
  2. ENTRY CONFIRMED  : on a LATER bar than the setup bar, RSI ticks up AND close > previous close.
  3. EXIT             : a completed bar closes with RSI(2) > 65 (bars after the entry bar only).

Why the old version could send an entry without a setup, or crash:
  * `r.iloc[-1]["Close"]` indexed a number (r is already a row) -> TypeError the first time RSI ticked up,
    so the script died before saving state and confirmations never went out.
  * The confirmation looked at the newest bar even if that bar WAS the setup bar, so a setup bar that closed
    up could confirm itself on the next run. Confirmation now only counts bars strictly after the setup bar.
  * Exits read positions[sym]["entry_price"] but entries were stored as "entry" -> KeyError.
  * The newest bar was dropped until midnight, days_held was never updated, and bars were evaluated once per
    RUN. Every bar is now processed exactly once (state remembers the last bar per symbol).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# ════════════════════════════ CONFIG ════════════════════════════
X_DAYS, Y_LEVEL = 2, 50
RSI_N, EXIT_RSI, SMA_N = 2, 65, 200
MIN_VOLUME, MIN_PRICE, VOL_WINDOW = 250_000, 5.0, 50
ENTRY_LIMIT_FACTOR = 0.998         # limit entry = confirming close x this
WATCH_MAX_AGE = 5                  # bars a setup may wait for its confirmation
COOLDOWN_DAYS = 5
MARKETS = ["etfs", "stocks", "crypto", "forex", "indices"]
ICON = {"etfs": "📊", "stocks": "📈", "crypto": "🪙", "forex": "💱", "indices": "🌍"}
STATE_FILE = Path("cumrsi_state.json")
POS_FILE = Path("cumrsi_positions.json")
TRADES_FILE = Path("cumrsi_trades.json")
NY = ZoneInfo("America/New_York")
US_INDICES = {"^GSPC", "^DJI", "^IXIC", "^RUT", "^NDX", "^VIX"}

ETFS = ["SPY", "QQQ", "DIA", "IWM", "MDY", "EFA", "EEM", "FXI", "EWZ", "EWJ", "EWG", "EWH", "SMH", "XLK", "XLF", "XLE", "XLV",
        "XLY", "XLP", "XLI", "XLU", "XLB"]


def market_of(sym: str) -> str:
    if sym in ETFS: return "etfs"
    if sym.endswith("-USD"): return "crypto"
    if sym.startswith("^"): return "indices"
    return "forex" if sym.endswith("=X") else "stocks"


def load_watchlists() -> dict[str, list[str]]:
    base = Path(__file__).parent / "watchlists"
    out = {"stocks": [], "forex": [], "crypto": [], "indices": []}
    for key in out:
        try:
            data = json.loads((base / f"{key}.json").read_text())
            items = list(data.keys()) if isinstance(data, dict) else list(data)
            out[key] = [str(x).strip().upper() for x in items if str(x).strip()]
        except Exception as exc:
            print(f"[warn] Could not load {key}.json: {exc}")
    return out


# ════════════════════════════ STATE ════════════════════════════
def load_json(path: Path, default):
    try:
        v = json.loads(path.read_text())
        return v if isinstance(v, type(default)) else default
    except Exception:
        return default


def save_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    tmp.replace(path)


# ════════════════════════════ TELEGRAM ════════════════════════════
def creds(market: str | None):
    m = market.upper() if market else None
    tok = ((os.getenv(f"CUMRSI_{m}_TELEGRAM_BOT_TOKEN") if m else None) or os.getenv("CUMRSI_TELEGRAM_BOT_TOKEN")
           or os.getenv("TELEGRAM_BOT_TOKEN"))
    chat = ((os.getenv(f"CUMRSI_{m}_TELEGRAM_CHAT_ID") if m else None) or os.getenv("CUMRSI_TELEGRAM_CHAT_ID")
            or os.getenv("TELEGRAM_CHAT_ID"))
    return tok, chat


def send(market: str | None, text: str, dry: bool = False) -> None:
    tok, chat = creds(market)
    if dry or not tok or not chat:
        print(f"[{'dry-run' if dry else 'no telegram creds'}] " + text.replace("\n", " | "))
        return
    for _ in range(2):
        try:
            r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                              data={"chat_id": chat, "text": text[:4000]}, timeout=20)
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
def bar_complete(d, sym: str, now_utc: datetime) -> bool:
    """US cash-market bars are final after 16:15 ET; crypto/forex/foreign indices at the UTC date roll."""
    if market_of(sym) in ("stocks", "etfs") or sym in US_INDICES:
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


def download(symbols: list[str], now_utc: datetime, period: str = "2y", chunk: int = 80) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(symbols), chunk):
        batch = symbols[i:i + chunk]
        raw = None
        for _ in range(2):
            try:
                raw = yf.download(batch, period=period, interval="1d", group_by="ticker", auto_adjust=True,
                                  progress=False, threads=True)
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
                sub = normalise(sub.dropna(subset=["Close"]))
                while len(sub) and not bar_complete(sub.index[-1].date(), s, now_utc):
                    sub = sub.iloc[:-1]
                if len(sub): out[s] = sub
            except Exception as exc:
                print(f"[warn] {s}: {exc}")
    return out


def fmt(sym: str, x: float) -> str:
    m = market_of(sym)
    if m == "forex": return f"{x:.3f}" if "JPY" in sym else f"{x:.5f}"
    if m == "crypto": return f"${x:,.2f}" if x >= 10 else f"${x:.4f}"
    return f"{x:,.2f}" if m == "indices" else f"${x:,.2f}"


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
    return sum(cum < t for t in [y] + [t for t in (35, 10) if t < y])


# ════════════════════════════ ENGINE ════════════════════════════
class Ctx:
    def __init__(self, a, state, positions, trades, dry):
        self.a, self.state, self.pos, self.trades, self.dry = a, state, positions, trades, dry
        self.w = state["watchlist"]
        self.cool = state["cooldowns"]
        self.last_bar = state.setdefault("last_bar", {})
        self.n = {"setups": 0, "entries": 0, "exits": 0, "expired": 0}


def process_symbol(sym: str, df: pd.DataFrame, c: Ctx) -> None:
    a, mkt = c.a, market_of(sym)
    dates = [d.strftime("%Y-%m-%d") for d in df.index]
    close = df["Close"]
    rsi, au, ad = rsi_parts(close)
    n = len(df)
    ic = f"{ICON[mkt]} {mkt.upper()}"

    # where to resume: the last bar already processed (legacy state: the setup / entry bar)
    start = c.last_bar.get(sym)
    if start is None:
        start = (c.w.get(sym, {}).get("bar") or c.pos.get(sym, {}).get("entry_date") or dates[-2 if n > 1 else -1])
    first = int(np.searchsorted(np.array(dates), start, side="right"))

    for k in range(max(first, 1), n):
        d = dates[k]
        # ── open position: exit on a completed bar after the entry bar ──
        if sym in c.pos:
            p = c.pos[sym]
            eb = p.get("entry_bar") or p.get("entry_date")
            if eb is not None and d <= eb: continue
            p["days_held"] = p.get("days_held", 0) + 1
            if float(rsi.iloc[k]) > EXIT_RSI:
                ep = float(p.get("entry_price", p.get("entry")))
                px = float(close.iloc[k])
                pl = (px / ep - 1) * 100
                send(mkt, f"🚪 EXIT TRIGGERED · {ic}\n\n{sym} closed with RSI(2) {rsi.iloc[k]:.1f} > {EXIT_RSI}.\n"
                          f"Entry: {fmt(sym, ep)} on {p.get('entry_date')}\nExit: {fmt(sym, px)} on {d}\n"
                          f"Held: {p['days_held']} days | {'PROFIT 🟢' if pl > 0 else 'LOSS 🔴'} {pl:+.2f}%", c.dry)
                c.trades.append({"sym": sym, "entry_date": p.get("entry_date"), "entry": ep, "exit_date": d,
                                 "exit": px, "pl_pct": pl, "days": p["days_held"]})
                del c.pos[sym]
                c.n["exits"] += 1
            continue

        # ── watchlist: confirmation only on a bar STRICTLY AFTER the setup bar ──
        if sym in c.w:
            sb = c.w[sym]["bar"]
            if d <= sb: continue
            ks = dates.index(sb) if sb in dates else None
            if ks is None:
                del c.w[sym]; continue
            if rsi.iloc[k] > rsi.iloc[k - 1] and close.iloc[k] > close.iloc[k - 1]:
                px = float(close.iloc[k])
                limit = px * ENTRY_LIMIT_FACTOR
                t5 = float(df["High"].iloc[max(0, ks - 4):ks + 1].max())
                t7 = float(df["High"].iloc[max(0, ks - 6):ks + 1].max())
                send(mkt, f"🚀 ENTRY CONFIRMED · {ic}\n\n{sym}\n\nSetup detected {sb}, confirmed {d}\n"
                          f"RSI(2): {rsi.iloc[k - 1]:.2f} → {rsi.iloc[k]:.2f}\n\nClose: {fmt(sym, px)}\n"
                          f"Entry limit: {fmt(sym, limit)}\nTarget 1: {fmt(sym, t5)}\nTarget 2: {fmt(sym, t7)}\n"
                          f"Exit: close with RSI(2) > {EXIT_RSI}\n\n📈 Trade is now being tracked.", c.dry)
                c.cool[sym] = d
                del c.w[sym]
                c.pos[sym] = {"entry_price": limit, "entry": limit, "entry_date": d, "entry_bar": d, "target1": t5,
                              "target2": t7, "days_held": 0, "market": mkt, "setup_bar": sb}
                c.n["entries"] += 1
            elif k - ks >= WATCH_MAX_AGE:
                send(mkt, f"⌛ SETUP EXPIRED · {ic}\n{sym}: no confirmation within {WATCH_MAX_AGE} bars of {sb}.", c.dry)
                del c.w[sym]
                c.n["expired"] += 1
            continue

        # ── new setups: latest bar only (never alert on stale history) ──
        if k != n - 1: continue
        last_cool = c.cool.get(sym)
        if last_cool and (pd.Timestamp(d) - pd.Timestamp(str(last_cool)[:10])).days < COOLDOWN_DAYS: continue
        y = a.y_stocks if (a.y_stocks is not None and mkt == "stocks") else a.y
        if k < SMA_N + a.x + 4: continue
        cl = float(close.iloc[k])
        if mkt == "stocks" and not a.no_stock_filters:
            vol = float(df["Volume"].tail(VOL_WINDOW).mean()) if "Volume" in df else 0.0
            if cl <= MIN_PRICE or vol < MIN_VOLUME: continue
        sma = float(close.rolling(SMA_N).mean().iloc[k])
        cum = float(rsi.rolling(a.x).sum().iloc[k])
        if not (cl > sma and cum < y): continue
        parts = " + ".join(f"{float(rsi.iloc[k - i]):.1f}" for i in reversed(range(a.x)))
        trig = exit_trigger(cl, float(au.iloc[k]), float(ad.iloc[k]))
        c.w[sym] = {"date": datetime.now(timezone.utc).isoformat(), "bar": d}
        send(mkt, f"🟡 SETUP DETECTED · {ic}\n\n{sym}  ({d})\n\ncum RSI({a.x}d): {cum:.1f} = {parts}\n"
                  f"Price: {fmt(sym, cl)} ({(cl / sma - 1) * 100:+.1f}% vs 200-SMA)\nRSI(2): {float(rsi.iloc[k]):.1f}\n"
                  f"{'⭐' * stars_for(cum, y)}\n\n✅ Above 200-SMA\n✅ Oversold\n\n"
                  f"⏳ Waiting up to {WATCH_MAX_AGE} bars for confirmation: a LATER bar with RSI up and close higher.\n"
                  f"(Entry alert follows only if that happens.)", c.dry)
        c.n["setups"] += 1

    c.last_bar[sym] = dates[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description="Connors cumulative RSI scanner (two-stage)")
    ap.add_argument("--x", type=int, default=X_DAYS)
    ap.add_argument("--y", type=float, default=Y_LEVEL)
    ap.add_argument("--y-stocks", type=float)
    ap.add_argument("--markets", default=",".join(MARKETS))
    ap.add_argument("--tickers")
    ap.add_argument("--limit-entry", action="store_true", help="(kept for old cron lines; the entry limit is always shown)")
    ap.add_argument("--no-stock-filters", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print alerts, save nothing")
    a = ap.parse_args()

    markets = {m.strip().lower() for m in a.markets.split(",")}
    if a.tickers:
        universe = [t.strip().upper() for t in a.tickers.split(",") if t.strip()]
    else:
        w = load_watchlists()
        universe = ETFS + w["stocks"] + w["crypto"] + w["forex"] + w["indices"]
    universe = list(dict.fromkeys(s for s in universe if market_of(s) in markets))

    state = load_json(STATE_FILE, {})
    state.setdefault("watchlist", {}); state.setdefault("cooldowns", {})
    positions = load_json(POS_FILE, {})
    trades = load_json(TRADES_FILE, [])

    fetch = list(dict.fromkeys(universe + list(positions) + list(state["watchlist"])))
    data = download(fetch, datetime.now(timezone.utc))
    print(f"downloaded {len(data)}/{len(fetch)} symbols")

    c = Ctx(a, state, positions, trades, a.dry_run)
    for sym, df in data.items():
        try:
            process_symbol(sym, df, c)
        except Exception as exc:                         # one bad symbol never aborts the scan or the save
            print(f"[warn] {sym}: {type(exc).__name__}: {exc}")
    missing = [s for s in list(positions) + list(state["watchlist"]) if s not in data]
    if missing: print(f"[warn] no data for tracked symbols: {', '.join(sorted(set(missing)))}")

    if not a.dry_run:
        save_json(STATE_FILE, state)
        save_json(POS_FILE, positions)
        save_json(TRADES_FILE, trades)
    if a.verbose:
        send(None, f"✅ Cum RSI scan: {c.n['setups']} new setups, {c.n['entries']} confirmed, {c.n['exits']} exits, "
                   f"{c.n['expired']} expired, {len(state['watchlist'])} watching, {len(positions)} open.", a.dry_run)


if __name__ == "__main__":
    main()
