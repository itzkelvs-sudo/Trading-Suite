#!/usr/bin/env python3
"""
Connors "Double 7's" + RSI(2) scanner -> Telegram
=================================================
Scans all 5 markets: ETFS, STOCKS, CRYPTO, FOREX, INDICES.
Tracks positions and sends exit alerts with P&L analysis.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests

# ════════════════════════════ CONFIG ════════════════════════════
_WL_DIR = Path(__file__).parent / "watchlists"

def _load_json(name: str, default: Any) -> Any:
    try:
        return json.loads((_WL_DIR / name).read_text())
    except Exception as exc:
        print(f"[warn] watchlists/{name} not loaded ({exc}); using defaults")
        return default

_DEFAULT_STOCKS = {"AAPL": "Tech", "MSFT": "Tech", "NVDA": "Tech", "SPY": "ETF"}
_DEFAULT_FOREX = ["EURUSD=X", "GBPUSD=X", "JPY=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X"]
_DEFAULT_CRYPTO = ["BTC-USD", "ETH-USD", "SOL-USD"]
_DEFAULT_INDICES = ["^GSPC", "^DJI", "^IXIC"]

_DEFAULT_CONFIG = {
    "entry_rsi_max": 5.0, "gate_rsi_max": 5.0, "sector_cap": 2,
    "min_price": 5.0, "min_avg_volume": 250_000, "vol_lookback": 100,
    "earnings_days": 7, "low_n": 7, "sma_n": 200, "rsi_n": 2, "gate_symbol": "SPY",
}

SECTOR: dict[str, str] = _load_json("stocks.json", _DEFAULT_STOCKS)
FOREX: list[str]       = _load_json("forex.json", _DEFAULT_FOREX)
CRYPTO: list[str]      = _load_json("crypto.json", _DEFAULT_CRYPTO)
INDICES: list[str]     = _load_json("indices.json", _DEFAULT_INDICES)

CFG: dict[str, Any]    = {**_DEFAULT_CONFIG, **_load_json("config.json", {})}
STOCKS = list(SECTOR)

ETFS = ["SPY", "QQQ", "DIA", "IWM", "MDY", "EFA", "EEM", "FXI", "EWZ", "EWJ", "EWG", "EWH", "SMH", "XLK", "XLF", "XLE", "XLV",
        "XLY", "XLP", "XLI", "XLU", "XLB"]

GATE_SYMBOL   = CFG["gate_symbol"]
LOW_N         = int(CFG["low_n"])
SMA_N         = int(CFG["sma_n"])
RSI_N         = int(CFG["rsi_n"])
ENTRY_RSI_MAX = float(CFG["entry_rsi_max"])
GATE_RSI_MAX  = float(CFG["gate_rsi_max"])
SECTOR_CAP    = int(CFG["sector_cap"])
MIN_PRICE     = float(CFG["min_price"])
MIN_AVG_VOL   = float(CFG["min_avg_volume"])
VOL_N         = int(CFG["vol_lookback"])
EARNINGS_DAYS = int(CFG["earnings_days"])

MIN_DAYS    = {"stocks": SMA_N, "forex": 50, "crypto": 50, "indices": 50, "etfs": 50}
POS_FILE    = Path(__file__).parent / "d7_positions.json"
TRADES_FILE = Path(__file__).parent / "d7_trades.json"
POS_VERSION = 1

MARKETS = ["etfs", "stocks", "crypto", "forex", "indices"]
ICON = {"etfs": "📊", "stocks": "📈", "crypto": "🪙", "forex": "💱", "indices": "🌍"}

def market_of(sym: str) -> str:
    if sym in ETFS: return "etfs"
    if sym.endswith("-USD"): return "crypto"
    if sym.startswith("^"): return "indices"
    return "forex" if sym.endswith("=X") else "stocks"

def sector_of(sym: str) -> str:
    return SECTOR.get(sym, "Other")

# ════════════════════════════ TELEGRAM ════════════════════════════
def creds(market: str | None) -> tuple[str | None, str | None]:
    m = market.upper() if market else None
    tok = (os.getenv(f"D7_{m}_TELEGRAM_BOT_TOKEN") if m else None) \
        or os.getenv("D7_TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN")
    chat = (os.getenv(f"D7_{m}_TELEGRAM_CHAT_ID") if m else None) \
        or os.getenv("D7_TELEGRAM_CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")
    return tok, chat

def send(market: str | None, text: str) -> None:
    tok, chat = creds(market)
    if not tok or not chat:
        print("[no telegram creds] " + text.replace("\n", " | "))
        return
    chunks, buf = [], ""
    for ln in text.split("\n"):
        if len(buf) + len(ln) + 1 > 3900:
            chunks.append(buf)
            buf = ln
        else:
            buf = f"{buf}\n{ln}" if buf else ln
    if buf:
        chunks.append(buf)
    for c in chunks:
        try:
            r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                              data={"chat_id": chat, "text": c}, timeout=15)
            if not r.ok:
                print(f"[telegram error] {r.status_code} {r.text}")
        except Exception as exc:
            print(f"[telegram error] {exc}")

# ════════════════════════════ DATA ════════════════════════════
def completed(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty: return df
    ts = df.index[-1]
    now = pd.Timestamp.now(tz=ts.tz) if getattr(ts, "tzinfo", None) else pd.Timestamp.now()
    return df.iloc[:-1] if ts + pd.Timedelta("1D") > now else df

def download(symbols: list[str], period: str = "2y", chunk: int = 60) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(symbols), chunk):
        batch = symbols[i:i + chunk]
        try:
            raw = yf.download(batch, period=period, interval="1d", group_by="ticker",
                              auto_adjust=True, progress=False, threads=True)
        except Exception as exc:
            print(f"[warn] download failed: {exc}")
            continue
        for s in batch:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if s not in raw.columns.get_level_values(0):
                        continue
                    sub = raw[s]
                else:
                    sub = raw
                sub = completed(sub.dropna(subset=["Close"]))
                if len(sub):
                    out[s] = sub
            except Exception as exc:
                print(f"[warn] {s}: {exc}")
    return out

def fmt(sym: str, x: float) -> str:
    m = market_of(sym)
    if m == "forex": return f"{x:.3f}" if "JPY" in sym else f"{x:.5f}"
    if m == "crypto": return f"${x:,.2f}" if x >= 10 else f"${x:.4f}"
    return f"{x:,.2f}" if m == "indices" else f"${x:,.2f}"

def rsi(close: pd.Series, n: int = RSI_N) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, pd.NA)
    return (100 - 100 / (1 + rs)).fillna(100)

# ════════════════════════════ SIGNALS ════════════════════════════
def check(sym: str, df: pd.DataFrame, entry_rsi_max: float,
          avg_vol: float | None = None) -> dict | None:
    mkt = market_of(sym)
    if len(df) < MIN_DAYS[mkt]: return None
    close = df["Close"]
    cur = float(close.iloc[-1])
    low7 = float(close.rolling(LOW_N).min().iloc[-1])
    if pd.isna(low7) or cur > low7: return None
    r2 = float(rsi(close).iloc[-1])
    if r2 >= entry_rsi_max: return None
    
    sma = None
    if mkt == "stocks":
        sma = float(close.rolling(SMA_N).mean().iloc[-1])
        if not cur > sma or cur < MIN_PRICE: return None
        if avg_vol is not None and avg_vol < MIN_AVG_VOL: return None
        
    return {"sym": sym, "market": mkt, "close": cur,
            "high7": float(close.rolling(LOW_N).max().iloc[-1]),
            "sma": sma, "rsi2": r2, "bar": df.index[-1]}

def entry_line(s: dict, earn_unknown: bool = False) -> str:
    sym = s["sym"]
    up = (s["high7"] / s["close"] - 1) * 100
    txt = (f"{sym}  {fmt(sym, s['close'])} | RSI2 {s['rsi2']:.1f} | "
           f"exit: close at 7-day high (now {fmt(sym, s['high7'])}, {up:+.1f}%)")
    if s["sma"]:
        txt += f" | {(s['close'] / s['sma'] - 1) * 100:+.1f}% vs 200-SMA | {sector_of(sym)}"
    if earn_unknown:
        txt += " | earnings date unknown"
    return txt

def exit_check(df: pd.DataFrame, pos: dict) -> dict | None:
    close = df["Close"]
    bar = df.index[-1].strftime("%Y-%m-%d")
    if bar <= pos["entry_date"] or len(close) < LOW_N: return None
    cur = float(close.iloc[-1])
    high7 = float(close.rolling(LOW_N).max().iloc[-1])
    if cur < high7: return None
    held = int((df.index.strftime("%Y-%m-%d") > pos["entry_date"]).sum())
    pl = (cur / pos["entry_price"] - 1) * 100
    return {"close": cur, "bar": bar, "held": held, "pl": pl}

# ════════════════════════════ EARNINGS ════════════════════════════
_EARN_CACHE: dict[tuple[str, str], bool | None] = {}
def earnings_soon(sym: str, today: str) -> bool | None:
    key = (sym, today)
    if key in _EARN_CACHE: return _EARN_CACHE[key]
    try:
        import yfinance as yf
        cal = yf.Ticker(sym).calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if not dates:
            _EARN_CACHE[key] = None
            return None
        t = date.fromisoformat(today)
        res = any(0 <= (d - t).days <= EARNINGS_DAYS for d in dates)
        _EARN_CACHE[key] = res
        return res
    except Exception:
        _EARN_CACHE[key] = None
        return None

# ════════════════════════════ STATE ════════════════════════════
def load_pos() -> dict[str, dict]:
    try:
        raw = json.loads(POS_FILE.read_text())
        if isinstance(raw, dict) and "positions" in raw and "version" in raw:
            return raw["positions"]
        return raw if isinstance(raw, dict) else {}
    except Exception: return {}

def save_pos(p: dict[str, dict]) -> None:
    POS_FILE.write_text(json.dumps({"version": POS_VERSION, "positions": p}, indent=1, sort_keys=True))

def load_trades() -> list[dict]:
    try:
        raw = json.loads(TRADES_FILE.read_text())
        return raw.get("trades", []) if isinstance(raw, dict) else []
    except Exception: return []

def append_trade(t: dict) -> None:
    trades = load_trades()
    trades.append(t)
    TRADES_FILE.write_text(json.dumps({"version": POS_VERSION, "trades": trades}, indent=1, sort_keys=True))

# ════════════════════════════ MAIN ════════════════════════════
def main() -> None:
    ap = argparse.ArgumentParser(description="Connors Double 7's + RSI(2) scanner")
    ap.add_argument("--markets", default="etfs,stocks,crypto,forex,indices")
    ap.add_argument("--tickers")
    ap.add_argument("--entry-rsi-max", type=float, default=ENTRY_RSI_MAX)
    ap.add_argument("--gate-rsi-max", type=float, default=GATE_RSI_MAX)
    ap.add_argument("--no-market-gate", action="store_true")
    ap.add_argument("--no-earnings-filter", action="store_true")
    ap.add_argument("--sector-cap", type=int, default=SECTOR_CAP)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--close", metavar="SYM")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    if args.list:
        pos = load_pos()
        for s, p in sorted(pos.items()):
            print(f"{s}  in {p['entry_date']} @ {fmt(s, p['entry_price'])}  [{p['market']}]")
        print(f"{len(pos)} open")
        return
    if args.close:
        pos = load_pos()
        pos.pop(args.close.upper(), None)
        save_pos(pos)
        print(f"removed {args.close.upper()}; {len(pos)} open")
        return
    if args.stats:
        trades = load_trades()
        if not trades:
            print("no closed trades yet")
            return
        n = len(trades)
        wins = [t for t in trades if t["pl"] > 0]
        avg = sum(t["pl"] for t in trades) / n
        avg_win = sum(t["pl"] for t in wins) / len(wins) if wins else 0.0
        losses = [t for t in trades if t["pl"] <= 0]
        avg_loss = sum(t["pl"] for t in losses) / len(losses) if losses else 0.0
        avg_hold = sum(t["held"] for t in trades) / n
        print(f"trades {n} | win rate {len(wins)/n*100:.1f}% | avg P&L {avg:+.2f}% | "
              f"avg win {avg_win:+.2f}% | avg loss {avg_loss:+.2f}% | avg hold {avg_hold:.1f} bars")
        return

    # ---- normal run
    pos = load_pos()
    markets = {m.strip().lower() for m in args.markets.split(",")}
    
    if args.tickers:
        universe = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    else:
        universe = ETFS + STOCKS + CRYPTO + FOREX + INDICES
        
    universe = list(dict.fromkeys(s for s in universe if market_of(s) in markets))

    n_st = sum(1 for s in universe if market_of(s) == "stocks")
    n_fx = sum(1 for s in universe if market_of(s) == "forex")
    n_cr = sum(1 for s in universe if market_of(s) == "crypto")
    n_in = sum(1 for s in universe if market_of(s) == "indices")
    n_et = sum(1 for s in universe if market_of(s) == "etfs")

    send(None, f"🚀 Double 7's Scan Started\n"
               f"Tickers: {len(universe)} (etfs {n_et}, stocks {n_st}, crypto {n_cr}, forex {n_fx}, indices {n_in})")

    need_gate = not args.no_market_gate and "stocks" in markets
    fetch = set(universe) | set(pos) | ({GATE_SYMBOL} if need_gate else set())
    data = download(sorted(fetch))

    # ---- 1. exits (always)
    exits = 0
    for sym in list(pos):
        df = data.get(sym)
        if df is None: continue
        x = exit_check(df, pos[sym])
        if not x: continue
        
        m = pos[sym]["market"]
        status = "PROFIT 🟢" if x["pl"] > 0 else "LOSS 🔴"
        
        send(m, f"{ICON[m]} EXIT {sym} · close {fmt(sym, x['close'])} is a 7-day high\n"
                f"Entry: {fmt(sym, pos[sym]['entry_price'])} on {pos[sym]['entry_date']}\n"
                f"Result: {status} {x['pl']:+.2f}% | Held {x['held']} bar(s)")
                
        append_trade({"sym": sym, "market": m, "entry_date": pos[sym]["entry_date"],
                      "entry_price": pos[sym]["entry_price"], "exit_date": x["bar"],
                      "exit_price": x["close"], "pl": round(x["pl"], 4), "held": x["held"]})
        del pos[sym]
        exits += 1

    # ---- 2. regime gate
    gate_open, gate_txt = True, ""
    if need_gate:
        spy = data.get(GATE_SYMBOL)
        if spy is None or len(spy) < SMA_N + 1:
            send(None, "⚠️ Double 7's: could not read SPY - entries skipped this run.")
            save_pos(pos)
            return
        c = spy["Close"]
        r2 = float(rsi(c).iloc[-1])
        above = float(c.iloc[-1]) > float(c.rolling(SMA_N).mean().iloc[-1])
        gate_open = above and r2 < args.gate_rsi_max
        gate_txt = (f"SPY RSI2 {r2:.1f} (needs < {args.gate_rsi_max:g}), "
                    f"{'above' if above else 'BELOW'} 200-SMA")
        print(f"gate: {gate_txt} -> {'OPEN' if gate_open else 'closed'}")

    # ---- 3. entries
    new_total = 0
    if gate_open:
        sector_counts: dict[str, int] = {}
        for s in pos:
            if market_of(s) == "stocks":
                sector_counts[sector_of(s)] = sector_counts.get(sector_of(s), 0) + 1

        today = date.today().isoformat()
        cands: list[dict] = []
        for sym in universe:
            if sym in pos: continue
            df = data.get(sym)
            if df is None: continue
            avg_vol = None
            if market_of(sym) == "stocks" and "Volume" in df:
                avg_vol = float(df["Volume"].tail(VOL_N).mean())
            s = check(sym, df, args.entry_rsi_max, avg_vol)
            if s: cands.append(s)

        cands.sort(key=lambda s: s["rsi2"])
        found: dict[str, list[tuple[dict, bool]]] = {m: [] for m in MARKETS}
        
        for s in cands:
            if s["market"] == "stocks":
                sec = sector_of(s["sym"])
                if sector_counts.get(sec, 0) >= args.sector_cap: continue
                earn_unknown = False
                if not args.no_earnings_filter:
                    e = earnings_soon(s["sym"], today)
                    if e: continue
                    earn_unknown = (e is None)
                sector_counts[sec] = sector_counts.get(sec, 0) + 1
                found["stocks"].append((s, earn_unknown))
            else:
                found[s["market"]].append((s, False))

        for m in MARKETS:
            if not found[m]: continue
            head = (f"{ICON[m]} {m.upper()} · DOUBLE 7'S + RSI(2)<{args.entry_rsi_max:g} · "
                    f"{len(found[m])} new signal(s)\n"
                    + (f"{gate_txt}\n" if gate_txt else "")
                    + "buy: close at a 7-day low with RSI(2) below threshold | "
                      "exit: close at a 7-day high (tracked automatically)")
            body = "\n".join(entry_line(s, eu) for s, eu in found[m])
            send(m, head + "\n" + body)
            for s, _ in found[m]:
                pos[s["sym"]] = {"market": m, "entry_date": f"{s['bar']:%Y-%m-%d}",
                                 "entry_price": s["close"]}
            new_total += len(found[m])

    save_pos(pos)

    print(f"done: {new_total} new, {exits} exit(s), {len(pos)} open; data {len(data)}/{len(fetch)}")
    
    # FINISH MESSAGE
    n_scanned = len(data)
    sc_et = sum(1 for s in data if market_of(s) == "etfs")
    sc_st = sum(1 for s in data if market_of(s) == "stocks")
    sc_cr = sum(1 for s in data if market_of(s) == "crypto")
    sc_fx = sum(1 for s in data if market_of(s) == "forex")
    sc_in = sum(1 for s in data if market_of(s) == "indices")
    
    send(None, f"✅ Double 7's Scan Complete\n\n"
               f"Markets Scanned: {n_scanned} of {len(fetch)}\n"
               f"(etfs {sc_et}, stocks {sc_st}, crypto {sc_cr}, forex {sc_fx}, indices {sc_in})\n\n"
               f"Found {new_total} new signal(s) | {exits} exit(s) | {len(pos)} open")

    if args.verbose:
        lines = []
        for sym, p in sorted(pos.items()):
            df = data.get(sym)
            if df is None:
                now, tgt = "n/a", "n/a"
            else:
                now = f"{(float(df['Close'].iloc[-1]) / p['entry_price'] - 1) * 100:+.1f}%"
                tgt = fmt(sym, float(df["Close"].rolling(LOW_N).max().iloc[-1]))
            lines.append(f"{sym} in {p['entry_date']} @ {fmt(sym, p['entry_price'])} | now {now} | 7-day high {tgt}")
        send(None, f"✅ Double 7's verbose run: gate {'OPEN' if gate_open else 'closed'}"
                   + (f" ({gate_txt})" if gate_txt else "")
                   + ("\n" + "\n".join(lines) if lines else ""))
    elif len(data) < 0.7 * len(fetch):
        send(None, "⚠️ Double 7's: many downloads returned no data - Yahoo may have limited this run.")

if __name__ == "__main__":
    main()
