#!/usr/bin/env python3
"""
Elder Triple Screen (Chapter 39) - Final Version with Stops & Targets
=====================================================================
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
EMA_TREND = 13
FORCE_N = 2
STATE_FILE = Path("ts_state.json")
POS_FILE = Path("ts_positions.json")
INTRADAY_LIMIT = 30
CHUNK = 60
STOP_BARS = 5
LIMIT_PCTS = {"stocks": (3, 5), "forex": ()} 
HIGHLIGHT_PCT = 5.0
CHANNEL_BARS, CHANNEL_PCT = 100, 0.95
PENETRATION_BARS = 60

MARKETS = ["etfs", "stocks", "crypto", "forex", "indices"]
ICON = {"etfs": "📊", "stocks": "📈", "crypto": "🪙", "forex": "💱", "indices": "🌍"}
NAMES = {"weekly_daily": ("Weekly", "daily"), "daily_hourly": ("Daily", "hourly")}

ETFS = ["SPY", "QQQ", "DIA", "IWM", "MDY", "EFA", "EEM", "FXI", "EWZ", "EWJ", "EWG", "EWH", "SMH", "XLK", "XLF", "XLE", "XLV",
        "XLY", "XLP", "XLI", "XLU", "XLB"]

TIMEFRAMES = {
    "weekly_daily": {"tide": "1wk", "wave": "1d", "history_tide": "10y", "history_wave": "2y"},
    "daily_hourly": {"tide": "1d", "wave": "60m", "history_tide": "2y", "history_wave": "60d"},
}
BAR_LENGTH = {"1wk": "5D", "1d": "1D", "60m": "60min"}
FX_FUT = {"EURUSD=X": "6E=F", "GBPUSD=X": "6B=F", "AUDUSD=X": "6A=F", "NZDUSD=X": "6N=F",
          "USDJPY=X": "6J=F", "JPY=X": "6J=F", "USDCAD=X": "6C=F", "USDCHF=X": "6S=F"}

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
    if t.endswith("=X"): return 0.01 if "JPY" in t else 0.0001
    if t.endswith("-USD"): return 0.01 if price >= 10 else 0.0001
    return 0.01 if price >= 1 else 0.001

def avoid_round(stop: float, tick: float, sgn: int) -> float:
    stop = round(stop / tick) * tick
    if round(stop / tick) % 50 == 0:
        stop -= sgn * 6 * tick
    return stop

# ════════════════════════════ TELEGRAM ════════════════════════════
def creds(market: str | None) -> tuple[str | None, str | None]:
    m = market.upper() if market else None
    tok = ((os.getenv(f"TS_{m}_TELEGRAM_BOT_TOKEN") if m else None) or os.getenv("TS_TELEGRAM_BOT_TOKEN")
           or os.getenv("TELEGRAM_BOT_TOKEN"))
    chat = ((os.getenv(f"TS_{m}_TELEGRAM_CHAT_ID") if m else None) or os.getenv("TS_TELEGRAM_CHAT_ID")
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

# ════════════════════════════ WATCHLIST LOADING ════════════════════════════
def clean(t) -> str:
    return str(t).strip().upper().replace(".", "-") if not str(t).strip().upper().endswith("=X") else str(t).strip().upper()

def read_list(path: Path) -> list[str]:
    try:
        data = json.loads(path.read_text())
        items = list(data.keys()) if isinstance(data, dict) else list(data)
        return [clean(x) for x in items if str(x).strip()]
    except Exception as exc:
        print(f"[warn] Could not load {path.name}: {exc}")
        return []

def load_watchlists(mode: str, intraday_limit: int) -> list[str]:
    base = Path(__file__).parent / "watchlists"
    stocks = read_list(base / "stocks.json")
    forex = read_list(base / "forex.json")
    crypto = read_list(base / "crypto.json")
    indices = read_list(base / "indices.json")
    
    if mode == "daily_hourly" and intraday_limit > 0:
        stocks = stocks[:intraday_limit]
        
    return list(dict.fromkeys(ETFS + stocks + crypto + forex + indices))

# ════════════════════════════ DATA ════════════════════════════
def drop_forming(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    if df.empty: return df
    ts = df.index[-1]
    now = pd.Timestamp.now(tz=ts.tz) if getattr(ts, "tzinfo", None) else pd.Timestamp.now()
    return df.iloc[:-1] if ts + pd.Timedelta(BAR_LENGTH[interval]) > now else df

def download(tickers: list[str], interval: str, period: str, live: bool = False) -> dict[str, pd.DataFrame]:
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
            except Exception:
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
                sub = sub if live else drop_forming(sub, interval)
                if len(sub) > 30: out[t] = sub
            except Exception:
                pass
    return out

def load_json(path: Path) -> dict:
    try: return json.loads(path.read_text())
    except: return {}

def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1, sort_keys=True))

# ════════════════════════════ INDICATORS ════════════════════════════
def align_volume(df: pd.DataFrame, fut: pd.DataFrame, interval: str) -> pd.Series:
    v = fut["Volume"].astype(float)
    if interval in ("1d", "1wk"):
        by_day = v.groupby(v.index.date).sum()
        return pd.Series([by_day.get(d, np.nan) for d in df.index.date], index=df.index).ffill().fillna(0)
    fv = v.copy()
    fv.index = fv.index.tz_localize("UTC") if fv.index.tz is None else fv.index.tz_convert("UTC")
    di = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return pd.Series(fv.reindex(di).to_numpy(), index=df.index).fillna(0)

def volume_for(t: str, df: pd.DataFrame, futs: dict, interval: str) -> tuple[pd.Series, str]:
    if market_of(t) in ("stocks", "etfs", "crypto", "indices"):
        v = df["Volume"].fillna(0).astype(float) if "Volume" in df else pd.Series(0.0, index=df.index)
        return (v, "volume") if float(v.sum()) > 0 else (pd.Series(1.0, index=df.index), "price-only force")
    code = FX_FUT.get(t)
    f = futs.get(code) if code else None
    if f is not None and "Volume" in f:
        v = align_volume(df, f, interval)
        if float(v.sum()) > 0:
            return v, f"{code} volume"
    return pd.Series(1.0, index=df.index), "price-only force"

def force_index(df: pd.DataFrame, vol: pd.Series, n: int = FORCE_N) -> pd.Series:
    return (df["Close"].diff() * vol).fillna(0).ewm(span=n, adjust=False).mean()

def weekly_trend_ema(df_tide: pd.DataFrame) -> pd.Series:
    return df_tide["Close"].ewm(span=EMA_TREND, adjust=False).mean()

def channel_levels(df: pd.DataFrame) -> tuple[float, float]:
    cl, hi, lo = df["Close"], df["High"], df["Low"]
    e26 = cl.ewm(span=26, adjust=False).mean()
    a = max(0, len(df) - CHANNEL_BARS)
    e = e26.iloc[a:]
    coef = float(np.quantile(np.maximum((hi.iloc[a:] - e) / e, (e - lo.iloc[a:]) / e), CHANNEL_PCT))
    p = float(e26.iloc[-1])
    return p * (1 + coef), p * (1 - coef)

# ════════════════════════════ TRACKING & EXITS ════════════════════════════
def manage_positions(data: dict, positions: dict) -> list[str]:
    exits = []
    to_remove = []
    trades_file = Path("ts_trades.json")
    trades = load_json(trades_file) if trades_file.exists() else []
    
    for sym, p in positions.items():
        if sym not in data: continue
        df = data[sym]
        current_high = float(df["High"].iloc[-1])
        current_low = float(df["Low"].iloc[-1])
        
        entry = p["entry"]
        tp1 = p["tp1"]
        stop = p.get("stop")
        sgn = p["sgn"]
        
        hit_tp1 = (current_high >= tp1) if sgn == 1 else (current_low <= tp1)
        hit_stop = (current_low <= stop) if sgn == 1 and stop else (current_high >= stop) if sgn == -1 and stop else False
        
        if hit_tp1:
            to_remove.append(sym)
            pl = ((tp1 / entry) - 1) * 100 if sgn == 1 else ((entry / tp1) - 1) * 100
            exits.append(f"🎯 TP1 HIT · {sym}\nEntry: {fp(sym, entry)}\nExit: {fp(sym, tp1)}\nResult: PROFIT 🟢 {pl:+.2f}%")
            trades.append({"sym": sym, "entry": entry, "exit": tp1, "pl_pct": pl})
            
        elif hit_stop:
            to_remove.append(sym)
            pl = ((stop / entry) - 1) * 100 if sgn == 1 else ((entry / stop) - 1) * 100
            exits.append(f"🚪 STOP HIT · {sym}\nEntry: {fp(sym, entry)}\nExit: {fp(sym, stop)}\nResult: LOSS 🔴 {pl:+.2f}%")
            trades.append({"sym": sym, "entry": entry, "exit": stop, "pl_pct": pl})
            
    for sym in to_remove:
        del positions[sym]
        
    if trades:
        trades_file.write_text(json.dumps(trades, indent=1))
        
    return exits

# ════════════════════════════ SCANNER ════════════════════════════
def scan_triple_screen(tickers: list[str], mode: str, confirm: bool, sent: set[str], live: bool,
                       pcts: dict, stop_bars: int, positions: dict):
    cfg = TIMEFRAMES[mode]
    tide_data = download(tickers, cfg["tide"], cfg["history_tide"], live)
    wave_data = download(tickers, cfg["wave"], cfg["history_wave"], live)
    fx_codes = sorted({FX_FUT[t] for t in tickers if t in FX_FUT})
    futs = download(fx_codes, cfg["wave"], cfg["history_wave"], live) if fx_codes else {}

    signals: dict[str, list[dict]] = {m: [] for m in MARKETS}
    stats = {m: {"requested": 0, "scanned": 0, "signals": 0} for m in MARKETS}
    
    for t in tickers:
        mkt = market_of(t)
        stats[mkt]["requested"] += 1
        if t not in tide_data or t not in wave_data: continue
        if t in positions: continue # Already holding
        
        wdf, df = tide_data[t], wave_data[t]
        if len(df) < 6 or len(wdf) < 15: continue
        stats[mkt]["scanned"] += 1

        ema = weekly_trend_ema(wdf)
        tide_up, tide_dn = ema.iloc[-1] > ema.iloc[-2], ema.iloc[-1] < ema.iloc[-2]
        vol, _ = volume_for(t, df, futs, cfg["wave"])
        fi = force_index(df, vol)
        fi_sig = float(fi.iloc[-2])

        prev_bar, curr_bar = df.iloc[-2], df.iloc[-1]
        trig_long = float(prev_bar["High"]) + tick_size(t, float(prev_bar["High"]))
        trig_short = float(prev_bar["Low"]) - tick_size(t, float(prev_bar["Low"]))
        br_long, br_short = curr_bar["High"] >= trig_long, curr_bar["Low"] <= trig_short
        if confirm:
            br_long, br_short = br_long and curr_bar["Close"] >= trig_long, br_short and curr_bar["Close"] <= trig_short

        if tide_up and fi_sig < 0 and br_long:
            sgn, trigger, side = 1, trig_long, "long"
        elif tide_dn and fi_sig > 0 and br_short:
            sgn, trigger, side = -1, trig_short, "short"
        else:
            continue
            
        key = f"{mode}_{side}|{t}|{df.index[-1]}"
        if key in sent: continue
        sent.add(key)
        stats[mkt]["signals"] += 1

        ref = float(curr_bar["Close"])
        up_w, dn_w = channel_levels(df)
        up_t, dn_t = channel_levels(wdf)
        tp1, tp2 = (up_w, up_t) if sgn == 1 else (dn_w, dn_t)
        
        # Calculate Stop Loss
        ext = float(df["Low"].iloc[-stop_bars:].min() if sgn == 1 else df["High"].iloc[-stop_bars:].max())
        tk = tick_size(t, ext)
        stop = avoid_round(ext - sgn * tk, tk, sgn)
        
        signals[mkt].append({"sym": t, "side": side, "sgn": sgn, "ref": ref, "trigger": trigger, "tp1": tp1, "tp2": tp2,
                             "fav1": sgn * (tp1 / ref - 1) * 100, "fav2": sgn * (tp2 / ref - 1) * 100, 
                             "pcts": pcts.get(mkt, ()), "bar": df.index[-1], "stop": stop})
                             
        # Save to positions
        positions[t] = {"entry": trigger, "tp1": tp1, "stop": stop, "sgn": sgn}
        
    return signals, stats

# ════════════════════════════ MESSAGES ════════════════════════════
def tp_text(t: str, label: str, tp: float, ref: float, fav: float) -> str:
    return f"{label} {fp(t, tp)} ({'passed' if fav <= 0 else f'{(tp / ref - 1) * 100:+.1f}%'})"

def digest_line(s: dict, highlight: float, with_stops: bool) -> str:
    t, sgn, ref = s["sym"], s["sgn"], s["ref"]
    star = " ★" if s["fav1"] >= highlight else ""
    parts = [f"{t}  {'🟢' if sgn == 1 else '🔴'} {fp(t, ref)}{star}",
             f"{tp_text(t, 'TP1', s['tp1'], ref, s['fav1'])} {tp_text(t, 'TP2', s['tp2'], ref, s['fav2'])}"]
             
    if s.get("stop"):
        parts.append(f"stop {fp(t, s['stop'])}")
        
    return " | ".join(parts)

def send_digest(m: str, sigs: list[dict], mode: str, confirm: bool, highlight: float, with_stops: bool) -> int:
    tide_n, wave_n = NAMES[mode]
    sigs = sorted(sigs, key=lambda s: (-(s["fav1"] if s["fav1"] > 0 else -1), -s["fav2"]))
    best = sigs[0]
    head = (f"{ICON[m]} {m.upper()} · TRIPLE SCREEN · {len(sigs)} signal(s){{PART}}\n"
            f"{tide_n} tide / {wave_n} wave | breakout {'confirmed by a CLOSE' if confirm else 'tick breakout'}\n"
            f"Sorted by TP1 % (biggest first, best now: {best['sym']} {best['fav1']:+.1f}%).")
    lines, parts, size = [], [], len(head)
    for s in sigs:
        ln = digest_line(s, highlight, with_stops)
        if lines and size + len(ln) + 1 > 3600:
            parts.append(lines)
            lines, size = [], len(head)
        lines.append(ln)
        size += len(ln) + 1
    if lines:
        parts.append(lines)
    for i, part in enumerate(parts, 1):
        send_telegram(head.replace("{PART}", f" ({i}/{len(parts)})" if len(parts) > 1 else "") + "\n" + "\n".join(part), m)
    return len(parts)

# ════════════════════════════ MAIN ════════════════════════════
def run(args) -> None:
    if args.tickers:
        tickers = [clean(t) for t in args.tickers.split(",") if t.strip()]
    else:
        tickers = load_watchlists(args.mode, args.intraday_limit)
        if not tickers: tickers = ["AAPL", "MSFT", "NVDA", "SPY"]
        
    n_st = sum(1 for t in tickers if market_of(t) == "stocks")
    n_fx = sum(1 for t in tickers if market_of(t) == "forex")
    n_cr = sum(1 for t in tickers if market_of(t) == "crypto")
    n_in = sum(1 for t in tickers if market_of(t) == "indices")
    n_et = sum(1 for t in tickers if market_of(t) == "etfs")
    
    sent = set(load_json(STATE_FILE).get("sent", [])) if isinstance(load_json(STATE_FILE), dict) else set()
    positions = load_json(POS_FILE)
    
    send_telegram(f"🔄 Elder Triple Screen scan started: {args.mode.replace('_', ' ')}, {len(tickers)} tickers "
                  f"(etfs {n_et}, stocks {n_st}, crypto {n_cr}, forex {n_fx}, indices {n_in})")

    # Load data for tracking and scanning
    data = download(tickers, TIMEFRAMES[args.mode]["wave"], TIMEFRAMES[args.mode]["history_wave"], args.live)
    
    # 1. Check Exits
    exit_msgs = manage_positions(data, positions)
    for msg in exit_msgs:
        t = msg.split("· ")[1].split("\n")[0]
        send_telegram(msg, market_of(t))

    # 2. Scan for new signals
    signals, stats = scan_triple_screen(tickers, args.mode, args.confirm, sent, args.live, args.pcts,
                                        args.stop_bars if args.with_stops else STOP_BARS, positions)
    for m in MARKETS:
        shown = [s for s in signals[m] if s["fav1"] >= args.min_pct]
        stats[m]["hidden"] = len(signals[m]) - len(shown)
        if shown:
            send_digest(m, shown, args.mode, args.confirm, args.highlight, args.with_stops)
            
    save_json(STATE_FILE, {"sent": list(sent)})
    save_json(POS_FILE, positions)

    for m in MARKETS:
        s = stats[m]
        if not s["requested"]: continue
        send_telegram(f"✅ {ICON[m]} {m.upper()} Triple Screen scan complete: scanned {s['scanned']} of {s['requested']} tickers, "
                      f"{s['signals']} signal(s).", m)
    print("Done. " + ", ".join(f"{m}: {stats[m]['scanned']}/{stats[m]['requested']} scanned, {stats[m]['signals']} signal(s)" for m in MARKETS if stats[m]['requested'] > 0))

def main() -> None:
    ap = argparse.ArgumentParser(description="Elder Triple Screen scanner - percentage digest, no stops")
    ap.add_argument("--tickers")
    ap.add_argument("--mode", choices=["weekly_daily", "daily_hourly"], default="weekly_daily")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--intraday-limit", type=int, default=INTRADAY_LIMIT)
    ap.add_argument("--limit-pcts", default="3,5")
    ap.add_argument("--forex-limit-pcts", default="")
    ap.add_argument("--no-limits", action="store_true")
    ap.add_argument("--highlight", type=float, default=HIGHLIGHT_PCT)
    ap.add_argument("--min-pct", type=float, default=0.0)
    ap.add_argument("--with-stops", action="store_true")
    ap.add_argument("--stop-bars", type=int, default=STOP_BARS)
    ap.add_argument("--start-message", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=int, default=0)
    args = ap.parse_args()
    parse = lambda txt: tuple(float(x) if "." in x else int(x) for x in txt.replace(" ", "").split(",") if x)
    args.pcts = {"stocks": (), "forex": ()} if args.no_limits else {"stocks": parse(args.limit_pcts), "forex": parse(args.forex_limit_pcts)}
    while True:
        run(args)
        if args.once or args.every <= 0: break
        time.sleep(args.every)

if __name__ == "__main__":
    main()
