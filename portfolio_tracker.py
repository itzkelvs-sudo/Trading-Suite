#!/usr/bin/env python3
"""
Master Portfolio Tracker + System Scoreboard
============================================
Reads open positions AND closed trade history to rank systems by performance.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import requests

# ════════════════════════════ CONFIG ════════════════════════════
# (label, position_file, trades_file_or_state_key)
SOURCES = [
    {"name": "Double 7's",       "file": "d7_positions.json",        "trades": "d7_trades.json",        "optional": False},
    {"name": "Cumulative RSI",   "file": "cumrsi_positions.json",    "trades": "cumrsi_trades.json",    "optional": True},
    {"name": "2-period RSI",     "file": "active_positions.json",    "trades": None,                    "optional": True},
    {"name": "Elder Divergence", "file": "div_positions.json",       "trades": "div_state.json",        "optional": False},
    {"name": "Triple Screen",    "file": "ts_positions.json",        "trades": None,                    "optional": True},
    {"name": "Bull Flag",        "file": "bull_flag_positions.json", "trades": "bull_flag_state.json",  "optional": False},
    {"name": "End-of-Month",     "file": "eom_positions.json",       "trades": "eom_trades.json",       "optional": True},
]

STALE_HOURS = 72
ETFS = {"SPY", "QQQ", "DIA", "IWM", "MDY", "SMH", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB"}
MARKET_NAMES = {"stock": "Stocks", "etf": "ETFs", "crypto": "Crypto", "forex": "Forex", "index": "Indices"}
SKIP_STATUS = {"closed", "exited", "cancelled", "canceled", "stopped"}
PENDING_STATUS = {"pending", "armed", "working"}

# ════════════════════════════ TELEGRAM ════════════════════════════
def creds():
    tok = os.getenv("PORTFOLIO_TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("PORTFOLIO_TELEGRAM_CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")
    return tok, chat

def send_telegram(text: str, dry: bool = False) -> bool:
    tok, chat = creds()
    if dry or not tok or not chat:
        print(f"[{'dry-run' if dry else 'no telegram creds'}]\n{text}\n")
        return dry
    
    # Try up to 3 times if the connection drops
    for attempt in range(3):
        try:
            r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                              data={"chat_id": chat, "text": text[:4000]}, timeout=30)
            if r.status_code == 429:
                time.sleep(int(r.json().get("parameters", {}).get("retry_after", 5)) + 1)
                continue
            if not r.ok:
                print(f"[telegram error] {r.status_code} {r.text}")
                return False
            time.sleep(0.5) # Be polite to the Telegram API
            return True
        except Exception as exc:
            print(f"[telegram error attempt {attempt+1}] {exc}")
            time.sleep(5) # Wait 5 seconds before retrying
            
    return False
def split_message(text: str, limit: int = 3800) -> list[str]:
    out, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:
            if cur: out.append(cur.rstrip()); cur = ""
            out.append(line[:limit]); line = line[limit:]
        if len(cur) + len(line) + 1 > limit:
            out.append(cur.rstrip()); cur = ""
        cur += line + "\n"
    if cur.strip(): out.append(cur.rstrip())
    return out

# ════════════════════════════ LABELS ════════════════════════════
def market_of(sym: str, stored: str | None = None) -> str:
    if sym in ETFS: return "ETFs"
    if sym.endswith("-USD"): return "Crypto"
    if sym.startswith("^"): return "Indices"
    if sym.endswith("=X"): return "Forex"
    if stored and str(stored).strip().lower() in MARKET_NAMES:
        return MARKET_NAMES[str(stored).strip().lower()]
    return "Stocks"

def fp(sym: str, x: float | None) -> str:
    if x is None: return "n/a"
    m = market_of(sym)
    if m == "Forex": return f"{x:.3f}" if "JPY" in sym else f"{x:.5f}"
    if m == "Crypto": return f"${x:,.2f}" if x >= 10 else f"${x:.4f}"
    return f"{x:,.2f}" if m == "Indices" else f"${x:,.2f}"

# ════════════════════════════ DATA STRUCTURES ════════════════════════════
@dataclass
class Pos:
    system: str
    sym: str
    side: int
    entry: float
    stop: float | None = None
    target: float | None = None
    shares: float | None = None
    days: int | None = None
    market: str = "Stocks"
    price: float | None = None

@dataclass
class Trade:
    system: str
    sym: str
    pl_pct: float
    exit_date: str

@dataclass
class Report:
    positions: list[Pos] = field(default_factory=list)
    trades: list[Trade] = field(default_factory=list)
    pending: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    ages: dict[str, float] = field(default_factory=dict)

# ════════════════════════════ PARSING HELPERS ════════════════════════════
def num(x) -> float | None:
    try:
        v = float(x)
        return None if math.isnan(v) or math.isinf(v) else v
    except (TypeError, ValueError):
        return None

def first(rec: dict, keys: tuple[str, ...]):
    for k in keys:
        if k in rec and rec[k] is not None:
            return rec[k]
    return None

def parse_side(rec: dict, entry: float, stop: float | None) -> int:
    s = first(rec, ("side", "direction", "dir"))
    if isinstance(s, str):
        s = s.strip().lower()
        if s in ("long", "buy", "bull", "bullish", "l"): return 1
        if s in ("short", "sell", "bear", "bearish", "s"): return -1
    elif isinstance(s, (int, float)) and s != 0:
        return 1 if s > 0 else -1
    b = rec.get("bullish")
    if isinstance(b, bool): return 1 if b else -1
    if stop is not None and stop != entry: return 1 if stop < entry else -1
    return 1

def parse_days(rec: dict, today: date) -> int | None:
    d = num(first(rec, ("days_held", "days", "bars_held")))
    if d is not None: return int(d)
    ed = first(rec, ("entry_date", "entry_bar", "opened", "date"))
    try:
        e = date.fromisoformat(str(ed)[:10])
        return int(np.busday_count(e, today))
    except Exception:
        return None

# ════════════════════════════ LOADING ════════════════════════════
def load_json(path: Path) -> dict | list | None:
    try: return json.loads(path.read_text())
    except: return None

def read_source(src: dict, base: Path, rep: Report, today: date) -> None:
    name = src["name"]
    
    # 1. Read Open Positions
    path = base / src["file"]
    if path.exists():
        rep.ages[name] = (time.time() - path.stat().st_mtime) / 3600
        data = load_json(path)
        if data:
            # Handle different scanner formats
            items = data.get("positions", data) if isinstance(data, dict) else data
            if isinstance(items, dict):
                for sym, rec in items.items():
                    if not isinstance(rec, dict): continue
                    status = str(rec.get("status", "open")).strip().lower()
                    if status in SKIP_STATUS: continue
                    if status in PENDING_STATUS:
                        rep.pending[name] = rep.pending.get(name, 0) + 1
                        continue
                    entry = num(first(rec, ("entry", "entry_price", "price", "fill")))
                    if entry is None or entry <= 0: continue
                    stop = num(rec.get("stop"))
                    rep.positions.append(Pos(name, sym, parse_side(rec, entry, stop), entry, stop, 
                                             num(rec.get("target")), None, parse_days(rec, today), 
                                             market_of(sym, rec.get("market"))))
            elif isinstance(items, list):
                for rec in items:
                    sym = first(rec, ("sym", "symbol", "ticker"))
                    if not sym: continue
                    entry = num(first(rec, ("entry", "entry_price", "price", "fill")))
                    if entry is None or entry <= 0: continue
                    stop = num(rec.get("stop"))
                    rep.positions.append(Pos(name, str(sym), parse_side(rec, entry, stop), entry, stop,
                                             num(rec.get("target")), None, parse_days(rec, today),
                                             market_of(str(sym), rec.get("market"))))
    else:
        rep.notes.append(f"{name}: no {src['file']}")

    # 2. Read Closed Trades (The Scoreboard)
    t_path = base / src["trades"] if src["trades"] else None
    if t_path and t_path.exists():
        t_data = load_json(t_path)
        if t_data:
            # Some files are {"trades": [...]}, others are {"closed": [...]}
            t_list = t_data.get("trades", t_data.get("closed", [])) if isinstance(t_data, dict) else t_data
            if isinstance(t_list, list):
                for t in t_list:
                    if not isinstance(t, dict): continue
                    pl = num(first(t, ("pl_pct", "pl", "pl_percent")))
                    if pl is not None:
                        rep.trades.append(Trade(name, str(first(t, ("sym", "symbol", "ticker"))), pl, 
                                                str(first(t, ("exit_date", "date", "exit_bar")))))

# ════════════════════════════ PRICES ════════════════════════════
def fetch_prices(symbols: list[str]) -> dict[str, float]:
    import yfinance as yf
    out: dict[str, float] = {}
    if not symbols: return out
    
    for attempt in range(3):
        try:
            raw = yf.download(symbols, period="5d", interval="1d", group_by="ticker", 
                              auto_adjust=True, progress=False, threads=True)
            if raw is not None and not raw.empty:
                for s in symbols:
                    try:
                        sub = raw[s] if raw.columns.nlevels > 1 else raw
                        close = sub["Close"].dropna()
                        if len(close): out[s] = float(close.iloc[-1])
                    except Exception:
                        continue
                return out
        except Exception as exc:
            print(f"[price download error attempt {attempt+1}] {exc}")
            time.sleep(5)
            
    return out
# ════════════════════════════ REPORT BUILDING ════════════════════════════
def metrics(p: Pos) -> dict:
    m = {"pnl": None, "r": None, "stop_dist": None, "tgt_dist": None, "risk": None}
    if p.stop is not None: m["risk"] = abs(p.entry - p.stop) / p.entry * 100
    if p.price is None: return m
    m["pnl"] = p.side * (p.price / p.entry - 1) * 100
    if p.stop is not None:
        m["stop_dist"] = p.side * (p.price - p.stop) / p.price * 100
        if p.stop != p.entry: m["r"] = p.side * (p.price - p.entry) / abs(p.entry - p.stop)
    if p.target is not None: m["tgt_dist"] = p.side * (p.target - p.price) / p.price * 100
    return m

def line(p: Pos) -> str:
    m = metrics(p)
    s = f"{p.sym} {'L' if p.side > 0 else 'S'} {fp(p.sym, p.entry)}"
    if p.price is not None:
        s += f" → {fp(p.sym, p.price)} {m['pnl']:+.1f}%"
        if m["r"] is not None: s += f" ({m['r']:+.1f}R)"
    if p.stop is not None:
        s += f" | stop {fp(p.sym, p.stop)}"
        if m["stop_dist"] is not None:
            s += " ⚠️ THROUGH STOP" if m["stop_dist"] < 0 else f" ({m['stop_dist']:.1f}% away)"
    if p.days is not None: s += f" | {p.days}d"
    return s

def build_report(rep: Report, prices_ok: bool, stale_hours: float) -> str:
    pos = rep.positions
    now = datetime.now(timezone.utc).strftime("%a %d %b %H:%M UTC")
    
    txt = f"📊 PORTFOLIO UPDATE · {now}\n\n"
    
    # ── 1. OPEN POSITIONS ──
    if not pos:
        txt += "No open positions.\n"
    else:
        by_sys: dict[str, list[Pos]] = {}
        by_sym: dict[str, list[Pos]] = {}
        for p in pos:
            by_sys.setdefault(p.system, []).append(p)
            by_sym.setdefault(p.sym, []).append(p)
            
        longs = sum(1 for p in pos if p.side > 0)
        by_mkt: dict[str, int] = {}
        for p in pos: by_mkt[p.market] = by_mkt.get(p.market, 0) + 1
        
        txt += f"Open trades: {len(pos)} in {len(by_sym)} symbols\n"
        txt += f"Long {longs} / Short {len(pos) - longs}\n"
        txt += f"Markets: {', '.join(f'{k} {v}' for k, v in sorted(by_mkt.items()))}\n"
        
        if prices_ok:
            ms = [(p, metrics(p)) for p in pos if p.price is not None]
            if ms:
                avg = sum(m["pnl"] for _, m in ms) / len(ms)
                wins = sum(1 for _, m in ms if m["pnl"] > 0)
                txt += f"Open P&L: avg {avg:+.1f}% | {wins} up / {len(ms) - wins} down\n"

        overlaps = {s: ps for s, ps in by_sym.items() if len(ps) > 1}
        if overlaps:
            txt += "\n🔗 OVERLAP (same symbol in several systems)\n"
            for s, ps in sorted(overlaps.items(), key=lambda kv: -len(kv[1])):
                opposite = len({p.side for p in ps}) > 1
                txt += f"{s}: " + ", ".join(f"{p.system} {'L' if p.side > 0 else 'S'}" for p in ps) + \
                       (" ⚠️ OPPOSING SIDES" if opposite else "") + "\n"

        for sysname, ps in by_sys.items():
            txt += f"\n🤖 {sysname} ({len(ps)})\n"
            for p in sorted(ps, key=lambda q: q.sym):
                txt += "  " + line(p) + "\n"

    # ── 2. SYSTEM SCOREBOARD ──
    if rep.trades:
        txt += "\n🏆 SYSTEM SCOREBOARD (Closed Trades)\n"
        txt += "-" * 30 + "\n"
        
        stats = {}
        for t in rep.trades:
            if t.system not in stats:
                stats[t.system] = {"wins": 0, "losses": 0, "total_pl": 0.0, "count": 0}
            stats[t.system]["count"] += 1
            stats[t.system]["total_pl"] += t.pl_pct
            if t.pl_pct > 0:
                stats[t.system]["wins"] += 1
            else:
                stats[t.system]["losses"] += 1
                
        # Sort by total P&L
        ranked = sorted(stats.items(), key=lambda x: x[1]["total_pl"], reverse=True)
        
        for sysname, s in ranked:
            win_rate = (s["wins"] / s["count"]) * 100 if s["count"] > 0 else 0
            avg_pl = s["total_pl"] / s["count"] if s["count"] > 0 else 0
            txt += f"{sysname}:\n"
            txt += f"  {s['count']} trades | {win_rate:.1f}% win rate | Avg {avg_pl:+.2f}% | Total {s['total_pl']:+.2f}%\n"
    else:
        txt += "\n🏆 SYSTEM SCOREBOARD\n"
        txt += "No closed trades recorded yet.\n"

    # ── 3. WARNINGS ──
    stale = [f"{k} ({h:.0f}h)" for k, h in rep.ages.items() if h > stale_hours]
    if stale:
        txt += "\n🕒 STALE FILES: " + ", ".join(stale) + "\n"
    if rep.warnings:
        txt += "\n⚠️ DATA ISSUES\n" + "\n".join(f"  {w}" for w in rep.warnings[:5]) + "\n"
    if rep.notes:
        txt += "\nℹ️ " + "; ".join(rep.notes) + "\n"
        
    return txt.rstrip()

# ════════════════════════════ MAIN ════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(description="Master portfolio tracker")
    ap.add_argument("--dir", default=str(Path(__file__).parent))
    ap.add_argument("--no-prices", action="store_true")
    ap.add_argument("--stale-hours", type=float, default=STALE_HOURS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    base, today = Path(args.dir), datetime.now(timezone.utc).date()
    rep = Report()
    
    for src in SOURCES:
        try: read_source(src, base, rep, today)
        except Exception as exc: rep.warnings.append(f"{src['name']}: failed ({type(exc).__name__}: {exc})")

    prices_ok = False
    if rep.positions and not args.no_prices:
        syms = sorted({p.sym for p in rep.positions})
        try:
            px = fetch_prices(syms)
            for p in rep.positions: p.price = px.get(p.sym)
            prices_ok = bool(px)
        except Exception as exc:
            rep.warnings.append(f"price download failed: {exc}")

    text = build_report(rep, prices_ok, args.stale_hours)
    parts = split_message(text)
    ok = True
    for i, part in enumerate(parts, 1):
        ok &= send_telegram(part if len(parts) == 1 else f"({i}/{len(parts)})\n{part}", args.dry_run)
        
    print(f"Portfolio report: {len(rep.positions)} open trades, {len(rep.trades)} closed trades, {len(parts)} message(s).")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
