#!/usr/bin/env python3
"""
Master Portfolio Tracker
========================
Reads all local position JSON files and sends a unified risk report.
"""

import json
import os
from pathlib import Path
import requests

# ════════════════════════════ CONFIG ════════════════════════════
POSITION_FILES = {
    "Double 7's": "d7_positions.json",
    "Cumulative RSI": "cumrsi_positions.json",
    "2prd RSI": "active_positions.json",
    "Elder Divergence": "div_positions.json",
    "Triple Screen": "ts_positions.json",
    "Bull Flag": "bull_flag_positions.json",
}

def creds() -> tuple[str | None, str | None]:
    tok = os.getenv("PORTFOLIO_TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("PORTFOLIO_TELEGRAM_CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")
    return tok, chat

def send_telegram(text: str) -> None:
    tok, chat = creds()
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

def market_of(sym: str) -> str:
    if sym in ["SPY", "QQQ", "DIA", "IWM", "SMH"]: return "ETFs"
    if sym.endswith("-USD"): return "Crypto"
    if sym.startswith("^"): return "Indices"
    return "Forex" if sym.endswith("=X") else "Stocks"

def fp(sym: str, x: float) -> str:
    m = market_of(sym)
    if m == "Forex": return f"{x:.3f}" if "JPY" in sym else f"{x:.5f}"
    if m == "Crypto": return f"${x:,.2f}" if x >= 10 else f"${x:.4f}"
    return f"{x:,.2f}" if m == "Indices" else f"${x:,.2f}"

def load_json(path: Path) -> dict:
    try: return json.loads(path.read_text())
    except: return {}

def main():
    open_trades = []
    
    for scanner_name, filename in POSITION_FILES.items():
        path = Path(__file__).parent / filename
        data = load_json(path)
        if not data: continue
        
        # Standardized extraction
        if scanner_name == "Double 7's":
            for sym, p in data.get("positions", {}).items():
                open_trades.append({"scanner": scanner_name, "sym": sym, "entry": p["entry_price"], "stop": None, "market": p["market"]})
                
        elif scanner_name == "Cumulative RSI":
            for sym, p in data.items():
                open_trades.append({"scanner": scanner_name, "sym": sym, "entry": p.get("entry_price"), "stop": None, "market": p.get("market", market_of(sym))})
                
        elif scanner_name in ["2prd RSI", "Elder Divergence", "Triple Screen", "Bull Flag"]:
            for sym, p in data.items():
                if p.get("status") == "pending": continue # Don't count pending orders
                entry = p.get("entry") or p.get("entry_price")
                stop = p.get("stop")
                if entry is None: continue
                
                open_trades.append({
                    "scanner": scanner_name, "sym": sym, "entry": entry, 
                    "stop": stop, "market": market_of(sym)
                })

    if not open_trades:
        send_telegram("📊 PORTFOLIO UPDATE\n\nYou have 0 open positions across all systems.")
        return

    by_scanner = {}
    by_market = {}
    for t in open_trades:
        by_scanner.setdefault(t["scanner"], []).append(t)
        by_market[t["market"]] = by_market.get(t["market"], 0) + 1

    msg = f"📊 PORTFOLIO UPDATE\n\n"
    msg += f"Total Open Trades: {len(open_trades)}\n"
    msg += f"Markets: " + ", ".join(f"{k} {v}" for k, v in by_market.items()) + "\n"
    msg += "-" * 30 + "\n\n"

    for scanner, trades in by_scanner.items():
        msg += f"🤖 {scanner} ({len(trades)})\n"
        for t in trades:
            sym, entry, stop = t["sym"], t["entry"], t["stop"]
            line = f"  {sym} @ {fp(sym, entry)}"
            if stop: 
                risk_pct = abs(entry - stop) / entry * 100
                line += f" | Stop {fp(sym, stop)} ({risk_pct:.1f}% risk)"
            msg += line + "\n"
        msg += "\n"

    send_telegram(msg)
    print("Portfolio summary sent.")

if __name__ == "__main__":
    main()
