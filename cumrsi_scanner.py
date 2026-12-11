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
