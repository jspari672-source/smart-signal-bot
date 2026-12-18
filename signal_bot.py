#!/usr/bin/env python3
"""
MULTI-MARKET SIGNAL BOT  (Index Options + Nifty50 Stocks + Crypto)
Strategy: Indicator Confluence (no SMC)

Indicators : Supertrend, EMA20/50, VWAP, RSI, MACD, ADX/DI, Volume, Donchian breakout
Signal     : score >= MIN_SCORE_RATIO of available checks, fresh cross only
Exits      : SL / Target in % or ATR  (1:3 ratio), Target1 + breakeven info
Output     : Telegram message (or console), CSV log
NOTE       : Signals only. No orders are placed. Paper trade first.

Install    : pip install yfinance ccxt pandas numpy requests
Run live   : python signal_bot.py
Backtest   : python signal_bot.py backtest
Telegram   : set env TELEGRAM_TOKEN and TELEGRAM_CHAT_ID
"""
import os, sys, time, csv, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests

# ============================ SETTINGS ============================
CONFIG = {
    "stocks": {"tf": "15m", "sl_pct": 2.0, "tp_pct": 6.0,  "mode": "pct"},
    "crypto": {"tf": "1h",  "sl_pct": 4.0, "tp_pct": 12.0, "mode": "pct"},
    "index":  {"tf": "15m", "sl_pct": 1.5, "tp_pct": 4.5,  "mode": "pct"},
}
# mode "atr": SL = ATR_SL_MULT * ATR, Target = 3 * SL distance
ATR_SL_MULT = 2.0
MIN_SCORE_RATIO = 0.75      # 0.75 = need ~75% of checks to agree
MIN_ADX = 20                # below this = sideways, skip
RISK_PER_TRADE_PCT = 1.0    # for position size suggestion
CAPITAL = 100000            # your capital, used only for qty suggestion
SCAN_SECONDS = 300
LOG_FILE = "signals_log.csv"

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "9010444745:AAF3HBxhTNqaW-74Lk8Q-Z8gCyPvTCIYYHg")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "8614440597")

IST = ZoneInfo("Asia/Kolkata")

INDICES = {   # name: (yfinance symbol, strike step)
    "NIFTY":     ("^NSEI",   50),
    "BANKNIFTY": ("^NSEBANK", 100),
    "SENSEX":    ("^BSESN",  100),
}
NIFTY50 = ["RELIANCE","TCS","HDFCBANK","ICICIBANK","INFY","BHARTIARTL","ITC","SBIN",
 "LT","KOTAKBANK","HINDUNILVR","AXISBANK","BAJFINANCE","MARUTI","SUNPHARMA","HCLTECH",
 "NTPC","ONGC","TATAMOTORS","M&M","ULTRACEMCO","POWERGRID","TITAN","ADANIENT",
 "ADANIPORTS","COALINDIA","ASIANPAINT","BAJAJFINSV","WIPRO","NESTLEIND","JSWSTEEL",
 "TATASTEEL","TECHM","GRASIM","INDUSINDBK","HINDALCO","CIPLA","DRREDDY","EICHERMOT",
 "BRITANNIA","APOLLOHOSP","HEROMOTOCO","BPCL","SBILIFE","HDFCLIFE","TATACONSUM",
 "DIVISLAB","BAJAJ-AUTO","LTIM","SHRIRAMFIN"]
CRYPTO = ["BTC","ETH","BNB","SOL","XRP","ADA","DOGE","TRX","AVAX","LINK","DOT","MATIC",
 "LTC","BCH","UNI","ATOM","XLM","ETC","FIL","NEAR","APT","ARB","OP","INJ","SUI",
 "AAVE","ALGO","HBAR","VET","ICP","RUNE","SAND","MANA","GRT","FTM","EGLD","THETA","TON"]

# ============================ INDICATORS ============================
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([df["high"]-df["low"], (df["high"]-pc).abs(), (df["low"]-pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def adx(df, n=14):
    up = df["high"].diff(); dn = -df["low"].diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    pdi = 100 * pd.Series(plus, index=df.index).ewm(alpha=1/n, adjust=False).mean() / a
    mdi = 100 * pd.Series(minus, index=df.index).ewm(alpha=1/n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1/n, adjust=False).mean(), pdi, mdi

def supertrend(df, n=10, mult=3.0):
    a = atr(df, n)
    hl2 = (df["high"] + df["low"]) / 2
    ub = (hl2 + mult * a).values; lb = (hl2 - mult * a).values
    close = df["close"].values
    fub, flb = ub.copy(), lb.copy()
    direction = np.ones(len(df))
    for i in range(1, len(df)):
        fub[i] = ub[i] if (ub[i] < fub[i-1] or close[i-1] > fub[i-1]) else fub[i-1]
        flb[i] = lb[i] if (lb[i] > flb[i-1] or close[i-1] < flb[i-1]) else flb[i-1]
        if direction[i-1] == 1:
            direction[i] = -1 if close[i] < flb[i] else 1
        else:
            direction[i] = 1 if close[i] > fub[i] else -1
    return pd.Series(direction, index=df.index)

def vwap(df, daily_reset=True):
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv = tp * df["volume"]
    if daily_reset:
        day = df.index.date
        return pv.groupby(day).cumsum() / df["volume"].groupby(day).cumsum().replace(0, np.nan)
    return pv.cumsum() / df["volume"].cumsum().replace(0, np.nan)

def add_indicators(df):
    df = df.copy()
    df["ema20"], df["ema50"] = ema(df["close"], 20), ema(df["close"], 50)
    df["rsi"] = rsi(df["close"])
    df["atr"] = atr(df)
    df["adx"], df["pdi"], df["mdi"] = adx(df)
    df["st"] = supertrend(df)
    macd = ema(df["close"], 12) - ema(df["close"], 26)
    df["hist"] = macd - ema(macd, 9)
    has_vol = df["volume"].sum() > 0
    df["has_vol"] = has_vol
    if has_vol:
        df["vwap"] = vwap(df)
        df["vol_ok"] = df["volume"] > 1.2 * df["volume"].rolling(20).mean()
    df["dc_hi"] = df["high"].rolling(20).max().shift(1)
    df["dc_lo"] = df["low"].rolling(20).min().shift(1)
    return df

# ============================ SIGNAL LOGIC ============================
def score_frame(df):
    """Returns df with long_score, short_score, n_checks, long_sig, short_sig, breakout."""
    df = add_indicators(df)
    L, S = [], []
    L.append(df["st"] == 1);                         S.append(df["st"] == -1)
    L.append((df["ema20"] > df["ema50"]) & (df["close"] > df["ema20"]))
    S.append((df["ema20"] < df["ema50"]) & (df["close"] < df["ema20"]))
    L.append(df["rsi"].between(50, 72));             S.append(df["rsi"].between(28, 50))
    L.append((df["hist"] > 0) & (df["hist"] > df["hist"].shift()))
    S.append((df["hist"] < 0) & (df["hist"] < df["hist"].shift()))
    L.append((df["adx"] > MIN_ADX) & (df["pdi"] > df["mdi"]))
    S.append((df["adx"] > MIN_ADX) & (df["mdi"] > df["pdi"]))
    if df["has_vol"].iloc[-1]:
        L.append(df["close"] > df["vwap"]);          S.append(df["close"] < df["vwap"])
        L.append(df["vol_ok"]);                      S.append(df["vol_ok"])
    n = len(L)
    df["n_checks"] = n
    df["long_score"] = sum(x.astype(int) for x in L)
    df["short_score"] = sum(x.astype(int) for x in S)
    need = int(np.ceil(MIN_SCORE_RATIO * n))
    df["need"] = need
    adx_ok = df["adx"] > MIN_ADX
    lg = (df["long_score"] >= need) & adx_ok
    sh = (df["short_score"] >= need) & adx_ok
    df["long_sig"] = lg & ~lg.shift(1, fill_value=False)    # fresh signal only
    df["short_sig"] = sh & ~sh.shift(1, fill_value=False)
    df["brk_up"] = df["close"] > df["dc_hi"]
    df["brk_dn"] = df["close"] < df["dc_lo"]
    return df

def levels(side, price, atr_val, cfg):
    if cfg["mode"] == "atr":
        sl_d = ATR_SL_MULT * atr_val
    else:
        sl_d = price * cfg["sl_pct"] / 100
    tp_d = sl_d * 3 if cfg["mode"] == "atr" else price * cfg["tp_pct"] / 100
    if side == "BUY":
        return price - sl_d, price + tp_d, price + 1.5 * sl_d, sl_d
    return price + sl_d, price - tp_d, price - 1.5 * sl_d, sl_d

def pick_option(side, spot, step, row):
    atm = round(spot / step) * step
    strong = row["adx"] >= 25
    if row["brk_up"] or row["brk_dn"]:
        kind, strike = "OTM", atm + step if side == "BUY" else atm - step
    elif strong:
        kind, strike = "ATM", atm
    else:
        kind, strike = "ITM", atm - step if side == "BUY" else atm + step
    return ("CE" if side == "BUY" else "PE"), kind, int(strike)

# ============================ DATA ============================
def get_yf(symbol, tf):
    import yfinance as yf
    period = "30d" if tf in ("5m", "15m") else "60d"
    d = yf.download(symbol, period=period, interval=tf, progress=False, auto_adjust=False)
    if d is None or d.empty: return None
    if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
    d = d.rename(columns=str.lower)[["open","high","low","close","volume"]].dropna()
    d.index = d.index.tz_convert(IST) if d.index.tz else d.index.tz_localize("UTC").tz_convert(IST)
    return d

_ex = None
def get_crypto(coin, tf, limit=300):
    global _ex
    import ccxt
    if _ex is None:
        for name in ["okx", "kucoin", "gateio", "kraken", "coinbase"]:
            try:
                ex = getattr(ccxt, name)({"enableRateLimit": True})
                q = "USD" if name in ("kraken", "coinbase") else "USDT"
                ex.fetch_ohlcv(f"BTC/{q}", timeframe=tf, limit=10)
                _ex = ex
                print("Crypto exchange:", name)
                break
            except Exception as e:
                print(name, "failed:", str(e)[:80])
        if _ex is None:
            raise RuntimeError("No crypto exchange reachable")
    quote = "USD" if _ex.id in ("kraken", "coinbase") else "USDT"
    o = _ex.fetch_ohlcv(f"{coin}/{quote}", timeframe=tf, limit=limit)
    d = pd.DataFrame(o, columns=["ts","open","high","low","close","volume"])
    d.index = pd.to_datetime(d["ts"], unit="ms", utc=True)
    return d.drop(columns="ts")

# ============================ ALERTS ============================
def send(msg):
    print("\n" + msg + "\n")
    if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
        try:
            requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                          data={"chat_id": TELEGRAM_CHAT_ID, "text": msg}, timeout=15)
        except Exception as e:
            print("Telegram error:", e)

def log(row):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["time","market","symbol","side","entry","sl","target","score"])
        w.writerow(row)

def qty_suggestion(entry, sl_dist):
    risk_amt = CAPITAL * RISK_PER_TRADE_PCT / 100
    return max(int(risk_amt / sl_dist), 0) if sl_dist > 0 else 0

# ============================ SCAN ============================
def check(df, market, name, cfg, extra=None):
    d = score_frame(df.iloc[:-1])          # drop running candle, use closed ones only
    if len(d) < 60: return
    r = d.iloc[-1]
    side = "BUY" if r["long_sig"] else "SELL" if r["short_sig"] else None
    if not side: return
    price = float(r["close"])
    sl, tp, t1, sl_d = levels(side, price, float(r["atr"]), cfg)
    sc = int(r["long_score"] if side == "BUY" else r["short_score"])
    lines = [f"{'🟢' if side=='BUY' else '🔴'} {market.upper()} | {name} | {side}",
             f"TF: {cfg['tf']}   Score: {sc}/{int(r['n_checks'])}   ADX: {r['adx']:.0f}   RSI: {r['rsi']:.0f}",
             f"Entry: {price:.2f}",
             f"SL: {sl:.2f}",
             f"Target 1 (1:1.5): {t1:.2f}  -> half book, SL to entry",
             f"Target 2 (final): {tp:.2f}"]
    if market == "index":
        opt, kind, strike = pick_option(side, price, extra, r)
        lines.append(f"Option: {name} {strike} {opt} ({kind}) - current weekly expiry")
        lines.append("Exit on underlying SL/Target above, or premium SL 30% / Target 90%")
    else:
        lines.append(f"Qty (1% risk of {CAPITAL}): {qty_suggestion(price, sl_d)}")
    lines.append(f"Time: {dt.datetime.now(IST):%d-%b %H:%M} IST")
    lines.append("Paper trade first. Not financial advice.")
    send("\n".join(lines))
    log([dt.datetime.now(IST).isoformat(), market, name, side, price, sl, tp, sc])

def india_open():
    n = dt.datetime.now(IST)
    return n.weekday() < 5 and dt.time(9, 20) <= n.time() <= dt.time(15, 30)

def scan_once():
    if india_open():
        for name, (sym, step) in INDICES.items():
            try:
                df = get_yf(sym, CONFIG["index"]["tf"])
                if df is not None: check(df, "index", name, CONFIG["index"], step)
            except Exception as e: print(name, "error:", e)
        for s in NIFTY50:
            try:
                df = get_yf(s + ".NS", CONFIG["stocks"]["tf"])
                if df is not None: check(df, "stocks", s, CONFIG["stocks"])
            except Exception as e: print(s, "error:", e)
    for c in CRYPTO:
        try:
            check(get_crypto(c, CONFIG["crypto"]["tf"]), "crypto", c, CONFIG["crypto"])
        except Exception as e: print(c, "error:", e)

# ============================ BACKTEST ============================
def backtest_df(df, cfg):
    d = score_frame(df)
    trades, pos = [], None
    for i in range(60, len(d) - 1):
        r, nxt = d.iloc[i], d.iloc[i + 1]
        if pos:
            hi, lo = nxt["high"], nxt["low"]
            if pos["side"] == "BUY":
                if lo <= pos["sl"]: trades.append(-pos["risk"]); pos = None
                elif hi >= pos["tp"]: trades.append(pos["risk"] * 3 if cfg["mode"]=="atr" else abs(pos["tp"]-pos["e"])/pos["e"]*100); pos = None
            else:
                if hi >= pos["sl"]: trades.append(-pos["risk"]); pos = None
                elif lo <= pos["tp"]: trades.append(pos["risk"] * 3 if cfg["mode"]=="atr" else abs(pos["tp"]-pos["e"])/pos["e"]*100); pos = None
            continue
        side = "BUY" if r["long_sig"] else "SELL" if r["short_sig"] else None
        if side:
            e = nxt["open"]
            sl, tp, _, sl_d = levels(side, e, r["atr"], cfg)
            pos = {"side": side, "e": e, "sl": sl, "tp": tp,
                   "risk": sl_d / e * 100}      # risk in % of price
    return trades

def run_backtest():
    print("Backtest (last ~30-60 days, results in % of price per trade)")
    sets = [("index", n, lambda s=s: get_yf(s[0], CONFIG["index"]["tf"])) for n, s in INDICES.items()]
    sets += [("stocks", s, lambda s=s: get_yf(s + ".NS", CONFIG["stocks"]["tf"])) for s in NIFTY50[:10]]
    sets += [("crypto", c, lambda c=c: get_crypto(c, CONFIG["crypto"]["tf"], 1000)) for c in CRYPTO[:10]]
    for market, name, fn in sets:
        try:
            t = backtest_df(fn(), CONFIG[market])
            if not t: print(f"{market:6} {name:10} no trades"); continue
            wins = sum(1 for x in t if x > 0)
            print(f"{market:6} {name:10} trades={len(t):3} win%={wins/len(t)*100:5.1f} net%={sum(t):7.2f}")
        except Exception as e:
            print(name, "error:", e)

# ============================ MAIN ============================
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "backtest":
        run_backtest()
    else:
        send("Bot started. Scanning Index Options, Nifty50 stocks, Crypto.")
        while True:
            try: scan_once()
            except Exception as e: print("scan error:", e)
            time.sleep(SCAN_SECONDS)
