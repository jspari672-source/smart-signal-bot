import os, sys, json, time, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests

# ============================ SETTINGS ============================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN") or "9010444745:AAF3HBxhTNqaW-74Lk8Q-Z8gCyPvTCIYYHg"
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID") or "8614440597"

IST = ZoneInfo("Asia/Kolkata")
SCAN_SECONDS = 300          # Check every 5 minutes
MAX_HOLD_HOURS = 96         # 4 days max hold time
CAPITAL_INR = 10000         # Your spot swing capital (adjust as needed)
RISK_PER_TRADE_PCT = 2.0    # Max 2% risk per trade
MAX_OPEN_TRADES = 5
STATE_FILE = "spot_trades_state.json"

# Popular CoinDCX / CoinSwitch available liquid Spot coins (OKX / KuCoin USDT pairs)
COINS = [
    "BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "TRX",
    "AVAX", "LINK", "DOT", "LTC", "BCH", "UNI", "ATOM", "XLM",
    "ETC", "FIL", "NEAR", "APT", "ARB", "OP", "INJ", "SUI",
    "AAVE", "ALGO", "HBAR", "VET", "ICP", "SAND", "MANA", "GRT",
    "EGLD", "THETA"
]

# ============================ HELPERS ============================
def fmt_price(p):
    p = float(p)
    if p >= 100: return f"{p:.2f}"
    if p >= 1:   return f"{p:.4f}"
    return f"{p:.6f}"

def send_tg(msg):
    print("\n" + msg + "\n")
    if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                data={"chat_id": TELEGRAM_CHAT_ID, "text": msg},
                timeout=15
            )
            print("Telegram:", r.status_code)
        except Exception as e:
            print("Telegram error:", e)

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"open_trades": {}, "sent_alerts": []}

def save_state(state):
    # Keep last 200 alert keys only
    state["sent_alerts"] = state.get("sent_alerts", [])[-200:]
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

# ============================ EXCHANGE ============================
_ex = None
def get_exchange():
    global _ex
    if _ex is not None:
        return _ex
    import ccxt
    for name in ["okx", "kucoin", "gateio", "kraken", "coinbase"]:
        try:
            ex = getattr(ccxt, name)({"enableRateLimit": True})
            q = "USD" if name in ("kraken", "coinbase") else "USDT"
            ex.fetch_ohlcv(f"BTC/{q}", timeframe="1h", limit=10)
            _ex = ex
            print("Connected Exchange:", name)
            return _ex
        except Exception as e:
            print(name, "failed:", str(e)[:60])
    raise RuntimeError("No exchange reachable")

def fetch_df(coin, tf, limit=220):
    ex = get_exchange()
    q = "USD" if ex.id in ("kraken", "coinbase") else "USDT"
    ohlcv = ex.fetch_ohlcv(f"{coin}/{q}", timeframe=tf, limit=limit)
    df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df["ts"], unit="ms", utc=True).tz_convert(IST)
    return df.drop(columns="ts")

# ============================ INDICATORS ============================
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - pc).abs(),
        (df["low"] - pc).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def adx(df, n=14):
    up = df["high"].diff()
    dn = -df["low"].diff()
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
    ub = (hl2 + mult * a).values
    lb = (hl2 - mult * a).values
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

def add_ind(df):
    df = df.copy()
    df["ema20"] = ema(df["close"], 20)
    df["ema50"] = ema(df["close"], 50)
    df["ema200"] = ema(df["close"], 200)
    df["rsi"] = rsi(df["close"])
    df["atr"] = atr(df)
    df["adx"], df["pdi"], df["mdi"] = adx(df)
    df["st"] = supertrend(df)
    macd = ema(df["close"], 12) - ema(df["close"], 26)
    df["hist"] = macd - ema(macd, 9)
    df["vol_avg"] = df["volume"].rolling(20).mean()
    # Support & Resistance (last 40 closed candles)
    df["support"] = df["low"].rolling(40).min().shift(1)
    df["resistance"] = df["high"].rolling(40).max().shift(1)
    return df

# ============================ ANALYSIS (A-to-Z) ============================
def analyze_coin(coin):
    df_1d = add_ind(fetch_df(coin, "1d", 220)).iloc[:-1]
    df_4h = add_ind(fetch_df(coin, "4h", 220)).iloc[:-1]
    df_1h = add_ind(fetch_df(coin, "1h", 120)).iloc[:-1]
    if len(df_1d) < 60 or len(df_4h) < 60 or len(df_1h) < 60:
        return None

    r1d, r4h, r1h = df_1d.iloc[-1], df_4h.iloc[-1], df_1h.iloc[-1]
    price = float(r4h["close"])
    a4 = float(r4h["atr"])
    sup = float(r4h["support"])
    res = float(r4h["resistance"])

    # 8-Point Institutional Confluence Score
    checks = []
    checks.append(("1D Trend (EMA20>50)", r1d["ema20"] > r1d["ema50"]))
    checks.append(("4H Supertrend Bullish", r4h["st"] == 1))
    checks.append(("4H EMA Trend (Close>20>50)", (price > r4h["ema20"]) and (r4h["ema20"] > r4h["ema50"])))
    checks.append(("4H RSI Sweet Spot (48-68)", 48 <= r4h["rsi"] <= 68))
    checks.append(("4H MACD Rising", (r4h["hist"] > 0) and (r4h["hist"] > df_4h["hist"].iloc[-2])))
    checks.append(("4H ADX Strong Trend (>20)", (r4h["adx"] > 20) and (r4h["pdi"] > r4h["mdi"])))
    checks.append(("1H Momentum Confirm", (r1h["close"] > r1h["ema20"]) and (r1h["rsi"] >= 50)))
    checks.append(("4H Volume Support", r4h["volume"] >= 1.05 * r4h["vol_avg"]))

    score = sum(1 for _, ok in checks if ok)
    if score < 7:   # Strict 7/8 or 8/8 confirmation only
        return None

    # SL-Hunting Protection: Put SL below Support with 0.5 * ATR buffer
    sl_support = sup - (0.5 * a4)
    sl_atr = price - (1.8 * a4)
    sl = max(sl_support, sl_atr)
    risk = price - sl
    if risk <= 0 or (risk / price) > 0.08:  # Skip if SL > 8% (too risky for spot swing)
        return None

    # Target before Resistance so it hits before reversal
    res_dist = res - price
    if res_dist > 1.8 * risk:
        t2 = res - (0.25 * a4)             # Just below Resistance
        t1 = price + min(1.5 * risk, 0.55 * (t2 - price))
    else:
        # Resistance already very close -> wait for breakout, skip now
        return None

    rr = (t2 - price) / risk
    return {
        "coin": coin,
        "candle_time": str(df_4h.index[-1]),
        "score": score,
        "entry": price,
        "sl": sl,
        "t1": t1,
        "t2": t2,
        "support": sup,
        "resistance": res,
        "rsi_4h": float(r4h["rsi"]),
        "adx_4h": float(r4h["adx"]),
        "rr": rr,
        "sl_pct": (risk / price) * 100,
        "t1_pct": ((t1 - price) / price) * 100,
        "t2_pct": ((t2 - price) / price) * 100,
    }

# ============================ TRADE MONITOR ============================
def monitor_open_trades(state):
    open_t = state["open_trades"]
    for coin in list(open_t.keys()):
        tr = open_t[coin]
        try:
            df = fetch_df(coin, "1h", 5)
            cur = float(df["close"].iloc[-1])
            hi = float(df["high"].iloc[-1])
            lo = float(df["low"].iloc[-1])
        except Exception as e:
            print(f"Monitor error {coin}:", e)
            continue

        entry = tr["entry"]
        sl = tr["sl"]
        t1 = tr["t1"]
        t2 = tr["t2"]
        opened_at = dt.datetime.fromisoformat(tr["opened_at"])
        hours_open = (dt.datetime.now(IST) - opened_at).total_seconds() / 3600

        # 1. SL HIT
        if lo <= sl:
            pnl = ((sl - entry) / entry) * 100
            send_tg(
                f"🛑 SPOT SL HIT | {coin} | EXIT NOW\n"
                f"Entry: {fmt_price(entry)} | SL: {fmt_price(sl)}\n"
                f"Approx Change: {pnl:.2f}% | Held: {hours_open:.0f}h\n"
                f"Action: Coin sell karke bahar niklo."
            )
            del open_t[coin]
            save_state(state)
            continue

        # 2. TARGET 2 HIT (Final Exit)
        if hi >= t2:
            pnl = ((t2 - entry) / entry) * 100
            send_tg(
                f"🎯🔥 TARGET 2 HIT | {coin} | SELL FULL\n"
                f"Entry: {fmt_price(entry)} | Target 2: {fmt_price(t2)}\n"
                f"Profit: +{pnl:.2f}% | Held: {hours_open:.0f}h\n"
                f"Action: Baaki poora coin sell karke profit book karo!"
            )
            del open_t[coin]
            save_state(state)
            continue

        # 3. TARGET 1 HIT (Book 50%, Move SL to Entry)
        if (not tr.get("t1_hit")) and hi >= t1:
            pnl = ((t1 - entry) / entry) * 100
            tr["t1_hit"] = True
            tr["sl"] = entry   # Trail SL to breakeven
            send_tg(
                f"✅ TARGET 1 HIT | {coin} | SELL 50%\n"
                f"Entry: {fmt_price(entry)} | Target 1: {fmt_price(t1)}\n"
                f"Gain: +{pnl:.2f}% | Held: {hours_open:.0f}h\n"
                f"Action: Aadha (50%) coin sell karo aur SL ko Entry ({fmt_price(entry)}) par shift karo."
            )
            save_state(state)
            continue

        # 4. 4-DAY TIME EXIT
        if hours_open >= MAX_HOLD_HOURS:
            pnl = ((cur - entry) / entry) * 100
            send_tg(
                f"⏳ 4-DAY TIME EXIT | {coin}\n"
                f"Entry: {fmt_price(entry)} | Current: {fmt_price(cur)}\n"
                f"Change: {pnl:.2f}% | Held: {hours_open:.0f}h\n"
                f"Action: 4 din poore ho gaye (sideways). Trade close karke doosre setup ka wait karo."
            )
            del open_t[coin]
            save_state(state)

# ============================ MAIN LOOP ============================
def scan_once():
    state = load_state()
    monitor_open_trades(state)

    if len(state["open_trades"]) >= MAX_OPEN_TRADES:
        print(f"Max open trades ({MAX_OPEN_TRADES}) active. Monitoring only.")
        return

    for coin in COINS:
        if coin in state["open_trades"]:
            continue
        try:
            sig = analyze_coin(coin)
            if not sig:
                continue
            key = f"{coin}:{sig['candle_time']}"
            if key in state["sent_alerts"]:
                continue

            state["sent_alerts"].append(key)
            state["open_trades"][coin] = {
                "entry": sig["entry"],
                "sl": sig["sl"],
                "t1": sig["t1"],
                "t2": sig["t2"],
                "t1_hit": False,
                "opened_at": dt.datetime.now(IST).isoformat()
            }
            save_state(state)

            msg = (
                f"🟢 SPOT SWING BUY | {coin}/USDT\n"
                f"CoinDCX / CoinSwitch Spot | Hold: 1-4 Days\n"
                f"Score: {sig['score']}/8 | 4H ADX: {sig['adx_4h']:.0f} | 4H RSI: {sig['rsi_4h']:.0f}\n"
                f"━━━━━━━━━━━━━━━━\n"
                f"Entry: {fmt_price(sig['entry'])}\n"
                f"SL (Anti-Hunt): {fmt_price(sig['sl'])} (-{sig['sl_pct']:.2f}%)\n"
                f"Target 1 (50% book): {fmt_price(sig['t1'])} (+{sig['t1_pct']:.2f}%)\n"
                f"Target 2 (Full exit): {fmt_price(sig['t2'])} (+{sig['t2_pct']:.2f}%)\n"
                f"Risk:Reward: 1:{sig['rr']:.2f}\n"
                f"━━━━━━━━━━━━━━━━\n"
                f"Support: {fmt_price(sig['support'])} | Resistance: {fmt_price(sig['resistance'])}\n"
                f"Time: {dt.datetime.now(IST):%d-%b %H:%M} IST"
            )
            send_tg(msg)
        except Exception as e:
            print(f"{coin} skip:", str(e)[:60])

if __name__ == "__main__":
    send_tg("Spot Swing Bot Started (1-4 Days | Multi-TF + S/R + Live Target/SL Tracker).")
    while True:
        try:
            scan_once()
        except Exception as e:
            print("Scan error:", e)
        time.sleep(SCAN_SECONDS)
