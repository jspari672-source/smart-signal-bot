import os, sys, json, time, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests

# ============================ SETTINGS ============================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN") or "9010444745:AAF3HBxhTNqaW-74Lk8Q-Z8gCyPvTCIYYHg"
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID") or "8614440597"

IST = ZoneInfo("Asia/Kolkata")
SCAN_SECONDS = 300          # Har 5 minute mein scan
MAX_HOLD_HOURS = 48         # 1-2 din swing hold time
MAX_OPEN_TRADES = 10        # Roz 5-10 quality trades allow
MIN_SCORE = 7               # 10 mein se kam se kam 7 checks pass
STATE_FILE = "spot_trades_state.json"

# 55+ Popular CoinDCX / CoinSwitch Liquid Spot Coins (OKX / KuCoin USDT pairs)
COINS = [
    "BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "TRX",
    "AVAX", "LINK", "DOT", "LTC", "BCH", "UNI", "ATOM", "XLM",
    "ETC", "FIL", "NEAR", "APT", "ARB", "OP", "INJ", "SUI",
    "AAVE", "ALGO", "HBAR", "ICP", "SAND", "MANA", "GRT", "EGLD",
    "THETA", "PEPE", "SHIB", "BONK", "WIF", "FET", "RENDER", "SEI",
    "TIA", "TON", "JUP", "ONDO", "CRV", "LDO", "PENDLE", "STX",
    "IMX", "GALA", "CHZ", "RUNE", "COMP", "ZEC", "SUSHI", "ENJ"
]

# ============================ HELPERS ============================
def fmt_price(p):
    p = float(p)
    if p >= 100: return f"{p:.2f}"
    if p >= 1:   return f"{p:.4f}"
    if p >= 0.01: return f"{p:.5f}"
    return f"{p:.8f}"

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
    state["sent_alerts"] = state.get("sent_alerts", [])[-300:]
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

# ============================ EXCHANGE ============================
_ex = None
_markets = set()

def get_exchange():
    global _ex, _markets
    if _ex is not None:
        return _ex
    import ccxt
    for name in ["okx", "kucoin", "gateio", "kraken", "coinbase"]:
        try:
            ex = getattr(ccxt, name)({"enableRateLimit": True})
            ex.load_markets()
            q = "USD" if name in ("kraken", "coinbase") else "USDT"
            ex.fetch_ohlcv(f"BTC/{q}", timeframe="1h", limit=10)
            _ex = ex
            _markets = set(ex.markets.keys())
            print("Connected Exchange:", name, "| Markets:", len(_markets))
            return _ex
        except Exception as e:
            print(name, "failed:", str(e)[:60])
    raise RuntimeError("No exchange reachable")

def fetch_df(coin, tf, limit=200):
    ex = get_exchange()
    q = "USD" if ex.id in ("kraken", "coinbase") else "USDT"
    symbol = f"{coin}/{q}"
    if _markets and symbol not in _markets:
        return None
    ohlcv = ex.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
    if not ohlcv:
        return None
    df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
    # FIXED: Proper DatetimeIndex conversion for pandas
    df.index = pd.DatetimeIndex(pd.to_datetime(df["ts"], unit="ms", utc=True)).tz_convert(IST)
    return df.drop(columns="ts")

# ============================ INDICATORS ============================
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()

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

def vwap(df):
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv = tp * df["volume"]
    day = df.index.date
    return pv.groupby(day).cumsum() / df["volume"].groupby(day).cumsum().replace(0, np.nan)

def add_ind(df):
    df = df.copy()
    df["ema20"] = ema(df["close"], 20)
    df["ema50"] = ema(df["close"], 50)
    df["rsi"] = rsi(df["close"])
    df["atr"] = atr(df)
    df["adx"], df["pdi"], df["mdi"] = adx(df)
    df["st"] = supertrend(df)
    macd = ema(df["close"], 12) - ema(df["close"], 26)
    df["hist"] = macd - ema(macd, 9)
    df["vwap"] = vwap(df)
    df["vol_avg"] = df["volume"].rolling(20).mean()
    # Support & Resistance (last 36 closed candles)
    df["support"] = df["low"].rolling(36).min().shift(1)
    df["resistance"] = df["high"].rolling(36).max().shift(1)
    return df

# ============================ 10-POINT ANALYSIS ============================
def analyze_coin(coin):
    raw_4h = fetch_df(coin, "4h", 150)
    raw_1h = fetch_df(coin, "1h", 150)
    raw_15m = fetch_df(coin, "15m", 100)
    if raw_4h is None or raw_1h is None or raw_15m is None:
        return None

    df_4h = add_ind(raw_4h).iloc[:-1]
    df_1h = add_ind(raw_1h).iloc[:-1]
    df_15m = add_ind(raw_15m).iloc[:-1]
    if len(df_4h) < 55 or len(df_1h) < 55 or len(df_15m) < 40:
        return None

    r4, r1, r15 = df_4h.iloc[-1], df_1h.iloc[-1], df_15m.iloc[-1]
    price = float(r1["close"])
    a1 = float(r1["atr"])
    sup = float(r1["support"])
    res = float(r1["resistance"])

    # 10-Point Institutional Swing Confluence (1-2 Days)
    checks = [
        ("4H Trend (EMA20>50)", r4["ema20"] > r4["ema50"]),
        ("4H RSI Bullish (>48)", r4["rsi"] >= 48),
        ("1H Supertrend Bullish", r1["st"] == 1),
        ("1H EMA Stack (Price>20>50)", (price > r1["ema20"]) and (r1["ema20"] > r1["ema50"])),
        ("1H RSI Sweet Spot (45-68)", 45 <= r1["rsi"] <= 68),
        ("1H MACD Rising", (r1["hist"] > 0) and (r1["hist"] > df_1h["hist"].iloc[-2])),
        ("1H ADX Trend (>18)", (r1["adx"] > 18) and (r1["pdi"] > r1["mdi"])),
        ("1H Price > VWAP", price > r1["vwap"]),
        ("15m Entry Trigger", (r15["close"] > r15["ema20"]) and (r15["rsi"] >= 50)),
        ("1H Volume Support", r1["volume"] >= 1.05 * r1["vol_avg"]),
    ]

    score = sum(1 for _, ok in checks if ok)
    if score < MIN_SCORE:
        return None

    # Anti-SL Hunting: SL below recent support with ATR buffer (capped at 6% max risk)
    sl_support = sup - (0.4 * a1)
    sl_atr = price - (2.0 * a1)
    sl = max(sl_support, sl_atr)
    risk = price - sl
    if risk <= 0 or (risk / price) > 0.06:
        return None

    # Targets tuned for 1-2 days hit rate
    t1 = price + (1.5 * risk)
    t2 = price + (2.8 * risk)
    if res > price and (res - 0.25 * a1) > t1:
        t2 = min(t2, res - (0.25 * a1))

    rr = (t2 - price) / risk
    return {
        "coin": coin,
        "candle_time": str(df_1h.index[-1]),
        "score": score,
        "entry": price,
        "sl": sl,
        "t1": t1,
        "t2": t2,
        "support": sup,
        "resistance": res,
        "rsi_1h": float(r1["rsi"]),
        "adx_1h": float(r1["adx"]),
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
            df = fetch_df(coin, "15m", 5)
            if df is None or df.empty:
                continue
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
                f"🛑 SPOT SL HIT | {coin}/USDT | EXIT\n"
                f"Entry: {fmt_price(entry)} | SL: {fmt_price(sl)}\n"
                f"Change: {pnl:.2f}% | Held: {hours_open:.1f}h\n"
                f"Action: Coin sell karke bahar niklo."
            )
            del open_t[coin]
            save_state(state)
            continue

        # 2. TARGET 2 HIT
        if hi >= t2:
            pnl = ((t2 - entry) / entry) * 100
            send_tg(
                f"🎯🔥 TARGET 2 HIT | {coin}/USDT | FULL BOOK\n"
                f"Entry: {fmt_price(entry)} | Target 2: {fmt_price(t2)}\n"
                f"Profit: +{pnl:.2f}% | Held: {hours_open:.1f}h\n"
                f"Action: Poora coin sell karke profit book karo!"
            )
            del open_t[coin]
            save_state(state)
            continue

        # 3. TARGET 1 HIT (Book 50%, SL to Entry)
        if (not tr.get("t1_hit")) and hi >= t1:
            pnl = ((t1 - entry) / entry) * 100
            tr["t1_hit"] = True
            tr["sl"] = entry
            send_tg(
                f"✅ TARGET 1 HIT | {coin}/USDT | SELL 50%\n"
                f"Entry: {fmt_price(entry)} | Target 1: {fmt_price(t1)}\n"
                f"Gain: +{pnl:.2f}% | Held: {hours_open:.1f}h\n"
                f"Action: 50% sell karo aur SL ko Entry ({fmt_price(entry)}) par shift karo."
            )
            save_state(state)
            continue

        # 4. 2-DAY TIME EXIT
        if hours_open >= MAX_HOLD_HOURS:
            pnl = ((cur - entry) / entry) * 100
            send_tg(
                f"⏳ 2-DAY TIME EXIT | {coin}/USDT\n"
                f"Entry: {fmt_price(entry)} | Current: {fmt_price(cur)}\n"
                f"Change: {pnl:.2f}% | Held: {hours_open:.1f}h\n"
                f"Action: 48 ghante poore ho gaye. Trade review karke close kar sakte ho."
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

    found = 0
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

            found += 1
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
                f"🟢 SPOT SWING PRO | {coin}/USDT\n"
                f"CoinDCX / CoinSwitch | Hold: 1-2 Days\n"
                f"Score: {sig['score']}/10 | 1H ADX: {sig['adx_1h']:.0f} | 1H RSI: {sig['rsi_1h']:.0f}\n"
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
            if len(state["open_trades"]) >= MAX_OPEN_TRADES:
                break
        except Exception as e:
            print(f"{coin} skip:", str(e)[:60])
    print(f"Scan complete | Signals sent: {found} | Open trades: {len(state['open_trades'])}")

if __name__ == "__main__":
    send_tg("Spot Swing PRO Bot Started (55+ Coins | 10-Point Multi-TF | 1-2 Days Target Tracker).")
    while True:
        try:
            scan_once()
        except Exception as e:
            print("Scan error:", e)
        time.sleep(SCAN_SECONDS)
