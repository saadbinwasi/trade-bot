"""
Strategy Comparison Tool
========================
Chalao:  python bot/compare.py

Kya karta hai:
  1. 5 coins ka pichle 180 din ka data Binance se lata hai (15m candles)
  2. Usse 1h aur 4h candles bhi bana leta hai
  3. 36 alag settings ka backtest chalata hai
  4. Data ko do hisson mein baant'ta hai:
       TRAIN = pehle 120 din (yahan best setting chuni jati hai)
       TEST  = aakhri 60 din (yahan check hota hai ke setting sach mein kaam karti hai)
     Agar koi setting TRAIN mein achi aur TEST mein buri ho, to woh "ratta" thi, asli nahi.

NOTE: Purana result future ki guarantee nahi hai.
"""

import itertools

import numpy as np
import pandas as pd

from trading_bot import COINS, FEE, Binance, fetch_candles

DAYS = 180
TEST_DAYS = 60
START = 100.0

TIMEFRAMES = ["15m", "1h", "4h"]
MA_PAIRS = [(9, 21), (20, 50)]
TREND = [False, True]                 # EMA 200 trend filter
EXITS = [(0.02, 0.04), (0.03, 0.06), (0.05, 0.10)]  # (stop-loss, take-profit)


def load_data():
    api = Binance()
    data = {}
    for sym in COINS:
        print(f"  {sym} ka {DAYS} din ka data aa raha hai...")
        df = fetch_candles(api, sym, DAYS * 96, "15m").set_index("time")
        data[sym] = {"15m": df["close"]}
        for tf, rule in (("1h", "1h"), ("4h", "4h")):
            data[sym][tf] = df["close"].resample(rule, label="left", closed="left").last().dropna()
    return data


def signals(close, fast, slow, trend):
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    above = (f > s).to_numpy()
    prev = np.roll(above, 1)
    prev[0] = above[0]
    sig = np.zeros(len(close), dtype=int)
    sig[above & ~prev] = 1
    sig[~above & prev] = -1
    sig[s.isna().to_numpy()] = 0
    if trend:
        ema = close.ewm(span=200, adjust=False).mean().to_numpy()
        sig[(sig == 1) & (close.to_numpy() < ema)] = 0
    return sig


def simulate(prices, sig, sl, tp):
    """Ek coin, ek setting. Return: (aakhri value, trades, jeete)."""
    usdt, coin, entry, entry_usdt = START, 0.0, None, None
    trades = wins = 0
    for p, s in zip(prices, sig):
        sell = coin > 0 and (p <= entry * (1 - sl) or p >= entry * (1 + tp) or s == -1)
        if sell:
            usdt = coin * p * (1 - FEE)
            trades += 1
            wins += usdt > entry_usdt
            coin = 0.0
        elif s == 1 and coin == 0:
            entry, entry_usdt = p, usdt
            coin = usdt * (1 - FEE) / p
            usdt = 0.0
    return usdt + coin * prices[-1], trades, wins


def run(data):
    rows = []
    cut = None
    for tf, (fast, slow), trend, (sl, tp) in itertools.product(TIMEFRAMES, MA_PAIRS, TREND, EXITS):
        res = {"train": [0.0, 0, 0], "test": [0.0, 0, 0]}
        for sym in COINS:
            close = data[sym][tf]
            cut = close.index[-1] - pd.Timedelta(days=TEST_DAYS)
            sig = signals(close, fast, slow, trend)
            train = close.index < cut
            for part, mask in (("train", train), ("test", ~train)):
                v, t, w = simulate(close.to_numpy()[mask], sig[mask], sl, tp)
                res[part][0] += v
                res[part][1] += t
                res[part][2] += w
        total = START * len(COINS)
        rows.append({
            "Timeframe": tf, "MA": f"{fast}/{slow}", "Trend": "ON" if trend else "off",
            "SL/TP": f"{sl * 100:.0f}/{tp * 100:.0f}%",
            "Train %": (res["train"][0] / total - 1) * 100,
            "Test %": (res["test"][0] / total - 1) * 100,
            "Trades/din": (res["train"][1] + res["test"][1]) / DAYS,
            "Win %": (res["train"][2] + res["test"][2]) / max(1, res["train"][1] + res["test"][1]) * 100,
        })
    return pd.DataFrame(rows), cut


def hold_baseline(data, cut):
    out = {}
    for part in ("train", "test"):
        r = []
        for sym in COINS:
            c = data[sym]["1h"]
            c = c[c.index < cut] if part == "train" else c[c.index >= cut]
            r.append(c.iloc[-1] / c.iloc[0] - 1)
        out[part] = np.mean(r) * 100
    return out


def main():
    print(f"\nData load ho raha hai ({len(COINS)} coins, {DAYS} din)...")
    data = load_data()
    print(f"{len(TIMEFRAMES) * len(MA_PAIRS) * len(TREND) * len(EXITS)} settings test ho rahi hain...\n")
    df, cut = run(data)
    hold = hold_baseline(data, cut)

    # Best setting TRAIN se chuno, phir TEST mein dekho
    df = df.sort_values("Train %", ascending=False).reset_index(drop=True)
    df.index += 1
    pd.set_option("display.width", 140)
    fmt = {"Train %": "{:+.2f}".format, "Test %": "{:+.2f}".format,
           "Trades/din": "{:.1f}".format, "Win %": "{:.0f}".format}
    print(f"TRAIN = pehle {DAYS - TEST_DAYS} din  |  TEST = aakhri {TEST_DAYS} din (cut: {cut:%Y-%m-%d})")
    print("Settings TRAIN result ke hisaab se sorted hain (upar = behtar)\n")
    print(df.to_string(formatters=fmt))
    print(f"\nSirf coins hold karte to:  Train {hold['train']:+.2f}%  |  Test {hold['test']:+.2f}%")

    best = df.iloc[0]
    print("\n================ NATIJA ================")
    print(f"TRAIN ki best setting: {best['Timeframe']}, MA {best['MA']}, Trend {best['Trend']}, SL/TP {best['SL/TP']}")
    print(f"  Train: {best['Train %']:+.2f}%   Test: {best['Test %']:+.2f}%   (Hold test: {hold['test']:+.2f}%)")
    if best["Test %"] > 0 and best["Test %"] > hold["test"]:
        print("  ✅ Test mein bhi profit aur hold se behtar. Paper mein try karne layak hai.")
    elif abs(best["Test %"]) < 0.005:
        print("  ⏸️  Test mein koi trade hi nahi hua (paisa safe raha). Abhi faisla nahi ho sakta.")
    elif best["Test %"] > hold["test"]:
        print("  ⚠️  Test mein hold se behtar, lekin phir bhi loss. Market gira hua tha, aur dekhna hoga.")
    else:
        print("  ❌ Test mein fail. Yeh setting sirf purane data pe achi thi (ratta). Real mein mat lagao.")
    print("\nbot/trading_bot.py ke CONFIG mein yeh badlo (sirf agar TEST bhi acha ho):")
    fast, slow = best["MA"].split("/")
    sl, tp = best["SL/TP"].rstrip("%").split("/")
    print(f'  TIMEFRAME = "{best["Timeframe"]}"\n  FAST_MA = {fast}\n  SLOW_MA = {slow}')
    print(f"  TREND_FILTER = {best['Trend'] == 'ON'}\n  STOP_LOSS = {int(sl) / 100}\n  TAKE_PROFIT = {int(tp) / 100}")
    print("========================================")


if __name__ == "__main__":
    main()
