"""
Scalp lab: kya chhote chhote (din ke) moves pakadna faida deta hai?
Har coin ko $100, poora $100 har trade mein (seedha hisaab). Fees 0.1% har buy aur sell pe.
Data ka pehla 2/3 TRAIN, aakhri 1/3 TEST. Sirf log mein result, bot ki setting nahi badalti.
"""
import numpy as np
import pandas as pd

import trading_bot as spot

FEE = 0.001
DAYS = 90


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def prep(df):
    df = df.copy()
    c = df["close"]
    df["fast"], df["slow"] = c.rolling(9).mean(), c.rolling(21).mean()
    df["trend"] = c.ewm(span=200, adjust=False).mean()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - c.shift()).abs(), (df["low"] - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["rsi"] = rsi(c)
    up = (df["fast"] > df["slow"]) & (df["fast"].shift() <= df["slow"].shift())
    df["cross_up"] = up
    df["cross_down"] = (df["fast"] < df["slow"]) & (df["fast"].shift() >= df["slow"].shift())
    return df


# Har strategy: entry(row, df, i) -> (tp, sl) ya None; exit_extra(row) -> True to bechna
def momentum(per_day):
    def entry(df, i):
        if i < per_day: return None
        if df["close"].iat[i] / df["close"].iat[i - per_day] > 1.02:
            p = df["close"].iat[i]; return p * 1.01, p * 0.99, per_day
    return entry


def dip(df, i):
    if df["rsi"].iat[i] < 30:
        p = df["close"].iat[i]; return p * 1.015, p * 0.98, None


def dip_trend(df, i):
    if df["rsi"].iat[i] < 30 and df["close"].iat[i] > df["trend"].iat[i]:
        p = df["close"].iat[i]; return p * 1.015, p * 0.98, None


def ma_cross(df, i):
    if df["cross_up"].iat[i] and df["close"].iat[i] > df["trend"].iat[i]:
        p, a = df["close"].iat[i], df["atr"].iat[i]
        return p + 4 * a, p - 2 * a, None


def simulate(df, entry, start, end):
    cash, qty, trades, fees, peak, dd = 100.0, 0.0, [], 0.0, 100.0, 0.0
    tp = sl = None; held = 0; limit = None; buy_val = 0
    for i in range(start, end):
        h, l, c = df["high"].iat[i], df["low"].iat[i], df["close"].iat[i]
        if qty:
            held += 1
            px = None
            if l <= sl: px = sl
            elif h >= tp: px = tp
            elif limit and held >= limit: px = c
            elif entry is ma_cross and df["cross_down"].iat[i]: px = c
            if px:
                val = qty * px; f = val * FEE; fees += f
                cash = val - f; trades.append(cash / buy_val - 1); qty = 0
        if not qty:
            sig = entry(df, i)
            if sig and i < end - 1:
                tp, sl, limit = sig; held = 0
                buy_val = cash; f = cash * FEE; fees += f
                qty = (cash - f) / c; cash = 0
        v = cash + qty * c
        peak = max(peak, v); dd = max(dd, 1 - v / peak)
    final = cash + qty * df["close"].iat[end - 1]
    return final, trades, fees, dd


def main():
    api = spot.Binance()
    tests = [
        ("Abhi wali: 4h MA + trend", "4h", ma_cross),
        ("1h MA cross + trend", "1h", ma_cross),
        ("15m MA cross + trend", "15m", ma_cross),
        ("Din ki chhalaang: 24h +2% pe buy, +1%/-1%", "1h", momentum(24)),
        ("Girawat pe buy (RSI<30), +1.5%/-2%", "1h", dip),
        ("Girawat pe buy + trend filter", "1h", dip_trend),
    ]
    per_day = {"4h": 6, "1h": 24, "15m": 96}
    cache = {}
    rows = []
    for name, tf, fn in tests:
        if tf not in cache:
            n = DAYS * per_day[tf] + 250
            cache[tf] = {s: prep(spot.fetch_candles(api, s, n, tf)) for s in spot.COINS}
        res = {}
        for part in ("train", "test"):
            tot, allt, fees, dds = 0, [], 0, []
            for s, df in cache[tf].items():
                N = len(df); first = N - DAYS * per_day[tf]; cut = first + (N - first) * 2 // 3
                a, b = (first, cut) if part == "train" else (cut, N)
                f, t, fe, dd = simulate(df, fn, a, b)
                tot += f; allt += t; fees += fe; dds.append(dd)
            res[part] = ((tot / (100 * len(cache[tf])) - 1) * 100, len(allt),
                         (sum(1 for x in allt if x > 0) / len(allt) * 100) if allt else 0,
                         (np.mean(allt) * 100) if allt else 0, fees, max(dds) * 100)
        rows.append((name, res))
        print(f"  {name} ho gaya")

    print(f"\n================ SCALP LAB ({DAYS} din, 10 coins, $1,000, fees 0.1%) ================")
    print(f"TRAIN = pehle {DAYS * 2 // 3} din | TEST = aakhri {DAYS - DAYS * 2 // 3} din")
    print(f"{'Strategy':<44}{'Train %':>8}{'Test %':>8}{'Trades':>8}{'Win %':>7}{'Avg/trade':>10}{'Fees $':>8}{'Coin DD':>8}")
    for name, r in rows:
        tr, te = r["train"], r["test"]
        n = tr[1] + te[1]
        win = (tr[2] * tr[1] + te[2] * te[1]) / n if n else 0
        avg = (tr[3] * tr[1] + te[3] * te[1]) / n if n else 0
        print(f"{name:<44}{tr[0]:>+8.2f}{te[0]:>+8.2f}{n:>8}{win:>6.0f}%{avg:>+9.2f}%{tr[4] + te[4]:>8.2f}{max(tr[5], te[5]):>7.1f}%")
    print("=====================================================================================")


if __name__ == "__main__":
    main()
