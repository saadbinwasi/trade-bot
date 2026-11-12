"""
Forex lab: kya hamari 4h strategy (MA 9/21 cross + EMA200 trend, 2 ATR stop, 2R target)
forex aur gold pe kaam karti hai? Bina leverage, har market ko $100.
Data: Yahoo Finance ka 1h data (pichle ~1 saal), 4h mein jor ke. Sirf log mein result.
"""
import subprocess
import sys

import pandas as pd

try:
    import yfinance as yf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "yfinance"])
    import yfinance as yf

from scalp_lab import prep

# (naam, Yahoo ticker, ek taraf ka kharcha: spread + fee)
MARKETS = [
    ("EUR/USD", "EURUSD=X", 0.0001),
    ("GBP/USD", "GBPUSD=X", 0.00015),
    ("USD/JPY", "JPY=X", 0.0001),
    ("Gold", "GC=F", 0.0002),
]


def load(ticker):
    df = yf.download(ticker, period="730d", interval="1h", progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    df = df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return df.reset_index(drop=True)


def simulate(df, start, end, cost, shorts):
    cash, side, qty, entry_val, trades = 100.0, 0, 0.0, 0.0, []
    peak, dd = 100.0, 0.0
    for i in range(start, end):
        h, l, c, a = df["high"].iat[i], df["low"].iat[i], df["close"].iat[i], df["atr"].iat[i]
        if side:
            px = None
            if side == 1:
                if l <= sl: px = sl
                elif h >= tp: px = tp
                elif df["cross_down"].iat[i]: px = c
            else:
                if h >= sl: px = sl
                elif l <= tp: px = tp
                elif df["cross_up"].iat[i]: px = c
            if px:
                pnl = side * qty * (px - entry_px)
                cash = entry_val + pnl - abs(qty * px) * cost
                trades.append(cash / entry_val - 1); side = 0
        if not side and i < end - 1 and a == a:
            if df["cross_up"].iat[i] and c > df["trend"].iat[i]:
                side, sl, tp = 1, c - 2 * a, c + 4 * a
            elif shorts and df["cross_down"].iat[i] and c < df["trend"].iat[i]:
                side, sl, tp = -1, c + 2 * a, c - 4 * a
            if side:
                cash -= cash * cost; entry_val = cash; qty = cash / c; entry_px = c
        v = cash + (side * qty * (c - entry_px) if side else 0)
        peak = max(peak, v); dd = max(dd, 1 - v / peak)
    if side:
        cash = cash + side * qty * (df["close"].iat[end - 1] - entry_px)
    return cash, trades, dd


def main():
    print("Forex data aa raha hai (Yahoo Finance)...")
    frames = {}
    for name, tk, cost in MARKETS:
        try:
            df = prep(load(tk))
            frames[name] = (df, cost)
            print(f"  {name}: {len(df)} candles ({len(df) // 6} din)")
        except Exception as e:
            print(f"  {name}: data nahi mila ({e})")
    print("\n================ FOREX LAB (4h, bina leverage, har market $100) ================")
    for shorts in (False, True):
        print(f"\n--- {'Long + Short' if shorts else 'Sirf Long (crypto bot jaisa)'} ---")
        print(f"{'Market':<10}{'Din':>6}{'Train %':>9}{'Test %':>9}{'Trades':>8}{'Win %':>7}{'Avg/trade':>11}{'DD':>7}")
        tot_tr = tot_te = 0
        for name, (df, cost) in frames.items():
            n = len(df); first = 250; cut = first + (n - first) * 2 // 3
            a, ta, da = simulate(df, first, cut, cost, shorts)
            b, tb, db = simulate(df, cut, n, cost, shorts)
            t = ta + tb
            win = sum(1 for x in t if x > 0) / len(t) * 100 if t else 0
            avg = sum(t) / len(t) * 100 if t else 0
            tot_tr += a - 100; tot_te += b - 100
            print(f"{name:<10}{(n - first) // 6:>6}{a - 100:>+9.2f}{b - 100:>+9.2f}{len(t):>8}{win:>6.0f}%{avg:>+10.2f}%{max(da, db) * 100:>6.1f}%")
        k = max(len(frames), 1)
        print(f"{'TOTAL':<10}{'':>6}{tot_tr / k:>+9.2f}{tot_te / k:>+9.2f}")
    print("\nTrain = pehle 2/3 waqt, Test = aakhri 1/3. 1x leverage pe 1% = asli 1% (koi zoom nahi).")
    print("================================================================================")


if __name__ == "__main__":
    main()
