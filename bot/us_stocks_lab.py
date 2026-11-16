"""
US stocks lab: kya hamari strategy (MA 9/21 cross + trend + 2 ATR stop, 2R target) bade
Amreeki stocks pe kaam karti hai? Daily candles, sirf long (stocks short nahi karte aam log),
har stock $100, fees 0.05% har trade. Data: Yahoo Finance ~2 saal.
Bot ko "sirf khareed ke rakhna" (buy & hold) se compare. Train = pehle 2/3, Test = aakhri 1/3.
"""
import subprocess
import sys

import pandas as pd

try:
    import yfinance as yf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "yfinance"])
    import yfinance as yf

from scalp_lab import prep, simulate, ma_cross

STOCKS = ["AAPL", "NVDA", "TSLA", "MSFT", "AMZN", "GOOGL", "META", "AMD", "NFLX", "SPY"]


def load(tk):
    df = yf.download(tk, period="2y", interval="1d", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna().reset_index(drop=True)
    return df


def main():
    print("US stocks lab: data aa raha hai (Yahoo Finance)...")
    frames = {}
    for s in STOCKS:
        try:
            df = prep(load(s))
            if len(df) > 260:
                frames[s] = df
                print(f"  {s}: {len(df)} din")
        except Exception as e:
            print(f"  {s}: data nahi mila ({e})")
    if not frames:
        print("Koi data nahi mila."); return

    print(f"\n============ US STOCKS LAB (daily, sirf long, fees 0.05%) ============")
    print(f"{'Stock':<8}{'Bot train':>10}{'Bot test':>10}{'Hold train':>11}{'Hold test':>10}{'Trades':>8}{'Win %':>7}")
    bt = bte = ht = hte = 0.0
    for s, df in frames.items():
        N = len(df); first = 210; cut = first + (N - first) * 2 // 3
        a, ta, _, _ = simulate(df, ma_cross, first, cut)
        b, tb, _, _ = simulate(df, ma_cross, cut, N)
        hold_tr = (df["close"].iat[cut - 1] / df["close"].iat[first] - 1) * 100
        hold_te = (df["close"].iat[N - 1] / df["close"].iat[cut] - 1) * 100
        t = ta + tb
        win = sum(1 for x in t if x > 0) / len(t) * 100 if t else 0
        bt += a - 100; bte += b - 100; ht += hold_tr; hte += hold_te
        print(f"{s:<8}{a - 100:>+10.1f}{b - 100:>+10.1f}{hold_tr:>+11.1f}{hold_te:>+10.1f}{len(t):>8}{win:>6.0f}%")
    k = len(frames)
    print(f"{'AVERAGE':<8}{bt / k:>+10.1f}{bte / k:>+10.1f}{ht / k:>+11.1f}{hte / k:>+10.1f}")
    print("\nBot test vs Hold test dekho. Agar Hold zyada hai to stocks pe bot ka faida nahi.")
    print("Train = pehle 2/3 waqt, Test = aakhri 1/3 (andekha).")
    print("====================================================================")


if __name__ == "__main__":
    main()
