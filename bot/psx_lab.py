"""
PSX lab: kya hamari strategy Pakistan Stock Exchange ke bade stocks pe kaam karti hai?
Daily candles (PSX din mein sirf ~6 ghante khulta hai, is liye 4h candle ka matlab nahi banta).
Sirf long (PSX mein aam investor short nahi kar sakta). Har stock ko 100, fees 0.2% har buy/sell pe.
Sirf log mein result.
"""
import pandas as pd
import requests

from scalp_lab import prep

STOCKS = ["KSE100", "OGDC", "PPL", "MARI", "LUCK", "ENGROH", "HUBC", "MCB", "UBL",
          "HBL", "MEBL", "FFC", "EFERT", "SYS", "PSO", "BAHL"]
FEE = 0.002
HDR = {"User-Agent": "Mozilla/5.0"}


def load(sym):
    try:  # pehle psxdata library (dps.psx.com.pk ka historical page parhti hai)
        import subprocess, sys
        try:
            import psxdata
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "psxdata"])
            import psxdata
        df = psxdata.stocks(sym, start="2021-01-01")
        df = df.reset_index()
        df.columns = [str(c).lower() for c in df.columns]
        tcol = next(c for c in df.columns if "date" in c or "time" in c)
        df = df.rename(columns={tcol: "time"})
        df["time"] = pd.to_datetime(df["time"])
        return df.sort_values("time").reset_index(drop=True)[["time", "open", "high", "low", "close"]].astype(
            {"open": float, "high": float, "low": float, "close": float})
    except Exception as e:
        print(f"    psxdata se nahi mila ({type(e).__name__}: {e}); seedha try kar raha hoon")
    r = requests.get(f"https://dps.psx.com.pk/timeseries/eod/{sym}", headers=HDR, timeout=30)
    r.raise_for_status()
    rows = r.json()["data"]
    # har row: [timestamp, close, volume, open]
    df = pd.DataFrame(rows).iloc[:, :4]
    df.columns = ["t", "close", "volume", "open"][:df.shape[1]]
    df = df.sort_values("t").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["t"], unit="s")
    if "open" not in df:
        df["open"] = df["close"].shift().fillna(df["close"])
    # sirf close/open milta hai: high/low ka andaza in dono se
    df["high"] = df[["open", "close"]].max(axis=1)
    df["low"] = df[["open", "close"]].min(axis=1)
    return df[["time", "open", "high", "low", "close"]]


def simulate(df, start, end):
    cash, qty, trades, peak, dd, buy = 100.0, 0.0, [], 100.0, 0.0, 0
    for i in range(start, end):
        h, l, c, a = df["high"].iat[i], df["low"].iat[i], df["close"].iat[i], df["atr"].iat[i]
        if qty:
            px = sl if l <= sl else tp if h >= tp else c if df["cross_down"].iat[i] else None
            if px:
                cash = qty * px * (1 - FEE); trades.append(cash / buy - 1); qty = 0
        if not qty and i < end - 1 and a == a and df["cross_up"].iat[i] and c > df["trend"].iat[i]:
            buy = cash; qty = cash * (1 - FEE) / c; cash = 0; sl, tp = c - 2 * a, c + 4 * a
        v = cash + qty * c
        peak = max(peak, v); dd = max(dd, 1 - v / peak)
    return cash + qty * df["close"].iat[end - 1], trades, dd


def main():
    print("PSX data aa raha hai (dps.psx.com.pk)...")
    rows = []
    for s in STOCKS:
        try:
            df = prep(load(s))
        except Exception as e:
            print(f"  {s}: data nahi mila ({e})"); continue
        n = len(df); first = 210; days = n - first
        if days < 300:
            print(f"  {s}: sirf {n} din ka data, chhod diya"); continue
        cut = first + days * 2 // 3
        a, ta, da = simulate(df, first, cut)
        b, tb, db = simulate(df, cut, n)
        hold_tr = (df["close"].iat[cut - 1] / df["close"].iat[first] - 1) * 100
        hold_te = (df["close"].iat[n - 1] / df["close"].iat[cut] - 1) * 100
        t = ta + tb
        rows.append((s, df["time"].iat[first].date(), df["time"].iat[cut].date(), a - 100, b - 100,
                     hold_tr, hold_te, len(t), (sum(x > 0 for x in t) / len(t) * 100) if t else 0, max(da, db) * 100))
        print(f"  {s}: {n} din")
    if not rows:
        print("Koi data nahi mila."); return
    print("\n================ PSX LAB (daily, sirf long, fees 0.2%) ================")
    print(f"Train: {rows[0][1]} se | Test: {rows[0][2]} se aaj tak")
    print(f"{'Stock':<8}{'Bot train':>10}{'Bot test':>10}{'Hold train':>11}{'Hold test':>10}{'Trades':>8}{'Win %':>7}{'DD':>7}")
    for r in rows:
        print(f"{r[0]:<8}{r[3]:>+10.1f}{r[4]:>+10.1f}{r[5]:>+11.1f}{r[6]:>+10.1f}{r[7]:>8}{r[8]:>6.0f}%{r[9]:>6.1f}%")
    k = len(rows)
    print(f"{'AVERAGE':<8}{sum(r[3] for r in rows) / k:>+10.1f}{sum(r[4] for r in rows) / k:>+10.1f}"
          f"{sum(r[5] for r in rows) / k:>+11.1f}{sum(r[6] for r in rows) / k:>+10.1f}")
    print("Hold = shuru mein khareed ke rakh lete to. Train = pehle 2/3 waqt, Test = aakhri 1/3.")
    print("========================================================================")


if __name__ == "__main__":
    main()
