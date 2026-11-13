"""
Strategy + Risk Lab
===================
Chalao:  python bot/compare.py      (ya GitHub Actions -> Run workflow -> compare)

Kya karta hai:
  1. 5 coins ka pichle 180 din ka data lata hai (15m candles -> 1h aur 4h bhi bana leta hai)
  2. Kuch strategies x kuch risk settings ka poore portfolio (500 USDT) pe backtest
  3. Har setting ke liye do cheezein napta hai:
       Return %      -> kitna kamaya/gawaya
       Max girawat % -> account apne peak se sabse zyada kitna gira (drawdown). Yahi asal "dard" hai.
  4. TRAIN = pehle 120 din (yahan best chuna jata hai), TEST = aakhri 60 din (asli imtehan)

NOTE: Purana result future ki guarantee nahi hai.
"""

import numpy as np
import pandas as pd

from trading_bot import ATR_PERIOD, BALANCE_PER_COIN, COINS, FEE, Binance, fetch_candles

DAYS = 180
TEST_DAYS = 60

# (timeframe, fast MA, slow MA, trend filter)
STRATEGIES = [("4h", 9, 21, True), ("4h", 9, 21, False), ("4h", 20, 50, True), ("1h", 20, 50, True)]

# naam: (stop mode, stop/ATR mult, take profit/reward-risk, risk per trade, max drawdown)
RISKS = {
    "A purana 2/4%":         ("fixed", 0.02, 0.04, None, None),
    "B fixed 5/10%":         ("fixed", 0.05, 0.10, None, None),
    "C ATR 2x, 2R":          ("atr", 2.0, 2.0, None, None),
    "D ATR + risk 0.5%":     ("atr", 2.0, 2.0, 0.005, None),
    "E ATR + 0.5% + kill10": ("atr", 2.0, 2.0, 0.005, 0.10),
    "F 2/4% + 0.5% + kill10": ("fixed", 0.02, 0.04, 0.005, 0.10),
}


def load_data():
    api = Binance()
    data = {}
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    for sym in COINS:
        print(f"  {sym} ka {DAYS} din ka data aa raha hai...")
        df = fetch_candles(api, sym, DAYS * 96, "15m").set_index("time")
        data[sym] = {"15m": df}
        for tf in ("1h", "4h"):
            data[sym][tf] = df.resample(tf, label="left", closed="left").agg(agg).dropna()
    return data


def indicators(df, fast, slow, trend):
    close = df["close"]
    f, s = close.rolling(fast).mean(), close.rolling(slow).mean()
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
    pc = close.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(ATR_PERIOD).mean().to_numpy()
    return close.to_numpy(), sig, atr


def simulate(prices, sigs, atrs, risk):
    """Poora portfolio. prices/sigs/atrs: [coins x time]. Return: (return %, max drawdown %, trades)."""
    mode, a, b, risk_pt, max_dd = risk
    n_coins, n = prices.shape
    cash = np.full(n_coins, BALANCE_PER_COIN)
    qty = np.zeros(n_coins)
    cost = np.zeros(n_coins)
    stop = np.zeros(n_coins)
    target = np.zeros(n_coins)
    start = cash.sum()
    peak, worst, trades = start, 0.0, 0
    for t in range(n):
        p = prices[:, t]
        for c in range(n_coins):
            if qty[c] > 0 and (p[c] <= stop[c] or p[c] >= target[c] or sigs[c, t] == -1):
                cash[c] += qty[c] * p[c] * (1 - FEE)
                qty[c] = 0.0
                trades += 1
        total = cash.sum() + (qty * p).sum()
        halted = bool(max_dd) and total < peak * (1 - max_dd)
        for c in range(n_coins):
            if sigs[c, t] == 1 and qty[c] == 0 and not halted and cash[c] > 1:
                if mode == "atr" and atrs[c, t] == atrs[c, t]:
                    dist = a * atrs[c, t]
                    tgt = p[c] + b * dist
                else:
                    dist = a * p[c]
                    tgt = p[c] * (1 + b)
                invest = cash[c]
                if risk_pt:
                    invest = min(invest, total * risk_pt / (dist / p[c]))
                if invest < 1:
                    continue
                qty[c] = invest * (1 - FEE) / p[c]
                cash[c] -= invest
                cost[c], stop[c], target[c] = invest, p[c] - dist, tgt
        total = cash.sum() + (qty * p).sum()
        peak = max(peak, total)
        worst = max(worst, 1 - total / peak)
    final = cash.sum() + (qty * prices[:, -1]).sum()
    return (final / start - 1) * 100, worst * 100, trades


def main():
    print(f"\nData load ho raha hai ({len(COINS)} coins, {DAYS} din)...")
    data = load_data()
    print(f"{len(STRATEGIES) * len(RISKS)} combinations test ho rahi hain...\n")

    rows, cut = [], None
    for tf, fast, slow, trend in STRATEGIES:
        frames = [data[sym][tf] for sym in COINS]
        idx = frames[0].index
        for f in frames[1:]:
            idx = idx.intersection(f.index)
        ind = [indicators(f.loc[idx], fast, slow, trend) for f in frames]
        prices = np.array([i[0] for i in ind])
        sigs = np.array([i[1] for i in ind])
        atrs = np.array([i[2] for i in ind])
        cut = idx[-1] - pd.Timedelta(days=TEST_DAYS)
        train = idx < cut
        strat = f"{tf} {fast}/{slow} trend {'ON' if trend else 'off'}"
        for name, risk in RISKS.items():
            r_tr, dd_tr, n_tr = simulate(prices[:, train], sigs[:, train], atrs[:, train], risk)
            r_te, dd_te, n_te = simulate(prices[:, ~train], sigs[:, ~train], atrs[:, ~train], risk)
            rows.append({"Strategy": strat, "Risk": name, "Train %": r_tr, "Train girawat": dd_tr,
                         "Test %": r_te, "Test girawat": dd_te, "Trades": n_tr + n_te})

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    fmt = {c: "{:+.2f}".format for c in ("Train %", "Test %")}
    fmt.update({c: "{:.1f}".format for c in ("Train girawat", "Test girawat")})

    # Hold baseline
    hold = {}
    for part in ("train", "test"):
        r = []
        for sym in COINS:
            c = data[sym]["1h"]["close"]
            c = c[c.index < cut] if part == "train" else c[c.index >= cut]
            r.append(c.iloc[-1] / c.iloc[0] - 1)
        hold[part] = np.mean(r) * 100

    print(f"TRAIN = pehle {DAYS - TEST_DAYS} din  |  TEST = aakhri {TEST_DAYS} din (cut: {cut:%Y-%m-%d})")
    print("girawat = max drawdown (peak se sabse bari girawat, kam = behtar)\n")
    for strat, g in df.groupby("Strategy", sort=False):
        print(f"--- {strat} ---")
        print(g.drop(columns="Strategy").set_index("Risk").to_string(formatters=fmt))
        print()
    print(f"Sirf coins hold karte to:  Train {hold['train']:+.2f}%  |  Test {hold['test']:+.2f}%\n")

    # Har risk setting ka average (saari strategies pe) -> kya risk layer sach mein madad karti hai?
    avg = df.groupby("Risk", sort=False)[["Train %", "Train girawat", "Test %", "Test girawat"]].mean()
    print("=========== RISK SETTINGS KA AVERAGE (saari strategies) ===========")
    print(avg.to_string(formatters=fmt))

    # TRAIN pe "return - girawat" sabse acha -> TEST mein dekho
    score = avg["Train %"] - avg["Train girawat"]
    best = score.idxmax()
    base = "A purana 2/4%"
    print("\n================ NATIJA ================")
    print(f"TRAIN ke hisaab se best risk setting: {best}")
    print(f"  Test return: {avg.at[best, 'Test %']:+.2f}%  (purana: {avg.at[base, 'Test %']:+.2f}%)")
    print(f"  Test girawat: {avg.at[best, 'Test girawat']:.1f}%  (purana: {avg.at[base, 'Test girawat']:.1f}%)")
    less_pain = avg.at[best, "Test girawat"] < avg.at[base, "Test girawat"]
    better_ret = avg.at[best, "Test %"] >= avg.at[base, "Test %"]
    if best == base:
        print("  Purani setting hi sabse achi rahi. Badalne ki zaroorat nahi.")
    elif less_pain and better_ret:
        print("  ✅ TEST mein bhi kam girawat aur behtar (ya barabar) return. Lagane layak hai.")
    elif less_pain:
        print("  ⚠️  Girawat kam hui lekin return bhi kam. Safety ke badle thora kam kamaai.")
    else:
        print("  ❌ TEST mein fayda nahi dikha. Purani setting rakho.")
    print("========================================")


if __name__ == "__main__":
    main()
    print("\n\nAb PSX lambi investment lab chal raha hai...")
    import psx_invest_lab
    psx_invest_lab.main()
