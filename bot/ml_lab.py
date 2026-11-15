"""
ML lab: asavinov/intelligent-trading-bot ke andaz par ek chhota machine-learning model,
IMAANDAAR walk-forward test ke saath. Maqsad: kya ML hamari purani MA strategy se behtar hai?

Tareeqa (ITB jaisa, magar simple):
  1. Features banao (RSI, MA gaps, volatility, momentum) - sirf GUZRE waqt se
  2. Label banao: agli N candles mein price pehle +1 ATR barhta hai ya -1 ATR girta hai (triple barrier)
  3. Walk-forward: pehle hisse pe train, agle block ko predict, phir aage barh ke dobara train
     (model hamesha ANDEKHE data pe test hota hai - yahi asli imtihan hai)
  4. Jahan model ko upar jaane ka bharosa ho (probability > threshold) AUR trend upar ho, wahan long
  5. Wahi ATR stop, 0.5% risk, 2R target jaisa hamara asli bot
Phir yahi out-of-sample hisse pe purani MA strategy se compare. Sirf log mein result.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import trading_bot as spot

CANDLES = 3000          # ~500 din 4h candles
TRAIN_MIN = 1200        # pehli dafa train karne ko kam se kam itni candles
STEP = 100              # har 100 candle baad model dobara train (walk-forward)
HORIZON = 12            # label: agli 12 candles (2 din) mein kya hua
ATR_MULT = 1.0          # +1 ATR upar pehle = jeeta, -1 ATR neeche pehle = haara
PROB_BUY = 0.55         # model ko kam se kam itna yaqeen ho tabhi long
FEE = spot.FEE
ATR_STOP_MULT = spot.ATR_STOP_MULT
RISK = spot.RISK_PER_TRADE


def features(df):
    """Sirf guzre waqt se bani cheezein (koi jhaank nahi)."""
    c, h, l = df["close"], df["high"], df["low"]
    f = pd.DataFrame(index=df.index)
    for w in (3, 6, 12, 24, 48):
        f[f"ret{w}"] = c.pct_change(w)                      # momentum
        f[f"vol{w}"] = c.pct_change().rolling(w).std()      # kitna hil raha
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    f["rsi"] = 100 - 100/(1 + up/dn)
    f["ma_gap"] = c.rolling(spot.FAST_MA).mean()/c.rolling(spot.SLOW_MA).mean() - 1
    f["trend_gap"] = c/c.ewm(span=spot.TREND_MA, adjust=False).mean() - 1
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    f["atr_pct"] = atr/c
    f["range"] = (h-l)/c
    return f, atr


def label(df, atr):
    """Triple barrier: agli HORIZON candles mein pehle upar ki deewar lagi ya neeche ki."""
    c, h, l = df["close"].values, df["high"].values, df["low"].values
    a = atr.values
    y = np.full(len(c), np.nan)
    for i in range(len(c) - HORIZON):
        if not (a[i] == a[i]):
            continue
        up, dn = c[i] + ATR_MULT*a[i], c[i] - ATR_MULT*a[i]
        y[i] = 0
        for j in range(i+1, i+1+HORIZON):
            if l[j] <= dn:
                y[i] = 0; break
            if h[j] >= up:
                y[i] = 1; break
    return pd.Series(y, index=df.index)


def walk_forward(df):
    """Har candle ke liye model ki 'upar jaane' ki probability (sirf andekhe data pe)."""
    f, atr = features(df)
    y = label(df, atr)
    cols = f.columns
    X = f.values
    prob = np.full(len(df), np.nan)
    start = TRAIN_MIN
    while start < len(df):
        end = min(start + STEP, len(df))
        # train: wo data jiska label (future) poora ban chuka hai
        tr_idx = np.arange(0, start - HORIZON)
        m = np.isfinite(y.values[tr_idx]) & np.isfinite(X[tr_idx]).all(axis=1)
        tr_idx = tr_idx[m]
        te_idx = np.arange(start, end)
        m2 = np.isfinite(X[te_idx]).all(axis=1)
        if len(tr_idx) > 200 and len(set(y.values[tr_idx])) == 2 and m2.any():
            sc = StandardScaler().fit(X[tr_idx])
            clf = LogisticRegression(max_iter=400, C=0.5, class_weight="balanced")
            clf.fit(sc.transform(X[tr_idx]), y.values[tr_idx])
            good = te_idx[m2]
            prob[good] = clf.predict_proba(sc.transform(X[good]))[:, 1]
        start = end
    return pd.Series(prob, index=df.index), atr


def _run(df, enter, atr, trend):
    """enter(i, price) -> True to open. Wahi risk sizing aur ATR stop har jagah."""
    cash, qty, cost, trades, peak, dd = 100.0, 0.0, 0.0, [], 100.0, 0.0
    stop = tgt = None
    c, h, l = df["close"], df["high"], df["low"]
    close_on = None
    for i in range(TRAIN_MIN, len(df)):
        price = c.iat[i]
        if qty:
            px = stop if l.iat[i] <= stop else tgt if h.iat[i] >= tgt else (price if close_on and close_on.iat[i] else None)
            if px:
                proceeds = qty*px*(1-FEE)
                cash += proceeds; trades.append(proceeds/cost - 1); qty = 0
        if not qty and i < len(df)-1 and atr.iat[i] == atr.iat[i] and enter(i, price):
            dist = ATR_STOP_MULT*atr.iat[i]
            notional = min(cash, 100.0 * RISK / (dist/price))   # account ka 0.5% risk
            cost = notional; fee = notional*FEE
            qty = (notional - fee)/price; cash -= notional
            stop, tgt = price - dist, price + spot.REWARD_RISK*dist
        v = cash + qty*price
        peak = max(peak, v); dd = max(dd, 1 - v/peak)
    return cash + qty*c.iat[-1], trades, dd*100


def sim_ml(df, prob, atr, trend):
    return _run(df, lambda i, p: prob.iat[i] >= PROB_BUY and p > trend.iat[i], atr, trend)


def sim_ma(df, atr, trend):
    """Purani strategy isi out-of-sample hisse pe (insaafi muqabla)."""
    fast = df["close"].rolling(spot.FAST_MA).mean()
    slow = df["close"].rolling(spot.SLOW_MA).mean()
    cu = (fast > slow) & (fast.shift() <= slow.shift())
    cd = (fast < slow) & (fast.shift() >= slow.shift())
    out = {"cd": cd}
    def enter(i, price):
        return bool(cu.iat[i]) and price > trend.iat[i]
    # MA strategy mein cross-down pe bhi band hota hai
    cash, qty, cost, trades, peak, dd = 100.0, 0.0, 0.0, [], 100.0, 0.0
    stop = tgt = None
    c, h, l = df["close"], df["high"], df["low"]
    for i in range(TRAIN_MIN, len(df)):
        price = c.iat[i]
        if qty:
            px = stop if l.iat[i] <= stop else tgt if h.iat[i] >= tgt else (price if cd.iat[i] else None)
            if px:
                proceeds = qty*px*(1-FEE); cash += proceeds; trades.append(proceeds/cost - 1); qty = 0
        if not qty and i < len(df)-1 and atr.iat[i] == atr.iat[i] and enter(i, price):
            dist = ATR_STOP_MULT*atr.iat[i]
            notional = min(cash, 100.0*RISK/(dist/price))
            cost = notional; fee = notional*FEE
            qty = (notional-fee)/price; cash -= notional
            stop, tgt = price - dist, price + spot.REWARD_RISK*dist
        v = cash + qty*price
        peak = max(peak, v); dd = max(dd, 1 - v/peak)
    return cash + qty*c.iat[-1], trades, dd*100


def main():
    api = spot.Binance()
    print("ML lab: data aa raha hai...")
    rows = []
    for s in spot.COINS:
        df = spot.fetch_candles(api, s, CANDLES).set_index("time")
        trend = df["close"].ewm(span=spot.TREND_MA, adjust=False).mean()
        prob, atr = walk_forward(df)
        ml = sim_ml(df, prob, atr, trend)
        ma = sim_ma(df, atr, trend)
        rows.append((s.split("/")[0], ml, ma))
        print(f"  {s.split('/')[0]} ho gaya")

    def line(name, pick):
        tot = sum(r[pick][0] for r in rows); start = 100*len(rows)
        allt = [x for r in rows for x in r[pick][1]]
        win = sum(x > 0 for x in allt)/len(allt)*100 if allt else 0
        dd = max(r[pick][2] for r in rows)
        return f"{name:<26}{(tot/start-1)*100:>+9.2f}{len(allt):>8}{win:>7.0f}%{dd:>8.1f}%"

    print(f"\n============ ML vs PURANI STRATEGY (walk-forward, andekha data, {len(rows)} coins) ============")
    print(f"{'Strategy':<26}{'Return %':>9}{'Trades':>8}{'Win %':>8}{'Max DD':>8}")
    print(line("ML (logistic, +prob)", 1))
    print(line("Purani (MA + trend)", 2))
    print("\nDono bilkul ek hi out-of-sample candles pe chale. ML tabhi behtar jab return zyada AUR DD kam.")
    print("====================================================================================")


if __name__ == "__main__":
    main()
