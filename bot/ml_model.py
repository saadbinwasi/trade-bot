"""
ML model: hamari strategy ka "dimaag jo seekhta hai".
asavinov/intelligent-trading-bot ke andaz par: guzre data se features banao, ek logistic model
train karo jo bataye ke agli candles mein price upar jaane ka kitna imkaan hai.
Live bot ise FILTER ki tarah use karta hai: MA cross + trend ke saath model bhi haan kahe tabhi BUY.

Model ko JSON mein store karte hain (scaler + coefficients) taake DB mein mehfooz rahe,
har hafte dobara train hota hai. Koi masla ho to bot purani MA strategy pe chalta rahta hai.
"""
import json

import numpy as np
import pandas as pd

HORIZON = 12        # agli 12 candles (2 din) dekho
ATR_MULT = 1.0      # +1 ATR pehle = jeeta, -1 ATR pehle = haara
FEAT_WINDOWS = (3, 6, 12, 24, 48)
FAST_MA, SLOW_MA, TREND_MA = 9, 21, 200


def features(df):
    """Sirf guzre waqt se bani cheezein (koi aage ki jhaank nahi)."""
    c, h, l = df["close"], df["high"], df["low"]
    f = pd.DataFrame(index=df.index)
    for w in FEAT_WINDOWS:
        f[f"ret{w}"] = c.pct_change(w)
        f[f"vol{w}"] = c.pct_change().rolling(w).std()
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi"] = 100 - 100 / (1 + up / dn)
    f["ma_gap"] = c.rolling(FAST_MA).mean() / c.rolling(SLOW_MA).mean() - 1
    f["trend_gap"] = c / c.ewm(span=TREND_MA, adjust=False).mean() - 1
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    f["atr_pct"] = atr / c
    f["range"] = (h - l) / c
    return f, atr


def _labels(df, atr):
    c, h, l = df["close"].values, df["high"].values, df["low"].values
    a = atr.values
    y = np.full(len(c), np.nan)
    for i in range(len(c) - HORIZON):
        if not (a[i] == a[i]):
            continue
        up, dn = c[i] + ATR_MULT * a[i], c[i] - ATR_MULT * a[i]
        y[i] = 0
        for j in range(i + 1, i + 1 + HORIZON):
            if l[j] <= dn:
                break
            if h[j] >= up:
                y[i] = 1
                break
    return pd.Series(y, index=df.index)


def train(df):
    """Poore guzre data pe train. Return: JSON-able dict (model) ya None agar na ho sake."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    f, atr = features(df)
    y = _labels(df, atr)
    cols = list(f.columns)
    X = f.values
    # sirf wo rows jinka label (future) ban chuka hai
    valid = int(len(df) - HORIZON)
    m = np.isfinite(y.values[:valid]) & np.isfinite(X[:valid]).all(axis=1)
    Xi, yi = X[:valid][m], y.values[:valid][m]
    if len(Xi) < 300 or len(set(yi)) < 2:
        return None
    sc = StandardScaler().fit(Xi)
    clf = LogisticRegression(max_iter=400, C=0.5, class_weight="balanced").fit(sc.transform(Xi), yi)
    return {"cols": cols, "mean": sc.mean_.tolist(), "std": sc.scale_.tolist(),
            "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}


def prob_series(df, model):
    """Har candle ke liye 'upar jaane' ki probability. Model na ho to sab NaN."""
    if not model:
        return pd.Series(np.nan, index=df.index)
    f, _ = features(df)
    X = f[model["cols"]].values
    z = (X - np.array(model["mean"])) / np.array(model["std"])
    lin = z @ np.array(model["coef"]) + model["intercept"]
    p = 1 / (1 + np.exp(-lin))
    p[~np.isfinite(X).all(axis=1)] = np.nan
    return pd.Series(p, index=df.index)


def dumps(model):
    return json.dumps(model) if model else ""


def loads(s):
    try:
        return json.loads(s) if s else None
    except Exception:
        return None


def walk_forward_prob(df, train_min=500, step=100):
    """Backtest ke liye imaandaar probability: model hamesha SIRF guzre data pe train,
    phir aage ke andekhe block ko predict. Koi jhaank nahi."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    f, atr = features(df)
    y = _labels(df, atr)
    X = f.values
    prob = np.full(len(df), np.nan)
    start = max(train_min, 300)
    n = len(df)
    while start < n:
        end = min(start + step, n)
        tr = np.arange(0, start - HORIZON)
        m = tr[np.isfinite(y.values[tr]) & np.isfinite(X[tr]).all(axis=1)]
        te = np.arange(start, end)
        mte = te[np.isfinite(X[te]).all(axis=1)]
        if len(m) > 200 and len(set(y.values[m])) == 2 and len(mte):
            sc = StandardScaler().fit(X[m])
            clf = LogisticRegression(max_iter=400, C=0.5, class_weight="balanced").fit(sc.transform(X[m]), y.values[m])
            prob[mte] = clf.predict_proba(sc.transform(X[mte]))[:, 1]
        start = end
    return pd.Series(prob, index=df.index)
