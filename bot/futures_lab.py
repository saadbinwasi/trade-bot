"""
Futures lab: naye upgrades ko purani setting se compare karta hai.
180 din ka data: pehle 120 din TRAIN, aakhri 60 din TEST (jo bot ne pehle kabhi nahi dekha).
Koi upgrade sirf tab lagana chahiye jab TEST mein bhi behtar ho.
Asli database ko haath nahi lagata (temp DB use karta hai).
"""
import contextlib
import io
import os
import tempfile

import db
import futures_bot as fb
import trading_bot as spot

DAYS, TRAIN_DAYS = 180, 120
PER_DAY = 6  # 4h candles

VARIANTS = {
    "Purani (base)":         {},
    "+ ADX":                 {"USE_ADX": True},
    "+ Trailing":            {"EXIT_MODE": "trailing"},
    "+ DD scaling":          {"DD_SCALING": True},
    "Donchian":              {"ENTRY_MODE": "donchian"},
    "Donchian + Trailing":   {"ENTRY_MODE": "donchian", "EXIT_MODE": "trailing"},
    "ADX + Trailing":        {"USE_ADX": True, "EXIT_MODE": "trailing"},
    "ADX + Trail + DD":      {"USE_ADX": True, "EXIT_MODE": "trailing", "DD_SCALING": True},
    "Sab kuch (Donch+ADX+Trail+DD)": {"ENTRY_MODE": "donchian", "USE_ADX": True,
                                      "EXIT_MODE": "trailing", "DD_SCALING": True},
}
KEYS = ["ENTRY_MODE", "USE_ADX", "EXIT_MODE", "DD_SCALING"]


def run(conn, frames, times):
    with contextlib.redirect_stdout(io.StringIO()):  # har trade ki line log mein na aaye
        accounts, dd = fb.run_sim(conn, "lab", frames, times)
    start = sum(a.start_balance for a in accounts)
    end = sum(a.value() for a in accounts)
    trades = sum(len(a.closed) for a in accounts)
    wins = sum(1 for a in accounts for p in a.closed if p > 0)
    return (end / start - 1) * 100, dd * 100, trades, (wins / trades * 100 if trades else 0)


def main():
    db.DB_PATH = os.path.join(tempfile.mkdtemp(), "lab.db")
    conn = fb.connect()
    api = spot.Binance()
    defaults = {k: getattr(fb, k) for k in KEYS}
    raw = {s: spot.fetch_candles(api, s, DAYS * PER_DAY + fb.TREND_MA + 50) for s in fb.COINS}

    rows = []
    for name, cfg in VARIANTS.items():
        for k in KEYS:
            setattr(fb, k, cfg.get(k, defaults[k]))
        frames = {s: fb.signals(df.copy()).set_index("time") for s, df in raw.items()}
        times = sorted(set.intersection(*(set(f.index) for f in frames.values())))[-DAYS * PER_DAY:]
        cut = TRAIN_DAYS * PER_DAY
        tr = run(conn, frames, times[:cut])
        te = run(conn, frames, times[cut:])
        rows.append((name, tr, te))
        print(f"  {name} ho gaya")
    for k in KEYS:
        setattr(fb, k, defaults[k])

    print("\n================ FUTURES LAB (2x, 10 coins, $1,000) ================")
    print(f"TRAIN = pehle {TRAIN_DAYS} din | TEST = aakhri {DAYS - TRAIN_DAYS} din (bot ne nahi dekhe)")
    print(f"{'Variant':<32}{'Train %':>8}{'Tr DD':>7}{'Test %':>8}{'Te DD':>7}{'Trades':>8}{'Win %':>7}")
    for name, tr, te in rows:
        print(f"{name:<32}{tr[0]:>+8.2f}{tr[1]:>6.1f}%{te[0]:>+8.2f}{te[1]:>6.1f}%{tr[2] + te[2]:>8}{te[3]:>6.0f}%")
    base = rows[0]
    good = [r for r in rows[1:] if r[1][0] > base[1][0] and r[2][0] > base[2][0] and r[2][1] <= base[2][1] + 1]
    print("\nFaisla (train AUR test dono mein base se behtar, girawat zyada nahi):")
    if not good:
        print("  ❌ Koi upgrade dono periods mein behtar nahi. Purani setting rakho.")
    else:
        best = max(good, key=lambda r: r[2][0])
        print(f"  ✅ Sabse acha: {best[0]} (test {best[2][0]:+.2f}% vs base {base[2][0]:+.2f}%)")
        print("  Doosre jo pass hue: " + (", ".join(r[0] for r in good if r is not best) or "koi nahi"))
    print("=====================================================================")


if __name__ == "__main__":
    main()
