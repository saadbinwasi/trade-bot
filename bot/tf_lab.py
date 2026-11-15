"""
Timeframe lab: wahi strategy (MA 9/21 cross + trend + 2 ATR stop, 2R target) alag alag candle size pe.
Sawal: chhoti candle (1h, 15m) se zyada/behtar trade milti hai ya 4h behtar hai?
10 coins, har coin $100, fees 0.1% har trade. ~120 din. Train = pehle 80 din, Test = aakhri 40.
"""
import trading_bot as spot
from scalp_lab import prep, simulate, ma_cross

TFS = [("4h (abhi wali)", "4h", 6), ("1h", "1h", 24), ("15m", "15m", 96)]
DAYS = 120


def main():
    api = spot.Binance()
    print("Timeframe lab: data aa raha hai...")
    rows = []
    for name, tf, per_day in TFS:
        n = DAYS * per_day + 250
        frames = {}
        for s in spot.COINS:
            try:
                frames[s] = prep(spot.fetch_candles(api, s, n, tf))
            except Exception as e:
                print(f"  {s} {tf}: {e}")
        tr_tot = te_tot = 0.0
        tr_n = te_n = 0
        fees = 0.0
        for s, df in frames.items():
            N = len(df); first = 250; cut = first + (N - first) * 2 // 3
            a, ta, fa, _ = simulate(df, ma_cross, first, cut)
            b, tb, fb, _ = simulate(df, ma_cross, cut, N)
            tr_tot += a - 100; te_tot += b - 100; tr_n += len(ta); te_n += len(tb); fees += fa + fb
        k = max(len(frames), 1)
        rows.append((name, tr_tot / k, te_tot / k, tr_n + te_n, fees))
        print(f"  {name} ho gaya")

    print(f"\n============ TIMEFRAME COMPARE ({DAYS} din, 10 coins, $1,000, fees 0.1%) ============")
    print("Train = pehle 80 din | Test = aakhri 40 din (bot ne nahi dekhe)")
    print(f"{'Candle':<18}{'Train %':>9}{'Test %':>9}{'Kul trades':>12}{'Fees $':>10}")
    for name, tr, te, n, fees in rows:
        print(f"{name:<18}{tr:>+9.2f}{te:>+9.2f}{n:>12}{fees:>10.2f}")
    print("\nZyada trades ka matlab zyada kamaai NAHI. Fees aur jhoothe signal dekho.")
    print("====================================================================")


if __name__ == "__main__":
    main()
