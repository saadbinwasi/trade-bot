"""
PSX lambi investment lab: 3 tareeqe, 15 bade stocks mein barabar paisa. Sirf log mein result.
  1. Ek dafa: shuru mein saara paisa
  2. SIP: har mahine Rs 10,000
  3. Ek dafa + crash se bachao: stock EMA200 se 5% neeche jaye to becho, EMA200 ke upar aaye to wapis lo
Split/bonus: PSX mein ek din mein 10% se zyada move circuit ki wajah se mumkin nahi, to aisi chhalaang
ko corporate action maan ke purane prices adjust kiye. Dividend shamil nahi (asal result thora behtar hoga).
"""
import pandas as pd

from psx_lab import load

STOCKS = ["OGDC", "PPL", "MARI", "LUCK", "ENGROH", "HUBC", "MCB", "UBL",
          "HBL", "MEBL", "FFC", "EFERT", "SYS", "PSO", "BAHL"]
MONTHLY = 10_000
FEE = 0.002


def adjust(df):
    c = df["close"].copy()
    r = c / c.shift()
    factor = pd.Series(1.0, index=c.index)
    for i in r.index[(r < 0.89) | (r > 1.12)]:
        factor.loc[:i - 1] *= r.loc[i]
    for col in ("open", "high", "low", "close"):
        df[col] = df[col] * factor
    return df, int(((r < 0.89) | (r > 1.12)).sum())


def max_dd(values):
    s = pd.Series(values)
    return float((1 - s / s.cummax()).max() * 100)


def main():
    px, fixes = {}, []
    for s in STOCKS:
        try:
            df, n = adjust(load(s))
            px[s] = df.set_index("time")["close"]
            if n: fixes.append(f"{s}({n})")
        except Exception as e:
            print(f"  {s}: data nahi mila ({e})")
    prices = pd.DataFrame(px).dropna()
    ema = prices.ewm(span=200, adjust=False).mean()
    prices, ema = prices.iloc[200:], ema.iloc[200:]
    days = prices.index
    month_start = [d for i, d in enumerate(days) if i == 0 or d.month != days[i - 1].month]
    total = MONTHLY * len(month_start)
    k = len(prices.columns)
    print(f"Split/bonus adjust kiye: {', '.join(fixes) or 'koi nahi'}")

    # 1. Ek dafa
    sh = {s: total / k * (1 - FEE) / prices[s].iat[0] for s in prices}
    v1 = [sum(sh[s] * prices[s].loc[d] for s in prices) for d in days]

    # 2. SIP
    sh2, v2, inv = {s: 0.0 for s in prices}, [], 0
    ms = set(month_start)
    for d in days:
        if d in ms:
            inv += MONTHLY
            for s in prices:
                sh2[s] += MONTHLY / k * (1 - FEE) / prices[s].loc[d]
        v2.append(sum(sh2[s] * prices[s].loc[d] for s in prices))

    # 3. Ek dafa + crash se bachao
    cash = {s: total / k for s in prices}
    sh3 = {s: 0.0 for s in prices}
    trades, v3 = 0, []
    for d in days:
        for s in prices:
            p, e = prices[s].loc[d], ema[s].loc[d]
            if sh3[s] and p < e * 0.95:
                cash[s] = sh3[s] * p * (1 - FEE); sh3[s] = 0; trades += 1
            elif not sh3[s] and p > e:
                sh3[s] = cash[s] * (1 - FEE) / p; cash[s] = 0; trades += 1
        v3.append(sum(cash[s] + sh3[s] * prices[s].loc[d] for s in prices))

    print(f"\n========== PSX LAMBI INVESTMENT ({days[0].date()} se {days[-1].date()}, {len(prices.columns)} stocks) ==========")
    print(f"Kul paisa lagaya: Rs {total:,.0f} ({len(month_start)} mahine x Rs {MONTHLY:,})")
    print(f"{'Tareeqa':<34}{'Aakhir mein Rs':>16}{'Munafa %':>10}{'Sabse bari girawat':>20}")
    for name, v in (("1. Ek dafa khareed ke rakho", v1), ("2. SIP: har mahine Rs 10,000", v2),
                    (f"3. Ek dafa + crash se bachao ({trades} trades)", v3)):
        print(f"{name:<34}{v[-1]:>16,.0f}{(v[-1] / total - 1) * 100:>+10.1f}{max_dd(v):>19.1f}%")
    # saal ba saal (ek dafa vs crash se bachao)
    print("\nSaal ba saal (1 aur 3):")
    s1, s3 = pd.Series(v1, index=days), pd.Series(v3, index=days)
    for y in sorted(set(days.year)):
        a, b = s1[s1.index.year == y], s3[s3.index.year == y]
        print(f"  {y}: {(a.iat[-1] / a.iat[0] - 1) * 100:>+7.1f}%   {(b.iat[-1] / b.iat[0] - 1) * 100:>+7.1f}%")
    print("Note: SIP ka munafa kam dikhta hai kyunke paisa dheere dheere laga, bohat sa paisa kam waqt ke liye laga.")
    print("=====================================================================================")


if __name__ == "__main__":
    main()
