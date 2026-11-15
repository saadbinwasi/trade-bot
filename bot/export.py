"""
Database se dashboard ke liye JSON banata hai: public/data/paper.json aur backtest.json
GitHub Actions har tick ke baad yeh chalata hai, phir Vercel naya data dikhata hai.

  python bot/export.py
"""

import json
import os

import db
from trading_bot import MAX_DRAWDOWN, ML_PROB_BUY, USE_ML, config, kill_switch, now_local

OUT_DIR = os.path.join(db.ROOT, "public", "data")


def build_summary(conn, mode):
    q = lambda sql, *a: [dict(r) for r in conn.execute(sql, a)]

    coins = []
    for s in q("SELECT * FROM state WHERE mode = ? ORDER BY symbol", mode):
        last = conn.execute(
            "SELECT * FROM snapshots WHERE mode = ? AND symbol = ? ORDER BY id DESC LIMIT 1",
            (mode, s["symbol"])).fetchone()
        t = conn.execute(
            """SELECT COUNT(*) AS sells, SUM(pnl_usdt > 0) AS wins
               FROM trades WHERE mode = ? AND symbol = ? AND side = 'SELL'""",
            (mode, s["symbol"])).fetchone()
        value = last["value"] if last else s["usdt"]
        coins.append({
            "symbol": s["symbol"], "coin": s["symbol"].split("/")[0],
            "start": s["start_balance"], "value": value, "pnl": value - s["start_balance"],
            "price": last["price"] if last else None,
            "in_position": s["coin"] > 0, "entry": s["entry"],
            "invested": s["entry_usdt"], "stop": s["stop_price"], "target": s["target_price"],
            "ma_gap": s["ma_gap"], "trend_gap": s["trend_gap"],
            "trades": t["sells"], "win_rate": (t["wins"] / t["sells"] * 100) if t["sells"] else None,
        })

    last_total = conn.execute(
        "SELECT * FROM snapshots WHERE mode = ? AND symbol = ? ORDER BY id DESC LIMIT 1",
        (mode, db.TOTAL)).fetchone()

    daily = q(
        """SELECT substr(time, 1, 10)                                   AS day,
                  SUM(CASE WHEN side = 'BUY'  THEN usdt ELSE 0 END)     AS invested,
                  SUM(CASE WHEN side = 'SELL' THEN pnl_usdt ELSE 0 END) AS profit,
                  SUM(fee)                                              AS fees,
                  SUM(side = 'BUY')                                     AS buys,
                  SUM(side = 'SELL' AND pnl_usdt > 0)                   AS wins,
                  SUM(side = 'SELL' AND pnl_usdt <= 0)                  AS losses
           FROM trades WHERE mode = ? GROUP BY day ORDER BY day DESC""", mode)

    values = q(
        """SELECT substr(s.time, 1, 10) AS day, s.value
           FROM snapshots s
           JOIN (SELECT MAX(id) AS id FROM snapshots WHERE mode = ? AND symbol = ?
                 GROUP BY substr(time, 1, 10)) m ON s.id = m.id
           ORDER BY day""", mode, db.TOTAL)

    # Chart ke liye account value ki series (max ~400 points)
    series = q("SELECT time, value FROM snapshots WHERE mode = ? AND symbol = ? ORDER BY id", mode, db.TOTAL)
    if len(series) > 400:
        step = len(series) / 400
        series = [series[int(i * step)] for i in range(400)] + [series[-1]]

    recent = q("SELECT * FROM trades WHERE mode = ? ORDER BY id DESC LIMIT 30", mode)
    learnings = build_learnings(conn, mode)
    decisions = build_decisions(conn, coins) if mode == "paper" else []
    totals = conn.execute(
        """SELECT COALESCE(SUM(fee), 0) AS fees, SUM(side='SELL' AND pnl_usdt > 0) AS wins,
                  SUM(side='SELL') AS sells FROM trades WHERE mode = ?""", (mode,)).fetchone()

    if mode == "paper":
        today = now_local().strftime("%Y-%m-%d")
    else:
        today = last_total["time"][:10] if last_total else None
    today_row = next((d for d in daily if d["day"] == today), None) or {
        "day": today, "invested": 0, "profit": 0, "fees": 0, "buys": 0, "wins": 0, "losses": 0}

    start = sum(c["start"] for c in coins)
    value = last_total["value"] if last_total else start

    # Max drawdown: account apne peak se sabse zyada kitna gira
    vals = [v for (v,) in conn.execute(
        "SELECT value FROM snapshots WHERE mode = ? AND symbol = ? ORDER BY id", (mode, db.TOTAL))]
    peak, max_dd = start, 0.0
    for v in vals:
        peak = max(peak, v)
        max_dd = max(max_dd, 1 - v / peak if peak else 0)
    sharpe = sharpe_ratio(vals, mode)
    return {
        "sharpe": sharpe, "closed_trades": totals["sells"] or 0,
        "mode": mode, "config": config(), "coins": coins,
        "start_balance": start, "value": value, "total_pnl": value - start,
        "last_update": last_total["time"] if last_total else None,
        "generated_at": now_local().strftime("%Y-%m-%d %H:%M:%S"),
        "fees": totals["fees"],
        "max_drawdown": max_dd * 100,
        "drawdown_now": (1 - value / peak) * 100 if peak else 0,
        "halted": mode == "paper" and kill_switch(value, peak),
        "kill_switch_at": MAX_DRAWDOWN * 100 if MAX_DRAWDOWN else None,
        "win_rate": (totals["wins"] / totals["sells"] * 100) if totals["sells"] else None,
        "today": today_row, "daily": daily, "values": values, "series": series, "recent": recent,
        "learnings": learnings, "decisions": decisions,
    }


def sharpe_ratio(values, mode):
    """Risk ke hisaab se return. Har period ka return le kar, uski raftaar (volatility) se taqseem,
    phir saal ke hisaab se scale. 1 se upar accha, 2-3 se upar aksar shak wala (ya kam trades)."""
    import math
    if len(values) < 10:
        return None
    rets = [values[i] / values[i - 1] - 1 for i in range(1, len(values)) if values[i - 1]]
    rets = [r for r in rets if r == r]
    if len(rets) < 10:
        return None
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    sd = math.sqrt(var)
    if sd == 0:
        return None
    per_year = 365 * 6 if mode != "paper" else 365 * 24   # backtest = 4h candle, paper = ghanta
    return round(mean / sd * math.sqrt(per_year), 2)


def build_decisions(conn, coins):
    """Har coin ka abhi ka faisla, plain English mein (asli state + ML probability se)."""
    import json
    try:
        board = json.loads(db.get_meta(conn, "ml_board") or "{}")
    except Exception:
        board = {}
    out = []
    for c in coins:
        prob = board.get(c["symbol"])
        ai = f"AI {round(prob * 100)}%" if prob is not None else "AI off"
        if c["in_position"]:
            action, why = "HOLD", f"position khuli — stop {c['stop']:.4g}, target {c['target']:.4g} pe nazar"
        elif c["trend_gap"] is not None and c["trend_gap"] < 0:
            action, why = "WAIT", f"trend se {abs(c['trend_gap']):.1f}% neeche (girta market) — BUY band"
        elif USE_ML and prob is not None and prob < ML_PROB_BUY:
            action, why = "SKIP", f"trend upar, par {ai} yaqeen ({round(ML_PROB_BUY*100)}% chahiye) — AI ne skip kiya"
        else:
            cross = "MA cross ban gaya" if (c["ma_gap"] or 0) > 0 else "MA cross ka intezar"
            action, why = "READY", f"trend upar, {ai} haan — {cross}"
        out.append({"coin": c["coin"], "action": action, "why": why,
                    "ml_prob": round(prob * 100) if prob is not None else None})
    return out


def build_learnings(conn, mode):
    """Asli trades se khud bane plain-English sabak (video wala 'learnings', imaandaar version)."""
    rows = conn.execute(
        """SELECT symbol,
                  SUM(side='SELL') AS n,
                  SUM(side='SELL' AND pnl_usdt > 0) AS wins,
                  COALESCE(SUM(CASE WHEN side='SELL' THEN pnl_usdt END), 0) AS pnl,
                  SUM(side='SELL' AND reason='stop-loss') AS stops
           FROM trades WHERE mode = ? GROUP BY symbol HAVING n > 0""", (mode,)).fetchall()
    out = []
    total_closed = sum(r["n"] for r in rows)
    if not total_closed:
        return ["Abhi tak koi trade band nahi hui. Jaise jaise bot trade karega, yahan khud sabak bante jayenge."]
    allwins = sum(r["wins"] for r in rows)
    out.append(f"Ab tak {total_closed} trade band hui, {allwins} jeeti ({allwins / total_closed * 100:.0f}% win). "
               "Niche har coin ka asli record:")
    for r in sorted(rows, key=lambda r: r["pnl"]):
        name = r["symbol"].split("/")[0]
        wr = r["wins"] / r["n"] * 100
        verdict = "faida de raha" if r["pnl"] > 0 else "nuksan mein" if r["pnl"] < 0 else "barabar"
        note = ""
        if r["n"] >= 4 and wr < 35:
            note = " — is coin pe signal aksar haar raha, ehtiyat."
        elif r["n"] >= 4 and wr >= 60:
            note = " — is coin pe signal accha chal raha."
        out.append(f"{name}: {r['n']} trade, {wr:.0f}% jeet, P/L {r['pnl']:+.2f}$ ({verdict}){note}")
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    conn = db.connect()
    for mode in ("paper", "backtest"):
        path = os.path.join(OUT_DIR, f"{mode}.json")
        with open(path, "w") as f:
            json.dump(build_summary(conn, mode), f, separators=(",", ":"))
        print(f"Likha: {os.path.relpath(path, db.ROOT)}")


if __name__ == "__main__":
    main()
