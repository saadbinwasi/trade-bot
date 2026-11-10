"""
Database se dashboard ke liye JSON banata hai: public/data/paper.json aur backtest.json
GitHub Actions har tick ke baad yeh chalata hai, phir Vercel naya data dikhata hai.

  python bot/export.py
"""

import json
import os

import db
from trading_bot import MAX_DRAWDOWN, config, kill_switch, now_local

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
    peak, max_dd = start, 0.0
    for (v,) in conn.execute("SELECT value FROM snapshots WHERE mode = ? AND symbol = ? ORDER BY id",
                             (mode, db.TOTAL)):
        peak = max(peak, v)
        max_dd = max(max_dd, 1 - v / peak if peak else 0)
    return {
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
    }


def build_futures(conn, mode):
    """Futures page ka data (mode: 'futures' ya 'futures_bt')."""
    import futures_bot as fb
    fb.connect()
    q = lambda sql, *a: [dict(r) for r in conn.execute(sql, a)]
    coins = []
    for s in q("SELECT * FROM fut_state WHERE mode = ? ORDER BY symbol", mode):
        last = conn.execute("SELECT price, value FROM snapshots WHERE mode = ? AND symbol = ? ORDER BY id DESC LIMIT 1",
                            (mode, s["symbol"])).fetchone()
        t = conn.execute("""SELECT COUNT(*) AS n, SUM(pnl_usdt > 0) AS wins FROM trades
                            WHERE mode = ? AND symbol = ? AND side LIKE 'CLOSE%'""", (mode, s["symbol"])).fetchone()
        price = last["price"] if last else None
        value = last["value"] if last else s["cash"]
        upnl = 0.0
        if s["side"] and price:
            upnl = s["qty"] * ((price - s["entry"]) if s["side"] == "long" else (s["entry"] - price))
        coins.append({
            "symbol": s["symbol"], "coin": s["symbol"].split("/")[0], "start": s["start_balance"],
            "value": value, "pnl": value - s["start_balance"], "price": price,
            "side": s["side"], "entry": s["entry"], "stop": s["stop"], "target": s["target"], "liq": s["liq"],
            "margin": s["margin"], "notional": (s["qty"] or 0) * (price or 0), "upnl": upnl,
            "ma_gap": s["ma_gap"], "trend_gap": s["trend_gap"], "funding": s["funding_paid"],
            "trades": t["n"], "win_rate": (t["wins"] / t["n"] * 100) if t["n"] else None,
        })
    start = sum(c["start"] for c in coins)
    last_total = conn.execute("SELECT time, value FROM snapshots WHERE mode = ? AND symbol = ? ORDER BY id DESC LIMIT 1",
                              (mode, db.TOTAL)).fetchone()
    value = last_total["value"] if last_total else start
    peak, max_dd = start, 0.0
    for (v,) in conn.execute("SELECT value FROM snapshots WHERE mode = ? AND symbol = ? ORDER BY id", (mode, db.TOTAL)):
        peak = max(peak, v)
        max_dd = max(max_dd, 1 - v / peak if peak else 0)
    series = q("SELECT time, value FROM snapshots WHERE mode = ? AND symbol = ? ORDER BY id", mode, db.TOTAL)
    if len(series) > 400:
        step = len(series) / 400
        series = [series[int(i * step)] for i in range(400)] + [series[-1]]
    daily = q("""SELECT substr(time, 1, 10) AS day,
                        SUM(side LIKE 'OPEN%') AS opens, SUM(side LIKE 'CLOSE%') AS closes,
                        COALESCE(SUM(pnl_usdt), 0) AS profit, SUM(fee) AS fees,
                        SUM(side LIKE 'CLOSE%' AND pnl_usdt > 0) AS wins,
                        SUM(side LIKE 'CLOSE%' AND pnl_usdt <= 0) AS losses
                 FROM trades WHERE mode = ? GROUP BY day ORDER BY day DESC""", mode)
    side_stats = {r["side"]: r for r in q("""SELECT side, COUNT(*) AS n, COALESCE(SUM(pnl_usdt), 0) AS pnl
                                             FROM trades WHERE mode = ? AND side LIKE 'CLOSE%' GROUP BY side""", mode)}
    liqs = conn.execute("SELECT COUNT(*) FROM trades WHERE mode = ? AND reason = 'liquidation'", (mode,)).fetchone()[0]
    recent = q("SELECT * FROM trades WHERE mode = ? ORDER BY id DESC LIMIT 30", mode)
    today = now_local().strftime("%Y-%m-%d") if mode == "futures" else (last_total["time"][:10] if last_total else None)
    today_row = next((d for d in daily if d["day"] == today), None) or {
        "day": today, "opens": 0, "closes": 0, "profit": 0, "fees": 0, "wins": 0, "losses": 0}
    return {
        "mode": mode, "config": fb.config(), "coins": coins, "start_balance": start, "value": value,
        "total_pnl": value - start, "last_update": last_total["time"] if last_total else None,
        "generated_at": now_local().strftime("%Y-%m-%d %H:%M:%S"),
        "max_drawdown": max_dd * 100, "halted": mode == "futures" and fb.kill_switch(value, peak),
        "funding": sum(c["funding"] for c in coins), "liquidations": liqs,
        "longs": side_stats.get("CLOSE LONG", {"n": 0, "pnl": 0}),
        "shorts": side_stats.get("CLOSE SHORT", {"n": 0, "pnl": 0}),
        "today": today_row, "daily": daily, "series": series, "recent": recent,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    conn = db.connect()
    for mode in ("paper", "backtest"):
        path = os.path.join(OUT_DIR, f"{mode}.json")
        with open(path, "w") as f:
            json.dump(build_summary(conn, mode), f, separators=(",", ":"))
        print(f"Likha: {os.path.relpath(path, db.ROOT)}")
    for mode, name in (("futures", "futures"), ("futures_bt", "futures_backtest")):
        path = os.path.join(OUT_DIR, f"{name}.json")
        with open(path, "w") as f:
            json.dump(build_futures(conn, mode), f, separators=(",", ":"))
        print(f"Likha: {os.path.relpath(path, db.ROOT)}")


if __name__ == "__main__":
    main()
