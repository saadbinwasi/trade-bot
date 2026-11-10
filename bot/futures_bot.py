"""
Futures Paper-Trading Bot (long + short, 2x leverage)
=====================================================
Commands (repo ke root folder se):
  python bot/futures_bot.py tick       -> ek round (GitHub Actions har ghante chalata hai)
  python bot/futures_bot.py backtest   -> purane data pe test
  python bot/futures_bot.py reset      -> futures paper account zero se shuru

Rules (4h candles, wahi coins jo spot bot ke hain):
  Tez MA dheemi MA ko neeche se upar kaate  -> short band, aur price EMA200 se upar ho to LONG
  Tez MA dheemi MA ko upar se neeche kaate  -> long band, aur price EMA200 se neeche ho to SHORT
  Har position pe ATR stop-loss aur 2R target. Har trade mein account ka max 0.5% risk.
  Isolated margin: liquidation price tak gaya to us position ka margin khatam.

Fark asli futures se: price spot ki hai (perpetual iske bohat kareeb chalta hai),
funding rate fixed 0.01% har 8 ghante maana gaya hai. Sirf NAKLI paisa.
"""

import os
import sys
from datetime import datetime, timezone

import pandas as pd

import db
import notify
import trading_bot as spot

# ------------------------- CONFIG -------------------------
COINS = spot.COINS
TIMEFRAME = spot.TIMEFRAME
FAST_MA, SLOW_MA, TREND_MA = spot.FAST_MA, spot.SLOW_MA, spot.TREND_MA
TREND_FILTER = True
BALANCE_PER_COIN = 100.0
LEVERAGE = 2
FEE = 0.0005              # 0.05% futures taker fee har taraf
FUNDING_RATE = 0.0001     # 0.01% har 8 ghante: long deta hai, short leta hai
MAINT_MARGIN = 0.005      # 0.5% maintenance margin (liquidation ke liye)
ATR_PERIOD = spot.ATR_PERIOD
ATR_STOP_MULT = 2.0
REWARD_RISK = 2.0
RISK_PER_TRADE = 0.005
MAX_DRAWDOWN = 0.10
BACKTEST_CANDLES = 1000
SUMMARY_HOUR = spot.SUMMARY_HOUR
# ----------------------------------------------------------

EVENTS = []


def config():
    return {"coins": COINS, "timeframe": TIMEFRAME, "fast_ma": FAST_MA, "slow_ma": SLOW_MA,
            "trend_filter": TREND_FILTER, "leverage": LEVERAGE, "fee": FEE, "funding_rate": FUNDING_RATE,
            "stop_mode": "atr", "atr_stop_mult": ATR_STOP_MULT, "reward_risk": REWARD_RISK,
            "risk_per_trade": RISK_PER_TRADE, "max_drawdown": MAX_DRAWDOWN,
            "balance_per_coin": BALANCE_PER_COIN}


def connect():
    conn = db.connect()
    cols = [r[1] for r in conn.execute("PRAGMA table_info(fut_state)")]
    if cols and "funding_paid" not in cols:
        conn.execute("ALTER TABLE fut_state ADD COLUMN funding_paid REAL NOT NULL DEFAULT 0")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS fut_state (
            mode          TEXT NOT NULL,      -- 'futures' ya 'futures_bt'
            symbol        TEXT NOT NULL,
            start_balance REAL NOT NULL,
            cash          REAL NOT NULL,      -- free USDT (margin ke ilawa)
            side          TEXT,               -- 'long', 'short' ya NULL
            qty           REAL,
            entry         REAL,
            margin        REAL,               -- position mein laga hua apna paisa
            stop          REAL,
            target        REAL,
            liq           REAL,               -- liquidation price
            last_candle   TEXT,
            ma_gap        REAL,
            trend_gap     REAL,
            funding_paid  REAL NOT NULL DEFAULT 0,
            PRIMARY KEY (mode, symbol)
        );
        """)
    return conn


def signals(df):
    df = df.copy()
    df["fast"] = df["close"].rolling(FAST_MA).mean()
    df["slow"] = df["close"].rolling(SLOW_MA).mean()
    df["trend"] = df["close"].ewm(span=TREND_MA, adjust=False).mean()
    above = df["fast"] > df["slow"]
    prev = above.shift(1, fill_value=False)
    ok = df["slow"].notna()
    df["cross_up"] = above & ~prev & ok
    df["cross_down"] = ~above & prev & ok
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(ATR_PERIOD).mean()
    return df


def fmt(p):
    return spot.fmt_price(p)


class FutAccount:
    def __init__(self, conn, mode, symbol):
        self.conn, self.mode, self.symbol = conn, mode, symbol
        self.name = symbol.split("/")[0]
        self.last_price = None
        self.closed = []      # band trades ka P/L %
        row = conn.execute("SELECT * FROM fut_state WHERE mode = ? AND symbol = ?", (mode, symbol)).fetchone()
        if row:
            for k in row.keys():
                setattr(self, k, row[k])
        else:
            self.start_balance, self.cash = BALANCE_PER_COIN, BALANCE_PER_COIN
            self.side = self.qty = self.entry = self.margin = self.stop = self.target = self.liq = None
            self.last_candle = self.ma_gap = self.trend_gap = None
            self.funding_paid = 0.0
            self.save()

    def save(self, commit=True):
        self.conn.execute(
            """INSERT OR REPLACE INTO fut_state (mode, symbol, start_balance, cash, side, qty, entry, margin,
                   stop, target, liq, last_candle, ma_gap, trend_gap, funding_paid)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (self.mode, self.symbol, self.start_balance, self.cash, self.side, self.qty, self.entry, self.margin,
             self.stop, self.target, self.liq, self.last_candle, self.ma_gap, self.trend_gap, self.funding_paid))
        if commit:
            self.conn.commit()

    def unrealized(self, price=None):
        price = price or self.last_price
        if not self.side or not price:
            return 0.0
        d = price - self.entry if self.side == "long" else self.entry - price
        return self.qty * d

    def value(self, price=None):
        return self.cash + (self.margin or 0) + self.unrealized(price)

    def record(self, t, side, price, usdt, fee, pnl=None, pnl_pct=None, reason=None):
        self.conn.execute(
            """INSERT INTO trades (mode, time, symbol, side, price, usdt, qty, fee, pnl_usdt, pnl_pct, reason)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (self.mode, spot.ts(t), self.symbol, side, price, usdt, self.qty or 0, fee, pnl, pnl_pct, reason))

    def open(self, side, price, atr, t, total, commit=True):
        if self.side or self.cash <= 1 or not (atr == atr and atr):
            return
        dist = ATR_STOP_MULT * atr
        notional = total * RISK_PER_TRADE / (dist / price)
        notional = min(notional, self.cash * LEVERAGE * 0.98)
        if notional < 5:
            return
        margin = notional / LEVERAGE
        fee = notional * FEE
        self.side, self.qty, self.entry, self.margin = side, notional / price, price, margin
        self.cash -= margin + fee
        if side == "long":
            self.stop, self.target = price - dist, price + REWARD_RISK * dist
            self.liq = price * (1 - 1 / LEVERAGE + MAINT_MARGIN)
        else:
            self.stop, self.target = price + dist, price - REWARD_RISK * dist
            self.liq = price * (1 + 1 / LEVERAGE - MAINT_MARGIN)
        self.record(t, "OPEN " + side.upper(), price, notional, fee, reason="MA cross")
        self.save(commit)
        if self.mode == "futures":
            icon = ":large_green_circle:" if side == "long" else ":red_circle:"
            EVENTS.append(f"{icon} *{side.upper()} {self.name}* @ {fmt(price)} · position ${notional:,.2f} "
                          f"({LEVERAGE}x, margin ${margin:,.2f}) · stop {fmt(self.stop)} · target {fmt(self.target)}")
        spot.log(t, f"FUT {self.name:<4} OPEN {side.upper():<5} @ {price:,.4f}  position {notional:.2f}  margin {margin:.2f}")

    def close(self, price, t, reason, commit=True):
        if not self.side:
            return
        side = self.side
        if reason == "liquidation":
            fee = 0.0
            pnl = -self.margin                      # isolated margin: poora margin gaya, isse zyada nahi
        else:
            fee = self.qty * price * FEE
            gross = max(self.unrealized(price), -self.margin)
            pnl = gross - fee
            self.cash += self.margin + gross - fee
        pct = pnl / self.margin * 100
        self.closed.append(pct)
        self.record(t, "CLOSE " + side.upper(), price, self.qty * price, fee, pnl, pct, reason)
        self.side = self.qty = self.entry = self.margin = self.stop = self.target = self.liq = None
        self.save(commit)
        if self.mode == "futures":
            icon = ":moneybag:" if pnl > 0 else ":small_red_triangle_down:"
            EVENTS.append(f"{icon} *CLOSE {side.upper()} {self.name}* @ {fmt(price)} ({reason}) · "
                          f"P/L *{pnl:+.2f} $* ({pct:+.1f}% margin pe)")
        spot.log(t, f"FUT {self.name:<4} CLOSE {side.upper():<5} @ {price:,.4f}  ({reason})  P/L {pnl:+.2f}")

    def check_exit(self, price, t, commit=True):
        if self.side == "long":
            if price <= self.liq:
                self.close(price, t, "liquidation", commit)
            elif price <= self.stop:
                self.close(price, t, "stop-loss", commit)
            elif price >= self.target:
                self.close(price, t, "take-profit", commit)
        elif self.side == "short":
            if price >= self.liq:
                self.close(price, t, "liquidation", commit)
            elif price >= self.stop:
                self.close(price, t, "stop-loss", commit)
            elif price <= self.target:
                self.close(price, t, "take-profit", commit)

    def check_intrabar(self, row, t):
        """Backtest: candle ke low/high se dekho stop, target ya liquidation laga ya nahi (stop pehle maana)."""
        if self.side == "long":
            if row["low"] <= self.liq:
                self.close(self.liq, t, "liquidation", False)
            elif row["low"] <= self.stop:
                self.close(self.stop, t, "stop-loss", False)
            elif row["high"] >= self.target:
                self.close(self.target, t, "take-profit", False)
        elif self.side == "short":
            if row["high"] >= self.liq:
                self.close(self.liq, t, "liquidation", False)
            elif row["high"] >= self.stop:
                self.close(self.stop, t, "stop-loss", False)
            elif row["low"] <= self.target:
                self.close(self.target, t, "take-profit", False)

    def on_candle(self, row, price, t, total, halted, commit=True):
        up_trend = row["close"] > row["trend"] if TREND_FILTER else True
        down_trend = row["close"] < row["trend"] if TREND_FILTER else True
        if row["cross_up"]:
            if self.side == "short":
                self.close(price, t, "MA cross", commit)
            if up_trend and not halted:
                self.open("long", price, row["atr"], t, total, commit)
        elif row["cross_down"]:
            if self.side == "long":
                self.close(price, t, "MA cross", commit)
            if down_trend and not halted:
                self.open("short", price, row["atr"], t, total, commit)

    def funding(self, price, commit=True):
        """Har 8 ghante: long funding deta hai, short leta hai."""
        if not self.side:
            return
        amt = self.qty * price * FUNDING_RATE * (1 if self.side == "long" else -1)
        self.cash -= amt
        self.funding_paid += amt
        self.save(commit)


def kill_switch(total, peak):
    return bool(MAX_DRAWDOWN) and total < peak * (1 - MAX_DRAWDOWN)


def snapshots(conn, mode, accounts, t):
    rows = [(mode, spot.ts(t), a.last_price, a.value(), a.symbol) for a in accounts if a.last_price]
    rows.append((mode, spot.ts(t), 0, sum(a.value() for a in accounts), db.TOTAL))
    conn.executemany("INSERT INTO snapshots (mode, time, price, value, symbol) VALUES (?, ?, ?, ?, ?)", rows)


def tick():
    api, conn = spot.Binance(), connect()
    accounts = [FutAccount(conn, "futures", s) for s in COINS]
    now = spot.now_local()
    utc = datetime.now(timezone.utc)
    slot = f"{utc:%Y-%m-%d}-{utc.hour // 8}"
    do_funding = utc.hour % 8 == 0 and db.get_meta(conn, "fut_funding_slot") != slot
    peak = max(conn.execute("SELECT MAX(value) FROM snapshots WHERE mode = 'futures' AND symbol = ?",
                            (db.TOTAL,)).fetchone()[0] or 0, sum(a.start_balance for a in accounts))
    for a in accounts:
        try:
            df = signals(spot.fetch_candles(api, a.symbol, TREND_MA * 3 + 5))
        except Exception as e:
            print(f"{a.name}: {e}")
            continue
        closed = df.iloc[-2]
        a.last_price = df["close"].iloc[-1]
        a.ma_gap = round((closed["fast"] / closed["slow"] - 1) * 100, 2)
        a.trend_gap = round((closed["close"] / closed["trend"] - 1) * 100, 2)
        if do_funding:
            a.funding(a.last_price)
        a.check_exit(a.last_price, now)
        if spot.ts(closed["time"]) != a.last_candle:
            a.last_candle = spot.ts(closed["time"])
            total = sum(x.value() for x in accounts)
            a.on_candle(closed, a.last_price, now, total, kill_switch(total, peak))
        a.save()
    if not any(a.last_price for a in accounts):
        raise RuntimeError("Futures: kisi bhi coin ka data nahi mila")
    if do_funding:
        db.set_meta(conn, "fut_funding_slot", slot)
    snapshots(conn, "futures", accounts, now)
    conn.commit()
    notify_after(conn, accounts, now, peak)
    total = sum(a.value() for a in accounts)
    spot.log(now, f"FUTURES total {total:.2f} USDT · open: "
                  f"{', '.join(f'{a.name} {a.side}' for a in accounts if a.side) or 'koi nahi'}")


def notify_after(conn, accounts, now, peak):
    total = sum(a.value() for a in accounts)
    start = sum(a.start_balance for a in accounts)
    msgs = list(EVENTS)
    EVENTS.clear()
    halted = kill_switch(total, peak)
    if halted and db.get_meta(conn, "fut_halted") != "1":
        msgs.append(f":octagonal_sign: *Futures kill switch ON.* Account ${total:,.2f}, peak ${peak:,.2f}. Nayi positions band.")
    db.set_meta(conn, "fut_halted", "1" if halted else "0")
    if msgs:
        msgs.insert(0, "*Futures bot*")
        msgs.append(f"Futures account: *${total:,.2f}* ({(total / start - 1) * 100:+.2f}%)")
        notify.send("\n".join(msgs))
    today = now.strftime("%Y-%m-%d")
    if now.hour >= SUMMARY_HOUR and db.get_meta(conn, "fut_summary_date") != today:
        open_pos = [f"{a.name} {a.side} ({a.unrealized():+.2f} $)" for a in accounts if a.side]
        text = "\n".join([
            f":chart_with_downwards_trend: *Futures khulasa, {today}*",
            f"Account: *${total:,.2f}* ({(total / start - 1) * 100:+.2f}%)",
            f"Khuli positions: {', '.join(open_pos) if open_pos else 'koi nahi'}",
            f"Funding ab tak: {sum(a.funding_paid for a in accounts):+.2f} $ (plus = humne diya)",
        ])
        if notify.send(text) or not os.environ.get("SLACK_WEBHOOK_URL"):
            db.set_meta(conn, "fut_summary_date", today)


def backtest():
    api, conn = spot.Binance(), connect()
    for table in ("trades", "snapshots", "fut_state"):
        conn.execute(f"DELETE FROM {table} WHERE mode = 'futures_bt'")
    conn.commit()
    frames, accounts = {}, []
    for s in COINS:
        print(f"{s} ka data aa raha hai...")
        frames[s] = signals(spot.fetch_candles(api, s, BACKTEST_CANDLES)).set_index("time")
        accounts.append(FutAccount(conn, "futures_bt", s))
    times = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    peak = max_dd = 0.0
    for t in times:
        for a in accounts:
            a.last_price = frames[a.symbol].at[t, "close"]
        if pd.Timestamp(t).hour % 8 == 0:
            for a in accounts:
                a.funding(a.last_price, commit=False)
        for a in accounts:
            row = frames[a.symbol].loc[t]
            a.check_intrabar(row, t)
            total = sum(x.value() for x in accounts)
            a.on_candle(row, row["close"], t, total, kill_switch(total, peak), commit=False)
        total = sum(x.value() for x in accounts)
        peak = max(peak, total)
        max_dd = max(max_dd, 1 - total / peak)
        snapshots(conn, "futures_bt", accounts, t)
    for a in accounts:
        last = frames[a.symbol].iloc[-1]
        a.ma_gap = round((last["fast"] / last["slow"] - 1) * 100, 2)
        a.trend_gap = round((last["close"] / last["trend"] - 1) * 100, 2)
        a.save(commit=False)
    conn.commit()

    print("\n=============== FUTURES RESULT ===============")
    print(f"Period: {times[0]} -> {times[-1]} ({TIMEFRAME}, {LEVERAGE}x, long + short)")
    print(f"{'Coin':<6}{'Shuru':>9}{'Aakhir':>10}{'Bot %':>9}{'Trades':>8}{'Win %':>7}{'Funding':>9}")
    for a in accounts:
        n = len(a.closed)
        wins = sum(1 for p in a.closed if p > 0)
        print(f"{a.name:<6}{a.start_balance:>9.2f}{a.value():>10.2f}{(a.value() / a.start_balance - 1) * 100:>+9.2f}"
              f"{n:>8}{(f'{wins / n * 100:.0f}' if n else '-'):>7}{a.funding_paid:>+9.2f}")
    start = sum(a.start_balance for a in accounts)
    end = sum(a.value() for a in accounts)
    longs = conn.execute("SELECT COUNT(*), COALESCE(SUM(pnl_usdt),0) FROM trades WHERE mode='futures_bt' AND side='CLOSE LONG'").fetchone()
    shorts = conn.execute("SELECT COUNT(*), COALESCE(SUM(pnl_usdt),0) FROM trades WHERE mode='futures_bt' AND side='CLOSE SHORT'").fetchone()
    liqs = conn.execute("SELECT COUNT(*) FROM trades WHERE mode='futures_bt' AND reason='liquidation'").fetchone()[0]
    print(f"{'TOTAL':<6}{start:>9.2f}{end:>10.2f}{(end / start - 1) * 100:>+9.2f}")
    print(f"Longs: {longs[0]} trades, {longs[1]:+.2f} $ | Shorts: {shorts[0]} trades, {shorts[1]:+.2f} $ | Liquidations: {liqs}")
    print(f"Max drawdown: {max_dd * 100:.1f}%")
    print("==============================================")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tick"
    if cmd == "tick":
        tick()
    elif cmd == "backtest":
        backtest()
    elif cmd == "reset":
        conn = connect()
        for table in ("trades", "snapshots", "fut_state"):
            conn.execute(f"DELETE FROM {table} WHERE mode = 'futures'")
        conn.commit()
        print("Futures paper account reset ho gaya.")
    else:
        sys.exit(f"Unknown command: {cmd}  (tick | backtest | reset)")
