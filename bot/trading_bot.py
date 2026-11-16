"""
Multi-Coin Crypto Paper-Trading Bot (Moving Average Crossover + Trend Filter)
=============================================================================
Commands (repo ke root folder se):
  python bot/trading_bot.py tick       -> ek round: price check, signal, trade (GitHub Actions har ghante yeh chalata hai)
  python bot/trading_bot.py paper      -> laptop pe lagatar chalao (har 30 second ek tick)
  python bot/trading_bot.py backtest   -> purane data pe test
  python bot/trading_bot.py reset      -> paper account zero se shuru

NOTE: Yeh bot sirf NAKLI (paper) paise se trade karta hai. Koi bot profit ki guarantee nahi deta.
"""

import os
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

import db
import notify

# ------------------------- CONFIG -------------------------
COINS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
         "ADA/USDT", "LINK/USDT", "AVAX/USDT", "LTC/USDT", "TRX/USDT"]  # DOGE screening mein fail (-19.9%), TRX uski jagah
TIMEFRAME = "4h"          # 15m, 1h, 4h, 1d
FAST_MA = 9
SLOW_MA = 21
BALANCE_PER_COIN = 100.0  # har coin ko itne nakli USDT (10 coins = 1000 total)
FEE = 0.001               # 0.1% har trade pe
TREND_FILTER = True       # True: coin EMA(200) se neeche ho to BUY mat karo (girta market)
TREND_MA = 200

# --- Risk management ---
STOP_MODE = "atr"         # "fixed": neeche wale % | "atr": market ki halat (volatility) ke hisaab se
STOP_LOSS = 0.02          # fixed mode: 2% loss pe nikal jao
TAKE_PROFIT = 0.04        # fixed mode: 4% profit pe nikal jao
ATR_PERIOD = 14
ATR_STOP_MULT = 2.0       # atr mode: stop = buy price - 2 x ATR
REWARD_RISK = 2.0         # atr mode: target = stop jitna faasla x 2 (upar)
RISK_PER_TRADE = 0.005    # e.g. 0.01 = har trade mein total account ka max 1% khatre mein. None = poora coin balance
MAX_DRAWDOWN = 0.10       # e.g. 0.10 = account peak se 10% gire to naye BUY band (kill switch). None = off

# --- ML filter (data se seekhne wala dimaag) ---
USE_ML = True             # True: MA cross + trend ke saath ML model bhi haan kahe tabhi BUY (haare setup skip)
ML_PROB_BUY = 0.55        # model ko kam se kam itna yaqeen ho ke price upar jayega
ML_RETRAIN_DAYS = 7       # har itne din baad model dobara train (live bot ke andar)
ML_TRAIN_CANDLES = 3000   # model ko train karne ko itni history

# --- Losing-streak cooldown (bad-streak pe break, revenge-trade se bachao) ---
USE_COOLDOWN = True       # True: lagataar COOLDOWN_LOSSES nuksan -> COOLDOWN_DAYS din naye BUY band
COOLDOWN_LOSSES = 3
COOLDOWN_DAYS = 3
BACKTEST_CANDLES = 1000
CHECK_EVERY_SEC = 30      # sirf 'paper' mode ke liye
TIMEZONE = "Asia/Karachi" # paper trades ka time is zone mein save hota hai
SUMMARY_HOUR = 21         # roz is ghante (Pakistan time) ke baad Slack pe din ka khulasa
CLOUDFLARE_GAP_HOURS = 2  # Cloudflare ka tick itne ghante na aaye to Slack pe alert
TICK_SOURCE = os.environ.get("TICK_SOURCE", "manual")  # cloudflare | github-schedule | manual
# ----------------------------------------------------------

# Pehla URL Pakistan se chalta hai. GitHub ke servers (USA) pe api.binance.com
# block hai, is liye wahan data-api.binance.vision (Binance ka public data) use hota hai.
BINANCE_HOSTS = ["https://api.binance.com", "https://data-api.binance.vision"]

EVENTS = []   # paper trades jo is round mein hue, Slack pe ek saath jayenge


def fmt_price(p):
    return f"${p:,.0f}" if p >= 1000 else f"${p:,.2f}" if p >= 1 else f"${p:,.4f}"


def config():
    return {"coins": COINS, "timeframe": TIMEFRAME, "fast_ma": FAST_MA, "slow_ma": SLOW_MA,
            "stop_mode": STOP_MODE, "stop_loss": STOP_LOSS, "take_profit": TAKE_PROFIT,
            "atr_stop_mult": ATR_STOP_MULT, "reward_risk": REWARD_RISK,
            "risk_per_trade": RISK_PER_TRADE, "max_drawdown": MAX_DRAWDOWN,
            "trend_filter": TREND_FILTER, "balance_per_coin": BALANCE_PER_COIN,
            "use_ml": USE_ML, "ml_prob_buy": ML_PROB_BUY,
            "cooldown": COOLDOWN_LOSSES if USE_COOLDOWN else 0, "cooldown_days": COOLDOWN_DAYS}


def now_local():
    return datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None)


class Binance:
    """Binance ka public data, koi API key nahi chahiye. Ek host block ho to dusra try karta hai."""

    def __init__(self):
        import requests
        self.s = requests.Session()
        self.hosts = list(BINANCE_HOSTS)

    def get(self, path, params):
        last_err = None
        for host in list(self.hosts):
            try:
                r = self.s.get(host + path, params=params, timeout=15)
                if r.status_code in (451, 403):     # is mulk se block
                    raise RuntimeError(f"{host} blocked ({r.status_code})")
                r.raise_for_status()
                if host != self.hosts[0]:           # jo chala usse aage rakho
                    self.hosts.remove(host)
                    self.hosts.insert(0, host)
                return r.json()
            except Exception as e:
                last_err = e
        raise RuntimeError(f"Binance se data nahi mila: {last_err}")


def fetch_candles(api, symbol, limit, timeframe=None):
    rows, end = [], None
    while len(rows) < limit:  # Binance ek dafa mein max 1000 candles deta hai
        params = {"symbol": symbol.replace("/", ""), "interval": timeframe or TIMEFRAME,
                  "limit": min(1000, limit - len(rows))}
        if end:
            params["endTime"] = end
        batch = api.get("/api/v3/klines", params)
        if not batch:
            break
        rows = batch + rows
        end = batch[0][0] - 1
    df = pd.DataFrame([row[:6] for row in rows],
                      columns=["time", "open", "high", "low", "close", "volume"])
    cols = ["open", "high", "low", "close", "volume"]
    df[cols] = df[cols].astype(float)
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    return df.reset_index(drop=True)


def add_signals(df, ml_model=None, ml_prob=None):
    """ml_model ya ml_prob diya ho to BUY sirf tab jab model ko bhi upar jaane ka yaqeen ho.
    ml_prob: pehle se nikali hui probability series (backtest walk-forward ke liye)."""
    df = df.copy()
    df["fast"] = df["close"].rolling(FAST_MA).mean()
    df["slow"] = df["close"].rolling(SLOW_MA).mean()
    above = df["fast"] > df["slow"]
    prev_above = above.shift(1, fill_value=False)
    prev_close = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_close).abs(),
                    (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(ATR_PERIOD).mean()
    df["signal"] = 0
    df.loc[above & ~prev_above, "signal"] = 1    # BUY cross
    df.loc[~above & prev_above, "signal"] = -1   # SELL cross
    df.loc[df["slow"].isna(), "signal"] = 0
    if TREND_FILTER:
        df["trend"] = df["close"].ewm(span=TREND_MA, adjust=False).mean()
        df.loc[(df["signal"] == 1) & (df["close"] < df["trend"]), "signal"] = 0
    # ML filter: BUY sirf tab jab model bhi haan kahe (probability pata ho AUR threshold se kam ho to rok do)
    if USE_ML and (ml_model is not None or ml_prob is not None):
        try:
            import ml_model as mlm
            prob = ml_prob if ml_prob is not None else mlm.prob_series(df, ml_model)
            df["ml_prob"] = prob
            block = (df["signal"] == 1) & prob.notna() & (prob < ML_PROB_BUY)
            df.loc[block, "signal"] = 0
        except Exception as e:
            print(f"ML filter skip (MA chal raha hai): {e}")
    return df


def ts(t):
    if isinstance(t, str):
        return t
    return pd.Timestamp(t).strftime("%Y-%m-%d %H:%M:%S")


def log(t, msg):
    print(f"[{ts(t)}] {msg}")


class CoinAccount:
    """Ek coin ka alag nakli account."""

    def __init__(self, conn, mode, symbol):
        self.conn, self.mode, self.symbol = conn, mode, symbol
        self.name = symbol.split("/")[0]
        self.trades = []
        self.last_price = None
        self.ma_gap = self.trend_gap = None
        row = conn.execute("SELECT * FROM state WHERE mode = ? AND symbol = ?",
                           (mode, symbol)).fetchone()
        if row:  # pichli dafa jahan chhora tha wahin se shuru
            self.start_balance = row["start_balance"]
            self.usdt, self.coin = row["usdt"], row["coin"]
            self.entry, self.entry_usdt = row["entry"], row["entry_usdt"]
            self.last_candle = row["last_candle"]
            self.stop_price, self.target_price = row["stop_price"], row["target_price"]
            if self.coin > 0 and self.stop_price is None:   # purani position: fixed % se bana do
                self.stop_price = self.entry * (1 - STOP_LOSS)
                self.target_price = self.entry * (1 + TAKE_PROFIT)
        else:
            self.start_balance = BALANCE_PER_COIN
            self.usdt, self.coin = BALANCE_PER_COIN, 0.0
            self.entry, self.entry_usdt = None, None
            self.last_candle = None
            self.stop_price, self.target_price = None, None
            self.save_state()

    def save_state(self, commit=True):
        self.conn.execute(
            """INSERT OR REPLACE INTO state
               (mode, symbol, start_balance, usdt, coin, entry, entry_usdt, last_candle,
                stop_price, target_price, ma_gap, trend_gap)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (self.mode, self.symbol, self.start_balance, self.usdt, self.coin,
             self.entry, self.entry_usdt, self.last_candle, self.stop_price, self.target_price,
             self.ma_gap, self.trend_gap))
        if commit:
            self.conn.commit()

    def record(self, t, side, price, usdt, qty, fee, pnl_usdt=None, pnl_pct=None, reason=None):
        self.conn.execute(
            """INSERT INTO trades (mode, time, symbol, side, price, usdt, qty, fee,
                                   pnl_usdt, pnl_pct, reason)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (self.mode, ts(t), self.symbol, side, price, usdt, qty, fee,
             pnl_usdt, pnl_pct, reason))

    def buy(self, price, t, atr=None, total_value=None, commit=True):
        if self.coin > 0 or self.usdt <= 1:
            return
        # Stop kitna neeche ho?
        if STOP_MODE == "atr" and atr and atr == atr:          # atr == atr: NaN nahi
            stop_dist = ATR_STOP_MULT * atr
            target = price + REWARD_RISK * stop_dist
        else:
            stop_dist = STOP_LOSS * price
            target = price * (1 + TAKE_PROFIT)
        stop_pct = stop_dist / price
        # Kitne paise lagayein? (position sizing)
        invest = self.usdt
        if RISK_PER_TRADE and total_value:
            invest = min(invest, total_value * RISK_PER_TRADE / stop_pct)
        if invest < 1:
            return
        fee = invest * FEE
        self.coin = (invest - fee) / price
        self.entry, self.entry_usdt = price, invest
        self.stop_price, self.target_price = price - stop_dist, target
        self.usdt -= invest
        self.record(t, "BUY", price, invest, self.coin, fee, reason="MA cross")
        self.save_state(commit)
        if self.mode == "paper":
            EVENTS.append(f":large_green_circle: *BUY {self.name}* @ {fmt_price(price)} · ${invest:,.2f} lagaye · "
                          f"stop {fmt_price(self.stop_price)} · target {fmt_price(self.target_price)}")
        log(t, f"{self.name:<4} BUY  @ {price:,.4f}  ({invest:.2f} USDT lagaye, "
               f"stop {self.stop_price:,.4f}, target {self.target_price:,.4f})")

    def sell(self, price, t, reason, commit=True):
        if self.coin <= 0:
            return
        gross = self.coin * price
        fee = gross * FEE
        back = gross - fee
        pnl = back - self.entry_usdt
        pnl_pct = pnl / self.entry_usdt * 100
        self.trades.append(pnl_pct)
        self.record(t, "SELL", price, back, self.coin, fee, pnl, pnl_pct, reason)
        if USE_COOLDOWN:                     # lagataar nuksan ginte raho; 3 pe break
            sk, ck = f"streak:{self.mode}", f"cooldown:{self.mode}"
            if pnl < 0:
                n = int(db.get_meta(self.conn, sk) or 0) + 1
                if n >= COOLDOWN_LOSSES:
                    db.set_meta(self.conn, ck, ts(pd.Timestamp(t) + pd.Timedelta(days=COOLDOWN_DAYS)))
                    n = 0
                db.set_meta(self.conn, sk, str(n))
            else:
                db.set_meta(self.conn, sk, "0")
        self.usdt += back
        self.coin = 0.0
        self.entry, self.entry_usdt = None, None
        self.stop_price, self.target_price = None, None
        self.save_state(commit)
        if self.mode == "paper":
            icon = ":moneybag:" if pnl > 0 else ":small_red_triangle_down:"
            EVENTS.append(f"{icon} *SELL {self.name}* @ {fmt_price(price)} ({reason}) · "
                          f"P/L *{pnl:+.2f} $* ({pnl_pct:+.2f}%)")
        log(t, f"{self.name:<4} SELL @ {price:,.4f}  ({reason})  P/L: {pnl:+.2f} USDT ({pnl_pct:+.2f}%)")

    def check_exit(self, price, t, commit=True):
        if self.coin > 0:
            if price <= self.stop_price:
                self.sell(price, t, "stop-loss", commit)
            elif price >= self.target_price:
                self.sell(price, t, "take-profit", commit)

    def on_candle(self, row, price, t, total_value=None, halted=False, commit=True):
        if row["signal"] == 1 and not halted:
            self.buy(price, t, row.get("atr"), total_value, commit)
        elif row["signal"] == -1:
            self.sell(price, t, "MA cross", commit)

    def value(self, price=None):
        price = price if price is not None else self.last_price
        return self.usdt + (self.coin * price if price else 0)


def kill_switch(total, peak):
    """True = account peak se MAX_DRAWDOWN se zyada gir chuka hai -> naye BUY band."""
    return bool(MAX_DRAWDOWN) and total < peak * (1 - MAX_DRAWDOWN)


def in_cooldown(conn, mode, now):
    """True = pichle kuch nuksan ke baad abhi timeout mein hain -> naye BUY band."""
    if not USE_COOLDOWN:
        return False
    cd = db.get_meta(conn, f"cooldown:{mode}")
    return bool(cd) and ts(now) < cd   # "YYYY-MM-DD HH:MM:SS" ka string compare = waqt ka compare


def save_snapshots(conn, mode, accounts, t):
    rows = [(mode, ts(t), a.last_price, a.value(), a.symbol) for a in accounts if a.last_price]
    rows.append((mode, ts(t), 0, sum(a.value() for a in accounts), db.TOTAL))
    conn.executemany(
        "INSERT INTO snapshots (mode, time, price, value, symbol) VALUES (?, ?, ?, ?, ?)", rows)


def ensure_models(conn, api, now):
    """Har ML_RETRAIN_DAYS baad model dobara train karke DB mein save (live bot ke andar).
    Koi masla ho to purane model (ya koi nahi) ke saath chalta rahta hai."""
    if not USE_ML:
        return
    import ml_model as mlm
    last = db.get_meta(conn, "ml_trained_date")
    if last:
        try:
            if (now.date() - datetime.strptime(last, "%Y-%m-%d").date()).days < ML_RETRAIN_DAYS:
                return
        except Exception:
            pass
    print("ML model dobara train ho raha hai...")
    trained = 0
    for sym in COINS:
        try:
            df = fetch_candles(api, sym, ML_TRAIN_CANDLES)
            model = mlm.train(df)
            if model:
                db.set_meta(conn, f"ml:{sym}", mlm.dumps(model)); trained += 1
        except Exception as e:
            print(f"  {sym} ML train fail: {e}")
    if trained:
        db.set_meta(conn, "ml_trained_date", now.strftime("%Y-%m-%d"))
    conn.commit()
    print(f"ML model train ho gaya ({trained}/{len(COINS)} coins)")


def load_model(conn, symbol):
    if not USE_ML:
        return None
    try:
        import ml_model as mlm
        return mlm.loads(db.get_meta(conn, f"ml:{symbol}"))
    except Exception:
        return None


def tick(api, conn, accounts, quiet=False):
    """Ek round. Return: True agar koi nayi candle band hui thi."""
    now = now_local()
    try:
        ensure_models(conn, api, now)
    except Exception as e:
        print(f"ML train skip (bot normal chal raha hai): {e}")
    candles_needed = max(SLOW_MA, ATR_PERIOD, TREND_MA * 3 if TREND_FILTER else 0) + 5
    new_candle = False
    ml_board = {}
    peak_row = conn.execute("SELECT MAX(value) FROM snapshots WHERE mode = 'paper' AND symbol = ?",
                            (db.TOTAL,)).fetchone()[0]
    peak = max(peak_row or 0, sum(a.start_balance for a in accounts))
    for a in accounts:
        try:
            df = add_signals(fetch_candles(api, a.symbol, candles_needed), ml_model=load_model(conn, a.symbol))
        except Exception as e:
            print(f"{a.name}: {e}")
            continue
        closed = df.iloc[-2]          # last COMPLETE candle
        if "ml_prob" in df.columns and closed.get("ml_prob") == closed.get("ml_prob"):
            ml_board[a.symbol] = round(float(closed["ml_prob"]), 3)
        a.last_price = df["close"].iloc[-1]
        # Signal kitna door hai (dashboard ke liye): band candle ke hisaab se
        a.ma_gap = round((closed["fast"] / closed["slow"] - 1) * 100, 2) if closed["slow"] == closed["slow"] else None
        a.trend_gap = (round((closed["close"] / closed["trend"] - 1) * 100, 2)
                       if TREND_FILTER and "trend" in closed and closed["trend"] == closed["trend"] else None)
        a.check_exit(a.last_price, now)
        if ts(closed["time"]) != a.last_candle:
            a.last_candle = ts(closed["time"])
            total = sum(x.value() for x in accounts)
            halted = kill_switch(total, peak) or in_cooldown(conn, "paper", now)
            if kill_switch(total, peak):
                print(f"KILL SWITCH: account {total:.2f} peak {peak:.2f} se {MAX_DRAWDOWN:.0%} se zyada neeche. Naye BUY band.")
            a.on_candle(closed, a.last_price, now, total, halted)
            new_candle = True
        a.save_state()
    if not any(a.last_price for a in accounts):
        raise RuntimeError("Kisi bhi coin ka data nahi mila")
    if ml_board:
        import json as _json
        db.set_meta(conn, "ml_board", _json.dumps(ml_board))
    save_snapshots(conn, "paper", accounts, now)
    conn.commit()
    notify_after_tick(conn, accounts, now, peak)
    if new_candle or not quiet:
        prices = " | ".join(f"{a.name} {a.last_price:,.2f}" for a in accounts if a.last_price)
        log(now, f"{prices} || Total {sum(a.value() for a in accounts):.2f} USDT")
    return new_candle


def track_source(conn, now):
    """Hisaab rakho ke tick kis ne chalaya, aur Cloudflare chup ho jaye to Slack pe alert do."""
    today, stamp = now.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d %H:%M")
    if TICK_SOURCE == "cloudflare":
        day, _, n = (db.get_meta(conn, "cloudflare_ticks") or "|0").partition("|")
        db.set_meta(conn, "cloudflare_ticks", f"{today}|{int(n) + 1 if day == today else 1}")
        db.set_meta(conn, "last_cloudflare_tick", stamp)
        if db.get_meta(conn, "cloudflare_alerted") == "1":
            notify.send(":white_check_mark: *Cloudflare wapas chal raha hai.* Har ghante ke ticks phir se aa rahe hain.")
            db.set_meta(conn, "cloudflare_alerted", "0")
        return
    last = db.get_meta(conn, "last_cloudflare_tick")
    if last is None:   # Cloudflare ka pehla tick abhi aaya hi nahi
        return
    gap = (now - datetime.strptime(last, "%Y-%m-%d %H:%M")).total_seconds() / 3600
    if gap > CLOUDFLARE_GAP_HOURS and db.get_meta(conn, "cloudflare_alerted") != "1":
        if notify.send(f":rotating_light: *Cloudflare ne tick miss kiya!* Aakhri Cloudflare tick {last} (PKT) "
                       f"pe aaya tha, {gap:.0f} ghante pehle. Yeh tick `{TICK_SOURCE}` se chala. "
                       "Cloudflare dashboard > trade-bot-cron > Logs dekho."):
            db.set_meta(conn, "cloudflare_alerted", "1")


def cloudflare_header(conn, now):
    """Khulase ke upar wali line: aaj Cloudflare se kitne ticks aaye."""
    last = db.get_meta(conn, "last_cloudflare_tick")
    if last is None:
        return ":grey_question: *Cloudflare se abhi koi tick nahi aaya*"
    today = now.strftime("%Y-%m-%d")
    day, _, n = (db.get_meta(conn, "cloudflare_ticks") or "|0").partition("|")
    got = int(n) if day == today else 0
    expected = now.hour + (1 if now.minute >= 12 else 0)   # Cloudflare har ghante minute 12 pe
    icon = ":cloud:" if got >= expected - 1 else ":warning:"
    return f"{icon} *Cloudflare se chal raha hai* · aaj {got}/{expected} ticks · aakhri {last[11:]} PKT"


def notify_after_tick(conn, accounts, now, peak):
    """Slack: is round ke trades, kill switch, aur roz raat ka khulasa."""
    track_source(conn, now)
    total = sum(a.value() for a in accounts)
    start = sum(a.start_balance for a in accounts)
    msgs = list(EVENTS)
    EVENTS.clear()

    halted = kill_switch(total, peak)
    if halted and db.get_meta(conn, "halted") != "1":
        msgs.append(f":octagonal_sign: *Kill switch ON.* Account ${total:,.2f} apne peak ${peak:,.2f} se "
                    f"{MAX_DRAWDOWN:.0%} se zyada gira. Naye buy band. Dobara shuru: Actions se `reset`.")
    db.set_meta(conn, "halted", "1" if halted else "0")

    if msgs:
        msgs.append(f"Account: *${total:,.2f}* ({(total / start - 1) * 100:+.2f}%)")
        notify.send("\n".join(msgs))

    today = now.strftime("%Y-%m-%d")
    if now.hour >= SUMMARY_HOUR and db.get_meta(conn, "summary_date") != today:
        t = conn.execute(
            """SELECT SUM(side = 'BUY') AS buys, SUM(side = 'SELL') AS sells,
                      COALESCE(SUM(CASE WHEN side = 'SELL' THEN pnl_usdt END), 0) AS pnl
               FROM trades WHERE mode = 'paper' AND substr(time, 1, 10) = ?""", (today,)).fetchone()
        holding = [a.name for a in accounts if a.coin > 0]
        best = max(accounts, key=lambda a: a.value() - a.start_balance)
        worst = min(accounts, key=lambda a: a.value() - a.start_balance)
        text = "\n".join([
            cloudflare_header(conn, now),
            f":bar_chart: *Aaj ka khulasa, {today}*",
            f"Account: *${total:,.2f}* (shuru ${start:,.0f} se {(total / start - 1) * 100:+.2f}%)",
            f"Aaj: {t['buys'] or 0} buy, {t['sells'] or 0} sell, band trades ka P/L {t['pnl']:+.2f} $",
            f"Hold mein: {', '.join(holding) if holding else 'koi nahi (sab wait)'}",
            f"Sabse acha: {best.name} {best.value() - best.start_balance:+.2f} $ · "
            f"sabse kamzor: {worst.name} {worst.value() - worst.start_balance:+.2f} $",
        ] + ([":octagonal_sign: Kill switch ON hai."] if halted else []))
        if notify.send(text) or not os.environ.get("SLACK_WEBHOOK_URL"):
            db.set_meta(conn, "summary_date", today)


def run_tick():
    conn = db.connect()
    accounts = [CoinAccount(conn, "paper", sym) for sym in COINS]
    tick(Binance(), conn, accounts)


def paper():
    api, conn = Binance(), db.connect()
    accounts = [CoinAccount(conn, "paper", sym) for sym in COINS]
    print(f"Paper trading shuru: {', '.join(COINS)} | {TIMEFRAME}  (Ctrl+C se band)\n")
    try:
        while True:
            try:
                tick(api, conn, accounts, quiet=True)
            except Exception as e:
                print(f"Masla: {e}")
            time.sleep(CHECK_EVERY_SEC)
    except KeyboardInterrupt:
        print(f"\nBand. Total: {sum(a.value() for a in accounts):.2f} USDT (DB mein save hai)")


def backtest():
    api, conn = Binance(), db.connect()
    db.reset_mode(conn, "backtest")   # har backtest fresh
    accounts, frames = [], {}
    ml = None
    if USE_ML:
        try:
            import ml_model as ml
        except Exception as e:
            print(f"ML off backtest mein ({e})"); ml = None
    for sym in COINS:
        print(f"{sym} ka data aa raha hai...")
        raw = fetch_candles(api, sym, BACKTEST_CANDLES)
        prob = ml.walk_forward_prob(raw) if ml else None   # imaandaar: sirf guzre data pe train
        frames[sym] = add_signals(raw, ml_prob=prob).set_index("time")
        accounts.append(CoinAccount(conn, "backtest", sym))

    times = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    peak = max_dd = 0.0
    curve = []
    for t in times:
        for a in accounts:
            a.last_price = frames[a.symbol].at[t, "close"]
        for a in accounts:
            row = frames[a.symbol].loc[t]
            a.check_exit(row["close"], t, commit=False)
            total = sum(x.value() for x in accounts)
            a.on_candle(row, row["close"], t, total, kill_switch(total, peak) or in_cooldown(conn, "backtest", t), commit=False)
        total = sum(x.value() for x in accounts)
        curve.append(total)
        peak = max(peak, total)
        max_dd = max(max_dd, 1 - total / peak)
        save_snapshots(conn, "backtest", accounts, t)
    for a in accounts:                    # aakhri candle pe signal kitna door tha (board ke liye)
        last = frames[a.symbol].iloc[-1]
        a.ma_gap = round((last["fast"] / last["slow"] - 1) * 100, 2)
        a.trend_gap = round((last["close"] / last["trend"] - 1) * 100, 2) if "trend" in last else None
        a.save_state(commit=False)
    conn.commit()

    print("\n================== RESULT ==================")
    print(f"Period: {times[0]}  ->  {times[-1]}  ({TIMEFRAME}, stop {STOP_MODE}, "
          f"risk {RISK_PER_TRADE or 'full'}, kill switch {MAX_DRAWDOWN or 'off'})")
    print(f"{'Coin':<6}{'Shuru':>9}{'Aakhir':>10}{'Bot %':>9}{'Hold %':>9}{'Trades':>8}{'Win %':>8}")
    for a in accounts:
        f = frames[a.symbol]
        hold = (f["close"].iloc[-1] / f["close"].iloc[SLOW_MA] - 1) * 100
        wins = sum(1 for p in a.trades if p > 0)
        wr = f"{wins / len(a.trades) * 100:.0f}" if a.trades else "-"
        print(f"{a.name:<6}{a.start_balance:>9.2f}{a.value():>10.2f}"
              f"{(a.value() / a.start_balance - 1) * 100:>+9.2f}{hold:>+9.2f}"
              f"{len(a.trades):>8}{wr:>8}")
    start = sum(a.start_balance for a in accounts)
    end = sum(a.value() for a in accounts)
    print(f"{'TOTAL':<6}{start:>9.2f}{end:>10.2f}{(end / start - 1) * 100:>+9.2f}")
    print(f"Max drawdown (peak se sabse bari girawat): {max_dd * 100:.1f}%")
    rets = [curve[i] / curve[i - 1] - 1 for i in range(1, len(curve)) if curve[i - 1]]
    if len(rets) > 10:
        import math
        mean = sum(rets) / len(rets)
        sd = math.sqrt(sum((r - mean) ** 2 for r in rets) / (len(rets) - 1))
        total_trades = sum(len(a.trades) for a in accounts)
        if sd:
            sh = mean / sd * math.sqrt(365 * 6)
            warn = "  (kam trades, bharosa kam)" if total_trades < 10 else ""
            print(f"Sharpe (risk ke hisaab se return): {sh:.2f}{warn}")
    print("============================================")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tick"
    if cmd == "paper":
        paper()
    elif cmd == "backtest":
        backtest()
    elif cmd == "reset":
        db.reset_mode(db.connect(), "paper")
        print("Paper account reset ho gaya.")
    elif cmd == "tick":
        run_tick()
    else:
        sys.exit(f"Unknown command: {cmd}  (tick | paper | backtest | reset)")
