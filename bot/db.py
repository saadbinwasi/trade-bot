"""SQLite database helpers (bot, export aur local dashboard sab isko use karte hain)."""

import os
import sqlite3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "data", "trades.db")
TOTAL = "ALL"   # snapshots mein poore account ki value is naam se save hoti hai


def _columns(conn, table):
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]


def connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    # Purane database ko naye format mein badlo
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    if "state" in tables:
        cols = _columns(conn, "state")
        if "symbol" not in cols:
            conn.execute("DROP TABLE state")
        else:
            for col in ("last_candle", "stop_price", "target_price", "ma_gap", "trend_gap"):
                if col not in cols:
                    conn.execute(f"ALTER TABLE state ADD COLUMN {col} {'TEXT' if col == 'last_candle' else 'REAL'}")
    if "snapshots" in tables and "symbol" not in _columns(conn, "snapshots"):
        conn.execute("ALTER TABLE snapshots ADD COLUMN symbol TEXT NOT NULL DEFAULT 'ALL'")
    conn.commit()

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS trades (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            mode        TEXT NOT NULL,          -- 'paper' ya 'backtest'
            time        TEXT NOT NULL,          -- 'YYYY-MM-DD HH:MM:SS'
            symbol      TEXT NOT NULL,          -- 'BTC/USDT'
            side        TEXT NOT NULL,          -- 'BUY' ya 'SELL'
            price       REAL NOT NULL,
            usdt        REAL NOT NULL,          -- BUY: kitne lagaye, SELL: kitne wapas aaye
            qty         REAL NOT NULL,
            fee         REAL NOT NULL,
            pnl_usdt    REAL,                   -- sirf SELL pe
            pnl_pct     REAL,
            reason      TEXT
        );
        CREATE TABLE IF NOT EXISTS snapshots (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            mode        TEXT NOT NULL,
            time        TEXT NOT NULL,
            price       REAL NOT NULL,
            value       REAL NOT NULL,
            symbol      TEXT NOT NULL DEFAULT 'ALL'   -- coin, ya 'ALL' = poora account
        );
        CREATE TABLE IF NOT EXISTS state (
            mode          TEXT NOT NULL,
            symbol        TEXT NOT NULL,
            start_balance REAL NOT NULL,
            usdt          REAL NOT NULL,
            coin          REAL NOT NULL,
            entry         REAL,
            entry_usdt    REAL,
            last_candle   TEXT,                 -- aakhri candle jis pe signal check hua
            stop_price    REAL,                 -- is price pe stop-loss lagega
            target_price  REAL,                 -- is price pe take-profit lagega
            ma_gap        REAL,                 -- tez MA dheemi MA se kitna % upar (+) ya neeche (-)
            trend_gap     REAL,                 -- price EMA(200) se kitna % upar (+) ya neeche (-)
            PRIMARY KEY (mode, symbol)
        );
        CREATE TABLE IF NOT EXISTS meta (
            key         TEXT PRIMARY KEY,       -- e.g. 'summary_date', 'halted'
            value       TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_trades_mode_time ON trades(mode, time);
        CREATE INDEX IF NOT EXISTS idx_snap_mode_sym ON snapshots(mode, symbol, id);
        """
    )
    return conn


def reset_mode(conn, mode):
    for table in ("trades", "snapshots", "state"):
        conn.execute(f"DELETE FROM {table} WHERE mode = ?", (mode,))
    for key in (f"streak:{mode}", f"cooldown:{mode}"):
        conn.execute("DELETE FROM meta WHERE key = ?", (key,))
    conn.commit()


def get_meta(conn, key, default=None):
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn, key, value):
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(value)))
    conn.commit()
