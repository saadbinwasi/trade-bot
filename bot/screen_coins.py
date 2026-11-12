"""
Coin screening: naye coins bot mein daalne se pehle unka backtest.
Asal database ko nahi chhedta (alag temp file use karta hai).

  python bot/screen_coins.py
"""

import os
import tempfile

import db
import trading_bot as tb

CANDIDATES = tb.COINS + ["PAXG/USDT"]   # PAXG = gold ki keemat follow karta hai

if __name__ == "__main__":
    db.DB_PATH = os.path.join(tempfile.mkdtemp(), "screen.db")
    tb.COINS = CANDIDATES
    tb.MAX_DRAWDOWN = None   # har coin ko alag parakhna hai, poore portfolio ka kill switch nahi
    print("Screening:", ", ".join(c.split("/")[0] for c in CANDIDATES))
    tb.backtest()
    print("Rule (test se pehle tay): PAXG tab add hoga jab us ka Bot % 0 ya zyada ho "
          "AUR abhi ke 10 coins ke average se behtar ho.")
