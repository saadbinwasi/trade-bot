"""
Coin screening: naye coins bot mein daalne se pehle unka backtest.
Asal database ko nahi chhedta (alag temp file use karta hai).

  python bot/screen_coins.py
"""

import os
import tempfile

import db
import trading_bot as tb

CANDIDATES = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
              "DOGE/USDT", "ADA/USDT", "LINK/USDT", "AVAX/USDT", "LTC/USDT",
              "TRX/USDT", "DOT/USDT", "SUI/USDT"]

if __name__ == "__main__":
    db.DB_PATH = os.path.join(tempfile.mkdtemp(), "screen.db")
    tb.COINS = CANDIDATES
    tb.MAX_DRAWDOWN = None   # har coin ko alag parakhna hai, poore portfolio ka kill switch nahi
    print("Screening:", ", ".join(c.split("/")[0] for c in CANDIDATES))
    tb.backtest()
    print("Rule: purane 5 rahenge. Naye 5: DOGE, ADA, LINK, AVAX, LTC. "
          "Jo -15% se bura ho uski jagah TRX, phir DOT, phir SUI.")
