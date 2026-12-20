"""KT-2 — King's Terminal 2.

A research and backtesting tool for XAUUSD (gold).

Research only: KT-2 does not connect to any broker, does not place
orders, and does not trade live. It reads candle data, detects common
market-structure concepts (swings, breaks of structure, fair value
gaps, liquidity sweeps), scores how well those signals line up, and
backtests the resulting rules on historical data you supply.
"""

__version__ = "0.1.0"
