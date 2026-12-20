"""Liquidity sweeps and equal highs / equal lows.

Liquidity tends to rest just beyond obvious levels — stop orders
above swing highs and below swing lows, and around *equal* highs or
lows (double tops/bottoms), where two swings print at almost the
same price.

A *sweep* happens when price pokes beyond such a level (grabbing
that liquidity) but then closes back inside it:

- Bearish sweep: a candle's high trades above a prior swing high,
  but the candle closes at or below that high. Buyers above the level
  were trapped; the move up failed.
- Bullish sweep: a candle's low trades below a prior swing low, but
  the candle closes at or above that low. The move down failed.

Sweeps are treated here as potential reversal signals — they are
one ingredient in the confluence score, never a trade on their own.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .structure import Swing


@dataclass
class Sweep:
    """One liquidity sweep."""

    pos: int  # candle that did the sweeping
    time: pd.Timestamp
    direction: str  # "bullish" (swept a low) or "bearish" (swept a high)
    level: float  # the swing price that was swept
    extreme: float  # wick extreme: low for bullish, high for bearish
    swing_pos: int  # position of the swing that was swept


def find_equal_levels(
    swings: list[Swing], tol_pct: float = 0.05
) -> list[tuple[Swing, Swing]]:
    """Find pairs of same-kind swings at (almost) the same price.

    ``tol_pct`` is the allowed difference as a percentage of price
    (0.05% on gold at $2,300 is about $1.15).
    """
    pairs: list[tuple[Swing, Swing]] = []
    by_kind: dict[str, list[Swing]] = {"high": [], "low": []}
    for s in swings:
        by_kind[s.kind].append(s)
    for kind_swings in by_kind.values():
        for a, b in zip(kind_swings, kind_swings[1:]):
            if abs(a.price - b.price) / a.price * 100.0 <= tol_pct:
                pairs.append((a, b))
    return pairs


def detect_sweeps(
    df: pd.DataFrame, swings: list[Swing], max_age: int = 100
) -> list[Sweep]:
    """Detect sweeps of prior swing highs and lows.

    Only the *first* sweep of each swing is recorded, and swings older
    than ``max_age`` candles before the sweep candle are ignored —
    very old levels are stale.
    """
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    times = df.index

    sweeps: list[Sweep] = []
    swept_swing_positions: set[int] = set()

    swing_highs = [s for s in swings if s.kind == "high"]
    swing_lows = [s for s in swings if s.kind == "low"]

    for i in range(len(df)):
        # Bearish sweep: wick above a prior swing high, close back below it.
        for s in swing_highs:
            if s.pos >= i or i - s.pos > max_age or s.pos in swept_swing_positions:
                continue
            if highs[i] > s.price and closes[i] <= s.price:
                sweeps.append(
                    Sweep(i, times[i], "bearish", s.price, float(highs[i]), s.pos)
                )
                swept_swing_positions.add(s.pos)
                break

        # Bullish sweep: wick below a prior swing low, close back above it.
        for s in swing_lows:
            if s.pos >= i or i - s.pos > max_age or s.pos in swept_swing_positions:
                continue
            if lows[i] < s.price and closes[i] >= s.price:
                sweeps.append(
                    Sweep(i, times[i], "bullish", s.price, float(lows[i]), s.pos)
                )
                swept_swing_positions.add(s.pos)
                break

    sweeps.sort(key=lambda s: s.pos)
    return sweeps
