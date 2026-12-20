"""Fair Value Gap (FVG) detection.

A fair value gap is a three-candle pattern where price moved so fast
that the first and third candles do not overlap, leaving a "gap" in
fair value that price often comes back to fill later.

- Bullish FVG: candle 3's low is *above* candle 1's high.
  Gap zone = [candle 1 high, candle 3 low].
- Bearish FVG: candle 3's high is *below* candle 1's low.
  Gap zone = [candle 3 high, candle 1 low].

A gap is *mitigated* (filled) once price trades back through the far
edge of the zone: for a bullish gap, a later low at or below the
zone's bottom; for a bearish gap, a later high at or above the top.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class FVG:
    """One fair value gap. ``pos`` is the middle candle's position."""

    pos: int
    time: pd.Timestamp
    direction: str  # "bullish" or "bearish"
    bottom: float
    top: float
    mitigated: bool = False
    mitigated_pos: int | None = None

    @property
    def size(self) -> float:
        return self.top - self.bottom

    def contains(self, price: float) -> bool:
        return self.bottom <= price <= self.top


def detect_fvgs(df: pd.DataFrame, min_size: float = 0.0) -> list[FVG]:
    """Detect all FVGs in ``df`` and mark which ones were later mitigated."""
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    times = df.index
    fvgs: list[FVG] = []

    for i in range(1, len(df) - 1):
        # Bullish: third candle's low above first candle's high.
        if lows[i + 1] > highs[i - 1]:
            gap = FVG(
                pos=i,
                time=times[i],
                direction="bullish",
                bottom=float(highs[i - 1]),
                top=float(lows[i + 1]),
            )
            if gap.size >= min_size:
                fvgs.append(gap)
        # Bearish: third candle's high below first candle's low.
        elif highs[i + 1] < lows[i - 1]:
            gap = FVG(
                pos=i,
                time=times[i],
                direction="bearish",
                bottom=float(highs[i + 1]),
                top=float(lows[i - 1]),
            )
            if gap.size >= min_size:
                fvgs.append(gap)

    # Second pass: has price come back and filled each gap?
    for gap in fvgs:
        for j in range(gap.pos + 2, len(df)):
            if gap.direction == "bullish" and lows[j] <= gap.bottom:
                gap.mitigated = True
                gap.mitigated_pos = j
                break
            if gap.direction == "bearish" and highs[j] >= gap.top:
                gap.mitigated = True
                gap.mitigated_pos = j
                break

    return fvgs


def active_fvgs(fvgs: list[FVG], pos: int) -> list[FVG]:
    """Gaps that existed at candle ``pos`` and were not yet mitigated then.

    This is the no-lookahead view used by the backtester: a gap only
    counts once its third candle has closed (pos + 1 <= pos), and it
    stops counting once mitigated.
    """
    out = []
    for g in fvgs:
        if g.pos + 1 > pos:
            continue
        if g.mitigated and g.mitigated_pos is not None and g.mitigated_pos <= pos:
            continue
        out.append(g)
    return out
