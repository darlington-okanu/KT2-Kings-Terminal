"""Market structure: swing points, HH/HL/LH/LL labels, BOS and CHoCH.

A *swing high* is a candle whose high is higher than the ``left``
candles before it and the ``right`` candles after it (a fractal).
Swing lows are the mirror image.

Comparing consecutive swings gives the classic structure labels:

- HH — higher high      HL — higher low
- LH — lower high       LL — lower low

A run of HH + HL is an uptrend; LH + LL is a downtrend.

Two events matter for trading:

- BOS (break of structure): price closes through the most recent
  swing in the direction of the existing trend — trend continuation.
- CHoCH (change of character): price closes through the most recent
  swing *against* the existing trend — first sign of a reversal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Swing:
    """One swing high or swing low."""

    pos: int  # integer position in the DataFrame (0-based)
    time: pd.Timestamp
    price: float
    kind: str  # "high" or "low"
    label: str = ""  # "HH"/"LH" for highs, "HL"/"LL" for lows


@dataclass
class StructureEvent:
    """A BOS or CHoCH event."""

    pos: int
    time: pd.Timestamp
    kind: str  # "BOS" or "CHoCH"
    direction: str  # "bullish" (broke up) or "bearish" (broke down)
    level: float  # the swing price that was broken


def find_swings(df: pd.DataFrame, left: int = 2, right: int = 2) -> list[Swing]:
    """Find swing highs and lows using a simple fractal rule."""
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    times = df.index
    swings: list[Swing] = []

    for i in range(left, len(df) - right):
        window_high = highs[i - left : i + right + 1]
        window_low = lows[i - left : i + right + 1]
        if highs[i] == window_high.max() and list(window_high).count(highs[i]) == 1:
            swings.append(Swing(i, times[i], float(highs[i]), "high"))
        if lows[i] == window_low.min() and list(window_low).count(lows[i]) == 1:
            swings.append(Swing(i, times[i], float(lows[i]), "low"))

    swings.sort(key=lambda s: s.pos)
    _label_swings(swings)
    return swings


def _label_swings(swings: list[Swing]) -> None:
    """Fill in HH/LH and HL/LL labels, comparing like with like."""
    last_high: Swing | None = None
    last_low: Swing | None = None
    for s in swings:
        if s.kind == "high":
            if last_high is not None:
                s.label = "HH" if s.price > last_high.price else "LH"
            last_high = s
        else:
            if last_low is not None:
                s.label = "HL" if s.price > last_low.price else "LL"
            last_low = s


def detect_structure_events(
    df: pd.DataFrame, swings: list[Swing]
) -> list[StructureEvent]:
    """Detect BOS and CHoCH events from closes through swing levels.

    We walk the candles in order, always knowing the most recent
    *confirmed* swing high and low (a swing is only usable once its
    ``right`` candles exist, which ``find_swings`` already guarantees
    by position). When the close crosses a level we record an event
    and then wait for a fresh swing beyond that point before the same
    level can trigger again.
    """
    closes = df["close"].to_numpy()
    times = df.index
    events: list[StructureEvent] = []

    trend: str | None = None  # "bullish", "bearish", or None (unknown)
    swing_by_pos: dict[int, Swing] = {s.pos: s for s in swings}
    last_high: Swing | None = None
    last_low: Swing | None = None
    broken_high_pos = -1
    broken_low_pos = -1

    for i in range(len(df)):
        if i in swing_by_pos:
            s = swing_by_pos[i]
            if s.kind == "high":
                last_high = s
            else:
                last_low = s

        # Close above the last swing high?
        if (
            last_high is not None
            and last_high.pos < i
            and last_high.pos != broken_high_pos
            and closes[i] > last_high.price
            and (i == 0 or closes[i - 1] <= last_high.price)
        ):
            kind = "CHoCH" if trend == "bearish" else "BOS"
            events.append(
                StructureEvent(i, times[i], kind, "bullish", last_high.price)
            )
            trend = "bullish"
            broken_high_pos = last_high.pos

        # Close below the last swing low?
        if (
            last_low is not None
            and last_low.pos < i
            and last_low.pos != broken_low_pos
            and closes[i] < last_low.price
            and (i == 0 or closes[i - 1] >= last_low.price)
        ):
            kind = "CHoCH" if trend == "bullish" else "BOS"
            events.append(
                StructureEvent(i, times[i], kind, "bearish", last_low.price)
            )
            trend = "bearish"
            broken_low_pos = last_low.pos

    return events


def trend_at(events: list[StructureEvent], pos: int) -> str | None:
    """Return the trend in force at candle ``pos`` ('bullish'/'bearish'/None)."""
    trend = None
    for e in events:
        if e.pos > pos:
            break
        trend = e.direction
    return trend
