"""Risk management: stop-loss, take-profit, R multiples, position size.

KT-2's rules, kept deliberately strict:

1. The stop-loss goes *beyond* the invalidation point — for a long
   trade after a bullish sweep, that is just below the sweep's low.
   If price goes back there, the idea was wrong. Full stop.
2. The take-profit is the next opposing liquidity/structure level —
   for a long, the nearest swing high above entry that offers enough
   reward (see below).
3. Minimum reward-to-risk is 1:2. If the distance to the target is
   less than twice the distance to the stop, the setup is rejected.
   No exceptions, no "but it looks good".
4. Position size comes from a fixed percentage of the account risked
   per trade: size = (account * risk%) / distance-to-stop.
   For XAUUSD, 1 unit = 1 troy ounce, so a $1 move = $1 per unit.
"""

from __future__ import annotations

from dataclasses import dataclass

from .structure import Swing

MIN_RR = 2.0  # minimum reward-to-risk KT-2 will accept


@dataclass
class TradePlan:
    """A fully specified trade: where in, where out, how big."""

    direction: str  # "long" or "short"
    entry: float
    stop: float
    target: float
    rr: float  # reward-to-risk ratio, e.g. 2.5 means target is 2.5x the risk
    risk_per_unit: float  # dollars risked per 1 oz if the stop is hit
    size_units: float  # position size in ounces
    risk_amount: float  # total dollars at risk if the stop is hit

    @property
    def is_long(self) -> bool:
        return self.direction == "long"


def next_target(
    direction: str, entry: float, swings: list[Swing], before_pos: int
) -> float | None:
    """Nearest opposing swing level beyond ``entry``, using only
    swings confirmed at or before ``before_pos`` (no lookahead).

    Long: the lowest swing high that is above entry.
    Short: the highest swing low that is below entry.
    """
    if direction == "long":
        candidates = [
            s.price for s in swings if s.kind == "high" and s.pos <= before_pos and s.price > entry
        ]
        return min(candidates) if candidates else None
    else:
        candidates = [
            s.price for s in swings if s.kind == "low" and s.pos <= before_pos and s.price < entry
        ]
        return max(candidates) if candidates else None


def plan_trade(
    direction: str,
    entry: float,
    invalidation: float,
    target: float | None,
    account_size: float = 10_000.0,
    risk_pct: float = 1.0,
    min_rr: float = MIN_RR,
    buffer: float | None = None,
) -> TradePlan | None:
    """Build a trade plan, or return None if it fails the RR filter.

    ``invalidation`` is the sweep/structure extreme the stop must sit
    beyond (the sweep low for a long, the sweep high for a short).
    ``buffer`` is how far beyond it the stop goes; by default a small
    fraction of price so normal noise does not clip the stop.
    """
    if target is None or account_size <= 0 or risk_pct <= 0:
        return None
    if buffer is None:
        buffer = max(0.10, entry * 0.0002)  # ~$0.46 at $2,300

    if direction == "long":
        stop = invalidation - buffer
        risk_per_unit = entry - stop
        reward_per_unit = target - entry
    elif direction == "short":
        stop = invalidation + buffer
        risk_per_unit = stop - entry
        reward_per_unit = entry - target
    else:
        raise ValueError(f"direction must be 'long' or 'short', got {direction!r}")

    if risk_per_unit <= 0 or reward_per_unit <= 0:
        return None

    rr = reward_per_unit / risk_per_unit
    if rr < min_rr:
        return None  # fails the minimum 1:2 filter

    risk_amount = account_size * (risk_pct / 100.0)
    size_units = risk_amount / risk_per_unit

    return TradePlan(
        direction=direction,
        entry=float(entry),
        stop=float(stop),
        target=float(target),
        rr=float(rr),
        risk_per_unit=float(risk_per_unit),
        size_units=float(size_units),
        risk_amount=float(risk_amount),
    )
