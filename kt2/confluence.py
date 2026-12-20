"""Confluence scoring: how well do the signals line up?

No single signal in KT-2 is a trade. A candidate setup earns points
from independent factors, up to 100. There are two scoring modes.

EXTENDED mode — the Fibonacci factor and/or the support/resistance
zone factor switched on (both are optional extras, off by default
everywhere — backtester, CLI and web UI):

    Liquidity sweep in the trade direction ......... 25
    Structure agrees (BOS/CHoCH in direction, or
      a CHoCH flipping toward the direction) ....... 20
    Unmitigated FVG aligned with the direction,
      at or near the entry price ................... 15
    Higher-timeframe bias agrees ................... 10
    A target level exists with room to reach it .... 10
    Entry inside the Fibonacci retracement zone
      of the most recent impulse leg ............... 10
    Entry just off a support/resistance zone ....... 10
                                                   ---
    Total                                           100

A factor that is switched off simply scores 0 — the other weights do
not change.

LEGACY mode — both extra factors off (the original KT-2 scoring,
and the default everywhere):

    Liquidity sweep ................................ 30
    Structure agrees ............................... 25
    Unmitigated FVG ................................ 20
    Higher-timeframe bias agrees ................... 15
    A target level exists .......................... 10
                                                   ---
    Total                                           100

The Fibonacci factor looks at the most recent completed impulse leg
(the last confirmed swing low -> swing high for a long, mirrored for
a short) and measures where the entry sits in its retracement:
inside the 61.8%-78.6% "optimal trade entry" zone scores the full
10, the neighbouring bands (50%-61.8% and 78.6%-88.6%) score 5.

The zone factor clusters confirmed swing highs into resistance zones
and swing lows into support zones (levels within 0.1% of each other
cluster; a zone's strength is its touch count). A long whose entry
sits within 0.15% above the nearest support zone scores 10 if that
zone has been touched 2+ times, 5 if only once. Shorts mirror this
against the nearest resistance zone above.

Both extra factors use ONLY swing points already confirmed at the
setup's entry candle — a swing at position p is confirmed once its
``right`` candles exist (p + swing_right <= entry position) — so
there is no lookahead, exactly like the rest of KT-2.

The backtester only takes setups scoring at or above a configurable
threshold (default 50) *and* passing the 1:2 risk filter in risk.py.
The score is a ranking device, not a probability — a score of 80
does not mean an 80% chance of winning.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .fvg import FVG, active_fvgs
from .liquidity import Sweep
from .structure import StructureEvent, Swing, trend_at

# Legacy weights (both extra factors off).
POINTS_SWEEP = 30
POINTS_STRUCTURE = 25
POINTS_FVG = 20
POINTS_HTF_BIAS = 15
POINTS_TARGET = 10

# Extended weights (Fibonacci and/or zone factor on). A toggled-off
# factor scores 0; these weights stay the same either way.
EXT_POINTS_SWEEP = 25
EXT_POINTS_STRUCTURE = 20
EXT_POINTS_FVG = 15
EXT_POINTS_HTF_BIAS = 10
EXT_POINTS_TARGET = 10
POINTS_FIB = 10
POINTS_ZONE = 10

# Fibonacci retracement bands (fractions of the impulse leg).
FIB_OTE_LO = 0.618  # "optimal trade entry" zone: 61.8% ...
FIB_OTE_HI = 0.786  # ... to 78.6% scores full points
FIB_NEAR_LO = 0.50  # neighbouring bands score half points
FIB_NEAR_HI = 0.886

# Support/resistance zone construction.
ZONE_CLUSTER_PCT = 0.1  # levels within 0.1% of each other cluster
ZONE_NEAR_PCT = 0.15  # entry within 0.15% of the zone edge scores


@dataclass
class ConfluenceResult:
    score: int
    direction: str  # "long" or "short"
    breakdown: dict[str, int] = field(default_factory=dict)

    def explain(self) -> str:
        parts = ", ".join(f"{k} +{v}" for k, v in self.breakdown.items() if v)
        return f"{self.score}/100 ({parts or 'no factors'})"


@dataclass
class Setup:
    """A candidate trade produced by the confluence engine."""

    pos: int  # candle position where the setup triggered (the sweep candle)
    time: pd.Timestamp
    direction: str  # "long" or "short"
    entry: float  # close of the trigger candle
    invalidation: float  # sweep extreme the stop must sit beyond
    score: int
    breakdown: dict[str, int]


def _confirmed_swings(
    swings: list[Swing], pos: int, swing_right: int
) -> list[Swing]:
    """Swings usable at candle ``pos`` with no lookahead.

    A swing at position p is only known once its ``right`` confirming
    candles have printed, i.e. when p + swing_right <= pos.
    """
    return [s for s in swings if s.pos + swing_right <= pos]


def fib_retracement(
    direction: str,
    pos: int,
    entry: float,
    swings: list[Swing],
    swing_right: int = 2,
) -> float | None:
    """Where ``entry`` sits in the retracement of the last impulse leg.

    The leg is the most recent *completed* impulse in the trade
    direction, built only from swings confirmed at candle ``pos``:

    - long:  the most recent confirmed swing high, and the most
      recent confirmed swing low before it (leg low -> high);
      retracement = (leg_high - entry) / (leg_high - leg_low).
    - short: mirrored — the most recent confirmed swing low, and the
      most recent confirmed swing high before it (leg high -> low);
      retracement = (entry - leg_low) / (leg_high - leg_low).

    Returns a fraction (0 = no retracement, 1 = full retracement),
    or None when no valid leg exists.
    """
    confirmed = _confirmed_swings(swings, pos, swing_right)
    if direction == "long":
        highs = [s for s in confirmed if s.kind == "high"]
        if not highs:
            return None
        leg_high = highs[-1]
        lows_before = [
            s for s in confirmed if s.kind == "low" and s.pos < leg_high.pos
        ]
        if not lows_before:
            return None
        leg_low = lows_before[-1]
        if leg_high.price <= leg_low.price:
            return None
        return (leg_high.price - entry) / (leg_high.price - leg_low.price)
    else:  # short
        lows = [s for s in confirmed if s.kind == "low"]
        if not lows:
            return None
        leg_low = lows[-1]
        highs_before = [
            s for s in confirmed if s.kind == "high" and s.pos < leg_low.pos
        ]
        if not highs_before:
            return None
        leg_high = highs_before[-1]
        if leg_high.price <= leg_low.price:
            return None
        return (entry - leg_low.price) / (leg_high.price - leg_low.price)


def fib_points(
    direction: str,
    pos: int,
    entry: float,
    swings: list[Swing],
    swing_right: int = 2,
) -> int:
    """Fibonacci factor points for a setup (0, 5 or POINTS_FIB)."""
    r = fib_retracement(direction, pos, entry, swings, swing_right)
    if r is None:
        return 0
    if FIB_OTE_LO <= r <= FIB_OTE_HI:
        return POINTS_FIB
    if FIB_NEAR_LO <= r < FIB_OTE_LO or FIB_OTE_HI < r <= FIB_NEAR_HI:
        return POINTS_FIB // 2
    return 0


@dataclass
class Zone:
    """A support or resistance zone clustered from swing points."""

    kind: str  # "support" (from swing lows) or "resistance" (swing highs)
    low: float  # bottom of the price band
    high: float  # top of the price band
    touches: int  # how many swing points formed the zone

    @property
    def center(self) -> float:
        return (self.low + self.high) / 2.0


def build_zones(
    swings: list[Swing],
    pos: int,
    swing_right: int = 2,
    cluster_pct: float = ZONE_CLUSTER_PCT,
) -> list[Zone]:
    """Cluster confirmed swing points into support/resistance zones.

    Swing lows form support zones, swing highs resistance zones.
    Levels within ``cluster_pct`` percent of a cluster's running mean
    belong to the same zone; a zone's strength is its touch count.
    Only swings confirmed at candle ``pos`` are used (no lookahead).
    """
    confirmed = _confirmed_swings(swings, pos, swing_right)
    zones: list[Zone] = []
    for kind, swing_kind in (("support", "low"), ("resistance", "high")):
        prices = sorted(s.price for s in confirmed if s.kind == swing_kind)
        cluster: list[float] = []
        for price in prices:
            if cluster:
                mean = sum(cluster) / len(cluster)
                if abs(price - mean) / mean * 100.0 > cluster_pct:
                    zones.append(
                        Zone(kind, min(cluster), max(cluster), len(cluster))
                    )
                    cluster = []
            cluster.append(price)
        if cluster:
            zones.append(Zone(kind, min(cluster), max(cluster), len(cluster)))
    return zones


def zone_points(
    direction: str,
    pos: int,
    entry: float,
    swings: list[Swing],
    swing_right: int = 2,
    near_pct: float = ZONE_NEAR_PCT,
) -> int:
    """Support/resistance factor points for a setup (0, 5 or POINTS_ZONE).

    Long: the nearest support zone at or below the entry. If the entry
    sits within ``near_pct`` percent above that zone's top edge (or
    inside the zone), it scores POINTS_ZONE when the zone has 2+
    touches, half points for a single touch. Short mirrors this
    against the nearest resistance zone at or above the entry.
    """
    zones = build_zones(swings, pos, swing_right)
    if direction == "long":
        candidates = [z for z in zones if z.kind == "support" and z.low <= entry]
        if not candidates:
            return 0
        zone = max(candidates, key=lambda z: z.high)  # nearest below entry
        gap_pct = max(0.0, (entry - zone.high) / zone.high * 100.0)
    else:  # short
        candidates = [z for z in zones if z.kind == "resistance" and z.high >= entry]
        if not candidates:
            return 0
        zone = min(candidates, key=lambda z: z.low)  # nearest above entry
        gap_pct = max(0.0, (zone.low - entry) / zone.low * 100.0)
    if gap_pct > near_pct:
        return 0
    return POINTS_ZONE if zone.touches >= 2 else POINTS_ZONE // 2


def score_setup(
    direction: str,
    pos: int,
    price: float,
    sweeps: list[Sweep],
    events: list[StructureEvent],
    fvgs: list[FVG],
    htf_bias: str | None,
    has_target: bool,
    sweep_lookback: int = 5,
    swings: list[Swing] | None = None,
    use_fib: bool = False,
    use_zone: bool = False,
    swing_right: int = 2,
) -> ConfluenceResult:
    """Score one candidate setup at candle ``pos``.

    ``direction`` is 'long'/'short'; the signals use their own
    'bullish'/'bearish' wording, so we translate once here.

    ``use_fib`` / ``use_zone`` switch on the Fibonacci and
    support/resistance factors. If either is on, the extended weight
    table applies (see the module docstring) and a switched-off
    factor simply scores 0. With both off, the legacy weights apply
    and the original scoring is reproduced exactly. ``swings`` is
    only needed by the two extra factors.
    """
    want = "bullish" if direction == "long" else "bearish"
    breakdown: dict[str, int] = {}

    if use_fib or use_zone:
        w_sweep = EXT_POINTS_SWEEP
        w_structure = EXT_POINTS_STRUCTURE
        w_fvg = EXT_POINTS_FVG
        w_htf_bias = EXT_POINTS_HTF_BIAS
        w_target = EXT_POINTS_TARGET
    else:
        w_sweep = POINTS_SWEEP
        w_structure = POINTS_STRUCTURE
        w_fvg = POINTS_FVG
        w_htf_bias = POINTS_HTF_BIAS
        w_target = POINTS_TARGET

    # 1) A sweep in our direction within the last few candles.
    recent_sweeps = [
        s for s in sweeps if s.direction == want and 0 <= pos - s.pos <= sweep_lookback
    ]
    if recent_sweeps:
        breakdown["sweep"] = w_sweep

    # 2) Structure: most recent event at/before pos agrees with us.
    #    A CHoCH *toward* our direction is the strongest version, but
    #    any agreeing event (BOS continuation included) earns points.
    past_events = [e for e in events if e.pos <= pos]
    if past_events and past_events[-1].direction == want:
        breakdown["structure"] = w_structure

    # 3) An unmitigated FVG in our direction whose zone is near price
    #    (price inside the zone, or within 0.25% of it).
    for g in active_fvgs(fvgs, pos):
        if g.direction != want:
            continue
        tolerance = price * 0.0025
        if g.bottom - tolerance <= price <= g.top + tolerance:
            breakdown["fvg"] = w_fvg
            break

    # 4) Higher-timeframe bias agrees (neutral earns nothing either way).
    if htf_bias is not None and htf_bias == want:
        breakdown["htf_bias"] = w_htf_bias

    # 5) There is an opposing level to target.
    if has_target:
        breakdown["target"] = w_target

    # 6) Fibonacci retracement of the most recent impulse leg.
    if use_fib:
        pts = fib_points(direction, pos, price, swings or [], swing_right)
        if pts:
            breakdown["fib"] = pts

    # 7) Entry just off a support/resistance zone.
    if use_zone:
        pts = zone_points(direction, pos, price, swings or [], swing_right)
        if pts:
            breakdown["zone"] = pts

    return ConfluenceResult(
        score=sum(breakdown.values()), direction=direction, breakdown=breakdown
    )


def generate_setups(
    df: pd.DataFrame,
    swings: list[Swing],
    events: list[StructureEvent],
    fvgs: list[FVG],
    sweeps: list[Sweep],
    htf_bias: str | None = None,
    min_score: int = 50,
    use_fib: bool = False,
    use_zone: bool = False,
    swing_right: int = 2,
) -> list[Setup]:
    """Scan for setups: every sweep is a candidate trigger.

    The trade direction is *against* the sweep's failed move — a
    bullish sweep (lows raided, close back up) sets up a long; a
    bearish sweep sets up a short. Entry is the trigger candle's
    close; invalidation is the sweep's wick extreme.
    """
    from .risk import next_target  # local import to avoid a cycle

    closes = df["close"].to_numpy()
    setups: list[Setup] = []

    for sweep in sweeps:
        direction = "long" if sweep.direction == "bullish" else "short"
        entry = float(closes[sweep.pos])
        target = next_target(direction, entry, swings, sweep.pos)
        result = score_setup(
            direction=direction,
            pos=sweep.pos,
            price=entry,
            sweeps=sweeps,
            events=events,
            fvgs=fvgs,
            htf_bias=htf_bias,
            has_target=target is not None,
            swings=swings,
            use_fib=use_fib,
            use_zone=use_zone,
            swing_right=swing_right,
        )
        if result.score >= min_score:
            setups.append(
                Setup(
                    pos=sweep.pos,
                    time=sweep.time,
                    direction=direction,
                    entry=entry,
                    invalidation=sweep.extreme,
                    score=result.score,
                    breakdown=result.breakdown,
                )
            )
    return setups
