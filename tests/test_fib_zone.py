"""Focused tests for the Fibonacci and support/resistance factors."""

import pandas as pd

from kt2.confluence import (
    build_zones,
    fib_points,
    fib_retracement,
    score_setup,
    zone_points,
)
from kt2.liquidity import Sweep
from kt2.structure import StructureEvent, Swing

T = pd.Timestamp("2024-01-01")


def sw(pos, price, kind):
    return Swing(pos, T, price, kind)


# --- Fibonacci ---------------------------------------------------------------
#
# Long leg: swing low 100 @ pos 0, swing high 200 @ pos 5. With the
# default swing_right=2 the high is confirmed at pos 7.
LONG_LEG = [sw(0, 100.0, "low"), sw(5, 200.0, "high")]
# Short leg: swing high 200 @ pos 0, swing low 100 @ pos 5.
SHORT_LEG = [sw(0, 200.0, "high"), sw(5, 100.0, "low")]


def test_fib_ote_zone_full_points_long():
    # Entry 130: retracement (200-130)/100 = 0.70 — inside 61.8%-78.6%.
    assert fib_retracement("long", 10, 130.0, LONG_LEG) == 0.70
    assert fib_points("long", 10, 130.0, LONG_LEG) == 10


def test_fib_partial_zones_long():
    # 55% retracement: in the 50%-61.8% neighbouring band -> 5.
    assert fib_points("long", 10, 145.0, LONG_LEG) == 5
    # 85% retracement: in the 78.6%-88.6% neighbouring band -> 5.
    assert fib_points("long", 10, 115.0, LONG_LEG) == 5
    # 10% retracement: far too shallow -> 0.
    assert fib_points("long", 10, 190.0, LONG_LEG) == 0


def test_fib_short_mirrors_long():
    # Entry 170 on a 200 -> 100 leg: (170-100)/100 = 0.70 — OTE zone.
    assert fib_retracement("short", 10, 170.0, SHORT_LEG) == 0.70
    assert fib_points("short", 10, 170.0, SHORT_LEG) == 10
    assert fib_points("short", 10, 155.0, SHORT_LEG) == 5


def test_fib_no_leg_scores_zero():
    assert fib_retracement("long", 10, 130.0, []) is None
    assert fib_points("long", 10, 130.0, []) == 0
    # A high with no low before it is not a leg.
    assert fib_points("long", 10, 130.0, [sw(5, 200.0, "high")]) == 0
    # A low with no high before it is not a short leg.
    assert fib_points("short", 10, 170.0, [sw(5, 100.0, "low")]) == 0


def test_fib_no_lookahead():
    # The swing high @ pos 5 is only confirmed at pos 7 (right=2).
    # At pos 6 there is no usable leg yet.
    assert fib_retracement("long", 6, 130.0, LONG_LEG) is None
    assert fib_points("long", 6, 130.0, LONG_LEG) == 0
    # At pos 7 the leg exists and the OTE entry scores in full.
    assert fib_points("long", 7, 130.0, LONG_LEG) == 10
    # Later swings must not leak into an earlier setup either: a new
    # leg (low 90 @ 18, high 300 @ 20) is invisible at pos 10, so the
    # retracement still comes from the 100 -> 200 leg.
    later = LONG_LEG + [sw(18, 90.0, "low"), sw(20, 300.0, "high")]
    assert fib_retracement("long", 10, 130.0, later) == 0.70
    assert fib_points("long", 10, 130.0, later) == 10


# --- Support / resistance zones ------------------------------------------------

def test_zone_clustering_and_touch_counts():
    swings = [sw(0, 100.00, "low"), sw(4, 100.05, "low"), sw(8, 105.00, "low")]
    zones = build_zones(swings, pos=20)
    supports = [z for z in zones if z.kind == "support"]
    assert len(supports) == 2
    strong = [z for z in supports if z.touches == 2]
    assert len(strong) == 1
    assert strong[0].low == 100.00
    assert strong[0].high == 100.05


def test_zone_strong_support_full_points_long():
    swings = [sw(0, 100.00, "low"), sw(4, 100.05, "low"), sw(8, 105.00, "low")]
    # Entry 100.15 is ~0.1% above the 2-touch zone's top edge (100.05).
    assert zone_points("long", 20, 100.15, swings) == 10


def test_zone_single_touch_partial_points():
    swings = [sw(0, 100.0, "low")]
    # Entry ~0.1% above a 1-touch support zone -> half points.
    assert zone_points("long", 10, 100.10, swings) == 5


def test_zone_resistance_mirror_short():
    swings = [sw(0, 200.00, "high"), sw(4, 200.10, "high")]
    # Entry 199.85 is 0.075% below the 2-touch resistance zone.
    assert zone_points("short", 10, 199.85, swings) == 10


def test_zone_nothing_nearby_scores_zero():
    swings = [sw(0, 100.0, "low"), sw(4, 100.05, "low")]
    # Entry 120 is nowhere near the support zone at ~100.
    assert zone_points("long", 10, 120.0, swings) == 0
    # No swings at all -> no zones -> 0, and no crash.
    assert zone_points("long", 10, 100.0, []) == 0
    assert zone_points("short", 10, 100.0, []) == 0


def test_zone_no_lookahead():
    swings = [sw(8, 100.0, "low")]
    # The low @ pos 8 is confirmed at pos 10 (right=2): invisible at 9.
    assert zone_points("long", 9, 100.05, swings) == 0
    assert zone_points("long", 10, 100.05, swings) == 5


# --- Scoring integration -------------------------------------------------------

def test_extended_weights_when_a_factor_is_on():
    sweeps = [Sweep(10, T, "bullish", 90.0, 88.0, 5)]
    events = [StructureEvent(9, T, "CHoCH", "bullish", 95.0)]
    from kt2.fvg import FVG

    fvgs = [FVG(9, T, "bullish", 99.0, 101.0)]
    result = score_setup(
        direction="long", pos=10, price=100.0, sweeps=sweeps,
        events=events, fvgs=fvgs, htf_bias="bullish", has_target=True,
        swings=[], use_fib=True, use_zone=True,
    )
    # Extended table: 25 + 20 + 15 + 10 + 10 = 80; no swings, so the
    # fib and zone factors score 0 and add no keys.
    assert result.breakdown == {
        "sweep": 25, "structure": 20, "fvg": 15, "htf_bias": 10, "target": 10,
    }
    assert result.score == 80


def test_fib_appears_in_breakdown():
    sweeps = [Sweep(10, T, "bullish", 90.0, 88.0, 5)]
    events = [StructureEvent(9, T, "CHoCH", "bullish", 95.0)]
    result = score_setup(
        direction="long", pos=10, price=130.0, sweeps=sweeps,
        events=events, fvgs=[], htf_bias=None, has_target=False,
        swings=LONG_LEG, use_fib=True,
    )
    assert result.breakdown["fib"] == 10
    assert result.breakdown["sweep"] == 25
    assert result.breakdown["structure"] == 20
    assert result.score == 55


def test_zone_appears_in_breakdown():
    sweeps = [Sweep(10, T, "bullish", 90.0, 88.0, 5)]
    result = score_setup(
        direction="long", pos=10, price=100.10, sweeps=sweeps,
        events=[], fvgs=[], htf_bias=None, has_target=False,
        swings=[sw(0, 100.0, "low")], use_zone=True,
    )
    assert result.breakdown == {"sweep": 25, "zone": 5}
    assert result.score == 30
