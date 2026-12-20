import pytest

from kt2.confluence import score_setup
from kt2.fvg import FVG
from kt2.liquidity import Sweep
from kt2.risk import MIN_RR, next_target, plan_trade
from kt2.structure import StructureEvent, Swing
import pandas as pd

T = pd.Timestamp("2024-01-01")


# --- risk.py -----------------------------------------------------------------

def test_plan_trade_long_rr_and_size():
    # Entry 100, invalidation 95 -> stop just below 95 (buffer 0.10 at
    # this price: max(0.10, 100*0.0002) = 0.10), so stop = 94.90,
    # risk/unit = 5.10. Target 115 -> reward 15 -> RR ~2.94.
    plan = plan_trade("long", entry=100.0, invalidation=95.0, target=115.0,
                      account_size=10_000.0, risk_pct=1.0)
    assert plan is not None
    assert plan.stop == pytest.approx(94.90)
    assert plan.rr == pytest.approx(15.0 / 5.10)
    assert plan.risk_amount == pytest.approx(100.0)  # 1% of 10,000
    assert plan.size_units == pytest.approx(100.0 / 5.10)


def test_plan_trade_rejected_below_min_rr():
    # Target only 108: reward 8 vs risk 5.10 -> RR ~1.57 < 2. Reject.
    plan = plan_trade("long", entry=100.0, invalidation=95.0, target=108.0)
    assert plan is None


def test_plan_trade_short():
    plan = plan_trade("short", entry=100.0, invalidation=105.0, target=85.0,
                      account_size=10_000.0, risk_pct=1.0)
    assert plan is not None
    assert plan.stop == pytest.approx(105.10)
    assert plan.rr >= MIN_RR


def test_plan_trade_no_target():
    assert plan_trade("long", 100.0, 95.0, None) is None


def test_next_target_long_and_short():
    swings = [
        Swing(1, T, 120.0, "high"),
        Swing(2, T, 90.0, "low"),
        Swing(3, T, 110.0, "high"),
        Swing(4, T, 80.0, "low"),
    ]
    # Long from 100: nearest swing high above is 110.
    assert next_target("long", 100.0, swings, before_pos=10) == 110.0
    # Short from 100: nearest swing low below is 90.
    assert next_target("short", 100.0, swings, before_pos=10) == 90.0
    # No lookahead: swings after before_pos are invisible.
    assert next_target("long", 100.0, swings, before_pos=0) is None


# --- confluence.py -------------------------------------------------------------

def test_score_full_house():
    sweeps = [Sweep(10, T, "bullish", 90.0, 88.0, 5)]
    events = [StructureEvent(9, T, "CHoCH", "bullish", 95.0)]
    fvgs = [FVG(9, T, "bullish", 99.0, 101.0)]
    result = score_setup(
        direction="long", pos=10, price=100.0, sweeps=sweeps,
        events=events, fvgs=fvgs, htf_bias="bullish", has_target=True,
    )
    assert result.score == 100
    assert result.breakdown == {
        "sweep": 30, "structure": 25, "fvg": 20, "htf_bias": 15, "target": 10,
    }


def test_score_nothing_lines_up():
    result = score_setup(
        direction="long", pos=10, price=100.0, sweeps=[], events=[],
        fvgs=[], htf_bias="bearish", has_target=False,
    )
    assert result.score == 0


def test_score_opposing_structure_gives_no_structure_points():
    events = [StructureEvent(9, T, "BOS", "bearish", 95.0)]
    result = score_setup(
        direction="long", pos=10, price=100.0, sweeps=[], events=events,
        fvgs=[], htf_bias=None, has_target=False,
    )
    assert "structure" not in result.breakdown
