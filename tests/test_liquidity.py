from kt2.liquidity import detect_sweeps, find_equal_levels
from kt2.structure import find_swings
from conftest import make_df


def _base_with_swing_high():
    return make_df(
        [
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 110, 99, 100),  # swing high 110 at pos 2
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 101, 99, 100),
        ]
    )


def test_bearish_sweep_wick_above_close_back():
    df = _base_with_swing_high()
    # Replace last candle: wick to 112 but close at 105 (back below 110).
    df.iloc[6] = [105, 112, 100, 105, 1000.0]
    swings = find_swings(df, left=2, right=2)
    sweeps = detect_sweeps(df, swings)
    bearish = [s for s in sweeps if s.direction == "bearish"]
    assert len(bearish) == 1
    assert bearish[0].level == 110.0
    assert bearish[0].extreme == 112.0
    assert bearish[0].pos == 6


def test_no_sweep_when_close_holds_above():
    df = _base_with_swing_high()
    df.iloc[6] = [105, 112, 100, 111, 1000.0]  # closes above 110: a break, not a sweep
    swings = find_swings(df, left=2, right=2)
    sweeps = detect_sweeps(df, swings)
    assert [s for s in sweeps if s.direction == "bearish"] == []


def test_bullish_sweep_of_swing_low():
    df = make_df(
        [
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 101, 90, 100),  # swing low 90 at pos 2
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (95, 100, 88, 95),  # wick to 88, close 95 back above 90
        ]
    )
    swings = find_swings(df, left=2, right=2)
    sweeps = detect_sweeps(df, swings)
    bullish = [s for s in sweeps if s.direction == "bullish"]
    assert len(bullish) == 1
    assert bullish[0].extreme == 88.0


def test_equal_highs_detected():
    df = make_df(
        [
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 110, 99, 100),  # swing high 110.0
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 110.05, 99, 100),  # swing high 110.05 — equal within 0.05%
            (100, 101, 99, 100),
            (100, 101, 99, 100),
        ]
    )
    swings = find_swings(df, left=2, right=2)
    pairs = find_equal_levels(swings, tol_pct=0.05)
    assert len(pairs) == 1
