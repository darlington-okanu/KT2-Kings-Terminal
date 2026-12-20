from kt2.structure import detect_structure_events, find_swings, trend_at
from conftest import make_df


def test_find_swings(flat_then_spike):
    swings = find_swings(flat_then_spike, left=2, right=2)
    kinds = {(s.kind, s.price) for s in swings}
    assert ("high", 110.0) in kinds
    assert ("low", 90.0) in kinds


def test_swing_labels_hh_and_ll():
    df = make_df(
        [
            (100, 102, 99, 100),
            (100, 102, 99, 100),
            (100, 105, 99, 100),  # first swing high 105
            (100, 102, 99, 100),
            (100, 102, 99, 100),
            (100, 110, 99, 100),  # higher high 110 -> HH
            (100, 102, 99, 100),
            (100, 102, 99, 100),
            (100, 103, 95, 100),  # first swing low 95
            (100, 102, 99, 100),
            (100, 102, 99, 100),
            (100, 103, 92, 100),  # lower low 92 -> LL
            (100, 102, 99, 100),
            (100, 102, 99, 100),
        ]
    )
    swings = find_swings(df, left=2, right=2)
    labels = [s.label for s in swings if s.label]
    assert "HH" in labels
    assert "LL" in labels


def test_bos_bullish_event():
    # Swing high at 110, then a candle closes above it -> bullish break.
    df = make_df(
        [
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 110, 99, 100),  # swing high 110
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 112, 100, 111),  # close 111 > 110: break
            (100, 112, 100, 111),
        ]
    )
    swings = find_swings(df, left=2, right=2)
    events = detect_structure_events(df, swings)
    assert events, "expected at least one structure event"
    assert events[0].direction == "bullish"
    assert events[0].level == 110.0
    assert trend_at(events, len(df) - 1) == "bullish"


def test_no_event_without_close_through():
    # Wicks above the swing high but closes below it: no BOS.
    df = make_df(
        [
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 110, 99, 100),
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 115, 100, 105),  # wick to 115, close 105 < 110
            (100, 112, 100, 104),
        ]
    )
    swings = find_swings(df, left=2, right=2)
    events = detect_structure_events(df, swings)
    assert events == []
