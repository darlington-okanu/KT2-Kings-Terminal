from kt2.fvg import active_fvgs, detect_fvgs
from conftest import make_df


def test_bullish_fvg_detected():
    df = make_df(
        [
            (100, 101, 99, 100),  # candle 1: high 101
            (100, 104, 100, 103),  # candle 2: the impulsive one
            (103, 105, 103, 104),  # candle 3: low 103 > 101 -> gap [101, 103]
            (104, 105, 103, 104),
        ]
    )
    fvgs = detect_fvgs(df)
    bullish = [g for g in fvgs if g.direction == "bullish"]
    assert len(bullish) == 1
    assert bullish[0].bottom == 101.0
    assert bullish[0].top == 103.0
    assert bullish[0].mitigated is False


def test_bearish_fvg_detected_and_mitigated():
    df = make_df(
        [
            (100, 101, 99, 100),  # candle 1: low 99
            (100, 100, 96, 97),  # candle 2
            (97, 97, 95, 96),  # candle 3: high 97 < 99 -> gap [97, 99]
            (96, 100, 95, 99),  # later high 100 >= 99 -> mitigated
        ]
    )
    fvgs = detect_fvgs(df)
    bearish = [g for g in fvgs if g.direction == "bearish"]
    assert len(bearish) == 1
    assert bearish[0].bottom == 97.0
    assert bearish[0].top == 99.0
    assert bearish[0].mitigated is True
    assert bearish[0].mitigated_pos == 3


def test_no_fvg_when_candles_overlap():
    df = make_df([(100, 102, 99, 101)] * 6)
    assert detect_fvgs(df) == []


def test_active_fvgs_excludes_mitigated():
    df = make_df(
        [
            (100, 101, 99, 100),
            (100, 100, 96, 97),
            (97, 97, 95, 96),
            (96, 100, 95, 99),  # mitigation candle
            (99, 100, 98, 99),
        ]
    )
    fvgs = detect_fvgs(df)
    bearish = [g for g in fvgs if g.direction == "bearish"]
    assert active_fvgs(bearish, pos=2) != []  # existed, not yet mitigated
    assert active_fvgs(bearish, pos=4) == []  # mitigated by now
