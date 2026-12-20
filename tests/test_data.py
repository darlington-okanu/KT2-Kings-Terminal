import pandas as pd
import pytest

from kt2.data import candles_from_text, resample_candles
from kt2.sample_data import generate_sample


def test_load_plain_csv():
    text = (
        "time,open,high,low,close,volume\n"
        "2024-01-01 00:00,100,102,99,101,500\n"
        "2024-01-01 01:00,101,103,100,102,600\n"
    )
    df = candles_from_text(text)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 2
    assert df["close"].iloc[-1] == 102.0


def test_load_mt5_style_csv():
    # MT5 export: angle-bracket headers, separate date/time, tab separated.
    text = (
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\n"
        "2024.01.02\t09:00:00\t2062.10\t2065.00\t2060.00\t2064.00\t1234\n"
        "2024.01.02\t10:00:00\t2064.00\t2066.00\t2061.00\t2062.00\t1100\n"
    )
    df = candles_from_text(text)
    assert len(df) == 2
    assert df["open"].iloc[0] == pytest.approx(2062.10)
    assert df["volume"].iloc[0] == 1234.0  # tick volume used as volume


def test_load_missing_column_raises():
    with pytest.raises(ValueError):
        candles_from_text("time,open,high,low\n2024-01-01,1,2,0.5\n")


def test_resample_m15_to_h1():
    times = pd.date_range("2024-01-01", periods=8, freq="15min")
    df = pd.DataFrame(
        {
            "open": [100.0] * 8,
            "high": [101.0, 105.0, 102.0, 103.0, 104.0, 102.0, 101.0, 106.0],
            "low": [99.0] * 8,
            "close": [100.5, 101.5, 102.5, 103.5, 104.5, 103.0, 102.0, 105.0],
            "volume": [10.0] * 8,
        },
        index=times,
    )
    df.index.name = "time"
    h1 = resample_candles(df, "H1")
    assert len(h1) == 2
    assert h1["high"].iloc[0] == 105.0  # max of the first four M15 highs
    assert h1["close"].iloc[0] == 103.5  # last close of the hour
    assert h1["volume"].iloc[0] == 40.0  # summed


def test_resample_unknown_timeframe():
    df = generate_sample(100)
    with pytest.raises(ValueError):
        resample_candles(df, "H9")


def test_sample_data_shape_and_ohlc_sanity():
    df = generate_sample(500, seed=7)
    assert len(df) == 500
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    # Same seed -> identical data (reproducibility matters).
    pd.testing.assert_frame_equal(df, generate_sample(500, seed=7))
