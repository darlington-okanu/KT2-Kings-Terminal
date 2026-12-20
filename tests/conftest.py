"""Shared helpers for the KT-2 test suite."""

import pandas as pd
import pytest


def make_df(rows):
    """Build a candle DataFrame from (open, high, low, close) tuples."""
    times = pd.date_range("2024-01-01", periods=len(rows), freq="1h")
    df = pd.DataFrame(
        rows, columns=["open", "high", "low", "close"], index=times, dtype=float
    )
    df["volume"] = 1000.0
    df.index.name = "time"
    return df


@pytest.fixture
def flat_then_spike():
    """Mostly flat candles with one obvious swing high and swing low."""
    return make_df(
        [
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 110, 99, 100),  # swing high @ 110 (pos 2)
            (100, 101, 99, 100),
            (100, 101, 99, 100),
            (100, 101, 90, 100),  # swing low @ 90 (pos 5)
            (100, 101, 99, 100),
            (100, 101, 99, 100),
        ]
    )
