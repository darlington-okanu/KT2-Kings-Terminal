"""Data loading and timeframe resampling.

KT-2 works with a single, simple candle format everywhere:

    time, open, high, low, close, volume

``time`` is a timestamp, the rest are numbers. Every loader in this
module returns a pandas DataFrame with a sorted ``DatetimeIndex``
called ``time`` and float columns ``open, high, low, close, volume``.

The loader is deliberately tolerant because real-world exports are
messy — in particular MetaTrader 5 (MT5) exports, which look like::

    <DATE>  <TIME>  <OPEN>  <HIGH>  <LOW>  <CLOSE>  <TICKVOL>  <VOL>  <SPREAD>
    2024.01.02  09:00:00  2062.10 ...

with tab or semicolon separators and separate date/time columns.
"""

from __future__ import annotations

import io

import pandas as pd

# Columns KT-2 needs, in order.
REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]

# Map our timeframe labels to pandas resample rules.
TIMEFRAME_RULES = {
    "M1": "1min",
    "M5": "5min",
    "M15": "15min",
    "M30": "30min",
    "H1": "1h",
    "H4": "4h",
    "D1": "1D",
    "W1": "1W",
}


def _clean_name(name: str) -> str:
    """Normalise a raw column name: '<TICKVOL>' -> 'tickvol'."""
    return str(name).strip().strip("<>").strip().lower()


def load_candles(source) -> pd.DataFrame:
    """Load candles from a CSV file path (or file-like object).

    Handles plain KT-2 CSVs and MT5-style exports. Raises ValueError
    with a readable message if the file cannot be understood.
    """
    # MT5 exports may be tab-, semicolon- or comma-separated. Let pandas
    # sniff the separator; fall back to the python engine if needed.
    try:
        raw = pd.read_csv(source, sep=None, engine="python")
    except Exception:
        if hasattr(source, "seek"):
            source.seek(0)
        raw = pd.read_csv(source, sep=",")

    raw.columns = [_clean_name(c) for c in raw.columns]

    # --- Build the timestamp -------------------------------------------------
    if "datetime" in raw.columns:
        time = pd.to_datetime(raw["datetime"])
    elif "date" in raw.columns and "time" in raw.columns:
        # MT5 style: separate date and time columns.
        time = pd.to_datetime(
            raw["date"].astype(str) + " " + raw["time"].astype(str)
        )
    elif "time" in raw.columns:
        time = pd.to_datetime(raw["time"])
    elif "date" in raw.columns:
        time = pd.to_datetime(raw["date"])
    else:
        raise ValueError(
            "Could not find a time column. Expected 'time', 'datetime', "
            "or MT5-style 'date' + 'time' columns."
        )

    # --- Pick the price/volume columns --------------------------------------
    data = {"time": time}
    for col in ["open", "high", "low", "close"]:
        if col not in raw.columns:
            raise ValueError(f"Missing required column: {col!r}")
        data[col] = pd.to_numeric(raw[col], errors="coerce")

    # Volume: prefer a real volume column, then MT5 tick volume.
    if "volume" in raw.columns:
        data["volume"] = pd.to_numeric(raw["volume"], errors="coerce")
    elif "tickvol" in raw.columns:
        data["volume"] = pd.to_numeric(raw["tickvol"], errors="coerce")
    elif "vol" in raw.columns:
        data["volume"] = pd.to_numeric(raw["vol"], errors="coerce")
    else:
        data["volume"] = 0.0

    df = pd.DataFrame(data)
    df = df.dropna(subset=["time", "open", "high", "low", "close"])
    df = df.sort_values("time").drop_duplicates(subset="time")
    df = df.set_index("time")
    df.index.name = "time"
    return df.astype(float)


def load_csv(path: str) -> pd.DataFrame:
    """Load candles from a CSV file on disk."""
    return load_candles(path)


def candles_from_text(text: str) -> pd.DataFrame:
    """Load candles from a string — handy in tests and notebooks."""
    return load_candles(io.StringIO(text))


def resample_candles(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample candles to a (usually higher) timeframe.

    Example: M15 candles -> H1 or H4. Aggregation follows the standard
    OHLCV rules: first open, highest high, lowest low, last close,
    summed volume. Empty periods are dropped.
    """
    key = timeframe.upper()
    if key not in TIMEFRAME_RULES:
        raise ValueError(
            f"Unknown timeframe {timeframe!r}. "
            f"Choose one of: {', '.join(TIMEFRAME_RULES)}"
        )
    rule = TIMEFRAME_RULES[key]
    out = (
        df.resample(rule)
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna(subset=["open", "high", "low", "close"])
    )
    return out
