"""Synthetic sample data so KT-2 runs out of the box.

The generator builds plausible-looking XAUUSD hourly candles with a
seeded random walk that switches between trending and ranging
regimes. It is *not* real market data and must never be treated as
such — it exists so you can run every command immediately, before
you have exported any real candles of your own.

Because the seed is fixed, everyone gets the same sample data and
the same backtest numbers, which makes the examples in the README
reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_sample(
    n_candles: int = 4000,
    seed: int = 42,
    start_price: float = 2300.0,
    start_time: str = "2024-01-01 00:00:00",
) -> pd.DataFrame:
    """Generate ``n_candles`` of synthetic hourly XAUUSD candles."""
    rng = np.random.default_rng(seed)

    closes = np.empty(n_candles)
    price = start_price
    drift = 0.0
    volatility = 3.0  # typical hourly point-to-point noise, in dollars

    for i in range(n_candles):
        # Occasionally switch regime: trend up, trend down, or range.
        if rng.random() < 0.01:
            drift = rng.choice([-0.55, -0.25, 0.0, 0.25, 0.55])
            volatility = float(rng.uniform(2.0, 5.0))
        step = drift + rng.normal(0.0, volatility)
        price = max(100.0, price + step)
        closes[i] = price

    # Build OHLC around the close-to-close path.
    opens = np.empty(n_candles)
    opens[0] = start_price
    opens[1:] = closes[:-1]

    intrabar = np.abs(rng.normal(0.0, volatility * 0.7, n_candles))
    highs = np.maximum(opens, closes) + intrabar
    lows = np.minimum(opens, closes) - np.abs(
        rng.normal(0.0, volatility * 0.7, n_candles)
    )
    volume = rng.integers(500, 5000, n_candles).astype(float)

    times = pd.date_range(start=start_time, periods=n_candles, freq="1h")
    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volume,
        },
        index=times,
    )
    df.index.name = "time"
    return df.astype(float)


def write_sample_csv(path: str, **kwargs) -> pd.DataFrame:
    """Generate sample data and write it to ``path`` as a KT-2 CSV."""
    df = generate_sample(**kwargs)
    df.to_csv(path, index_label="time")
    return df


if __name__ == "__main__":  # pragma: no cover - manual helper
    out = "sample_xauusd_h1.csv"
    write_sample_csv(out)
    print(f"Wrote {out}")
