import numpy as np
import pandas as pd
import pytest

from kt2.backtest import BacktestConfig, run_backtest, walk_forward
from kt2.sample_data import generate_sample


@pytest.fixture(scope="module")
def sample_result():
    df = generate_sample(2000, seed=42)
    return run_backtest(df, BacktestConfig())


def test_backtest_runs_and_produces_trades(sample_result):
    assert sample_result.summary()["total_trades"] > 0
    assert len(sample_result.equity_curve) >= 2


def test_every_trade_respects_min_rr(sample_result):
    for t in sample_result.trades:
        reward = abs(t.target - t.entry)
        risk = abs(t.entry - t.stop)
        assert reward / risk >= 2.0 - 1e-9


def test_accounting_identity(sample_result):
    s = sample_result.summary()
    total_pnl = sum(t.pnl for t in sample_result.trades)
    assert s["total_pnl"] == pytest.approx(total_pnl)
    assert s["final_equity"] == pytest.approx(10_000.0 + total_pnl)
    # Equity curve ends at the final equity.
    assert sample_result.equity_curve["equity"].iloc[-1] == pytest.approx(
        s["final_equity"]
    )


def test_win_rate_and_r_consistency(sample_result):
    s = sample_result.summary()
    wins = [t for t in sample_result.trades if t.pnl > 0]
    assert s["wins"] == len(wins)
    assert s["win_rate_pct"] == pytest.approx(
        100.0 * len(wins) / len(sample_result.trades)
    )
    rs = [t.r_multiple for t in sample_result.trades]
    assert s["average_r"] == pytest.approx(float(np.mean(rs)))


def test_max_drawdown_not_negative(sample_result):
    s = sample_result.summary()
    assert s["max_drawdown"] >= 0
    equity = sample_result.equity_curve["equity"]
    assert s["max_drawdown"] <= equity.max() - equity.min() + 1e-6


def test_tiny_dataset_is_safe():
    df = generate_sample(20)
    result = run_backtest(df, BacktestConfig())
    assert result.summary()["total_trades"] == 0


def test_walk_forward_shape():
    df = generate_sample(2000, seed=42)
    rows = walk_forward(df, BacktestConfig(), n_windows=3)
    assert len(rows) == 3
    for row in rows:
        assert "out_of_sample_trades" in row
        assert "in_sample_expectancy_r" in row
    # Windows are sequential: each OOS starts after the previous one ends.
    starts = [r["out_of_sample_start"] for r in rows]
    assert starts == sorted(starts)


def test_min_score_filter_reduces_or_keeps_trades():
    df = generate_sample(2000, seed=42)
    loose = run_backtest(df, BacktestConfig(min_score=40))
    strict = run_backtest(df, BacktestConfig(min_score=90))
    assert strict.summary()["total_trades"] <= loose.summary()["total_trades"]
