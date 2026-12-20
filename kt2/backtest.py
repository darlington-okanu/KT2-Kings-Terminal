"""Event-driven backtester with walk-forward analysis.

How a backtest runs:

1. Detect swings, structure events, FVGs and sweeps on the data.
2. Walk the candles in order. Each sweep is a candidate setup; it is
   scored by the confluence engine (with the higher-timeframe trend
   as it stood *at that moment* — no lookahead).
3. Setups that pass the score threshold are planned with risk.py:
   structural stop, next opposing level as target, minimum 1:2 RR.
4. One trade at a time. Entry is the trigger candle's close, adjusted
   for spread and slippage. Each later candle is checked for stop or
   target; if both are touched in one candle, the stop is assumed
   first (the conservative choice).
5. Results are reported in R (multiples of the amount risked) as
   well as in account currency.

Costs live in ONE place: ``BacktestConfig`` below. Change the spread
and slippage there and nowhere else.

Walk-forward analysis splits the data into sequential windows. For
each window, the preceding window is the "in-sample" period and the
window itself is "out-of-sample": the same fixed rules are run on
both and reported side by side, so you can see whether performance
on unseen data resembles performance on the data before it. KT-2's
rules have no fitted parameters, so nothing is optimised in-sample —
the split is purely a consistency check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .confluence import score_setup
from .data import resample_candles
from .fvg import detect_fvgs
from .liquidity import detect_sweeps
from .risk import next_target, plan_trade
from .structure import detect_structure_events, find_swings, trend_at


@dataclass
class BacktestConfig:
    """All backtest knobs in one place."""

    account_size: float = 10_000.0
    risk_pct: float = 1.0  # % of account risked per trade
    min_score: int = 50  # minimum confluence score to take a setup
    min_rr: float = 2.0  # minimum reward-to-risk (see risk.py)
    spread: float = 0.35  # XAUUSD spread assumption, in dollars
    slippage: float = 0.10  # per-side slippage assumption, in dollars
    swing_left: int = 2
    swing_right: int = 2
    htf_timeframe: str = "H4"  # higher timeframe used for bias
    use_fib: bool = False  # Fibonacci retracement factor (optional extra)
    use_zone: bool = False  # support/resistance zone factor (optional extra)
    # Both off by default: scoring uses the original legacy weights
    # (see confluence.py). Turn either on to add that factor.


@dataclass
class Trade:
    entry_pos: int
    entry_time: pd.Timestamp
    exit_pos: int
    exit_time: pd.Timestamp
    direction: str
    entry: float
    stop: float
    target: float
    size_units: float
    exit_price: float
    exit_reason: str  # "target", "stop", or "end_of_data"
    pnl: float  # account currency
    r_multiple: float  # pnl / amount risked
    score: int


@dataclass
class BacktestResult:
    config: BacktestConfig
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)

    def summary(self) -> dict:
        """Headline statistics. All values are plain, checkable maths."""
        n = len(self.trades)
        if n == 0:
            return {
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate_pct": 0.0,
                "average_r": 0.0,
                "expectancy_r": 0.0,
                "total_pnl": 0.0,
                "final_equity": self.config.account_size,
                "max_drawdown": 0.0,
                "max_drawdown_pct": 0.0,
                "profit_factor": 0.0,
            }
        rs = np.array([t.r_multiple for t in self.trades])
        pnls = np.array([t.pnl for t in self.trades])
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]
        gross_profit = float(wins.sum())
        gross_loss = float(abs(losses.sum()))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        equity = self.equity_curve["equity"].to_numpy()
        running_max = np.maximum.accumulate(equity)
        drawdowns = running_max - equity
        max_dd = float(drawdowns.max()) if len(drawdowns) else 0.0
        max_dd_pct = (
            float((drawdowns / running_max).max() * 100.0) if len(drawdowns) else 0.0
        )

        return {
            "total_trades": n,
            "wins": int((pnls > 0).sum()),
            "losses": int((pnls < 0).sum()),
            "win_rate_pct": float((pnls > 0).mean() * 100.0),
            "average_r": float(rs.mean()),
            "expectancy_r": float(rs.mean()),  # expectancy = mean R per trade
            "total_pnl": float(pnls.sum()),
            "final_equity": float(self.config.account_size + pnls.sum()),
            "max_drawdown": max_dd,
            "max_drawdown_pct": max_dd_pct,
            "profit_factor": profit_factor,
        }


def _htf_bias_at(htf_events, when: pd.Timestamp) -> str | None:
    """Higher-timeframe trend in force at timestamp ``when``."""
    bias = None
    for e in htf_events:
        if e.time > when:
            break
        bias = e.direction
    return bias


def run_backtest(
    df: pd.DataFrame, config: BacktestConfig | None = None
) -> BacktestResult:
    """Run the full backtest over ``df``."""
    cfg = config or BacktestConfig()
    result = BacktestResult(config=cfg)
    if len(df) < 50:
        result.equity_curve = pd.DataFrame(
            {"time": [df.index[0]] if len(df) else [], "equity": [cfg.account_size] if len(df) else []}
        )
        return result

    swings = find_swings(df, cfg.swing_left, cfg.swing_right)
    events = detect_structure_events(df, swings)
    fvgs = detect_fvgs(df)
    sweeps = detect_sweeps(df, swings)

    # Higher-timeframe bias from a resampled copy of the same data.
    try:
        htf = resample_candles(df, cfg.htf_timeframe)
        htf_events = detect_structure_events(htf, find_swings(htf, cfg.swing_left, cfg.swing_right))
    except Exception:
        htf_events = []

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    times = df.index

    sweeps_by_pos: dict[int, list] = {}
    for s in sweeps:
        sweeps_by_pos.setdefault(s.pos, []).append(s)

    open_trade = None  # (setup, plan)
    equity_rows = [{"time": times[0], "equity": cfg.account_size}]
    equity = cfg.account_size

    for i in range(len(df)):
        # --- Manage an open trade first -----------------------------------
        if open_trade is not None:
            trade_info, plan = open_trade
            exit_price = None
            reason = None
            if plan.is_long:
                if lows[i] <= plan.stop:
                    exit_price, reason = plan.stop, "stop"
                elif highs[i] >= plan.target:
                    exit_price, reason = plan.target, "target"
            else:
                if highs[i] >= plan.stop:
                    exit_price, reason = plan.stop, "stop"
                elif lows[i] <= plan.target:
                    exit_price, reason = plan.target, "target"

            if exit_price is not None:
                # Slippage makes exits slightly worse, never better.
                if plan.is_long:
                    exit_price -= cfg.slippage if reason == "stop" else 0.0
                    pnl = (exit_price - plan.entry) * plan.size_units
                else:
                    exit_price += cfg.slippage if reason == "stop" else 0.0
                    pnl = (plan.entry - exit_price) * plan.size_units
                equity += pnl
                result.trades.append(
                    Trade(
                        entry_pos=trade_info["pos"],
                        entry_time=trade_info["time"],
                        exit_pos=i,
                        exit_time=times[i],
                        direction=plan.direction,
                        entry=plan.entry,
                        stop=plan.stop,
                        target=plan.target,
                        size_units=plan.size_units,
                        exit_price=float(exit_price),
                        exit_reason=reason,
                        pnl=float(pnl),
                        r_multiple=float(pnl / plan.risk_amount),
                        score=trade_info["score"],
                    )
                )
                equity_rows.append({"time": times[i], "equity": equity})
                open_trade = None

        # --- Look for a new setup ------------------------------------------
        if open_trade is None and i in sweeps_by_pos and i > cfg.swing_right:
            for sweep in sweeps_by_pos[i]:
                direction = "long" if sweep.direction == "bullish" else "short"
                raw_entry = float(closes[i])
                target = next_target(direction, raw_entry, swings, i)
                scored = score_setup(
                    direction=direction,
                    pos=i,
                    price=raw_entry,
                    sweeps=sweeps,
                    events=events,
                    fvgs=fvgs,
                    htf_bias=_htf_bias_at(htf_events, times[i]),
                    has_target=target is not None,
                    swings=swings,
                    use_fib=cfg.use_fib,
                    use_zone=cfg.use_zone,
                    swing_right=cfg.swing_right,
                )
                if scored.score < cfg.min_score:
                    continue
                # Entry pays the spread + slippage.
                entry = raw_entry + (cfg.spread / 2 + cfg.slippage) * (
                    1 if direction == "long" else -1
                )
                plan = plan_trade(
                    direction=direction,
                    entry=entry,
                    invalidation=sweep.extreme,
                    target=target,
                    account_size=equity,  # size off the current equity
                    risk_pct=cfg.risk_pct,
                    min_rr=cfg.min_rr,
                )
                if plan is None:
                    continue
                open_trade = (
                    {"pos": i, "time": times[i], "score": scored.score},
                    plan,
                )
                break

    # Close any trade still open at the end of the data, at the last close.
    if open_trade is not None:
        trade_info, plan = open_trade
        exit_price = float(closes[-1])
        pnl = (
            (exit_price - plan.entry) * plan.size_units
            if plan.is_long
            else (plan.entry - exit_price) * plan.size_units
        )
        equity += pnl
        result.trades.append(
            Trade(
                entry_pos=trade_info["pos"],
                entry_time=trade_info["time"],
                exit_pos=len(df) - 1,
                exit_time=times[-1],
                direction=plan.direction,
                entry=plan.entry,
                stop=plan.stop,
                target=plan.target,
                size_units=plan.size_units,
                exit_price=exit_price,
                exit_reason="end_of_data",
                pnl=float(pnl),
                r_multiple=float(pnl / plan.risk_amount),
                score=trade_info["score"],
            )
        )
        equity_rows.append({"time": times[-1], "equity": equity})

    result.equity_curve = pd.DataFrame(equity_rows)
    return result


def walk_forward(
    df: pd.DataFrame,
    config: BacktestConfig | None = None,
    n_windows: int = 3,
) -> list[dict]:
    """Sequential walk-forward consistency check.

    The data is split into ``n_windows + 1`` equal sequential chunks.
    For window k (1..n_windows): chunk k-1 is reported as in-sample
    and chunk k as out-of-sample, with the same fixed rules on both.
    """
    cfg = config or BacktestConfig()
    if n_windows < 1:
        raise ValueError("n_windows must be at least 1")
    chunks = np.array_split(np.arange(len(df)), n_windows + 1)
    rows: list[dict] = []
    for k in range(1, n_windows + 1):
        is_df = df.iloc[chunks[k - 1]]
        oos_df = df.iloc[chunks[k]]
        is_summary = run_backtest(is_df, cfg).summary()
        oos_summary = run_backtest(oos_df, cfg).summary()
        rows.append(
            {
                "window": k,
                "in_sample_start": str(is_df.index[0]),
                "in_sample_end": str(is_df.index[-1]),
                "in_sample_trades": is_summary["total_trades"],
                "in_sample_expectancy_r": round(is_summary["expectancy_r"], 3),
                "out_of_sample_start": str(oos_df.index[0]),
                "out_of_sample_end": str(oos_df.index[-1]),
                "out_of_sample_trades": oos_summary["total_trades"],
                "out_of_sample_expectancy_r": round(oos_summary["expectancy_r"], 3),
                "out_of_sample_win_rate_pct": round(oos_summary["win_rate_pct"], 1),
                "out_of_sample_pnl": round(oos_summary["total_pnl"], 2),
            }
        )
    return rows
