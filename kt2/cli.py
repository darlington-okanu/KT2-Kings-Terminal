"""Command-line interface.

Examples (run from the project root):

    python -m kt2 analyse                      # sample data, H1
    python -m kt2 analyse --data my.csv --timeframe H4
    python -m kt2 backtest                     # sample data
    python -m kt2 backtest --data my.csv --equity equity.csv
    python -m kt2 backtest --data my.csv --walk-forward 3

With no --data file, KT-2 generates its built-in synthetic sample
data so every command works with zero setup.
"""

from __future__ import annotations

import argparse

from .backtest import BacktestConfig, run_backtest, walk_forward
from .confluence import build_zones, generate_setups
from .data import load_csv, resample_candles
from .fvg import active_fvgs, detect_fvgs
from .liquidity import detect_sweeps, find_equal_levels
from .sample_data import generate_sample
from .structure import detect_structure_events, find_swings, trend_at


def _load(args):
    """Load the user's CSV, or fall back to generated sample data."""
    if args.data:
        print(f"Loading {args.data} ...")
        return load_csv(args.data)
    print("No --data file given: using generated sample data (synthetic, not real market data).")
    return generate_sample()


def cmd_analyse(args) -> int:
    df = _load(args)
    if args.timeframe:
        df = resample_candles(df, args.timeframe)

    swings = find_swings(df)
    events = detect_structure_events(df, swings)
    fvgs = detect_fvgs(df)
    sweeps = detect_sweeps(df, swings)
    equal = find_equal_levels(swings)
    last_pos = len(df) - 1
    trend = trend_at(events, last_pos) or "no clear trend yet"
    setups = generate_setups(
        df, swings, events, fvgs, sweeps, htf_bias=None,
        use_fib=args.fib, use_zone=args.zone,
    )

    print()
    print("=" * 64)
    print(f"KT-2 ANALYSIS — XAUUSD ({args.timeframe or 'as loaded'})")
    print("=" * 64)
    print(f"Candles analysed : {len(df)}  ({df.index[0]} -> {df.index[-1]})")
    print(f"Latest close     : {df['close'].iloc[-1]:,.2f}")
    print(f"Structure trend  : {trend}")
    print(f"Swing points     : {len(swings)}")
    print(f"BOS/CHoCH events : {len(events)}")
    print(f"Equal highs/lows : {len(equal)} pairs")
    print(f"Liquidity sweeps : {len(sweeps)}")
    print(f"Setups >= 50/100 : {len(setups)}")

    print("\nLast 5 swings:")
    for s in swings[-5:]:
        print(f"  {s.time}  {s.kind:4s} {s.label or '--'}  @ {s.price:,.2f}")

    print("\nLast 5 structure events:")
    for e in events[-5:]:
        print(f"  {e.time}  {e.kind:5s} {e.direction:7s} through {e.level:,.2f}")

    live = active_fvgs(fvgs, last_pos)
    print(f"\nUnmitigated FVGs at the latest candle: {len(live)}")
    for g in live[-5:]:
        print(f"  {g.time}  {g.direction:7s} zone {g.bottom:,.2f} - {g.top:,.2f}")

    print("\nLast 5 sweeps:")
    for s in sweeps[-5:]:
        print(f"  {s.time}  {s.direction:7s} swept {s.level:,.2f} (wick {s.extreme:,.2f})")

    zones = build_zones(swings, last_pos)
    last_close = float(df["close"].iloc[-1])
    supports = [z for z in zones if z.kind == "support" and z.low <= last_close]
    resistances = [z for z in zones if z.kind == "resistance" and z.high >= last_close]
    print("\nNearest support / resistance zones:")
    if supports:
        z = max(supports, key=lambda z: z.high)
        print(f"  Support     : {z.low:,.2f} - {z.high:,.2f}  ({z.touches} touches)")
    else:
        print("  Support     : none below the latest close")
    if resistances:
        z = min(resistances, key=lambda z: z.low)
        print(f"  Resistance  : {z.low:,.2f} - {z.high:,.2f}  ({z.touches} touches)")
    else:
        print("  Resistance  : none above the latest close")

    if setups:
        s = setups[-1]
        print(
            f"\nMost recent setup: {s.direction.upper()} @ {s.entry:,.2f} "
            f"on {s.time}, confluence {s.score}/100 {s.breakdown}"
        )
    print()
    return 0


def _print_summary(summary: dict, cfg: BacktestConfig) -> None:
    print()
    print("=" * 64)
    print("KT-2 BACKTEST SUMMARY")
    print("=" * 64)
    print(f"Account start    : ${cfg.account_size:,.2f}   Risk/trade: {cfg.risk_pct}%")
    print(f"Costs            : spread ${cfg.spread:.2f}, slippage ${cfg.slippage:.2f}/side")
    print(f"Filters          : min score {cfg.min_score}/100, min RR 1:{cfg.min_rr:g}")
    print(
        f"Extra factors    : Fibonacci {'on' if cfg.use_fib else 'off'}, "
        f"S/R zones {'on' if cfg.use_zone else 'off'}"
        + ("" if (cfg.use_fib or cfg.use_zone) else " (original scoring)")
    )
    print("-" * 64)
    print(f"Total trades     : {summary['total_trades']}")
    print(f"Wins / Losses    : {summary['wins']} / {summary['losses']}")
    print(f"Win rate         : {summary['win_rate_pct']:.1f}%")
    print(f"Average R        : {summary['average_r']:+.2f}R")
    print(f"Expectancy       : {summary['expectancy_r']:+.2f}R per trade")
    print(f"Profit factor    : {summary['profit_factor']:.2f}")
    print(f"Total P&L        : ${summary['total_pnl']:+,.2f}")
    print(f"Final equity     : ${summary['final_equity']:,.2f}")
    print(f"Max drawdown     : ${summary['max_drawdown']:,.2f} ({summary['max_drawdown_pct']:.1f}%)")
    print()
    print("Reminder: past performance on any dataset — real or synthetic —")
    print("does not predict future results. See README.md.")
    print()


def cmd_backtest(args) -> int:
    df = _load(args)
    if args.timeframe:
        df = resample_candles(df, args.timeframe)

    cfg = BacktestConfig(
        account_size=args.account,
        risk_pct=args.risk,
        min_score=args.min_score,
        use_fib=args.fib,
        use_zone=args.zone,
    )
    result = run_backtest(df, cfg)
    _print_summary(result.summary(), cfg)

    if result.trades:
        print("Last 10 trades:")
        for t in result.trades[-10:]:
            print(
                f"  {t.entry_time}  {t.direction.upper():5s} @ {t.entry:,.2f} "
                f"-> {t.exit_reason:11s} {t.r_multiple:+.2f}R  (${t.pnl:+,.2f})  score {t.score}"
            )
        print()

    if args.equity:
        result.equity_curve.to_csv(args.equity, index=False)
        print(f"Equity curve written to {args.equity}")

    if args.walk_forward:
        rows = walk_forward(df, cfg, n_windows=args.walk_forward)
        print(f"\nWalk-forward ({args.walk_forward} windows):")
        for r in rows:
            print(
                f"  Window {r['window']}: IS {r['in_sample_trades']} trades, "
                f"exp {r['in_sample_expectancy_r']:+.2f}R | "
                f"OOS {r['out_of_sample_trades']} trades, "
                f"exp {r['out_of_sample_expectancy_r']:+.2f}R, "
                f"win {r['out_of_sample_win_rate_pct']}%, "
                f"P&L ${r['out_of_sample_pnl']:+,.2f}  ({r['out_of_sample_start']} -> {r['out_of_sample_end']})"
            )
        print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kt2",
        description="KT-2 — XAUUSD market-structure analysis and backtesting (research only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyse", help="Analyse market structure on candle data")
    p_an.add_argument("--data", help="CSV file of candles (default: sample data)")
    p_an.add_argument("--timeframe", help="Resample to e.g. M15, H1, H4, D1")
    p_an.add_argument("--fib", action="store_true",
                      help="Add the optional Fibonacci retracement scoring factor")
    p_an.add_argument("--zone", action="store_true",
                      help="Add the optional support/resistance zone scoring factor")
    p_an.add_argument("--no-fib", action="store_true",
                      help=argparse.SUPPRESS)  # legacy flag, now a no-op
    p_an.add_argument("--no-zone", action="store_true",
                      help=argparse.SUPPRESS)  # legacy flag, now a no-op
    p_an.set_defaults(func=cmd_analyse)

    p_bt = sub.add_parser("backtest", help="Backtest the confluence rules")
    p_bt.add_argument("--data", help="CSV file of candles (default: sample data)")
    p_bt.add_argument("--timeframe", help="Resample to e.g. M15, H1, H4, D1")
    p_bt.add_argument("--account", type=float, default=10_000.0, help="Starting account size")
    p_bt.add_argument("--risk", type=float, default=1.0, help="Risk %% per trade")
    p_bt.add_argument("--min-score", type=int, default=50, help="Minimum confluence score")
    p_bt.add_argument("--fib", action="store_true",
                      help="Add the optional Fibonacci retracement scoring factor")
    p_bt.add_argument("--zone", action="store_true",
                      help="Add the optional support/resistance zone scoring factor")
    p_bt.add_argument("--no-fib", action="store_true",
                      help=argparse.SUPPRESS)  # legacy flag, now a no-op
    p_bt.add_argument("--no-zone", action="store_true",
                      help=argparse.SUPPRESS)  # legacy flag, now a no-op
    p_bt.add_argument("--equity", help="Write the equity curve to this CSV file")
    p_bt.add_argument("--walk-forward", type=int, metavar="N", help="Also run N walk-forward windows")
    p_bt.set_defaults(func=cmd_backtest)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
