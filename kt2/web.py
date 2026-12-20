"""KT-2 web interface — run KT-2 from your browser, no Terminal needed.

Start it with either:

    python -m kt2.web

or by double-clicking "KT2 Web.command" in the project folder.

It serves a single page on http://127.0.0.1:8765 (this computer only —
nothing is exposed to the internet) and opens your browser for you.
All analysis and backtesting is done by the same KT-2 modules the
command-line tool uses, with the same defaults, so the numbers match
the CLI exactly.

Only the Python standard library is used for the web server itself
(http.server); the KT-2 engine underneath still uses pandas/numpy.
"""

from __future__ import annotations

import json
import math
import re
import threading
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .backtest import BacktestConfig, run_backtest
from .confluence import generate_setups
from .data import TIMEFRAME_RULES, load_csv, resample_candles
from .fvg import active_fvgs, detect_fvgs
from .liquidity import detect_sweeps, find_equal_levels
from .sample_data import generate_sample
from .structure import detect_structure_events, find_swings, trend_at

HOST = "127.0.0.1"
PORT = 8765
URL = f"http://{HOST}:{PORT}"

# The project folder is the parent of this package folder — that is
# where the user's CSV files live (e.g. xauusd_h1.csv).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MAX_UPLOAD_BYTES = 60 * 1024 * 1024  # 60 MB is plenty for candle CSVs

TIMEFRAME_CHOICES = ["", "M1", "M5", "M15", "H1", "H4", "D1"]

# Plain-English names for the confluence ("setup score") factors.
FACTOR_LABELS = {
    "sweep": "Liquidity sweep",
    "structure": "Market structure agrees",
    "fvg": "Fair value gap nearby",
    "htf_bias": "Bigger-picture trend agrees",
    "target": "Room to reach a target",
    "fib": "Fibonacci zone",
    "zone": "Support/resistance zone",
}

EXIT_LABELS = {
    "target": "Hit target",
    "stop": "Hit stop",
    "end_of_data": "Still open when the data ended",
}


# ---------------------------------------------------------------------------
# Data loading — mirrors kt2.cli._load exactly.
# ---------------------------------------------------------------------------

def list_csv_files() -> list[str]:
    """CSV files in the project folder, sorted by name.

    The refresh backups (``*.backup.csv``) are safety copies, not data
    to analyse, so they are left out of the list.
    """
    try:
        return sorted(
            p.name
            for p in PROJECT_ROOT.glob("*.csv")
            if p.is_file() and not p.name.lower().endswith(".backup.csv")
        )
    except OSError:
        return []


def _safe_csv_path(name: str) -> Path:
    """Resolve a user-supplied file name inside the project folder only."""
    clean = Path(str(name)).name  # strips any directory parts
    if not clean.lower().endswith(".csv"):
        raise ValueError("That file is not a .csv file.")
    path = PROJECT_ROOT / clean
    if not path.is_file():
        raise ValueError(f"Could not find the file {clean!r} in the KT-2 folder.")
    return path


def _load_dataframe(source: str):
    """Return (dataframe, is_sample). Mirrors the CLI's loading behaviour."""
    if source in ("", "sample"):
        return generate_sample(), True
    return load_csv(str(_safe_csv_path(source))), False


def _prepare(params: dict):
    """Load + optionally resample, exactly as the CLI does."""
    source = str(params.get("source") or "sample")
    timeframe = str(params.get("timeframe") or "").upper()
    if timeframe and timeframe not in TIMEFRAME_RULES:
        raise ValueError(
            f"Unknown timeframe {timeframe!r}. "
            f"Choose one of: {', '.join(TIMEFRAME_CHOICES[1:])}."
        )
    df, is_sample = _load_dataframe(source)
    if timeframe:
        df = resample_candles(df, timeframe)
    if len(df) == 0:
        raise ValueError("That file loaded, but it contains no usable candles.")
    return df, is_sample, (timeframe or "as loaded")


def _num(params: dict, key: str, default: float, lo: float, hi: float, label: str) -> float:
    raw = params.get(key, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number.")
    if not (lo <= value <= hi):
        raise ValueError(f"{label} must be between {lo:g} and {hi:g}.")
    return value


def _flag(params: dict, key: str, default: bool = True) -> bool:
    """Read an on/off toggle (checkbox) from the request parameters."""
    raw = params.get(key, default)
    if isinstance(raw, str):
        return raw.strip().lower() not in ("", "false", "0", "off", "no")
    return bool(raw)


# ---------------------------------------------------------------------------
# Live data refresh — keeps one data file per timeframe up to date:
# xauusd_m1.csv, xauusd_m5.csv, xauusd_m15.csv, xauusd_h1.csv,
# xauusd_h4.csv and xauusd_d1.csv. One press of the Refresh button
# updates all of them.
#
# The bars come from Binance's public klines feed for PAXGUSDT. PAXG is
# a gold-backed token whose price tracks spot gold closely (within
# ~0.5%); this feed is for analysis only — it is NOT a broker price.
#
# The CSVs' timestamps are naive EST (UTC-5), while Binance stamps its
# bars in UTC, so each fetched bar is shifted back 5 hours to match
# the files' convention exactly. Only bars strictly after a file's
# last timestamp are appended — existing rows are never rewritten —
# and a bar that is still forming is left for the next refresh, when
# it will be complete. Before a file is changed, its previous contents
# are kept in a ".backup.csv" copy next to it.
#
# A timeframe file that does not exist yet is created from fetched
# history: roughly the last 3 days for M1, 14 days for M5, 30 days for
# M15, 120 days for H1/H4 and 2 years for D1.
# ---------------------------------------------------------------------------

LIVE_FILE_NAME = "xauusd_h1.csv"
LIVE_BACKUP_NAME = "xauusd_h1.backup.csv"
LIVE_FEED_HOSTS = (
    "https://data-api.binance.vision",  # public data host — try first
    "https://api.binance.com",
)
LIVE_FEED_PATH = "/api/v3/klines?symbol=PAXGUSDT&interval={interval}&limit=1000&startTime={start_ms}"
EST_BEHIND_UTC = timedelta(hours=5)
FETCH_TIMEOUT_SECONDS = 30
MAX_FETCH_PAGES = 12  # safety cap: 12,000 bars per timeframe per refresh

# Bar length per Binance interval, in milliseconds — used to page
# forward through the feed (Binance returns at most 1000 bars a call).
INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

# The timeframes the refresh maintains, in display order.
TIMEFRAME_ORDER = ["M1", "M5", "M15", "H1", "H4", "D1"]

# Per timeframe: its data file, the Binance interval to fetch, and how
# much history to seed when the file is first created.
TIMEFRAME_FEEDS = {
    "M1": {"file": "xauusd_m1.csv", "interval": "1m",
           "seed_window": timedelta(days=3)},
    "M5": {"file": "xauusd_m5.csv", "interval": "5m",
           "seed_window": timedelta(days=14)},
    "M15": {"file": "xauusd_m15.csv", "interval": "15m",
            "seed_window": timedelta(days=30)},
    "H1": {"file": LIVE_FILE_NAME, "interval": "1h",
           "seed_window": timedelta(days=120)},
    "H4": {"file": "xauusd_h4.csv", "interval": "4h",
           "seed_window": timedelta(days=120)},
    "D1": {"file": "xauusd_d1.csv", "interval": "1d",
           "seed_window": timedelta(days=730)},
}

# Timeframe label -> its data file (the page uses this to pick the
# right file automatically when a timeframe is chosen).
TIMEFRAME_FILE_MAP = {tf: spec["file"] for tf, spec in TIMEFRAME_FEEDS.items()}


def _kline_bar(kline) -> dict:
    """Convert one Binance kline array to a bar dict (EST naive time)."""
    open_utc = datetime.fromtimestamp(int(kline[0]) / 1000, tz=timezone.utc)
    return {
        "time": open_utc.replace(tzinfo=None) - EST_BEHIND_UTC,
        "open": float(kline[1]),
        "high": float(kline[2]),
        "low": float(kline[3]),
        "close": float(kline[4]),
        "volume": float(kline[5]),
        "close_ms": int(kline[6]),
    }


def klines_to_new_bars(klines, after: datetime, now_ms: int = None) -> list:
    """Complete bars from raw klines, strictly after `after` (EST naive).

    Bars still forming (close time in the future) are skipped, as are
    malformed entries. The result is sorted by time, de-duplicated.
    """
    if now_ms is None:
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    bars = {}
    for kline in klines or []:
        try:
            bar = _kline_bar(kline)
        except (TypeError, ValueError, IndexError):
            continue
        if bar["close_ms"] > now_ms:
            continue  # still forming — pick it up complete next time
        if bar["time"] <= after:
            continue
        bars[bar["time"]] = bar
    return [bars[t] for t in sorted(bars)]


def _fmt_volume(value: float) -> str:
    text = f"{value:.8f}".rstrip("0").rstrip(".")
    return text or "0"


def format_bar_row(bar: dict) -> str:
    """One CSV line in the file's format: time,open,high,low,close,volume."""
    return ",".join(
        [
            bar["time"].strftime("%Y-%m-%d %H:%M:%S"),
            f"{bar['open']:.2f}",
            f"{bar['high']:.2f}",
            f"{bar['low']:.2f}",
            f"{bar['close']:.2f}",
            _fmt_volume(bar["volume"]),
        ]
    )


def _last_csv_row(csv_text: str, file_name: str = LIVE_FILE_NAME):
    """(timestamp, close) of the last data row in candle CSV text."""
    for line in reversed(csv_text.splitlines()):
        line = line.strip()
        if not line or line.lower().startswith("time"):
            continue
        fields = line.split(",")
        try:
            stamp = datetime.strptime(fields[0].strip(), "%Y-%m-%d %H:%M:%S")
            close = float(fields[4])
        except (ValueError, IndexError):
            continue
        return stamp, close
    raise ValueError(f"Could not read the last row of {file_name}.")


def merge_live_bars(csv_text: str, klines, now_ms: int = None) -> dict:
    """Merge fetched klines into CSV text. Pure — no file/network IO.

    Existing rows are returned untouched and in order, with any new
    bars appended. Returns {"text", "bars_added", "last_time",
    "latest_close"} where last_time/latest_close describe the final
    bar of the merged file.
    """
    last_time, last_close = _last_csv_row(csv_text)
    new_bars = klines_to_new_bars(klines, last_time, now_ms=now_ms)
    if not new_bars:
        return {
            "text": csv_text,
            "bars_added": 0,
            "last_time": last_time,
            "latest_close": last_close,
        }
    text = csv_text if csv_text.endswith("\n") else csv_text + "\n"
    text += "".join(format_bar_row(bar) + "\n" for bar in new_bars)
    return {
        "text": text,
        "bars_added": len(new_bars),
        "last_time": new_bars[-1]["time"],
        "latest_close": new_bars[-1]["close"],
    }


def seed_csv_text(klines, after: datetime, now_ms: int = None) -> dict:
    """Build a brand-new candle CSV (header + rows) from raw klines.

    Used when a timeframe's data file does not exist yet. Only
    complete bars opening after `after` (EST naive) are included.
    Same return shape as merge_live_bars; last_time/latest_close are
    None when no bars came back.
    """
    bars = klines_to_new_bars(klines, after, now_ms=now_ms)
    text = "time,open,high,low,close,volume\n" + "".join(
        format_bar_row(bar) + "\n" for bar in bars
    )
    return {
        "text": text,
        "bars_added": len(bars),
        "last_time": bars[-1]["time"] if bars else None,
        "latest_close": bars[-1]["close"] if bars else None,
    }


def _fetch_klines_page(interval: str, start_ms: int) -> list:
    """One page (up to 1000) of PAXGUSDT klines from `start_ms` (UTC).

    Tries each feed host in turn. Raises ValueError with a readable
    message if no host answers with a kline list.
    """
    problems = []
    for host in LIVE_FEED_HOSTS:
        url = host + LIVE_FEED_PATH.format(interval=interval, start_ms=start_ms)
        request = urllib.request.Request(url, headers={"User-Agent": "KT-2"})
        try:
            with urllib.request.urlopen(
                request, timeout=FETCH_TIMEOUT_SECONDS
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            problems.append(f"{host}: {exc}")
            continue
        if isinstance(payload, list):
            return payload
        problems.append(f"{host} answered with an error: {str(payload)[:120]}")
    raise ValueError(
        "Could not reach the live data feed — check your internet "
        "connection and try again. (" + "; ".join(problems) + ")"
    )


def fetch_klines(interval: str, after: datetime) -> list:
    """Fetch PAXGUSDT klines at `interval` opening after `after`.

    `after` is a naive EST timestamp, matching the CSV files. Binance
    returns at most 1000 bars per call, so this pages forward until
    the feed answers with a short page (or the safety cap is hit).
    """
    start_utc = (after + EST_BEHIND_UTC).replace(tzinfo=timezone.utc)
    start_ms = int(start_utc.timestamp() * 1000)
    step = INTERVAL_MS[interval]
    collected = []
    for _ in range(MAX_FETCH_PAGES):
        page = _fetch_klines_page(interval, start_ms)
        if not page:
            break
        collected.extend(page)
        if len(page) < 1000:
            break
        try:
            start_ms = int(page[-1][0]) + step
        except (TypeError, ValueError, IndexError):
            break
    return collected


def fetch_live_klines(after: datetime) -> list:
    """Fetch hourly PAXGUSDT klines opening after `after` (EST naive)."""
    return fetch_klines("1h", after)


def _default_fetcher(interval: str, after: datetime) -> list:
    """The real feed fetch, as a callable the refresh can be given."""
    return fetch_klines(interval, after)


def _fmt_stamp(value) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S") if value is not None else None


def refresh_timeframe_file(tf_key: str, root=None, fetcher=None,
                           now_ms: int = None) -> dict:
    """Bring one timeframe's data file up to date. Pure file IO + the
    given fetcher (interval, after_est) -> raw klines; no network of
    its own, so tests can pass a fake fetcher and a temp folder.

    Existing file: only bars strictly after its last timestamp are
    appended, and the previous contents are backed up first.
    Missing file: it is created from fetched history (see
    TIMEFRAME_FEEDS for how far back each timeframe seeds).
    """
    spec = TIMEFRAME_FEEDS[tf_key]
    root = Path(root) if root is not None else PROJECT_ROOT
    fetcher = fetcher or _default_fetcher
    file_name = spec["file"]
    path = root / file_name
    result = {
        "timeframe": tf_key,
        "file": file_name,
        "created": False,
        "bars_added": 0,
        "last_time": None,
        "latest_close": None,
        "error": None,
    }

    if path.is_file():
        original = path.read_bytes()
        try:
            csv_text = original.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"{file_name} could not be read as text.")
        last_time, _ = _last_csv_row(csv_text, file_name)
        klines = fetcher(spec["interval"], last_time)
        merged = merge_live_bars(csv_text, klines, now_ms=now_ms)
        if merged["bars_added"]:
            backup_name = file_name[: -len(".csv")] + ".backup.csv"
            (root / backup_name).write_bytes(original)
            path.write_text(merged["text"], encoding="utf-8")
        result.update(
            bars_added=merged["bars_added"],
            last_time=_fmt_stamp(merged["last_time"]),
            latest_close=merged["latest_close"],
        )
        return result

    # No file yet — seed it from fetched history.
    if now_ms is None:
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    now_est = (
        datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc).replace(tzinfo=None)
        - EST_BEHIND_UTC
    )
    seed_after = now_est - spec["seed_window"]
    klines = fetcher(spec["interval"], seed_after)
    seeded = seed_csv_text(klines, seed_after, now_ms=now_ms)
    if not seeded["bars_added"]:
        result["error"] = f"The feed returned no {tf_key} bars to create {file_name}."
        return result
    path.write_text(seeded["text"], encoding="utf-8")
    result.update(
        created=True,
        bars_added=seeded["bars_added"],
        last_time=_fmt_stamp(seeded["last_time"]),
        latest_close=seeded["latest_close"],
    )
    return result


def refresh_live_data(params: dict, root=None, fetcher=None,
                      now_ms: int = None) -> dict:
    """Refresh every timeframe's data file in one go.

    Each timeframe is updated independently: one timeframe failing
    (say, an unreadable file) is reported in its own entry and does
    not stop the others. Only if every timeframe fails is the whole
    refresh reported as an error. The top-level fields keep describing
    the main H1 file, as before, and "timeframes" carries the
    per-timeframe detail the page summarises.
    """
    root = Path(root) if root is not None else PROJECT_ROOT
    results = []
    for tf_key in TIMEFRAME_ORDER:
        try:
            results.append(
                refresh_timeframe_file(
                    tf_key, root=root, fetcher=fetcher, now_ms=now_ms
                )
            )
        except ValueError as exc:
            results.append(
                {
                    "timeframe": tf_key,
                    "file": TIMEFRAME_FEEDS[tf_key]["file"],
                    "created": False,
                    "bars_added": 0,
                    "last_time": None,
                    "latest_close": None,
                    "error": str(exc),
                }
            )
    if all(r["error"] for r in results):
        raise ValueError(results[0]["error"] or "The live refresh failed.")
    h1 = next(r for r in results if r["timeframe"] == "H1")
    try:
        files = sorted(
            p.name
            for p in root.glob("*.csv")
            if p.is_file() and not p.name.lower().endswith(".backup.csv")
        )
    except OSError:
        files = []
    return {
        "ok": True,
        "file": LIVE_FILE_NAME,
        "selected_file": str((params or {}).get("source") or ""),
        "bars_added": sum(r["bars_added"] for r in results),
        "last_time": h1["last_time"],
        "latest_close": h1["latest_close"],
        "timeframes": results,
        "files": files,
    }


# ---------------------------------------------------------------------------
# Analyse / backtest — same calls, same order, same defaults as the CLI.
# ---------------------------------------------------------------------------

def run_analyse(params: dict) -> dict:
    df, is_sample, tf_label = _prepare(params)

    swings = find_swings(df)
    events = detect_structure_events(df, swings)
    fvgs = detect_fvgs(df)
    sweeps = detect_sweeps(df, swings)
    equal = find_equal_levels(swings)
    last_pos = len(df) - 1
    trend = trend_at(events, last_pos) or "no clear trend yet"
    setups = generate_setups(
        df, swings, events, fvgs, sweeps, htf_bias=None,
        use_fib=_flag(params, "use_fib", default=False), use_zone=_flag(params, "use_zone", default=False),
    )
    live_fvgs = active_fvgs(fvgs, last_pos)

    trend_plain = {"bullish": "Upward (bullish)", "bearish": "Downward (bearish)"}.get(
        trend, "No clear direction yet"
    )

    recent_setup = None
    if setups:
        s = setups[-1]
        recent_setup = {
            "direction": s.direction,
            "entry": s.entry,
            "time": str(s.time),
            "score": s.score,
            "breakdown": [
                {"label": FACTOR_LABELS.get(k, k), "points": v}
                for k, v in s.breakdown.items()
                if v
            ],
        }

    return {
        "is_sample": is_sample,
        "timeframe": tf_label,
        "candles": len(df),
        "start": str(df.index[0]),
        "end": str(df.index[-1]),
        "latest_close": float(df["close"].iloc[-1]),
        "trend": trend,
        "trend_plain": trend_plain,
        "swings": len(swings),
        "structure_events": len(events),
        "equal_pairs": len(equal),
        "sweeps": len(sweeps),
        "setups_50_plus": len(setups),
        "open_fvgs": len(live_fvgs),
        "last_swings": [
            {"time": str(s.time), "kind": s.kind, "label": s.label or "--", "price": s.price}
            for s in swings[-5:]
        ],
        "last_events": [
            {"time": str(e.time), "kind": e.kind, "direction": e.direction, "level": e.level}
            for e in events[-5:]
        ],
        "open_fvg_list": [
            {"time": str(g.time), "direction": g.direction, "bottom": g.bottom, "top": g.top}
            for g in live_fvgs[-5:]
        ],
        "last_sweeps": [
            {"time": str(s.time), "direction": s.direction, "level": s.level, "extreme": s.extreme}
            for s in sweeps[-5:]
        ],
        "recent_setup": recent_setup,
    }


def _plain_backtest_summary(s: dict, cfg: BacktestConfig) -> str:
    """One short paragraph explaining the result in plain words."""
    n = s["total_trades"]
    if n == 0:
        return (
            "In plain words: no trades passed the filters on this data, so there is "
            "nothing to judge yet. Try a lower minimum setup score, or a different "
            "timeframe or data file."
        )
    exp = s["expectancy_r"]
    pnl = s["total_pnl"]
    pf = s["profit_factor"]
    parts = [
        f"Out of {n} trades, {s['wins']} made money and {s['losses']} lost money "
        f"(win rate {s['win_rate_pct']:.1f}%).",
        f"On average each trade {'made' if exp >= 0 else 'lost'} {abs(exp):.2f}R — "
        "“R” is the amount risked on that trade, so this is the average result "
        "measured in risk units.",
    ]
    if math.isfinite(pf):
        parts.append(f"For every $1 lost, the strategy made back ${pf:.2f}.")
    parts.append(
        f"Overall the account {'grew' if pnl >= 0 else 'shrank'} by "
        f"${abs(pnl):,.2f}, ending at ${s['final_equity']:,.2f} from a "
        f"${cfg.account_size:,.2f} start. The worst dip along the way was "
        f"${s['max_drawdown']:,.2f} ({s['max_drawdown_pct']:.1f}% down from a peak)."
    )
    parts.append(
        "This is a backtest on past data: it shows what would have happened, "
        "not what will happen. Research only — not financial advice."
    )
    return " ".join(parts)


def run_backtest_web(params: dict) -> dict:
    df, is_sample, tf_label = _prepare(params)

    account = _num(params, "account", 10_000.0, 100.0, 1e12, "Account size")
    risk = _num(params, "risk", 1.0, 0.01, 100.0, "Risk per trade")
    min_score = int(_num(params, "min_score", 50, 0, 100, "Minimum setup score"))

    # Defaults for spread (0.35), slippage (0.10) and min RR (1:2) come
    # from BacktestConfig itself — identical to the CLI.
    cfg = BacktestConfig(
        account_size=account, risk_pct=risk, min_score=min_score,
        use_fib=_flag(params, "use_fib", default=False), use_zone=_flag(params, "use_zone", default=False),
    )
    result = run_backtest(df, cfg)
    s = result.summary()

    pf = s["profit_factor"]
    summary = dict(s)
    summary["profit_factor"] = pf if math.isfinite(pf) else None

    trades = [
        {
            "entry_time": str(t.entry_time),
            "direction": t.direction,
            "entry": t.entry,
            "exit_reason": t.exit_reason,
            "exit_label": EXIT_LABELS.get(t.exit_reason, t.exit_reason),
            "r_multiple": t.r_multiple,
            "pnl": t.pnl,
            "score": t.score,
        }
        for t in result.trades[-10:]
    ]
    equity = [
        {"time": str(row.time), "equity": float(row.equity)}
        for row in result.equity_curve.itertuples()
    ] if len(result.equity_curve) else []

    return {
        "is_sample": is_sample,
        "timeframe": tf_label,
        "config": {
            "account_size": cfg.account_size,
            "risk_pct": cfg.risk_pct,
            "min_score": cfg.min_score,
            "min_rr": cfg.min_rr,
            "spread": cfg.spread,
            "slippage": cfg.slippage,
            "use_fib": cfg.use_fib,
            "use_zone": cfg.use_zone,
        },
        "summary": summary,
        "plain_summary": _plain_backtest_summary(s, cfg),
        "trades": trades,
        "equity": equity,
    }


# ---------------------------------------------------------------------------
# The page — one self-contained HTML document, no external assets.
# ---------------------------------------------------------------------------

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KT-2 — King's Terminal</title>
<style>
  :root{
    --bg:#0e1116; --card:#171c24; --card2:#1d242f; --line:#2a3342;
    --text:#e9eef5; --muted:#9aa7b4; --gold:#e3b341; --gold-dark:#8a6d1f;
    --green:#2fbf71; --red:#e5534b; --blue:#58a6ff;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);
       font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;}
  .wrap{max-width:980px;margin:0 auto;padding:28px 18px 60px}
  h1{font-size:30px;margin:0 0 4px;color:var(--gold);letter-spacing:.3px}
  .sub{color:var(--muted);margin:0 0 20px;font-size:15px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;
        padding:18px 20px;margin-bottom:18px}
  .howto{border-left:4px solid var(--gold);background:var(--card2)}
  .howto p{margin:4px 0;font-size:14.5px;line-height:1.5}
  label{display:block;font-size:13px;color:var(--muted);margin:0 0 6px;
        text-transform:uppercase;letter-spacing:.6px}
  select,input[type=number],input[type=file]{
    width:100%;background:#0b0e13;color:var(--text);border:1px solid var(--line);
    border-radius:8px;padding:11px 12px;font-size:16px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
  .grid3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px}
  @media (max-width:640px){.grid,.grid3{grid-template-columns:1fr}}
  .row{margin-bottom:16px}
  .btns{display:flex;gap:14px;flex-wrap:wrap;margin-top:6px}
  button{cursor:pointer;border-radius:10px;font-size:18px;font-weight:600;
         padding:14px 28px;border:1px solid var(--line)}
  #btn-analyse{background:var(--card2);color:var(--text)}
  #btn-analyse:hover{border-color:var(--blue)}
  #btn-backtest{background:var(--gold);color:#171106;border-color:var(--gold-dark)}
  #btn-backtest:hover{filter:brightness(1.08)}
  #btn-upload{background:var(--card2);color:var(--text);font-size:14px;padding:10px 18px}
  #btn-refresh{background:var(--card2);color:var(--text);font-size:15px;padding:11px 20px}
  #btn-refresh:hover{border-color:var(--gold)}
  #refresh-status{display:none;margin-top:9px;font-size:14.5px;border-radius:8px;padding:10px 13px}
  #refresh-status.ok{display:block;background:#123324;border:1px solid var(--green);color:#a9e8c8}
  #refresh-status.error{display:block;background:#3a1715;border:1px solid var(--red);color:#ffb4ae}
  button:disabled{opacity:.5;cursor:wait}
  .hint{font-size:13px;color:var(--muted);margin-top:6px}
  .checks{display:flex;gap:26px;flex-wrap:wrap}
  .check{display:flex;align-items:center;gap:9px;font-size:15.5px;color:var(--text);
         text-transform:none;letter-spacing:0;margin:0;cursor:pointer}
  .check input[type=checkbox]{width:20px;height:20px;accent-color:var(--gold);cursor:pointer}
  #status{display:none;border-radius:10px;padding:13px 16px;margin-bottom:18px;font-size:15px}
  #status.error{display:block;background:#3a1715;border:1px solid var(--red);color:#ffb4ae}
  #status.working{display:block;background:#14263c;border:1px solid var(--blue);color:#bcd8ff}
  h2{font-size:21px;margin:6px 0 14px}
  h3{font-size:16px;margin:20px 0 8px;color:var(--muted);text-transform:uppercase;letter-spacing:.6px}
  .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
  .stat{background:var(--card2);border:1px solid var(--line);border-radius:10px;padding:13px 14px}
  .stat .k{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:5px}
  .stat .v{font-size:22px;font-weight:700}
  .pos{color:var(--green)} .neg{color:var(--red)}
  table{width:100%;border-collapse:collapse;font-size:14px}
  th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
  th{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.6px}
  .tblwrap{overflow-x:auto}
  .plain{background:var(--card2);border:1px solid var(--line);border-radius:10px;
         padding:14px 16px;font-size:15.5px;line-height:1.6;margin-top:14px}
  .setupbox{background:var(--card2);border:1px solid var(--gold-dark);border-radius:10px;
            padding:14px 16px;margin-top:14px;font-size:15.5px;line-height:1.6}
  .sample-note{color:var(--gold);font-size:14px;margin-bottom:10px}
  svg{width:100%;height:auto;display:block}
  .footer{color:var(--muted);font-size:13px;margin-top:26px;line-height:1.5}
</style>
</head>
<body>
<div class="wrap">
  <h1>KT-2 — King's Terminal</h1>
  <p class="sub">Gold (XAUUSD) market-structure analysis and backtesting. Research only — not financial advice.</p>

  <div class="card howto">
    <p><strong>How to use:</strong> 1) Pick your data file (your real gold data is pre-selected when it's there),
    or pick a timeframe and KT-2 uses that timeframe's own file.
    2) Leave the settings as they are unless you want to experiment.
    3) Press <strong>Analyse</strong> to read the market structure, or <strong>Run Backtest</strong> to test the strategy on that data.
    <strong>Refresh live data</strong> updates every timeframe's file at once.
    Everything runs on this computer only.</p>
  </div>

  <div class="card">
    <div class="grid">
      <div class="row">
        <label for="source">Data file</label>
        <select id="source"></select>
        <div class="hint" id="source-hint"></div>
      </div>
      <div class="row">
        <label for="timeframe">Timeframe</label>
        <select id="timeframe">
          <option value="M1">M1 — 1 minute</option>
          <option value="M5">M5 — 5 minutes</option>
          <option value="M15">M15 — 15 minutes</option>
          <option value="H1" selected>H1 — hourly</option>
          <option value="H4">H4 — 4 hours</option>
          <option value="D1">D1 — daily</option>
          <option value="">No change — use the file as it is</option>
        </select>
        <div class="hint" id="timeframe-hint">Picking a timeframe uses its own data file (H1 uses xauusd_h1.csv).</div>
      </div>
    </div>
    <div class="row">
      <label for="upload">Add your own candle file (CSV)</label>
      <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center">
        <input type="file" id="upload" accept=".csv" style="flex:1;min-width:220px">
        <button id="btn-upload" type="button">Upload CSV</button>
      </div>
      <div class="hint">MT5 exports work too — KT-2 understands their format.</div>
    </div>
    <div class="row">
      <label>Live data</label>
      <button id="btn-refresh" type="button">Refresh live data</button>
      <div class="hint">Pulls the latest bars for every timeframe — 1 minute up to daily — from a public gold-token feed (tracks spot gold within ~0.5%). For analysis — not your broker's price.</div>
      <div id="refresh-status"></div>
    </div>
    <div class="grid3">
      <div class="row">
        <label for="account">Account size ($)</label>
        <input type="number" id="account" value="10000" min="100" step="100">
      </div>
      <div class="row">
        <label for="risk">Risk per trade (%)</label>
        <input type="number" id="risk" value="1" min="0.1" max="100" step="0.1">
      </div>
      <div class="row">
        <label for="minscore">Minimum setup score (out of 100)</label>
        <input type="number" id="minscore" value="50" min="0" max="100" step="1">
        <div class="hint">Only setups scoring at least this are traded in the backtest.</div>
      </div>
    </div>
    <div class="row">
      <label>Extra scoring bonuses</label>
      <div class="checks">
        <label class="check"><input type="checkbox" id="use_fib"> Fibonacci zone bonus</label>
        <label class="check"><input type="checkbox" id="use_zone"> Support/resistance zone bonus</label>
      </div>
      <div class="hint">Optional extras, off by default — the original scoring is used
      unless you tick one. Ticked, setups earn bonus points when the entry sits in the Fibonacci
      “sweet spot” of the last big move, or just off a well-tested support/resistance zone.</div>
    </div>
    <div class="btns">
      <button id="btn-analyse" type="button">Analyse</button>
      <button id="btn-backtest" type="button">Run Backtest</button>
    </div>
  </div>

  <div id="status"></div>

  <div id="analyse-results" style="display:none">
    <h2>Market analysis</h2>
    <div class="sample-note" id="analyse-sample" style="display:none">
      Note: this is the built-in sample data (made-up prices for practice), not real market data.
    </div>
    <div class="cards" id="analyse-cards"></div>
    <div id="analyse-setup"></div>
    <h3>Most recent swing points</h3>
    <div class="tblwrap"><table id="tbl-swings"></table></div>
    <h3>Most recent structure breaks (BOS / CHoCH)</h3>
    <div class="tblwrap"><table id="tbl-events"></table></div>
    <h3>Open fair value gaps (price zones not yet revisited)</h3>
    <div class="tblwrap"><table id="tbl-fvgs"></table></div>
    <h3>Most recent liquidity sweeps</h3>
    <div class="tblwrap"><table id="tbl-sweeps"></table></div>
  </div>

  <div id="backtest-results" style="display:none">
    <h2>Backtest results</h2>
    <div class="sample-note" id="backtest-sample" style="display:none">
      Note: this is the built-in sample data (made-up prices for practice), not real market data.
    </div>
    <div class="cards" id="backtest-cards"></div>
    <div class="plain" id="backtest-plain"></div>
    <h3>Account growth (equity curve)</h3>
    <div id="chart"></div>
    <h3>Last 10 trades</h3>
    <div class="tblwrap"><table id="tbl-trades"></table></div>
  </div>

  <p class="footer">KT-2 is a research tool. A backtest shows what would have happened on past
  data — it does not predict future results and is not financial advice. No live trading, no broker connection.</p>
</div>

<script>
"use strict";
const $ = id => document.getElementById(id);
const fmt$ = v => (v < 0 ? "-$" : "$") + Math.abs(v).toLocaleString("en-US",{minimumFractionDigits:2, maximumFractionDigits:2});
const fmt$signed = v => (v < 0 ? "-$" : "+$") + Math.abs(v).toLocaleString("en-US",{minimumFractionDigits:2, maximumFractionDigits:2});
const fmtN = v => Number(v).toLocaleString("en-US",{minimumFractionDigits:2, maximumFractionDigits:2});
const cls = v => v > 0 ? "pos" : (v < 0 ? "neg" : "");

function setStatus(kind, msg){
  const el = $("status");
  el.className = kind || "";
  el.textContent = msg || "";
  if(!kind) el.style.display = "none"; else el.style.display = "block";
}

// Timeframe -> its own data file, as reported by the server. Picking
// a timeframe uses that file as it is (no conversion needed).
let TF_FILES = {M1:"xauusd_m1.csv", M5:"xauusd_m5.csv", M15:"xauusd_m15.csv",
                H1:"xauusd_h1.csv", H4:"xauusd_h4.csv", D1:"xauusd_d1.csv"};
let autoTfFile = "xauusd_h1.csv";  // matches the defaults: H1 + its file

async function loadFiles(selected){
  const res = await fetch("/api/files");
  const data = await res.json();
  if(data.timeframe_files) TF_FILES = data.timeframe_files;
  const sel = $("source");
  sel.innerHTML = "";
  const sampleOpt = document.createElement("option");
  sampleOpt.value = "sample";
  sampleOpt.textContent = "Built-in sample data (practice prices)";
  sel.appendChild(sampleOpt);
  (data.files || []).forEach(name => {
    const o = document.createElement("option");
    o.value = name; o.textContent = name;
    sel.appendChild(o);
  });
  if(selected && [...sel.options].some(o => o.value === selected)){
    sel.value = selected;
    autoTfFile = (TF_FILES[$("timeframe").value] === selected) ? selected : null;
    updateTfHint();
  }else{
    if(data.files && data.files.includes("xauusd_h1.csv")) sel.value = "xauusd_h1.csv";
    applyTimeframeFile();
  }
  updateSourceHint();
}
function fileOptions(){
  return [...$("source").options].map(o => o.value);
}
// If the chosen timeframe has its own data file, select it — the file
// is then used exactly as it is.
function applyTimeframeFile(){
  const file = TF_FILES[$("timeframe").value];
  autoTfFile = null;
  if(file && fileOptions().includes(file)){
    $("source").value = file;
    autoTfFile = file;
  }
  updateTfHint();
}
function updateTfHint(){
  const tf = $("timeframe").value;
  const el = $("timeframe-hint");
  if(!el) return;
  if(!tf){ el.textContent = "The data file above is used exactly as it is."; return; }
  const file = TF_FILES[tf];
  if(file && fileOptions().includes(file)){
    el.textContent = tf + " uses its own data file: " + file + ".";
  }else if(file){
    el.textContent = "No " + file + " yet — press Refresh live data to create it, or pick a file above and KT-2 will convert it to " + tf + ".";
  }else{
    el.textContent = "";
  }
}
function updateSourceHint(){
  $("source-hint").textContent = $("source").value === "sample"
    ? "Practice data generated by KT-2 — good for trying things out."
    : "A real candle file from the KT-2 folder.";
}
$("source").addEventListener("change", () => {
  if($("source").value !== autoTfFile) autoTfFile = null;
  updateSourceHint();
});
$("timeframe").addEventListener("change", () => {
  applyTimeframeFile();
  updateSourceHint();
});

function params(){
  // When the data file is the chosen timeframe's own file, it is
  // already in that timeframe — use it as it is.
  const usingTfFile = autoTfFile && $("source").value === autoTfFile;
  return {
    source: $("source").value,
    timeframe: usingTfFile ? "" : $("timeframe").value,
    account: parseFloat($("account").value),
    risk: parseFloat($("risk").value),
    min_score: parseInt($("minscore").value, 10),
    use_fib: $("use_fib").checked,
    use_zone: $("use_zone").checked
  };
}

async function post(path, body){
  const res = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"},
                                 body: JSON.stringify(body)});
  const data = await res.json();
  if(!res.ok || data.error) throw new Error(data.error || ("Something went wrong (" + res.status + ")"));
  return data;
}

function statCards(el, items){
  el.innerHTML = items.map(([k, v, c]) =>
    `<div class="stat"><div class="k">${k}</div><div class="v ${c||""}">${v}</div></div>`).join("");
}
function fillTable(el, head, rows){
  el.innerHTML = "<tr>" + head.map(h => `<th>${h}</th>`).join("") + "</tr>" +
    (rows.length ? rows.join("") : `<tr><td colspan="${head.length}">Nothing to show.</td></tr>`);
}

async function runAnalyse(){
  setStatus("working", "Analysing — this can take a few seconds on large files…");
  $("btn-analyse").disabled = true; $("btn-backtest").disabled = true;
  try{
    const d = await post("/api/analyse", params());
    $("analyse-sample").style.display = d.is_sample ? "block" : "none";
    statCards($("analyse-cards"), [
      ["Candles analysed", d.candles.toLocaleString()],
      ["Date range", d.start.slice(0,10) + " → " + d.end.slice(0,10)],
      ["Latest close", fmt$(d.latest_close)],
      ["Market direction", d.trend_plain],
      ["Swing points", d.swings.toLocaleString()],
      ["Structure breaks", d.structure_events.toLocaleString()],
      ["Liquidity sweeps", d.sweeps.toLocaleString()],
      ["Open fair value gaps", d.open_fvgs.toLocaleString()],
      ["Possible setups (score 50+)", d.setups_50_plus.toLocaleString()]
    ]);
    const sb = $("analyse-setup");
    if(d.recent_setup){
      const s = d.recent_setup;
      const bits = s.breakdown.map(b => `${b.label} +${b.points}`).join(" · ");
      sb.innerHTML = `<div class="setupbox"><strong>Most recent setup:</strong>
        ${s.direction.toUpperCase()} at ${fmtN(s.entry)} on ${s.time.slice(0,16)} —
        <strong>setup score ${s.score}/100</strong>${bits ? "<br>Scored from: " + bits : ""}</div>`;
    } else sb.innerHTML = "";
    fillTable($("tbl-swings"), ["Time","Type","Label","Price"],
      d.last_swings.map(s => `<tr><td>${s.time.slice(0,16)}</td><td>${s.kind}</td><td>${s.label}</td><td>${fmtN(s.price)}</td></tr>`));
    fillTable($("tbl-events"), ["Time","Break type","Direction","Level broken"],
      d.last_events.map(e => `<tr><td>${e.time.slice(0,16)}</td><td>${e.kind}</td><td>${e.direction}</td><td>${fmtN(e.level)}</td></tr>`));
    fillTable($("tbl-fvgs"), ["Time","Direction","Zone bottom","Zone top"],
      d.open_fvg_list.map(g => `<tr><td>${g.time.slice(0,16)}</td><td>${g.direction}</td><td>${fmtN(g.bottom)}</td><td>${fmtN(g.top)}</td></tr>`));
    fillTable($("tbl-sweeps"), ["Time","Direction","Level swept","Wick extreme"],
      d.last_sweeps.map(s => `<tr><td>${s.time.slice(0,16)}</td><td>${s.direction}</td><td>${fmtN(s.level)}</td><td>${fmtN(s.extreme)}</td></tr>`));
    $("analyse-results").style.display = "block";
    setStatus("", "");
    $("analyse-results").scrollIntoView({behavior:"smooth"});
  }catch(err){
    setStatus("error", err.message);
  }finally{
    $("btn-analyse").disabled = false; $("btn-backtest").disabled = false;
  }
}

function drawChart(points){
  const box = $("chart");
  if(!points || points.length < 2){ box.innerHTML = "<p class='hint'>No trades, so no equity curve to draw.</p>"; return; }
  const W = 640, H = 220, P = 8;
  const vals = points.map(p => p.equity);
  let min = Math.min(...vals), max = Math.max(...vals);
  if(max - min < 1e-9){ max += 1; min -= 1; }
  const x = i => P + (W - 2*P) * i / (points.length - 1);
  const y = v => H - P - (H - 2*P) * (v - min) / (max - min);
  const line = points.map((p,i) => `${x(i).toFixed(1)},${y(p.equity).toFixed(1)}`).join(" ");
  const area = `${P},${H-P} ` + line + ` ${W-P},${H-P}`;
  box.innerHTML =
    `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Equity curve">
       <polygon points="${area}" fill="rgba(227,179,65,0.13)"></polygon>
       <polyline points="${line}" fill="none" stroke="#e3b341" stroke-width="2"></polyline>
     </svg>
     <div class="hint">Starts at ${fmt$(vals[0])} · lowest ${fmt$(min)} · highest ${fmt$(max)} · ends at ${fmt$(vals[vals.length-1])}</div>`;
}

async function runBacktest(){
  setStatus("working", "Running the backtest — this can take a few seconds on large files…");
  $("btn-analyse").disabled = true; $("btn-backtest").disabled = true;
  try{
    const d = await post("/api/backtest", params());
    const s = d.summary;
    $("backtest-sample").style.display = d.is_sample ? "block" : "none";
    statCards($("backtest-cards"), [
      ["Total trades", s.total_trades.toLocaleString()],
      ["Wins / losses", `${s.wins} / ${s.losses}`],
      ["Win rate", s.win_rate_pct.toFixed(1) + "%"],
      ["Average result per trade", (s.expectancy_r >= 0 ? "+" : "") + s.expectancy_r.toFixed(2) + "R", cls(s.expectancy_r)],
      ["Profit factor", s.profit_factor === null ? "No losses" : s.profit_factor.toFixed(2)],
      ["Total profit / loss", fmt$signed(s.total_pnl), cls(s.total_pnl)],
      ["Final account value", fmt$(s.final_equity), cls(s.total_pnl)],
      ["Biggest dip (max drawdown)", fmt$(s.max_drawdown) + " (" + s.max_drawdown_pct.toFixed(1) + "%)", s.max_drawdown > 0 ? "neg" : ""]
    ]);
    $("backtest-plain").textContent = d.plain_summary;
    drawChart(d.equity);
    fillTable($("tbl-trades"), ["Entry time","Direction","Entry","How it ended","Result (R)","Profit / loss","Setup score"],
      d.trades.map(t => `<tr><td>${t.entry_time.slice(0,16)}</td><td>${t.direction.toUpperCase()}</td>
        <td>${fmtN(t.entry)}</td><td>${t.exit_label}</td>
        <td class="${cls(t.r_multiple)}">${(t.r_multiple >= 0 ? "+" : "") + t.r_multiple.toFixed(2)}R</td>
        <td class="${cls(t.pnl)}">${fmt$signed(t.pnl)}</td><td>${t.score}</td></tr>`));
    $("backtest-results").style.display = "block";
    setStatus("", "");
    $("backtest-results").scrollIntoView({behavior:"smooth"});
  }catch(err){
    setStatus("error", err.message);
  }finally{
    $("btn-analyse").disabled = false; $("btn-backtest").disabled = false;
  }
}

$("btn-analyse").addEventListener("click", runAnalyse);
$("btn-backtest").addEventListener("click", runBacktest);
$("btn-upload").addEventListener("click", async () => {
  const f = $("upload").files[0];
  if(!f){ setStatus("error", "Choose a CSV file first, then press Upload CSV."); return; }
  const fd = new FormData();
  fd.append("file", f);
  setStatus("working", "Uploading " + f.name + "…");
  try{
    const res = await fetch("/api/upload", {method:"POST", body: fd});
    const data = await res.json();
    if(!res.ok || data.error) throw new Error(data.error || "Upload failed.");
    await loadFiles(data.filename);
    setStatus("", "");
  }catch(err){ setStatus("error", err.message); }
});

const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
function fmtBarTime(ts){
  const m = /^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})/.exec(ts || "");
  if(!m) return ts || "";
  return parseInt(m[3],10) + " " + MONTHS[parseInt(m[2],10)-1] + " " + m[4] + ":" + m[5];
}
function setRefreshStatus(kind, msg){
  const el = $("refresh-status");
  el.className = kind || "";
  el.textContent = msg || "";
  el.style.display = kind ? "block" : "none";
}
function refreshSummary(d){
  const parts = [];
  let changed = false;
  (d.timeframes || []).forEach(r => {
    if(r.error){ parts.push(r.timeframe + " couldn't update"); return; }
    if(r.created){
      changed = true;
      parts.push(r.timeframe + " file created with " + r.bars_added.toLocaleString() + " bars");
    }else if(r.bars_added > 0){
      changed = true;
      parts.push(r.timeframe + " +" + r.bars_added.toLocaleString() + " new bar" + (r.bars_added === 1 ? "" : "s"));
    }else{
      parts.push(r.timeframe + " up to date");
    }
  });
  if(!parts.length) return "Updated.";
  return (changed ? "Updated just now — " : "Already up to date — ") + parts.join(" · ") + ".";
}
$("btn-refresh").addEventListener("click", async () => {
  const btn = $("btn-refresh");
  const oldText = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Updating…";
  setRefreshStatus("", "");
  try{
    const d = await post("/api/refresh", {source: $("source").value});
    await loadFiles();
    setRefreshStatus("ok", refreshSummary(d));
  }catch(err){
    setRefreshStatus("error", err.message);
  }finally{
    btn.disabled = false;
    btn.textContent = oldText;
  }
});

loadFiles().catch(err => setStatus("error", "Could not load the file list: " + err.message));
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# HTTP server (standard library only).
# ---------------------------------------------------------------------------

def _parse_multipart(body: bytes, content_type: str):
    """Minimal multipart/form-data parser — enough for a file upload form.

    Returns {field_name: (filename_or_None, bytes)}.
    """
    m = re.search(r'boundary=(?:"([^"]+)"|([^;]+))', content_type or "")
    if not m:
        raise ValueError("Upload request was not understood (no boundary).")
    boundary = (m.group(1) or m.group(2)).strip().encode()
    fields = {}
    for part in body.split(b"--" + boundary):
        part = part.strip(b"\r\n")
        if not part or part == b"--":
            continue
        if part.endswith(b"--"):
            part = part[:-2].rstrip(b"\r\n")
        head, sep, data = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        disp = re.search(
            rb'Content-Disposition:\s*form-data;\s*name="([^"]+)"'
            rb'(?:;\s*filename="([^"]*)")?',
            head,
            re.IGNORECASE,
        )
        if not disp:
            continue
        name = disp.group(1).decode("utf-8", "replace")
        filename = disp.group(2).decode("utf-8", "replace") if disp.group(2) else None
        fields[name] = (filename, data)
    return fields


def _handle_upload(handler) -> dict:
    length = int(handler.headers.get("Content-Length") or 0)
    if length <= 0:
        raise ValueError("No file was received.")
    if length > MAX_UPLOAD_BYTES:
        raise ValueError("That file is too large (60 MB limit).")
    body = handler.rfile.read(length)
    fields = _parse_multipart(body, handler.headers.get("Content-Type", ""))
    if "file" not in fields or not fields["file"][0]:
        raise ValueError("No file was received — choose a CSV file first.")
    filename, data = fields["file"]
    clean = Path(filename).name
    if not clean.lower().endswith(".csv"):
        raise ValueError("Only .csv files can be uploaded.")
    if not data.strip():
        raise ValueError("That file is empty.")
    # Validate it parses as candles before keeping it.
    from io import BytesIO

    from .data import load_candles

    try:
        load_candles(BytesIO(data))
    except Exception as exc:
        raise ValueError(f"That file could not be read as candle data: {exc}")
    (PROJECT_ROOT / clean).write_bytes(data)
    return {"filename": clean, "files": list_csv_files()}


class KT2Handler(BaseHTTPRequestHandler):
    server_version = "KT2Web/1.0"

    # -- helpers ------------------------------------------------------------
    def _send(self, code: int, body: bytes, content_type: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            raise ValueError("The request could not be understood.")

    # -- routes ---------------------------------------------------------------
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/files":
            self._send_json(
                200,
                {"files": list_csv_files(), "timeframe_files": TIMEFRAME_FILE_MAP},
            )
        else:
            self._send_json(404, {"error": "Not found."})

    def do_POST(self):
        try:
            if self.path == "/api/analyse":
                self._send_json(200, run_analyse(self._read_json()))
            elif self.path == "/api/backtest":
                self._send_json(200, run_backtest_web(self._read_json()))
            elif self.path == "/api/upload":
                self._send_json(200, _handle_upload(self))
            elif self.path == "/api/refresh":
                self._send_json(200, refresh_live_data(self._read_json()))
            else:
                self._send_json(404, {"error": "Not found."})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except FileNotFoundError:
            self._send_json(400, {"error": "That data file could not be found."})
        except Exception as exc:  # readable error, never a stack trace on the page
            self._send_json(500, {"error": f"Something went wrong: {exc}"})

    def log_message(self, fmt, *args):  # keep the launcher window tidy
        pass


def main() -> int:
    try:
        server = ThreadingHTTPServer((HOST, PORT), KT2Handler)
    except OSError:
        # Almost certainly already running — just open the page.
        print(f"KT-2 Web already seems to be running. Opening {URL} ...")
        webbrowser.open(URL)
        return 0
    server.daemon_threads = True
    print("=" * 60)
    print("  KT-2 — King's Terminal (web interface)")
    print(f"  Open in your browser:  {URL}")
    print("  Running on this computer only. Close this window,")
    print("  or press Ctrl+C, to stop it.")
    print("=" * 60)
    threading.Timer(0.8, lambda: webbrowser.open(URL)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
