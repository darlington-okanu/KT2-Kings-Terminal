"""Tests for the web UI's multi-timeframe live refresh (no network).

The refresh is driven through a fake fetcher that hands back fixture
klines, and all file IO happens in pytest's tmp_path — the real data
files in the project folder are never touched.
"""

from datetime import datetime, timedelta, timezone

import pytest

from kt2.web import (
    LIVE_BACKUP_NAME,
    TIMEFRAME_FILE_MAP,
    TIMEFRAME_ORDER,
    refresh_live_data,
    refresh_timeframe_file,
    seed_csv_text,
)

# A fixed "now": 17:00 UTC on 20 Dec 2026 == 12:00 EST.
NOW_MS = int(datetime(2026, 12, 20, 17, 0, tzinfo=timezone.utc).timestamp() * 1000)
NOW_EST = datetime(2026, 12, 20, 12, 0)


def make_kline(est_time, minutes=60, o=100.0, h=101.0, l=99.0, c=100.5,
               v=12.5, close_ms=None):
    """Binance-style kline for a bar opening at `est_time` (naive EST).

    Binance stamps bars in UTC, which is EST + 5 hours. `minutes` is
    the bar length, used to set a realistic close time.
    """
    open_utc = (est_time + timedelta(hours=5)).replace(tzinfo=timezone.utc)
    open_ms = int(open_utc.timestamp() * 1000)
    if close_ms is None:
        close_ms = open_ms + minutes * 60_000 - 1
    return [open_ms, str(o), str(h), str(l), str(c), str(v), close_ms,
            "0", 0, "0", "0", "0"]


def fake_fetcher(series, fail_intervals=()):
    """A fetcher returning fixture klines per interval.

    It ignores `after` on purpose: the merge/seed code under test is
    responsible for filtering, exactly as with the real feed.
    """
    def fetch(interval, after):
        if interval in fail_intervals:
            raise ValueError("feed down")
        return list(series.get(interval, []))

    return fetch


def recent_series(minutes, count=3, step=None):
    """`count` complete bars ending a couple of hours before NOW_EST."""
    step = step or minutes
    start = NOW_EST - timedelta(hours=2) - timedelta(minutes=step * (count - 1))
    return [
        make_kline(start + timedelta(minutes=step * i), minutes=minutes)
        for i in range(count)
    ]


ALL_SERIES = {
    "1m": recent_series(1),
    "5m": recent_series(5),
    "15m": recent_series(15),
    "1h": recent_series(60),
    "4h": recent_series(240),
    "1d": recent_series(1440),
}


# ---------------------------------------------------------------------------
# Seeding — creating a timeframe file that does not exist yet.
# ---------------------------------------------------------------------------

def test_seed_csv_text_keeps_only_complete_bars_in_window():
    after = NOW_EST - timedelta(days=30)
    klines = [
        make_kline(NOW_EST - timedelta(days=40), minutes=15),  # too old
        make_kline(NOW_EST - timedelta(hours=2), minutes=15),
        make_kline(NOW_EST - timedelta(minutes=15), minutes=15,
                   close_ms=NOW_MS + 60_000),  # still forming
    ]
    result = seed_csv_text(klines, after, now_ms=NOW_MS)
    assert result["bars_added"] == 1
    lines = result["text"].splitlines()
    assert lines[0] == "time,open,high,low,close,volume"
    assert len(lines) == 2
    assert lines[1].startswith("2026-12-20 10:00:00,")


def test_seed_creates_timeframe_file(tmp_path):
    fetcher = fake_fetcher({"15m": recent_series(15, count=4)})
    result = refresh_timeframe_file(
        "M15", root=tmp_path, fetcher=fetcher, now_ms=NOW_MS
    )
    assert result["created"] is True
    assert result["bars_added"] == 4
    assert result["error"] is None
    path = tmp_path / "xauusd_m15.csv"
    assert path.is_file()
    lines = path.read_text().splitlines()
    assert lines[0] == "time,open,high,low,close,volume"
    assert len(lines) == 1 + 4
    # A brand-new file has nothing to back up.
    assert not (tmp_path / "xauusd_m15.backup.csv").exists()


def test_seed_with_no_bars_reports_error_and_writes_nothing(tmp_path):
    fetcher = fake_fetcher({"1m": []})
    result = refresh_timeframe_file(
        "M1", root=tmp_path, fetcher=fetcher, now_ms=NOW_MS
    )
    assert result["created"] is False
    assert result["bars_added"] == 0
    assert result["error"]
    assert not (tmp_path / "xauusd_m1.csv").exists()


# ---------------------------------------------------------------------------
# Appending — existing files only ever gain bars after their last one.
# ---------------------------------------------------------------------------

M5_EXISTING = (
    "time,open,high,low,close,volume\n"
    "2026-12-20 10:00:00,100.00,101.00,99.00,100.50,12.5\n"
    "2026-12-20 10:05:00,100.50,101.50,99.50,101.00,10\n"
)


def test_existing_file_appends_only_new_bars_and_backs_up(tmp_path):
    path = tmp_path / "xauusd_m5.csv"
    path.write_text(M5_EXISTING)
    klines = [
        make_kline(datetime(2026, 12, 20, 10, 0), minutes=5),  # in file
        make_kline(datetime(2026, 12, 20, 10, 5), minutes=5),  # last bar
        make_kline(datetime(2026, 12, 20, 10, 10), minutes=5, c=101.25),
        make_kline(datetime(2026, 12, 20, 10, 15), minutes=5, c=101.75),
        make_kline(datetime(2026, 12, 20, 11, 55), minutes=5,
                   close_ms=NOW_MS + 60_000),  # still forming — skipped
    ]
    result = refresh_timeframe_file(
        "M5", root=tmp_path, fetcher=fake_fetcher({"5m": klines}),
        now_ms=NOW_MS,
    )
    assert result["created"] is False
    assert result["bars_added"] == 2
    assert result["last_time"] == "2026-12-20 10:15:00"
    assert result["latest_close"] == 101.75
    text = path.read_text()
    assert text.startswith(M5_EXISTING)  # existing rows untouched
    assert len(text.strip().splitlines()) == 1 + 2 + 2
    backup = tmp_path / "xauusd_m5.backup.csv"
    assert backup.is_file()
    assert backup.read_text() == M5_EXISTING


def test_h1_backup_keeps_its_established_name(tmp_path):
    path = tmp_path / "xauusd_h1.csv"
    path.write_text(M5_EXISTING)
    klines = [make_kline(datetime(2026, 12, 20, 11, 0), minutes=60)]
    result = refresh_timeframe_file(
        "H1", root=tmp_path, fetcher=fake_fetcher({"1h": klines}),
        now_ms=NOW_MS,
    )
    assert result["bars_added"] == 1
    assert (tmp_path / LIVE_BACKUP_NAME).is_file()


def test_second_refresh_adds_nothing(tmp_path):
    fetcher = fake_fetcher({"5m": recent_series(5, count=3)})
    first = refresh_timeframe_file(
        "M5", root=tmp_path, fetcher=fetcher, now_ms=NOW_MS
    )
    assert first["bars_added"] == 3
    text_after_first = (tmp_path / "xauusd_m5.csv").read_text()
    second = refresh_timeframe_file(
        "M5", root=tmp_path, fetcher=fetcher, now_ms=NOW_MS
    )
    assert second["bars_added"] == 0
    assert (tmp_path / "xauusd_m5.csv").read_text() == text_after_first


# ---------------------------------------------------------------------------
# The whole refresh — every timeframe in one call.
# ---------------------------------------------------------------------------

def test_refresh_all_creates_every_timeframe_file(tmp_path):
    result = refresh_live_data(
        {}, root=tmp_path, fetcher=fake_fetcher(ALL_SERIES), now_ms=NOW_MS
    )
    assert result["ok"] is True
    assert result["file"] == "xauusd_h1.csv"
    assert [r["timeframe"] for r in result["timeframes"]] == TIMEFRAME_ORDER
    assert all(r["created"] for r in result["timeframes"])
    assert all(r["error"] is None for r in result["timeframes"])
    assert result["bars_added"] == sum(
        r["bars_added"] for r in result["timeframes"]
    )
    for name in TIMEFRAME_FILE_MAP.values():
        assert (tmp_path / name).is_file()
    # The file list offered to the page holds the data files, not backups.
    assert sorted(result["files"]) == sorted(TIMEFRAME_FILE_MAP.values())


def test_one_timeframe_failure_does_not_block_others(tmp_path):
    fetcher = fake_fetcher(ALL_SERIES, fail_intervals={"1m"})
    result = refresh_live_data(
        {}, root=tmp_path, fetcher=fetcher, now_ms=NOW_MS
    )
    by_tf = {r["timeframe"]: r for r in result["timeframes"]}
    assert "feed down" in by_tf["M1"]["error"]
    assert not (tmp_path / "xauusd_m1.csv").exists()
    for tf in ("M5", "M15", "H1", "H4", "D1"):
        assert by_tf[tf]["error"] is None
        assert (tmp_path / TIMEFRAME_FILE_MAP[tf]).is_file()


def test_all_timeframes_failing_raises(tmp_path):
    fetcher = fake_fetcher(ALL_SERIES, fail_intervals=set(ALL_SERIES))
    with pytest.raises(ValueError):
        refresh_live_data({}, root=tmp_path, fetcher=fetcher, now_ms=NOW_MS)


def test_timeframe_file_map_matches_refresh_order():
    assert list(TIMEFRAME_FILE_MAP) == TIMEFRAME_ORDER
    assert TIMEFRAME_FILE_MAP == {
        "M1": "xauusd_m1.csv",
        "M5": "xauusd_m5.csv",
        "M15": "xauusd_m15.csv",
        "H1": "xauusd_h1.csv",
        "H4": "xauusd_h4.csv",
        "D1": "xauusd_d1.csv",
    }
