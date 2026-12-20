"""Tests for the web UI's live-data refresh merge logic (no network).

The functions under test are pure: raw Binance-style klines go in,
merged CSV text comes out. The feed itself is never contacted here.
"""

from datetime import datetime, timedelta, timezone

from kt2.web import klines_to_new_bars, merge_live_bars

CSV_TEXT = (
    "time,open,high,low,close,volume\n"
    "2026-12-18 22:00:00,3635.66,3637.48,3635.65,3637.47,0\n"
    "2026-12-18 23:00:00,3637.47,3641.55,3636.89,3638.01,0\n"
)
LAST_TIME = datetime(2026, 12, 18, 23, 0, 0)
# A fixed "now" — midday EST on 19 Dec 2026 — as epoch milliseconds.
NOW_MS = int(
    datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc).timestamp() * 1000
) + 5 * 3600 * 1000


def make_kline(est_time, o=100.0, h=101.0, l=99.0, c=100.5, v=12.5,
               close_ms=None):
    """Build a Binance-style kline array for a bar opening at `est_time`.

    `est_time` is a naive EST datetime; Binance stamps bars in UTC,
    which is EST + 5 hours.
    """
    open_utc = (est_time + timedelta(hours=5)).replace(tzinfo=timezone.utc)
    open_ms = int(open_utc.timestamp() * 1000)
    if close_ms is None:
        close_ms = open_ms + 3_600_000 - 1
    return [open_ms, str(o), str(h), str(l), str(c), str(v), close_ms,
            "0", 0, "0", "0", "0"]


def test_appends_only_bars_after_last_timestamp():
    klines = [
        make_kline(datetime(2026, 12, 18, 22, 0)),  # already in the file
        make_kline(datetime(2026, 12, 18, 23, 0)),  # the file's last bar
        make_kline(datetime(2026, 12, 19, 0, 0), c=3640.25),
        make_kline(datetime(2026, 12, 19, 1, 0), c=3642.50),
    ]
    result = merge_live_bars(CSV_TEXT, klines, now_ms=NOW_MS)
    assert result["bars_added"] == 2
    assert result["last_time"] == datetime(2026, 12, 19, 1, 0)
    assert result["latest_close"] == 3642.50
    # Existing rows are untouched and still first, in order.
    assert result["text"].startswith(CSV_TEXT)
    lines = result["text"].strip().splitlines()
    assert len(lines) == 1 + 2 + 2  # header + old rows + new rows
    assert lines[3].startswith("2026-12-19 00:00:00,")
    assert lines[4].startswith("2026-12-19 01:00:00,")


def test_utc_open_time_is_converted_to_est():
    # 05:00 UTC is 00:00 EST — the bar must land on the EST timestamp.
    open_ms = int(datetime(2026, 12, 19, 5, 0,
                           tzinfo=timezone.utc).timestamp() * 1000)
    kline = [open_ms, "100", "101", "99", "100.5", "3",
             open_ms + 3_599_999, "0", 0, "0", "0", "0"]
    bars = klines_to_new_bars([kline], LAST_TIME, now_ms=NOW_MS)
    assert len(bars) == 1
    assert bars[0]["time"] == datetime(2026, 12, 19, 0, 0)


def test_bar_still_forming_is_skipped():
    forming = make_kline(datetime(2026, 12, 19, 0, 0),
                          close_ms=NOW_MS + 3_600_000)  # closes in future
    done = make_kline(datetime(2026, 12, 19, 1, 0))
    bars = klines_to_new_bars([forming, done], LAST_TIME, now_ms=NOW_MS)
    assert [b["time"] for b in bars] == [datetime(2026, 12, 19, 1, 0)]


def test_duplicate_klines_are_added_once():
    kline = make_kline(datetime(2026, 12, 19, 0, 0))
    result = merge_live_bars(CSV_TEXT, [kline, kline, list(kline)],
                             now_ms=NOW_MS)
    assert result["bars_added"] == 1


def test_no_new_bars_leaves_text_unchanged():
    klines = [make_kline(datetime(2026, 12, 18, 23, 0))]
    result = merge_live_bars(CSV_TEXT, klines, now_ms=NOW_MS)
    assert result["bars_added"] == 0
    assert result["text"] == CSV_TEXT
    assert result["last_time"] == LAST_TIME
    assert result["latest_close"] == 3638.01  # from the file's last row


def test_row_format_matches_file_convention():
    kline = make_kline(datetime(2026, 12, 19, 0, 0),
                        o=3638.01, h=3641.5, l=3636.0, c=3640.2, v=46.3382)
    result = merge_live_bars(CSV_TEXT, [kline], now_ms=NOW_MS)
    new_line = result["text"].strip().splitlines()[-1]
    assert new_line == "2026-12-19 00:00:00,3638.01,3641.50,3636.00,3640.20,46.3382"


def test_malformed_klines_are_ignored():
    good = make_kline(datetime(2026, 12, 19, 0, 0))
    bars = klines_to_new_bars([["nonsense"], [], None, good],
                              LAST_TIME, now_ms=NOW_MS)
    assert len(bars) == 1
