"""
Checks for the results page. Everything here uses made-up data and temporary
folders. Nothing contacts Alpaca or OpenAI.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dashboard

TODAY = "2026-12-10"


def _trade(day="2026-12-09", pnl=None, **extra):
    return {"date": day, "symbol": "TEST", "side": "buy", "shares": 10, "entry_price": 100.0,
            "exit_price": None if pnl is None else 100 + pnl / 10, "exit_reason": None, "pnl": pnl,
            "outcome": "open" if pnl is None else "win" if pnl > 0 else "loss", **extra}


def _page_data(html):
    return json.loads(html.split('id="data">')[1].split("</script>")[0])


def test_totals_add_up_and_unfinished_trades_are_left_out():
    view = dashboard.build_view([_trade(pnl=50.25), _trade(pnl=-20), _trade(pnl=0), _trade()], [], TODAY)
    assert view["total"] == {"trades": 4, "wins": 1, "losses": 1, "unfinished": 1, "pnl": 30.25}


def test_only_todays_open_trade_counts_as_still_open():
    view = dashboard.build_view([_trade(day="2026-12-09"), _trade(day=TODAY)], [], TODAY)
    assert [t["result"] for t in view["trades"]] == ["open", "missing"]  # newest first


def test_trades_beat_an_out_of_date_summary():
    stale = {"date": "2026-12-09", "total_trades": 1, "wins": 0, "losses": 0, "total_pnl": 0, "insights": "Hi"}
    day, = dashboard.build_view([_trade(pnl=40)], [stale], TODAY)["days"]
    assert (day["pnl"], day["wins"], day["review"]) == (40, 1, "Hi")


def test_summary_is_used_when_the_trades_are_gone_and_the_latest_one_wins():
    first = {"date": "2026-12-09", "total_trades": 3, "wins": 1, "losses": 1, "total_pnl": 5, "insights": "a"}
    second = {**first, "wins": 2, "total_pnl": 15, "insights": "b"}
    view = dashboard.build_view([], [first, second], TODAY)
    assert view["total"] == {"trades": 3, "wins": 2, "losses": 1, "unfinished": 0, "pnl": 15}
    assert view["days"][0]["review"] == "b"


def test_build_works_before_any_trade_and_never_mixes_in_the_examples(tmp_path):
    data = _page_data(dashboard.build(tmp_path).read_text(encoding="utf-8"))
    assert data["real"] == {"total": {"trades": 0, "wins": 0, "losses": 0, "unfinished": 0, "pnl": 0},
                            "days": [], "trades": [], "gaps": False, "trend": True}
    assert all(t["symbol"].startswith("DEMO-") for t in data["sample"]["trades"])


def test_text_in_a_review_cannot_break_the_page(tmp_path):
    nasty = "</script><script>bad()</script>"
    (tmp_path / "daily_summaries.json").write_text(json.dumps([{"date": "2026-12-09", "insights": nasty}]))
    data = _page_data(dashboard.build(tmp_path).read_text(encoding="utf-8"))
    assert data["real"]["days"][0]["review"] == nasty


def test_missing_numbers_and_damaged_files(tmp_path):
    log = tmp_path / "trade_log.json"
    log.write_text(json.dumps([_trade(pnl=5, rsi=float("nan"))]))
    dashboard.build(tmp_path)
    log.write_text("[{")
    with pytest.raises(SystemExit, match="trade_log.json is damaged"):
        dashboard.build(tmp_path)


def test_a_slow_trend_holding_stays_open_and_counts_on_the_day_it_closes():
    held = _trade(day="2026-01-05", strategy="slow_trend", open_pnl=120.5)
    row, = dashboard.build_view([held], [], TODAY)["trades"]
    assert (row["result"], row["so_far"]) == ("open", 120.5)

    sold = _trade(day="2026-01-05", pnl=300, strategy="slow_trend", exit_date="2026-12-09")
    day, = dashboard.build_view([sold], [], TODAY)["days"]
    assert (day["date"], day["pnl"]) == ("2026-12-09", 300)


def test_gap_wording_shows_only_when_it_applies():
    def shown(trades, strategy):
        view = dashboard.build_view(trades, [], TODAY, strategy)
        return view["gaps"], view["trend"]

    old, new = _trade(pnl=5), _trade(pnl=5, strategy="slow_trend")
    assert shown([], "slow_trend") == (False, True)
    assert shown([new], "slow_trend") == (False, True)
    assert shown([old, new], "slow_trend") == (True, True)
    assert shown([old], "gaps") == (True, False)


def test_the_example_matches_the_strategy():
    views = {s: dashboard.build_view(*dashboard.sample_records(s), dashboard.SAMPLE_TODAY, s)
             for s in ("slow_trend", "gaps")}
    assert (views["slow_trend"]["gaps"], views["slow_trend"]["trend"]) == (False, True)
    assert (views["gaps"]["gaps"], views["gaps"]["trend"]) == (True, False)
    assert views["slow_trend"]["total"] == {"trades": 4, "wins": 2, "losses": 1, "unfinished": 1, "pnl": 7575}
    assert views["slow_trend"]["trades"][0]["so_far"] == 2563
