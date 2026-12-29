"""
Safety checks for the loss limit, the daily trade cap and the scheduler.

Everything here uses made-up data. Nothing contacts Alpaca or OpenAI and no
orders are placed, so these are safe to run at any time:

    python -m pytest tests -v
"""

import sys
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main as trading_main
import risk_agent
import scheduler
from alpaca.trading.models import Calendar, Order

ET = ZoneInfo("America/New_York")
STOCK = {"symbol": "ABC", "today_open": 100.0, "gap_pct": 0.05}


# ---------------------------------------------------------------------------
# Loss limit
# ---------------------------------------------------------------------------

@pytest.fixture
def trade_allowed(monkeypatch, tmp_path):
    """Call trade_allowed(equity, yesterday) to ask if a trade would be approved."""
    monkeypatch.setattr(risk_agent, "PEAK_FILE", tmp_path / "peak_equity.json", raising=False)
    # Fixed here so the tests still hold if the limit in config.py is changed.
    monkeypatch.setattr(risk_agent, "MAX_DRAWDOWN", 0.05)

    def ask(equity, yesterday):
        account = SimpleNamespace(equity=equity, last_equity=yesterday, portfolio_value=equity)
        monkeypatch.setattr(risk_agent, "get_trading_client",
                            lambda: SimpleNamespace(get_account=lambda: account))
        return bool(risk_agent.evaluate([dict(STOCK)]))
    return ask


def test_slow_losses_reach_the_overall_limit(trade_allowed):
    """Losing 2% a day never breaks the limit in one day, but it adds up."""
    assert trade_allowed(100_000, 100_000)
    assert trade_allowed(98_000, 100_000)
    assert trade_allowed(96_000, 98_000)
    assert not trade_allowed(95_000, 96_000)      # exactly 5% below the peak
    assert not trade_allowed(95_000, 95_000)      # and it stays stopped


def test_overall_limit_follows_the_account_up(trade_allowed):
    assert trade_allowed(100_000, 100_000)
    assert trade_allowed(120_000, 118_000)
    assert not trade_allowed(113_000, 115_000)    # above the start, 5.8% below the peak


def test_one_bad_day_stops_trading(trade_allowed):
    assert trade_allowed(95_100, 100_000)
    assert not trade_allowed(95_000, 100_000)


def test_deleting_the_peak_file_starts_again(trade_allowed):
    trade_allowed(100_000, 100_000)
    assert not trade_allowed(80_000, 80_000)
    risk_agent.PEAK_FILE.unlink()
    assert trade_allowed(80_000, 80_000)


@pytest.mark.parametrize("contents", ["", "not json", "{}", "[]", '{"peak_equity": null}'])
def test_unreadable_peak_file_blocks_trading(trade_allowed, contents):
    risk_agent.PEAK_FILE.write_text(contents)
    with pytest.raises(RuntimeError, match="loss limit can't be checked"):
        trade_allowed(100_000, 100_000)


# ---------------------------------------------------------------------------
# Five trades a day
# ---------------------------------------------------------------------------

def _order(symbol, order_class, when, side="buy"):
    """Build a real alpaca-py Order, the same object the live app receives."""
    return Order(id=str(uuid.uuid4()), client_order_id="x", symbol=symbol, created_at=when,
                 updated_at=when, submitted_at=when, order_class=order_class, type="market",
                 order_type="market", side=side, time_in_force="day", status="filled",
                 extended_hours=False, qty="10")


class FakeBroker:
    def __init__(self):
        self.orders = []

    def get_account(self):
        return SimpleNamespace(equity=100_000, last_equity=100_000, portfolio_value=100_000)

    def get_orders(self, filter=None):
        assert filter.nested and filter.status.value == "all"
        after = filter.after if filter.after.tzinfo else filter.after.replace(tzinfo=timezone.utc)
        return [o for o in self.orders if o.submitted_at > after]

    def submit_order(self, request):
        order = _order(request.symbol, request.order_class.value, datetime.now(timezone.utc))
        self.orders.append(order)
        return order


@pytest.fixture
def morning(monkeypatch, tmp_path):
    """Returns (broker, run). run(symbols) is a morning run that finds those stocks."""
    broker = FakeBroker()
    monkeypatch.setattr(risk_agent, "PEAK_FILE", tmp_path / "peak_equity.json", raising=False)
    monkeypatch.setattr(risk_agent, "get_trading_client", lambda: broker)
    monkeypatch.setattr(trading_main.reflector_agent, "log_trade", lambda *a: None)
    monkeypatch.setattr(trading_main.filter_agent, "StockHistoricalDataClient", lambda *a: None)
    monkeypatch.setattr(trading_main.filter_agent, "_get_technicals",
                        lambda *a: {"volume_ratio": 2, "rsi": 50})

    def run(symbols):
        monkeypatch.setattr(trading_main.finder_agent, "run",
                            lambda: [{**STOCK, "symbol": s} for s in symbols])
        trading_main.morning_run()
        return [o.symbol for o in broker.orders]
    return broker, run


def test_second_morning_run_cannot_pass_the_cap(morning):
    _, run = morning
    assert run("ABCDEFG") == list("ABCDE")
    assert run("HIJ") == list("ABCDE")


def test_second_run_only_fills_the_free_places(morning):
    _, run = morning
    assert run("ABC") == list("ABC")
    # A to C are already traded, so only D and E may be added.
    assert run("ABCDEFG") == list("ABCDE")


def test_closing_orders_and_older_trades_do_not_use_up_the_cap(morning):
    broker, run = morning
    now = datetime.now(timezone.utc)
    broker.orders = [_order("OLD", "bracket", now - timedelta(days=2)) for _ in range(5)]
    broker.orders += [_order("OLD", "simple", now, side="sell") for _ in range(5)]
    assert run("ABCDEFG")[10:] == list("ABCDE")


def test_no_trades_if_todays_count_is_unknown(morning, monkeypatch):
    broker, run = morning
    def fail(filter=None):
        raise ConnectionError("offline")
    monkeypatch.setattr(broker, "get_orders", fail)
    assert run("ABC") == []


# ---------------------------------------------------------------------------
# Market days
# ---------------------------------------------------------------------------

@pytest.fixture
def run_day(monkeypatch):
    """Call run_day(day, close) to play a whole day through the scheduler and
    list what ran and when. close=None means the market is shut."""
    def play(day, close, lookup_fails=lambda now: False, strategy="gaps"):
        clock, ran = {}, []

        def get_calendar(filters=None):
            if lookup_fails(clock["now"]):
                raise ConnectionError("offline")
            if close is None:
                return []
            return [Calendar(date=str(day), open="09:30", close=close)]

        monkeypatch.setattr(scheduler, "get_trading_client",
                            lambda: SimpleNamespace(get_calendar=get_calendar))
        monkeypatch.setattr(scheduler, "_SCHEDULE", [
            (*row[:-1], lambda label=row[-2]: ran.append((f"{clock['now']:%H:%M}", label)))
            for row in scheduler._SCHEDULES[strategy]])

        schedule = scheduler.DailySchedule()
        now = datetime(day.year, day.month, day.day, tzinfo=ET)
        while now.date() == day:
            clock["now"] = now
            schedule.run_due(now)
            now += timedelta(seconds=30)
        return ran
    return play


# One day in winter time and one in summer time.
@pytest.mark.parametrize("day", [date(2026, 12, 15), date(2026, 7, 14)])
def test_normal_day_runs_each_stage_once(run_day, day):
    assert run_day(day, "16:00") == [
        ("09:31", "MORNING SCAN"), ("15:55", "FLATTEN POSITIONS"), ("16:05", "END OF DAY")]


def test_nothing_runs_on_a_market_holiday(run_day):
    assert run_day(date(2027, 1, 1), None) == []      # New Year's Day, a Friday


def test_nothing_runs_at_the_weekend(run_day):
    assert run_day(date(2026, 12, 19), None) == []


def test_early_close_brings_the_closing_stages_forward(run_day):
    """The market shuts at 13:00 ET on Christmas Eve. Closing positions at the
    usual 15:55 would be too late."""
    assert run_day(date(2026, 12, 24), "13:00") == [
        ("09:31", "MORNING SCAN"), ("12:55", "FLATTEN POSITIONS"), ("13:05", "END OF DAY")]


def test_unknown_hours_block_new_trades_but_still_close_old_ones(run_day):
    assert run_day(date(2026, 12, 15), "16:00", lookup_fails=lambda now: True) == [
        ("15:55", "FLATTEN POSITIONS"), ("16:05", "END OF DAY")]


def test_brief_outage_recovers(run_day):
    ran = run_day(date(2026, 12, 15), "16:00", lookup_fails=lambda now: now.hour < 9)
    assert [label for _, label in ran] == ["MORNING SCAN", "FLATTEN POSITIONS", "END OF DAY"]


# ---------------------------------------------------------------------------
# The slow trend schedule
# ---------------------------------------------------------------------------

def test_slow_trend_never_scans_for_gaps_or_sells_everything(run_day):
    assert run_day(date(2026, 12, 15), "16:00", strategy="slow_trend") == [
        ("15:50", "SLOW TREND CHECK"), ("16:05", "END OF DAY")]


def test_slow_trend_follows_an_early_close(run_day):
    assert run_day(date(2026, 12, 24), "13:00", strategy="slow_trend") == [
        ("12:50", "SLOW TREND CHECK"), ("13:05", "END OF DAY")]


def test_slow_trend_does_not_trade_if_market_hours_are_unknown(run_day):
    assert run_day(date(2026, 12, 15), "16:00", lookup_fails=lambda now: True, strategy="slow_trend") == [
        ("16:05", "END OF DAY")]
