"""
Safety checks for the morning price scan and the end-of-day trade results.

Everything here uses made-up data. Nothing contacts Alpaca or OpenAI and no
orders are placed, so these are safe to run at any time:

    python -m pytest tests -v
"""

import json
import sys
import uuid
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import backtest_engine
import filter_agent
import finder_agent
import reflector_agent
from alpaca.trading.models import Order

ET = ZoneInfo("America/New_York")


# ---------------------------------------------------------------------------
# Pretend market-data service
# ---------------------------------------------------------------------------

def _bar(day, open_, close, volume=1_000_000):
    # Alpaca stamps a daily bar with midnight New York time.
    return SimpleNamespace(timestamp=datetime.combine(day, time(), ET),
                           open=open_, close=close, volume=volume)


def _weekdays_before(day, count):
    days = []
    while len(days) < count:
        day -= timedelta(days=1)
        if day.weekday() < 5:
            days.append(day)
    return days[::-1]


class FakeMarketData:
    """Follows Alpaca's documented rules: start and end are inclusive, dates
    mean midnight UTC, and the free plan refuses all-exchange ("sip") data
    from the last 15 minutes."""

    def __init__(self, bars, now):
        self.bars, self.now = bars, now

    def get_stock_bars(self, request):
        utc = lambda d: d.replace(tzinfo=timezone.utc)
        feed = getattr(request.feed, "value", request.feed)
        recent = self.now - timedelta(minutes=15)
        end = utc(request.end) if request.end else (self.now if feed == "iex" else recent)
        if feed != "iex" and end > recent:
            raise RuntimeError("subscription does not permit querying recent SIP data")
        wanted = request.symbol_or_symbols
        wanted = [wanted] if isinstance(wanted, str) else wanted
        found = {s: [b for b in self.bars.get(s, []) if utc(request.start) <= b.timestamp <= end]
                 for s in wanted}
        found = {s: b for s, b in found.items() if b}

        class Result(dict):
            data = found
        return Result(found)


@pytest.fixture
def market(monkeypatch):
    """Call market(bars, day) to pretend it is 09:31 New York time on `day`."""
    def setup(bars, day):
        now = datetime.combine(day, time(9, 31), ET)

        class FakeDate(date):
            @classmethod
            def today(cls):
                return cls(day.year, day.month, day.day)

        class FakeDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return now.astimezone(tz)

        for module in (finder_agent, filter_agent):
            monkeypatch.setattr(module, "date", FakeDate, raising=False)
            monkeypatch.setattr(module, "datetime", FakeDateTime, raising=False)
            monkeypatch.setattr(module, "StockHistoricalDataClient",
                                lambda *a: FakeMarketData(bars, now))
    return setup


# A Tuesday in winter and a Tuesday in summer (the clocks differ).
@pytest.mark.parametrize("today", [date(2026, 12, 15), date(2026, 7, 14)])
def test_scan_uses_this_mornings_gap_not_yesterdays(market, today):
    d1, d2 = _weekdays_before(today, 2)
    market({
        # Jumped yesterday, flat this morning: must NOT be picked.
        "OLDGAP": [_bar(d1, 100, 100), _bar(d2, 110, 110), _bar(today, 110, 110)],
        # Flat yesterday, jumps 5% this morning: must be picked.
        "NEWGAP": [_bar(d1, 100, 100), _bar(d2, 100, 100), _bar(today, 105, 105)],
    }, today)

    gaps = finder_agent.find_gaps(["OLDGAP", "NEWGAP"])

    assert [g["symbol"] for g in gaps] == ["NEWGAP"]
    assert gaps[0]["prev_close"] == 100
    assert gaps[0]["today_open"] == 105
    assert gaps[0]["gap_pct"] == 0.05


def test_scan_picks_nothing_when_there_is_no_price_for_today(market):
    """Market holiday, or a share that has not traded yet this morning."""
    today = date(2026, 12, 15)
    d1, d2 = _weekdays_before(today, 2)
    market({"OLDGAP": [_bar(d1, 100, 100), _bar(d2, 110, 110)]}, today)

    assert finder_agent.find_gaps(["OLDGAP"]) == []


def test_share_class_symbols_keep_their_dot(monkeypatch):
    """Alpaca knows Berkshire Hathaway as BRK.B, not BRK-B."""
    page = "<table><tr><th>Symbol</th></tr><tr><td>BRK.B</td></tr><tr><td>AAPL</td></tr></table>"
    monkeypatch.setattr(finder_agent.requests, "get", lambda *a, **k: SimpleNamespace(text=page))

    assert finder_agent.get_sp500_symbols() == ["BRK.B", "AAPL"]


def test_filter_matches_the_backtester(market):
    """The filter judges volume and RSI on finished days only, as the
    backtester does. Today's few seconds of volume must not count."""
    today = date(2026, 12, 15)
    days = _weekdays_before(today, 25)
    finished = [_bar(d, 100, 100 + i % 3, 1_000_000 + i * 1000) for i, d in enumerate(days)]
    finished[-1].volume = 2_000_000
    bars = {"ABC": finished + [_bar(today, 105, 105, volume=500)]}
    market(bars, today)

    result = filter_agent._get_technicals("ABC", FakeMarketData(
        bars, datetime.combine(today, time(9, 31), ET)))

    assert result["volume_ratio"] == pytest.approx(
        backtest_engine._volume_ratio([b.volume for b in finished], 2_000_000), abs=0.01)
    assert result["volume_ratio"] > 1.5
    assert result["rsi"] == backtest_engine._compute_rsi([b.close for b in finished])


# ---------------------------------------------------------------------------
# Pretend broker, for the end-of-day results
# ---------------------------------------------------------------------------

ENTRY_TIME = datetime(2026, 12, 15, 14, 31, tzinfo=timezone.utc)


def _order(side, type_, status, price=None, when=ENTRY_TIME, legs=None, order_id=None):
    """Build a real alpaca-py Order, the same object the live app receives."""
    return Order(id=order_id or str(uuid.uuid4()), client_order_id="x", symbol="ABC",
                 created_at=when, updated_at=when, submitted_at=when,
                 order_class="bracket" if legs else "simple", type=type_, order_type=type_,
                 side=side, time_in_force="day", status=status, extended_hours=False,
                 qty="10", filled_avg_price=price, legs=legs)


class FakeBroker:
    """Only includes the exit legs when asked for them (nested=True)."""

    def __init__(self, parent, others=()):
        self.parent, self.others = parent, list(others)

    def get_orders(self, filter=None):
        return [*self.others, self.parent.model_copy(update={"legs": None})]

    def get_order_by_id(self, order_id, filter=None):
        assert str(order_id) == str(self.parent.id)
        if filter is not None and filter.nested:
            return self.parent
        return self.parent.model_copy(update={"legs": None})


def _close_day(monkeypatch, tmp_path, side, broker):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(reflector_agent, "get_trading_client", lambda: broker)
    monkeypatch.setattr(reflector_agent, "_run_postmortem", lambda trades: "(skipped)")
    Path("trade_log.json").write_text(json.dumps([{
        "date": str(date.today()), "timestamp": "2026-12-15T14:31:05",
        "symbol": "ABC", "side": side, "shares": 10, "entry_price": 100.0,
        "order_id": str(broker.parent.id), "exit_price": None, "exit_reason": None,
        "pnl": None, "outcome": "open"}]))
    summary = reflector_agent.close_day()
    return json.loads(Path("trade_log.json").read_text())[0], summary


@pytest.mark.parametrize("side, target, stop, reason, pnl", [
    ("buy",  104, None, "target",  40),
    ("buy",  None, 98,  "stop",   -20),
    ("sell", 96,  None, "target",  40),
    ("sell", None, 102, "stop",   -20),
])
def test_finished_trade_gets_a_result(monkeypatch, tmp_path, side, target, stop, reason, pnl):
    exit_side = "sell" if side == "buy" else "buy"
    legs = [_order(exit_side, "limit", "filled" if target else "canceled", target),
            _order(exit_side, "stop", "filled" if stop else "canceled", stop)]
    broker = FakeBroker(_order(side, "market", "filled", 100, legs=legs))

    trade, summary = _close_day(monkeypatch, tmp_path, side, broker)

    assert (trade["exit_reason"], trade["pnl"]) == (reason, pnl)
    assert trade["outcome"] == ("win" if pnl > 0 else "loss")
    assert summary["total_pnl"] == pnl


@pytest.mark.parametrize("side, price", [("buy", 101), ("sell", 99)])
def test_trade_closed_before_the_bell_gets_a_result(monkeypatch, tmp_path, side, price):
    exit_side = "sell" if side == "buy" else "buy"
    legs = [_order(exit_side, "limit", "canceled"), _order(exit_side, "stop", "canceled")]
    closing = _order(exit_side, "market", "filled", price, ENTRY_TIME + timedelta(hours=6))
    broker = FakeBroker(_order(side, "market", "filled", 100, legs=legs), [closing])

    trade, _ = _close_day(monkeypatch, tmp_path, side, broker)

    assert (trade["exit_reason"], trade["pnl"], trade["outcome"]) == ("flatten", 10, "win")


def test_trade_still_open_stays_open(monkeypatch, tmp_path):
    """An older sale of the same share must not be mistaken for this exit."""
    legs = [_order("sell", "limit", "new"), _order("sell", "stop", "held")]
    old_sale = _order("sell", "market", "filled", 150, ENTRY_TIME - timedelta(days=1))
    broker = FakeBroker(_order("buy", "market", "filled", 100, legs=legs), [old_sale])

    trade, _ = _close_day(monkeypatch, tmp_path, "buy", broker)

    assert (trade["outcome"], trade["pnl"]) == ("open", None)
