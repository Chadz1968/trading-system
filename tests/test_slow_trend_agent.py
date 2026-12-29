"""
Safety checks for the slow trend strategy in the app. Made-up data only.
Nothing contacts Alpaca and no orders are placed.
"""

import json
import subprocess
import sys
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import risk_agent
import slow_trend_agent as agent
import slow_trend_test
from alpaca.trading.enums import OrderSide, OrderStatus

TODAY = datetime.now(agent._ET).date()


def daily(start, end, price):
    """{day: price} for every weekday. price is a number or a function of the day number."""
    out, d, n = {}, start, 0
    while d <= end:
        if d.weekday() < 5:
            out[d] = float(price(n) if callable(price) else price)
            n += 1
        d += timedelta(days=1)
    return out


RISING = daily(TODAY - timedelta(days=420), TODAY - timedelta(days=1), lambda n: 100 + n)
FALLING = daily(TODAY - timedelta(days=420), TODAY - timedelta(days=1), lambda n: 900 - n)


class FakeBroker:
    """Behaves like a tiny paper account. Orders fill at once at `price`."""

    def __init__(self):
        self.price, self.cash, self.shares = 500.0, 100_000.0, 0.0
        self.is_open, self.fills, self.orders, self.others = True, True, [], []

    def equity(self):
        return self.cash + self.shares * self.price

    def get_clock(self):
        return SimpleNamespace(is_open=self.is_open)

    def get_account(self):
        return SimpleNamespace(equity=self.equity(), last_equity=self.equity(),
                               portfolio_value=self.equity(), cash=self.cash)

    def get_all_positions(self):
        mine = [SimpleNamespace(symbol="SPY", qty=str(self.shares), current_price=str(self.price))]
        return (mine if self.shares else []) + self.others

    def _order(self, side, qty):
        now = datetime.now(timezone.utc)
        done = self.fills
        order = SimpleNamespace(
            id=uuid.uuid4(), side=side, status=OrderStatus.FILLED if done else OrderStatus.NEW,
            filled_avg_price=str(self.price) if done else None, filled_qty=str(qty) if done else "0",
            filled_at=now if done else None, submitted_at=now)
        self.orders.append(order)
        if done:
            sign = 1 if side == OrderSide.BUY else -1
            self.shares += sign * qty
            self.cash -= sign * qty * self.price
        return order

    def submit_order(self, request):
        assert request.symbol == "SPY" and request.side == OrderSide.BUY
        return self._order(OrderSide.BUY, request.qty)

    def close_position(self, symbol):
        assert symbol == "SPY"
        return self._order(OrderSide.SELL, self.shares)

    def get_orders(self, filter):
        if filter.status.value == "open":
            return [o for o in self.orders if o.status == OrderStatus.NEW]
        return [o for o in self.orders if o.side == filter.side and o.status != OrderStatus.NEW]

    def get_order_by_id(self, order_id):
        return next(o for o in self.orders if str(o.id) == str(order_id))


@pytest.fixture
def broker(monkeypatch, tmp_path):
    b = FakeBroker()
    b.closes = RISING
    monkeypatch.chdir(tmp_path)   # so the real trade log is never touched
    monkeypatch.setattr(risk_agent, "PEAK_FILE", tmp_path / "peak_equity.json")
    monkeypatch.setattr(agent, "TREND_MAX_DRAWDOWN", 0.30)
    monkeypatch.setattr(agent, "get_trading_client", lambda: b)
    monkeypatch.setattr(agent, "_get_closes", lambda today: b.closes)
    monkeypatch.setattr(agent, "_latest_price", lambda: b.price)
    return b


def trades():
    return json.loads(Path("trade_log.json").read_text())


# --- The decision ----------------------------------------------------------

def test_app_makes_the_same_decisions_as_the_tested_rule():
    """Compare every month of a wobbly made-up market with slow_trend_test.py."""
    closes = daily(date(2015, 1, 1), date(2025, 6, 30), lambda n: 100 + n / 50 + 25 * ((n // 130) % 2) + n % 7)
    prices = sorted(closes.items())
    plan = slow_trend_test.decisions(prices, 10)
    for position, hold in plan.items():
        assert agent.decide(closes, prices[position][0], 10)["hold"] == hold
    assert len(plan) > 100 and len(set(plan.values())) == 2


def test_this_months_prices_do_not_change_the_answer():
    closes = daily(date(2025, 1, 1), date(2026, 3, 20), lambda n: 100 + n)
    crashed = {d: (1.0 if d >= date(2026, 3, 1) else p) for d, p in closes.items()}
    assert agent.decide(crashed, date(2026, 3, 21), 10) == agent.decide(closes, date(2026, 3, 2), 10)


def test_missing_prices_stop_the_decision():
    closes = daily(date(2025, 1, 1), date(2026, 3, 20), 100)
    no_june = {d: p for d, p in closes.items() if (d.year, d.month) != (2025, 6)}
    half_feb = {d: p for d, p in closes.items() if not date(2026, 2, 10) < d < date(2026, 3, 1)}
    for broken in (no_june, half_feb, {}):
        with pytest.raises(ValueError, match="missing"):
            agent.decide(broken, date(2026, 3, 21), 10)


# --- Trading ---------------------------------------------------------------

def test_buys_once_with_cash_only_then_leaves_it_alone(broker):
    assert agent.run() == "bought"
    assert broker.shares == 196 and broker.cash > 0       # 98% of $100,000 at $500
    assert [agent.run() for _ in range(3)] == ["unchanged"] * 3
    assert len(trades()) == 1


def test_sells_when_the_trend_turns_and_stays_in_cash(broker):
    agent.run()
    broker.closes = FALLING
    assert agent.run() == "sold"
    assert agent.run() == "unchanged"
    assert broker.shares == 0


def test_nothing_is_sent_while_the_market_is_closed_or_an_order_waits(broker):
    broker.is_open = False
    assert agent.run() == "closed"
    broker.is_open, broker.fills = True, False
    assert agent.run() == "bought"
    assert agent.run() == "waiting"
    assert len(broker.orders) == 1


def test_missing_prices_place_no_order(broker):
    broker.closes = {}
    with pytest.raises(ValueError):
        agent.run()
    assert broker.orders == []


def test_other_holdings_are_left_alone_and_nothing_is_borrowed(broker):
    broker.others = [SimpleNamespace(symbol="ABC", qty="10", current_price="1")]
    broker.cash = 10_000.0
    agent.run()
    assert broker.shares == 19


# --- Loss limit ------------------------------------------------------------

def test_loss_limit_sells_and_stays_out_until_reset(broker):
    agent.run()
    broker.price = 360.0       # the account falls about 27%: keep holding
    assert agent.run() == "unchanged"
    broker.price = 340.0       # about 31%
    assert agent.run() == "sold"
    assert agent.run() == "stopped"
    risk_agent.PEAK_FILE.unlink()
    assert agent.run() == "bought"


def test_unreadable_peak_file_blocks_buying_but_not_selling(broker):
    risk_agent.PEAK_FILE.write_text("not json")
    assert agent.run() == "blocked"
    broker.shares, broker.closes = 10.0, FALLING
    assert agent.run() == "sold"


# --- End of day ------------------------------------------------------------

def test_results_use_the_real_prices(broker):
    agent.run()
    broker.orders[0].filled_avg_price = "501"     # the real price differed from the estimate
    broker.price = 511.0
    agent.close_day()
    trade, = trades()
    assert (trade["entry_price"], trade["open_pnl"], trade["outcome"]) == (501.0, 1960.0, "open")

    broker.closes = FALLING
    agent.run()
    summary = agent.close_day()
    trade, = trades()
    assert (trade["pnl"], trade["outcome"], trade["exit_reason"]) == (1960.0, "win", "trend")
    assert trade["exit_date"] == str(TODAY) and "open_pnl" not in trade
    assert (summary["total_trades"], summary["wins"], summary["total_pnl"]) == (1, 1, 1960.0)


def test_running_end_of_day_twice_saves_one_summary(broker):
    agent.close_day()
    agent.close_day()
    assert len(json.loads(Path("daily_summaries.json").read_text())) == 1


def test_an_order_that_never_went_through_is_removed(broker):
    broker.fills = False
    agent.run()
    broker.orders[0].status = OrderStatus.CANCELED
    agent.close_day()
    assert trades() == []


def test_a_sale_made_by_hand_is_recorded(broker):
    agent.run()
    broker.price = 490.0
    broker.close_position("SPY")
    agent.close_day()
    trade, = trades()
    assert (trade["exit_reason"], trade["pnl"], trade["outcome"]) == ("manual", -1960.0, "loss")


# --- The command line ------------------------------------------------------

def test_flatten_alone_does_not_sell_a_slow_trend_holding(tmp_path):
    out = subprocess.run([sys.executable, str(ROOT / "main.py"), "--flatten"],
                         capture_output=True, text=True, cwd=tmp_path)
    assert "holds for months" in out.stdout and "FLATTEN POSITIONS" not in out.stdout
