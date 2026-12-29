"""Checks for catalyst_test.py using made-up prices. No internet or keys needed."""

import os
import sys
from datetime import date, timedelta

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import catalyst_test as ct

LONG_AGO = date(2000, 1, 1)
PERIOD = (date(2010, 1, 1), date(2018, 12, 31))


def weekdays(count, start=date(2010, 1, 4)):
    days, d = [], start
    while len(days) < count:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


DAYS = weekdays(120)


def stock(jump=0.08, busy=3.0, changes=None):
    """Flat at 100, jumps on day 31 (results on day 30). `changes` replaces single days."""
    rows = []
    for i, d in enumerate(DAYS):
        p = 100.0 if i < 31 else 100 * (1 + jump)
        row = {"date": d.isoformat(), "open": p, "high": p, "low": p, "close": p,
               "volume": 1000 * (busy if i in (30, 31) else 1)}
        row.update((changes or {}).get(i, {}))
        row["adjclose"] = row["close"]
        rows.append(row)
    return ct.prepare(pd.DataFrame(rows))


SPY = {d: 100.0 for d in DAYS}


def signals(s, smallest=0.05, joined=LONG_AGO, spy=SPY):
    return ct.find_signals({"A": s}, {"A": [DAYS[30]]}, {"A": joined}, spy, smallest, *PERIOD)


def test_buys_the_day_after_the_reaction_is_known():
    found = signals(stock())
    assert [s["day"] for s in found] == [DAYS[32]]
    assert found[0]["reaction"] == pytest.approx(0.08)


def test_weak_quiet_or_market_wide_moves_are_skipped():
    assert not signals(stock(jump=0.04))
    assert not signals(stock(busy=1.2))
    assert not signals(stock(), spy={d: 100.0 if i < 31 else 105.0 for i, d in enumerate(DAYS)})


def test_company_is_ignored_before_it_joined():
    assert not signals(stock(), joined=DAYS[33])


def test_later_prices_do_not_change_the_signal():
    later = {i: {"open": 500, "high": 500, "low": 1, "close": 300, "volume": 9e9} for i in range(32, 120)}
    assert signals(stock(changes=later)) == signals(stock())


def test_stop_follows_the_highest_price():
    # Bought at 108. High of 120 on day 40 moves the stop to 108; day 41 falls through it.
    s = stock(changes={40: {"high": 120.0}, 41: {"open": 115.0, "low": 105.0}})
    t = ct.make_trade(s, 32, 0.10)
    assert t["stopped"] and t["path"][-1][0] == DAYS[41]
    assert t["path"][-1][1] == pytest.approx(108 / 108)


def test_overnight_jump_sells_at_the_worse_opening_price():
    s = stock(changes={40: {"open": 80.0, "low": 79.0, "high": 82.0, "close": 81.0}})
    t = ct.make_trade(s, 32, 0.10)
    assert t["path"][-1][1] == pytest.approx(80 / 108)
    assert t["profit"] == pytest.approx(80 / 108 * 0.998 / 1.001 - 1)


def test_same_day_high_does_not_raise_the_stop():
    s = stock(changes={40: {"high": 130.0, "low": 108.0}, 41: {"low": 118.0, "open": 125.0, "high": 125.0, "close": 119.0}})
    t = ct.make_trade(s, 32, 0.10)
    assert t["path"][-1][0] == DAYS[42]          # stop is 117 from day 41; day 42 trades at 108
    assert t["path"][-1][1] == pytest.approx(1.0)


def test_without_a_stop_it_sells_on_day_60():
    t = ct.make_trade(stock(changes={40: {"low": 10.0}}), 32, None)
    assert not t["stopped"] and len(t["path"]) == 60 and t["path"][-1][0] == DAYS[91]


def test_dividends_count_as_profit():
    s = stock()
    s["factor"] = [0.95 if i < 50 else 1.0 for i in range(len(DAYS))]
    assert ct.make_trade(s, 32, 0.10)["path"][-1][1] == pytest.approx(1 / 0.95)


def test_lead_is_measured_against_the_average_company():
    stocks = {"A": stock(), "B": stock()}
    found = ct.find_signals(stocks, {"A": [DAYS[30]]}, dict.fromkeys(stocks, LONG_AGO), SPY, 0.05, *PERIOD)
    trade = ct.make_trades(stocks, found, ct.basket(stocks, dict.fromkeys(stocks, LONG_AGO)), 0.10)[0]
    assert trade["lead"] == pytest.approx(0.999 / 1.001 - 1)      # flat prices, so only the costs


def test_account_limits_places_and_counts_costs():
    trade = {"day": DAYS[0], "path": [(DAYS[0], 1.0), (DAYS[1], 2.0)], "selling_cost": 0.001}
    result = ct.account([{**trade, "symbol": str(n)} for n in range(30)], DAYS[:3])
    assert result["taken"] == 20
    one = ct.account([{**trade, "symbol": "A"}], DAYS[:3])
    assert one["growth_of_1"] == pytest.approx(1 - 0.05 * 1.001 + 0.05 * 2 * 0.999)
