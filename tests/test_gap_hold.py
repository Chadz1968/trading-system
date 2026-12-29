"""Checks for gap_hold_test.py using made-up prices. No internet or keys needed."""

import os
import sys
from datetime import date, timedelta

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gap_hold_test as gh

LONG_AGO = date(2000, 1, 1)


def weekdays(count, start=date(2016, 1, 4)):
    days, d = [], start
    while len(days) < count:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def stock(gap_at=30, gap=0.05, after=0.0, count=60, busy=True):
    """Wobbles around 100, then gaps on one day and drifts by `after` a day from its open."""
    rows = []
    for i, day in enumerate(weekdays(count)):
        if i < gap_at:
            price = 100 + (i % 2)
            rows.append([day, price, price, 2000 if busy and i == gap_at - 1 else 1000, 1.0])
        else:
            base = rows[gap_at - 1][2] * (1 + gap)
            n = i - gap_at
            rows.append([day, base * (1 + after) ** n, base * (1 + after) ** (n + 1), 1000, 1.0])
    return [tuple(r) for r in rows]


def signals(stocks, gap=0.04, joined=None):
    return gh.find_signals(stocks, joined or {s: LONG_AGO for s in stocks}, gap)


def test_finds_the_gap_on_the_right_day():
    found = signals({"A": stock()})
    assert list(found) == [weekdays(60)[30]]
    assert found[weekdays(60)[30]][0]["gap"] == pytest.approx(0.05)


def test_quiet_volume_and_small_gaps_are_skipped():
    assert not signals({"A": stock(busy=False)})
    assert not signals({"A": stock(gap=0.03)})


def test_company_is_ignored_before_it_joined():
    assert not signals({"A": stock()}, joined={"A": date(2020, 1, 1)})


def test_only_the_five_largest_gaps_are_taken():
    found = signals({f"S{n}": stock(gap=0.05 + n / 100) for n in range(8)})
    assert [s["symbol"] for s in found[weekdays(60)[30]]] == ["S7", "S6", "S5", "S4", "S3"]


def test_five_days_counts_the_entry_day_and_costs_both_ways():
    stocks = {"A": stock(after=0.01)}
    trade = gh.make_trades(stocks, signals(stocks), 5)[0]
    grown = 1.01**5
    assert len(trade["path"]) == 5
    assert trade["before_costs"] == pytest.approx(grown - 1)
    assert trade["after_costs"] == pytest.approx(grown - 1 - 0.001 - 0.001 * grown)


def test_gap_down_profits_from_a_fall():
    stocks = {"A": stock(gap=-0.05, after=-0.01)}
    trade = gh.make_trades(stocks, signals(stocks), 5)[0]
    assert trade["side"] == -1 and trade["before_costs"] > 0


def test_dividends_are_counted():
    rows = stock()
    rows = [(d, o, c, v, 0.98 if i < 32 else 1.0) for i, (d, o, c, v, _) in enumerate(rows)]
    trade = gh.make_trades({"A": rows}, signals({"A": rows}), 5)[0]
    assert trade["before_costs"] == pytest.approx(1 / 0.98 - 1)


def test_signal_uses_no_later_prices():
    rows = stock(after=0.01)
    changed = rows[:30] + [(d, o, 1.0, 9e9, f) if i == 30 else (d, 1.0, 1.0, 9e9, f)
                           for i, (d, o, _, _, f) in enumerate(rows[30:], 30)]
    day = weekdays(60)[30]
    assert signals({"A": changed})[day] == signals({"A": rows})[day]


def test_account_matches_the_single_trade():
    stocks = {"A": stock(after=0.01)}
    trades = gh.make_trades(stocks, signals(stocks), 5)
    result = gh.account(trades, weekdays(60), 5)
    assert result["growth_of_1"] == pytest.approx(1 + 0.04 * trades[0]["after_costs"])
