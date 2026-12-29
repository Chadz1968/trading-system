"""Checks for slow_trend_test.py using made-up prices. No internet or keys needed."""

import os
import sys
from datetime import date, timedelta

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import slow_trend_test as st


def weekdays(start, count):
    days, d = [], start
    while len(days) < count:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def rising(count=800, step=1.0005):
    return [(d, 100 * step**i) for i, d in enumerate(weekdays(date(2020, 1, 1), count))]


def test_always_rising_matches_holding():
    out = st.run(rising())
    assert out["results"][10]["growth_of_1"] == pytest.approx(out["hold"]["growth_of_1"])
    assert out["results"][10]["switches"] == 1


def test_long_fall_is_mostly_avoided():
    up = rising(600)
    days = weekdays(up[-1][0] + timedelta(days=1), 400)
    prices = up + [(d, up[-1][1] * 0.998 ** (i + 1)) for i, d in enumerate(days)]
    out = st.run(prices)
    assert out["hold"]["worst_fall"] > 0.5
    assert out["results"][10]["worst_fall"] < 0.25
    assert out["passed"]


def test_always_falling_stays_in_cash():
    out = st.run(rising(step=0.999))
    assert out["results"][10]["growth_of_1"] == 1.0
    assert out["results"][10]["switches"] == 0


def test_decision_uses_no_later_prices():
    prices = rising(500)
    before = st.decisions(prices, 10)
    trade_day = sorted(before)[3]
    changed = prices[:trade_day] + [(d, 1.0) for d, _ in prices[trade_day:]]
    assert st.decisions(changed, 10)[trade_day] == before[trade_day]


def test_trades_happen_the_day_after_month_end():
    prices = rising(500)
    for i in st.decisions(prices, 10):
        assert prices[i][0].month != prices[i - 1][0].month


def test_each_switch_costs_a_tenth_of_a_percent():
    flat = [(d, 100.0) for d in weekdays(date(2020, 1, 1), 400)]
    hold = st.simulate(flat, st.first_trade_position(flat), None)
    assert hold["growth_of_1"] == pytest.approx(0.999)


def test_pass_mark_edges():
    hold = {"worst_fall": 0.40, "yearly_return": 0.10}
    assert st.checks({"worst_fall": 0.29, "yearly_return": 0.081}, hold) == (True, True)
    assert st.checks({"worst_fall": 0.31, "yearly_return": 0.079}, hold) == (False, False)


def test_too_little_history_is_refused():
    with pytest.raises(ValueError):
        st.run(rising(100))
