"""Checks for strongest_sectors_test.py using made-up prices. No internet or keys needed."""

import os
import sys
from datetime import date, timedelta

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import strongest_sectors_test as ss


def make(steps, count=1000):
    days, d = [], date(2015, 1, 1)
    while len(days) < count:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return {s: [(day, 100 * step**i) for i, day in enumerate(days)] for s, step in steps.items()}


def steps(**special):
    return {s: special.get(s, 1.0002) for s in ["SPY", *ss.SECTORS]}


def test_picks_the_three_that_rose_most():
    days, closes = ss.line_up(make(steps(XLK=1.001, XLE=1.0008, XLV=1.0006)))
    assert all(p == ["XLK", "XLE", "XLV"] for p in ss.plan(days, closes, 12, 3).values())


def test_steady_leaders_beat_the_market():
    out = ss.run(make(steps(XLK=1.001, XLE=1.0008, XLV=1.0006)))
    assert out["main"]["yearly_return"] > out["market"]["yearly_return"] + 0.1
    assert out["passed"]


def test_identical_funds_do_not_beat_the_market():
    out = ss.run(make(steps()))
    assert out["main"]["growth_of_1"] == pytest.approx(out["market"]["growth_of_1"])
    assert not out["passed"]


def test_full_swap_costs_both_the_sale_and_the_purchase():
    days, closes = ss.line_up(make(steps(**{s: 1.0 for s in ["SPY", *ss.SECTORS]})))
    result = ss.simulate(days, closes, 10, 40, {10: ["XLB"], 20: ["XLE"]})
    assert result["growth_of_1"] == pytest.approx(0.999 * 0.998)


def test_decision_uses_no_later_prices():
    data = make(steps(XLK=1.001))
    days, closes = ss.line_up(data)
    before = ss.plan(days, closes, 12, 3)
    trade_day = sorted(before)[3]
    changed = {s: c[:trade_day] + [1.0] * (len(c) - trade_day) for s, c in closes.items()}
    assert ss.plan(days, changed, 12, 3)[trade_day] == before[trade_day]


def test_too_little_history_is_refused():
    with pytest.raises(ValueError):
        ss.run(make(steps(), count=200))
