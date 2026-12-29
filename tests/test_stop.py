"""Checks for stop_test.py using made-up prices. No internet or keys needed."""

import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import catalyst_test as ct
import slow_trend_test as st
import stop_test as sp
from test_catalyst import weekdays


def series(closes, spread=1.0):
    """Every day opens at the previous close and reaches `spread` beyond both prices."""
    opens = [closes[0]] + closes[:-1]
    return {"dates": weekdays(len(closes)), "open": opens, "close": list(closes),
            "high": [max(a, b) + spread for a, b in zip(opens, closes)],
            "low": [min(a, b) - spread for a, b in zip(opens, closes)],
            "volume": [1.0] * len(closes), "factor": [1.0] * len(closes)}


def wandering(count=600, seed=3):
    pick, closes = random.Random(seed), [100.0]
    for _ in range(count - 1):
        closes.append(closes[-1] * (1 + pick.gauss(0.0003, 0.015)))
    return series(closes)


def levels(days, first, stop, last=None):
    return list(sp.stop_levels(days, first, days["open"][first], last or first + 40, stop))


# Falls to 90 on day 30, rises to 110 on day 50, dips to 104 on day 56, then climbs.
SHAPE = ([100.0] * 20 + [100 - n for n in range(1, 11)] + [90 + n for n in range(1, 21)]
         + [110 - n for n in range(1, 7)] + [104 + n for n in range(1, 60)])


def test_plain_stop_matches_the_earlier_test():
    days = wandering()
    for buy in range(50, 400, 37):
        old = ct.make_trade(days, buy, 0.10, 60)
        new = sp.make_trade(days, buy, 60, ("plain", 0.10))
        assert new["profit"] == pytest.approx(old["profit"]) and len(new["path"]) == len(old["path"])


def test_support_starts_just_under_the_last_low():
    days = series(SHAPE)
    movement = sp.normal_movement(days)
    assert levels(days, 45, sp.SUPPORT, 45)[0] == pytest.approx(days["low"][30] - 0.5 * movement[44])


def test_a_low_is_not_used_until_it_is_confirmed():
    days = series(SHAPE)
    assert sp.first_support(days, 34, 200.0, 5) != days["low"][29]
    assert sp.first_support(days, 60, 200.0, 5) == days["low"][30]     # low of day 56 needs day 61 to finish
    assert sp.first_support(days, 63, 200.0, 5) == days["low"][56]


def test_stop_rises_only_after_resistance_is_broken():
    days = series(SHAPE)
    found = dict(zip(range(45, 86), levels(days, 45, sp.SUPPORT, 85)))
    resistance = days["high"][50]
    broken = next(k for k in range(57, 86) if days["close"][k] > resistance)
    assert found[broken] == found[45]
    assert found[broken + 1] == pytest.approx(days["low"][56] - 0.5 * sp.normal_movement(days)[broken])


@pytest.mark.parametrize("stop", [sp.SUPPORT, sp.MOVEMENT, ("plain", 0.1)])
def test_stops_never_fall_and_never_see_the_future(stop):
    days = wandering()
    before = levels(days, 300, stop, 340)
    assert before == sorted(before)
    changed = {k: list(v) for k, v in days.items() if k != "helpers"}
    for name in ("open", "high", "low", "close"):
        changed[name][320:] = [v * 3 for v in changed[name][320:]]
    assert levels(changed, 300, stop, 340)[:21] == before[:21]          # up to day 320 itself


def test_jumpy_shares_get_more_room():
    calm, jumpy = series([100.0] * 100, 1.0), series([100.0] * 100, 4.0)
    assert levels(calm, 50, sp.MOVEMENT, 50)[0] == pytest.approx(94)
    assert levels(jumpy, 50, sp.MOVEMENT, 50)[0] == pytest.approx(76)


def test_matching_plain_stop_has_the_same_starting_distance():
    days = wandering()
    purchases = [(days, b, 60, {"day": days["dates"][b]}) for b in range(100, 400, 25)]
    new, plain, distance = sp.matched(purchases, sp.MOVEMENT)
    assert sp.mean(t["distance"] for t in plain) == pytest.approx(distance)


def test_slow_trend_without_a_stop_matches_the_original():
    days = wandering(1500)
    prices = list(zip(days["dates"], days["close"]))
    original = st.simulate(prices, st.first_trade_position(prices), st.MAIN_MONTHS)
    result = sp.slow_trend(days, None)
    assert result["growth_of_1"] == pytest.approx(original["growth_of_1"])
    assert result["trades"] == original["switches"]
    assert sp.slow_trend(days, ("plain", 0.99))["growth_of_1"] == pytest.approx(original["growth_of_1"])


def test_slow_trend_waits_for_the_next_month_after_a_stop():
    closes = [100 * 1.001 ** n for n in range(400)]
    days = series(closes, 0.1)
    fall = 330
    days["low"][fall] = days["low"][fall] * 0.5
    result = sp.slow_trend(days, ("plain", 0.10))
    assert result["stopped"] == 1 and result["trades"] == 3
    first = len(days["dates"]) - len(result["curve"])
    after = result["curve"][fall - first :]
    waiting = next(n for n, v in enumerate(after) if v != after[0])
    again = days["dates"][fall + waiting - 0]
    assert (again.year, again.month) != (days["dates"][fall].year, days["dates"][fall].month)
