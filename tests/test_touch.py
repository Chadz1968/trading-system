"""Checks for touch_test.py using made-up prices. No internet or keys needed."""

import os
import sys
from datetime import date

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import touch_test as tt
from test_stop import series, wandering


def path(*points):
    """Straight lines between (day, price) points."""
    closes = []
    for (a, x), (b, y) in zip(points, points[1:]):
        closes += [x + (y - x) * n / (b - a) for n in range(b - a)]
    return series(closes + [points[-1][1]], 0.5)


# Low of 90 on day 40, then returns to it on about days 60, 80 and 100.
FLAT = path((0, 110), (40, 90), (50, 105), (60, 90.2), (70, 105), (80, 90.2), (90, 105), (100, 90.2), (110, 105), (170, 130))


def test_counts_touches_of_the_same_level():
    found = tt.find_touches(FLAT, "flat")
    assert [t["touch"] for t in found][:3] == [1, 2, 3]
    assert [abs(t["position"] - d) <= 2 for t, d in zip(found, (60, 80, 100))] == [True] * 3
    assert {t["support"] for t in found[:3]} == {FLAT["low"][40]}


def test_staying_close_to_support_is_one_touch():
    days = path((0, 110), (40, 90), (50, 105), (60, 90.5), (75, 91), (90, 90.6), (110, 120), (150, 130))
    assert [t["touch"] for t in tt.find_touches(days, "flat")] == [1]


def test_a_close_well_below_is_a_break_and_ends_the_level():
    days = path((0, 110), (40, 90), (50, 105), (60, 91), (61, 80), (62, 78), (150, 60))
    found = tt.find_touches(days, "flat")
    assert [t["touch"] for t in found] == [1]
    t = found[0]
    result = "break" if t["broken_today"] else tt.outcome(days["close"], t["position"], t["support"], 0.0, t["size"])
    assert result == "break"


def test_rising_line_needs_a_higher_low():
    rising = path((0, 110), (30, 90), (40, 105), (55, 95), (65, 112), (80, 100), (95, 125), (160, 150))
    found = tt.find_touches(rising, "rising")
    assert found and found[0]["slope"] == pytest.approx(5 / 25, rel=0.02) and abs(found[0]["position"] - 80) <= 2
    assert not tt.find_touches(path((0, 110), (30, 95), (40, 105), (55, 90), (65, 105), (80, 91), (160, 130)), "rising")


@pytest.mark.parametrize("kind", ["flat", "rising"])
def test_touches_never_use_later_prices(kind):
    days = wandering(900)
    changed = {k: list(v) for k, v in days.items() if k != "helpers"}
    for name in ("open", "high", "low", "close"):
        changed[name][500:] = [v * 2 for v in changed[name][500:]]
    early = lambda d: [t for t in tt.find_touches(d, kind) if t["position"] < 500]
    assert early(days) and early(changed) == early(days)


def test_outcomes():
    close = [100.0] * 10 + [96.0] + [100.0] * 30
    assert tt.outcome(close, 5, 98.0, 0.0, 2.0) == "break"
    assert tt.outcome([100.0] * 10 + [102.0] * 30, 5, 98.0, 0.0, 2.0) == "bounce"
    assert tt.outcome([100.0] * 40, 5, 98.0, 0.0, 2.0) == "neither"
    assert tt.outcome([100.0] * 40, 5, 98.0, 0.2, 2.0) == "break"      # the rising line catches up


def test_lead_starts_at_the_next_open():
    days = series([100.0] * 50 + [110.0] * 50)
    index = tt.growth_index({d: (1.0, 1.0) for d in days["dates"]})
    assert tt.lead(days, 40, 20, index) == pytest.approx(0.10)
    assert tt.lead(days, 50, 20, index) == pytest.approx(0.0)


def test_range_of_a_difference():
    a = [(date(2010, 1 + n % 12, 1), 0.02) for n in range(48)]
    b = [(date(2010, 1 + n % 12, 1), 0.01) for n in range(48)]
    assert tt.plausible_range(a, b) == pytest.approx((0.01, 0.01))


def test_full_run_on_made_up_data():
    stocks = {f"S{n}": wandering(1200, n) for n in range(6)}
    period = (date(2010, 1, 1), date(2018, 12, 31))
    out = tt.run(stocks, dict.fromkeys(stocks, date(2000, 1, 1)), {}, period, "flat")
    held = [t for t in out["found"] if not t["broken_today"]]
    assert len(out["picked"]) == tt.PICKS * len(held) and len(out["checks"]) == 4
    tt.report(out)
