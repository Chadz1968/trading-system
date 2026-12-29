"""
Test the slow trend strategy on past prices. Places no orders.

The rules and the pass mark are in SLOW-TREND-RULES.md. In short: once a month,
hold SPY if it is above the average of its last 10 month-end prices, otherwise
hold cash. Compare that with simply holding SPY.

Usage:
    python slow_trend_test.py                   # prices from Alpaca, 2016 onwards
    python slow_trend_test.py --csv prices.csv  # a file with columns: date,close
    python slow_trend_test.py --csv prices.csv --start 2016-01-01

Prices must include dividends ("adjusted" prices), or the comparison is unfair.
"""

import argparse
import csv
from datetime import date

COST = 0.001                  # 0.1% on every buy and every sell
MAIN_MONTHS = 10              # the setting being tested
NEARBY_MONTHS = [8, 9, 11, 12]
MAX_FALL_RATIO = 0.75         # worst fall must be at least a quarter smaller
MAX_RETURN_GAP = 0.02         # at most 2 percentage points a year lower
MIN_NEARBY_PASSES = 3

Prices = list[tuple[date, float]]


def load_csv(path: str) -> Prices:
    with open(path, newline="") as fh:
        rows = [(date.fromisoformat(r["date"]), float(r["close"])) for r in csv.DictReader(fh)]
    return sorted(rows)


def load_alpaca(symbol: str = "SPY") -> Prices:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from alpaca.data.enums import Adjustment
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    from config import API_KEY, SECRET_KEY

    new_york = ZoneInfo("America/New_York")
    client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
    # end=today means midnight UTC, so only finished days are returned.
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Day,
        start=date(2016, 1, 1),
        end=datetime.now(new_york).date(),
        adjustment=Adjustment.ALL,   # include dividends and share splits
    )
    bars = client.get_stock_bars(request).data[symbol]
    return sorted((b.timestamp.astimezone(new_york).date(), b.close) for b in bars)


def month_end_positions(prices: Prices) -> list[int]:
    """Positions of the last trading day of each month that has a later month."""
    return [
        i for i in range(len(prices) - 1)
        if (prices[i][0].year, prices[i][0].month) != (prices[i + 1][0].year, prices[i + 1][0].month)
    ]


def decisions(prices: Prices, months: int) -> dict[int, bool]:
    """Map the day a trade would happen to whether SPY should be held after it."""
    ends = month_end_positions(prices)
    result = {}
    for n in range(months - 1, len(ends)):
        recent = [prices[i][1] for i in ends[n - months + 1 : n + 1]]
        # Decide at the month end, trade at the next day's close.
        result[ends[n] + 1] = recent[-1] > sum(recent) / months
    return result


def first_trade_position(prices: Prices, start: date | None = None) -> int:
    """First day every setting has enough history, so all cover the same dates."""
    ends = month_end_positions(prices)
    longest = max([MAIN_MONTHS, *NEARBY_MONTHS])
    if len(ends) < longest:
        raise ValueError(f"Need at least {longest} full months of prices.")
    for end in ends[longest - 1 :]:
        if start is None or prices[end + 1][0] >= start:
            return end + 1
    raise ValueError("No full months of prices after the start date.")


def simulate(prices: Prices, first: int, months: int | None) -> dict:
    """Value of $1 each day from `first`. months=None means buy and hold."""
    plan = decisions(prices, months) if months else {first: True}
    value, holding, switches = 1.0, False, 0
    curve = []
    days_held = 0
    for i in range(first, len(prices)):
        if holding:
            value *= prices[i][1] / prices[i - 1][1]
            days_held += 1
        want = plan.get(i, holding)
        if want != holding:
            value *= 1 - COST
            holding = want
            switches += 1
        curve.append(value)
    return measure(prices[first:], curve, switches, days_held)


def measure(prices: Prices, curve: list[float], switches: int, days_held: int) -> dict:
    years = (prices[-1][0] - prices[0][0]).days / 365.25
    peak, worst, worst_day = 1.0, 0.0, prices[0][0]
    for (day, _), value in zip(prices, curve):
        peak = max(peak, value)
        if 1 - value / peak > worst:
            worst, worst_day = 1 - value / peak, day
    return {
        "yearly_return": curve[-1] ** (1 / years) - 1,
        "growth_of_1": curve[-1],
        "worst_fall": worst,
        "worst_day": worst_day,
        "switches": switches,
        "share_of_days_held": days_held / max(len(curve) - 1, 1),
        "curve": curve,
    }


def checks(result: dict, hold: dict) -> tuple[bool, bool]:
    """Return (falls are enough smaller, return is close enough)."""
    return (
        result["worst_fall"] <= hold["worst_fall"] * MAX_FALL_RATIO,
        result["yearly_return"] >= hold["yearly_return"] - MAX_RETURN_GAP,
    )


def run(prices: Prices, start: date | None = None) -> dict:
    first = first_trade_position(prices, start)
    hold = simulate(prices, first, None)
    results = {m: simulate(prices, first, m) for m in sorted([MAIN_MONTHS, *NEARBY_MONTHS])}
    smaller_falls, close_return = checks(results[MAIN_MONTHS], hold)
    nearby = sum(all(checks(results[m], hold)) for m in NEARBY_MONTHS)
    return {
        "from": prices[first][0], "to": prices[-1][0],
        "hold": hold, "results": results,
        "smaller_falls": smaller_falls, "close_return": close_return,
        "nearby_passes": nearby,
        "passed": smaller_falls and close_return and nearby >= MIN_NEARBY_PASSES,
    }


def report(out: dict) -> None:
    print(f"\nSlow trend test, {out['from']} to {out['to']}\n")
    print(f"{'':<22}{'Return/yr':>10}{'$1 became':>11}{'Worst fall':>12}{'Trades':>8}{'Time in SPY':>13}")
    rows = [("Hold SPY", out["hold"])]
    rows += [(f"{m}-month average" + (" *" if m == MAIN_MONTHS else ""), r) for m, r in out["results"].items()]
    for name, r in rows:
        print(f"{name:<22}{r['yearly_return']:>10.1%}{r['growth_of_1']:>11.2f}{r['worst_fall']:>12.1%}"
              f"{r['switches']:>8}{r['share_of_days_held']:>13.0%}")
    print("\n* the setting being tested\n")
    yes = lambda ok: "PASS" if ok else "FAIL"
    print(f"{yes(out['smaller_falls'])}  Worst fall at least a quarter smaller than holding")
    print(f"{yes(out['close_return'])}  Return no more than 2 points a year lower")
    print(f"{yes(out['nearby_passes'] >= MIN_NEARBY_PASSES)}  Nearby settings: {out['nearby_passes']} of 4 pass both (need {MIN_NEARBY_PASSES})")
    print(f"\nOverall: {yes(out['passed'])}. Past results do not promise future profit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the slow trend strategy on past prices")
    parser.add_argument("--csv", help="Price file with columns date,close. Default: fetch SPY from Alpaca")
    parser.add_argument("--start", type=date.fromisoformat, help="Ignore results before this date, YYYY-MM-DD")
    args = parser.parse_args()
    report(run(load_csv(args.csv) if args.csv else load_alpaca(), args.start))
