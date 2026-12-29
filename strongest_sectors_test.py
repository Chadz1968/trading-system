"""
Test the strongest sectors strategy on past prices. Places no orders.

The rules and the pass mark are in STRONGEST-SECTORS-RULES.md. In short: once a
month, hold the three sector funds that rose most over the past 12 months.
Compare that with simply holding SPY.

Usage:
    python strongest_sectors_test.py                     # prices from Alpaca, 2016 onwards
    python strongest_sectors_test.py --csv-folder prices # files named SPY.csv, XLB.csv, ...
    python strongest_sectors_test.py --csv-folder prices --start 2016-01-01

Each file has the columns date,close. Prices must include dividends.
"""

import argparse
import os
from datetime import date

from slow_trend_test import COST, load_alpaca, load_csv, measure, month_end_positions

SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
MARKET = "SPY"
MAIN = (12, 3)                                 # (months to rank over, funds to hold)
NEARBY = [(9, 3), (15, 3), (12, 2), (12, 4)]
MIN_EXTRA_RETURN = 0.01                        # at least 1 percentage point a year better
MIN_NEARBY_PASSES = 3


def line_up(series: dict) -> tuple[list[date], dict[str, list[float]]]:
    """Keep only the days on which every fund has a price."""
    by_day = {sym: dict(prices) for sym, prices in series.items()}
    days = sorted(set.intersection(*(set(p) for p in by_day.values())))
    return days, {sym: [p[d] for d in days] for sym, p in by_day.items()}


def month_ends(days: list[date]) -> list[int]:
    return month_end_positions([(d, 0.0) for d in days])


def plan(days, closes, months: int, count: int) -> dict[int, list[str]]:
    """Map each trading day position to the funds to hold after it."""
    ends = month_ends(days)
    result = {}
    for n in range(months, len(ends)):
        now, then = ends[n], ends[n - months]
        ranked = sorted(SECTORS, key=lambda s: closes[s][now] / closes[s][then], reverse=True)
        # Decide at the month end, trade at the next day's close.
        result[now + 1] = ranked[:count]
    return result


def first_trade_position(days, start: date | None = None) -> int:
    """First day every setting has enough history, so all cover the same dates."""
    ends = month_ends(days)
    longest = max(months for months, _ in [MAIN, *NEARBY])
    for end in ends[longest:]:
        if start is None or days[end + 1] >= start:
            return end + 1
    raise ValueError(f"Need at least {longest + 1} full months of prices.")


def simulate(days, closes, first: int, last: int, targets: dict[int, list[str]]) -> dict:
    """Follow $1 from position `first` to `last`, resetting to equal shares on each target day."""
    cash, held = 1.0, {}
    curve, traded = [], 0.0
    for i in range(first, last + 1):
        held = {s: v * closes[s][i] / closes[s][i - 1] for s, v in held.items()}
        if i in targets:
            total = cash + sum(held.values())
            goal = {s: total / len(targets[i]) for s in targets[i]}
            moved = sum(abs(goal.get(s, 0) - held.get(s, 0)) for s in {*goal, *held})
            traded += moved / total
            keep = 1 - moved * COST / total
            held, cash = {s: v * keep for s, v in goal.items()}, 0.0
        curve.append(cash + sum(held.values()))
    prices = [(d, 0.0) for d in days[first : last + 1]]
    result = measure(prices, curve, 0, 0)
    result["traded_per_year"] = traded / ((days[last] - days[first]).days / 365.25)
    return result


def run(series: dict, start: date | None = None) -> dict:
    days, closes = line_up(series)
    first, last = first_trade_position(days, start), len(days) - 1
    middle = (first + last) // 2

    def hold(a, b):
        return simulate(days, closes, a, b, {a: [MARKET]})

    def sectors(a, b, setting):
        targets = {i: t for i, t in plan(days, closes, *setting).items() if i >= a}
        if a not in targets:   # starting mid-month: use the latest decision already made
            earlier = plan(days, closes, *setting)
            targets[a] = earlier[max(i for i in earlier if i <= a)]
        return simulate(days, closes, a, b, targets)

    market, main = hold(first, last), sectors(first, last, MAIN)
    nearby = {s: sectors(first, last, s) for s in NEARBY}
    monthly = [i for i in plan(days, closes, *MAIN) if i >= first]
    all_nine = simulate(days, closes, first, last, {i: SECTORS for i in monthly})
    halves = [(days[a], days[b], sectors(a, b, MAIN), hold(a, b)) for a, b in [(first, middle), (middle, last)]]
    better = sum(r["yearly_return"] > market["yearly_return"] for r in nearby.values())
    checks = {
        "Return at least 1 point a year higher than SPY":
            main["yearly_return"] >= market["yearly_return"] + MIN_EXTRA_RETURN,
        "Worst fall no bigger than SPY's": main["worst_fall"] <= market["worst_fall"] + 1e-9,  # allow for rounding
        "At least as good as SPY in both halves":
            all(s["yearly_return"] >= m["yearly_return"] for _, _, s, m in halves),
        f"Nearby settings beating SPY: {better} of 4 (need {MIN_NEARBY_PASSES})": better >= MIN_NEARBY_PASSES,
    }
    return {
        "from": days[first], "to": days[last], "market": market, "main": main, "nearby": nearby,
        "all_nine": all_nine, "halves": halves, "checks": checks, "passed": all(checks.values()),
    }


def report(out: dict) -> None:
    name = lambda s: f"Top {s[1]}, {s[0]} months"
    print(f"\nStrongest sectors test, {out['from']} to {out['to']}\n")
    print(f"{'':<24}{'Return/yr':>10}{'$1 became':>11}{'Worst fall':>12}{'Traded/yr':>11}")
    rows = [("Hold SPY", out["market"]), (name(MAIN) + " *", out["main"])]
    rows += [(name(s), r) for s, r in out["nearby"].items()] + [("All nine, equal", out["all_nine"])]
    for label, r in rows:
        print(f"{label:<24}{r['yearly_return']:>10.1%}{r['growth_of_1']:>11.2f}{r['worst_fall']:>12.1%}"
              f"{r['traded_per_year']:>10.1f}x")
    print("\n* the setting being tested. Traded/yr: amount bought and sold, as a multiple of the account\n")
    for a, b, s, m in out["halves"]:
        print(f"{a} to {b}: sectors {s['yearly_return']:.1%} a year, SPY {m['yearly_return']:.1%}")
    print()
    for label, ok in out["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {label}")
    print(f"\nOverall: {'PASS' if out['passed'] else 'FAIL'}. Past results do not promise future profit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the strongest sectors strategy on past prices")
    parser.add_argument("--csv-folder", help="Folder of price files. Default: fetch from Alpaca")
    parser.add_argument("--start", type=date.fromisoformat, help="Ignore results before this date, YYYY-MM-DD")
    args = parser.parse_args()
    symbols = [MARKET, *SECTORS]
    if args.csv_folder:
        data = {s: load_csv(os.path.join(args.csv_folder, f"{s}.csv")) for s in symbols}
    else:
        data = {s: load_alpaca(s) for s in symbols}
    report(run(data, args.start))
