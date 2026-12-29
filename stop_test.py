"""
Test trailing stops based on support and resistance, or on normal daily
movement. Places no orders and needs no Alpaca keys.

The rules and the pass mark are in STOP-RULES.md. This uses the data saved by
catalyst_test.py and insider_test.py, so run both with --download first.

Usage:
    python stop_test.py --download    # one more file: SPY prices since 1993
    python stop_test.py               # both parts
    python stop_test.py --final       # Part 1 on 2019 to 2025; only for a stop that passed
"""

import argparse
import os
import random
from collections import defaultdict
from datetime import date

import pandas as pd

import catalyst_test as ct
import insider_test as it
import slow_trend_test as st

LOOK_BACK = 60               # days to search for the first support level
NORMAL_DAYS = 20             # days in "a normal day's movement"
GAP_UNDER = 0.5              # "just under" support, in normal days' movement
FALLBACK = 3                 # used when there is no support level
SUPPORT, MOVEMENT = ("support", 5), ("movement", 3)
NEARBY = {SUPPORT: [("support", 3), ("support", 8)], MOVEMENT: [("movement", 2), ("movement", 4)]}
SHOWN = [("plain", 0.10), ("plain", 0.15), ("plain", 0.20)]
TREND_STOPS = [("plain", 0.10), ("plain", 0.15), SUPPORT, MOVEMENT]
RESHUFFLES = 5000


# ---------------------------------------------------------------------------
# The stops. Every level for day k uses only days before k.
# ---------------------------------------------------------------------------

def normal_movement(days: dict) -> list[float | None]:
    """Average true range over the last 20 days, as known at each close."""
    high, low, close = days["high"], days["low"], days["close"]
    ranges = [high[0] - low[0]] + [
        max(high[k], close[k - 1]) - min(low[k], close[k - 1]) for k in range(1, len(close))
    ]
    result, total = [], 0.0
    for k, r in enumerate(ranges):
        total += r - (ranges[k - NORMAL_DAYS] if k >= NORMAL_DAYS else 0)
        result.append(total / NORMAL_DAYS if k >= NORMAL_DAYS - 1 else None)
    return result


def turning_points(prices: list[float], side: int, best) -> list[int]:
    """Days whose price is the lowest (best=min) or highest (best=max) of `side` days each way."""
    return [m for m in range(side, len(prices) - side)
            if prices[m] == best(prices[m - side : m + side + 1])]


def helpers(days: dict, side: int) -> dict:
    """Work out once per company what the stops need. Kept inside `days`."""
    kept = days.setdefault("helpers", {})
    if "movement" not in kept:
        kept["movement"] = normal_movement(days)
    if side and side not in kept:
        def latest(points):
            """The latest turning point that is confirmed by each close."""
            result, current = [None] * len(days["close"]), None
            confirmed = {m + side: m for m in points}
            for k in range(len(result)):
                current = confirmed.get(k, current)
                result[k] = current
            return result
        lows = turning_points(days["low"], side, min)
        kept[side] = {"lows": lows, "low": latest(lows),
                      "high": latest(turning_points(days["high"], side, max))}
    return kept


def first_support(days: dict, first: int, price: float, side: int) -> float | None:
    """The latest confirmed support level below `price`, known before day `first`."""
    for m in reversed(helpers(days, side)[side]["lows"]):
        if m + side >= first:
            continue
        if m < first - LOOK_BACK:
            return None
        if days["low"][m] < price:
            return days["low"][m]
    return None


def stop_levels(days: dict, first: int, price: float, last: int, stop: tuple):
    """Yield the stop for each day from `first` to `last`, after buying at `price`."""
    kind, size = stop
    side = size if kind == "support" else 0
    known = helpers(days, side)
    movement, high, close = known["movement"], days["high"], days["close"]
    if kind == "support":
        support = first_support(days, first, price, side)
        level = (support - GAP_UNDER * movement[first - 1] if support is not None
                 else price - FALLBACK * movement[first - 1])
    else:
        level = 0.0
    highest = price
    for k in range(first, last + 1):
        if kind == "plain":
            level = max(level, highest * (1 - size))
        elif kind == "movement":
            level = max(level, highest - size * movement[k - 1])
        elif k > first:
            low_day, high_day = known[side]["low"][k - 1], known[side]["high"][k - 1]
            if low_day is not None and high_day is not None and close[k - 1] > high[high_day]:
                level = max(level, days["low"][low_day] - GAP_UNDER * movement[k - 1])
        yield level
        highest = max(highest, high[k])


# ---------------------------------------------------------------------------
# Part 1: single shares
# ---------------------------------------------------------------------------

def make_trade(days: dict, buy: int, max_days: int, stop: tuple | None) -> dict:
    """The same trade as catalyst_test.make_trade, with any kind of stop."""
    if stop is None:
        return {**ct.make_trade(days, buy, None, max_days), "distance": None}
    opens, lows, closes, factor = (days[k] for k in ("open", "low", "close", "factor"))
    paid, last, path, stopped, distance = opens[buy] * factor[buy], buy + max_days - 1, [], False, None
    for k, level in enumerate(stop_levels(days, buy, opens[buy], last, stop), buy):
        if distance is None:
            distance = 1 - level / opens[buy]
        price = closes[k]
        if lows[k] <= level:
            price, stopped = min(opens[k], level), True
        path.append((days["dates"][k], price * factor[k] / paid))
        if stopped:
            break
    selling = ct.COST + (ct.STOP_EXTRA_COST if stopped else 0)
    return {"path": path, "stopped": stopped, "selling_cost": selling, "distance": distance,
            "profit": path[-1][1] * (1 - selling) / (1 + ct.COST) - 1}


def trades_with(purchases: list, stop: tuple | None) -> list[dict]:
    """`purchases` is a list of (company's days, buy position, max days, signal)."""
    return [{**signal, **make_trade(days, buy, longest, stop)} for days, buy, longest, signal in purchases]


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def worst_twentieth(trades: list[dict]) -> float:
    profits = sorted(t["profit"] for t in trades)
    return mean(profits[: max(1, len(profits) // 20)])


def matched(purchases: list, stop: tuple) -> tuple[list, list, float]:
    """Trades with the new stop, and with a plain stop of the same average starting distance."""
    new = trades_with(purchases, stop)
    distance = mean(t["distance"] for t in new)
    return new, trades_with(purchases, ("plain", distance)), distance


def gains(new: list, plain: list) -> list[tuple[date, float]]:
    return [(a["day"], a["profit"] - b["profit"]) for a, b in zip(new, plain)]


def plausible_range(changes: list[tuple[date, float]]) -> tuple[float, float]:
    quarters = defaultdict(list)
    for day, change in changes:
        quarters[(day.year, (day.month - 1) // 3)].append(change)
    totals = [(sum(q), len(q)) for q in quarters.values()]
    pick, results = random.Random(1), []
    for _ in range(RESHUFFLES):
        chosen = pick.choices(totals, k=len(totals))
        results.append(sum(t for t, _ in chosen) / sum(n for _, n in chosen))
    results.sort()
    return results[int(RESHUFFLES * 0.025)], results[int(RESHUFFLES * 0.975) - 1]


def judge(sets: dict[str, list], stop: tuple, middle: date) -> dict:
    pairs = {name: matched(purchases, stop) for name, purchases in sets.items()}
    changes = [c for new, plain, _ in pairs.values() for c in gains(new, plain)]
    low, high = plausible_range(changes)
    halves = [mean(c for d, c in changes if d < middle), mean(c for d, c in changes if d >= middle)]
    nearby = []
    for other in NEARBY[stop]:
        both = [matched(purchases, other) for purchases in sets.values()]
        nearby.append(mean(c for new, plain, _ in both for _, c in gains(new, plain)))
    checks = {
        "Higher average profit in both sets, whole plausible range above zero":
            low > 0 and all(mean(c for _, c in gains(new, plain)) > 0 for new, plain, _ in pairs.values()),
        "Improvement in both halves": all(h > 0 for h in halves),
        "Worst 5% of trades no more than 1 point worse":
            all(worst_twentieth(new) >= worst_twentieth(plain) - 0.01 for new, plain, _ in pairs.values()),
        "Both nearby settings also better": all(n > 0 for n in nearby),
    }
    return {"pairs": pairs, "change": mean(c for _, c in changes), "range": (low, high), "halves": halves,
            "nearby": nearby, "checks": checks, "passed": all(checks.values())}


def report_shares(sets: dict[str, list], calendar: list[date], middle: date) -> None:
    results = {stop: judge(sets, stop, middle) for stop in (SUPPORT, MOVEMENT)}
    names = {SUPPORT: "Support and resistance", MOVEMENT: "Normal movement"}
    print(f"\nPart 1: single shares, {calendar[0]} to {calendar[-1]}")
    for name, purchases in sets.items():
        no_stop = trades_with(purchases, None)
        rows = [("No stop", no_stop)] + [(f"Plain {s[1]:.0%}", trades_with(purchases, s)) for s in SHOWN]
        for stop, r in results.items():
            new, plain, distance = r["pairs"][name]
            rows += [(names[stop], new), (f"  matching plain {distance:.1%}", plain)]
        print(f"\n{name}, {len(purchases)} trades")
        print(f"{'':<26}{'Profit':>8}{'Worst 5%':>10}{'Winners':>9}{'Stopped':>9}{'Too soon':>10}{'Days':>6}{'Account/yr':>12}{'Worst fall':>12}")
        for label, trades in rows:
            stopped = [(t, n) for t, n in zip(trades, no_stop) if t["stopped"]]
            soon = mean(n["profit"] > t["profit"] for t, n in stopped)
            whole = ct.account(trades, calendar)
            print(f"{label:<26}{mean(t['profit'] for t in trades):>8.2%}{worst_twentieth(trades):>10.1%}"
                  f"{mean(t['profit'] > 0 for t in trades):>9.0%}{len(stopped) / len(trades):>9.0%}{soon:>10.0%}"
                  f"{mean(len(t['path']) for t in trades):>6.0f}{whole['yearly_return']:>12.1%}{whole['worst_fall']:>12.1%}")
    print("\nToo soon: of the trades that were stopped, how many would have done better by waiting")
    for stop, r in results.items():
        print(f"\n{names[stop]}: {r['change']:+.2%} per trade against its matching plain stop, "
              f"plausible range {r['range'][0]:+.2%} to {r['range'][1]:+.2%}")
        print(f"  halves {r['halves'][0]:+.2%} and {r['halves'][1]:+.2%}; nearby settings "
              + " and ".join(f"{n:+.2%}" for n in r["nearby"]))
        for label, ok in r["checks"].items():
            print(f"  {'PASS' if ok else 'FAIL'}  {label}")
        print(f"  Overall: {'PASS' if r['passed'] else 'FAIL'}")


# ---------------------------------------------------------------------------
# Part 2: slow trend
# ---------------------------------------------------------------------------

def slow_trend(days: dict, stop: tuple | None) -> dict:
    """Slow trend on SPY, with a stop between the monthly decisions."""
    dates, factor = days["dates"], days["factor"]
    full = [c * f for c, f in zip(days["close"], factor)]
    prices = list(zip(dates, full))
    plan, first = st.decisions(prices, st.MAIN_MONTHS), st.first_trade_position(prices)
    value, curve, levels, holding, sales, trades, held = 1.0, [], None, False, 0, 0, 0
    for i in range(first, len(prices)):
        if holding:
            held += 1
            level = next(levels) if levels else None
            if level is not None and days["low"][i] <= level:
                price = min(days["open"][i], level) * factor[i]
                value *= price / full[i - 1] * (1 - ct.COST - ct.STOP_EXTRA_COST)
                holding, sales, trades = False, sales + 1, trades + 1
            else:
                value *= full[i] / full[i - 1]
        want = plan.get(i, holding)
        if want != holding:
            value *= 1 - ct.COST
            holding, trades = want, trades + 1
            if holding and stop and i + 1 < len(prices):
                levels = stop_levels(days, i + 1, days["close"][i], len(prices) - 1, stop)
        curve.append(value)
    return {**ct.measure(dates[first:], curve), "curve": curve, "dates": dates[first:],
            "stopped": sales, "trades": trades, "held": held / max(len(curve) - 1, 1)}


def part(result: dict, start: int, end: int) -> dict:
    """Return and worst fall between two positions, starting again from $1."""
    curve = result["curve"][start:end]
    return ct.measure(result["dates"][start:end], [v / curve[0] for v in curve])


def judge_trend(result: dict, base: dict) -> dict:
    middle, end = len(base["curve"]) // 2, len(base["curve"])
    halves = [(part(result, a, b), part(base, a, b)) for a, b in ((0, middle), (middle, end))]
    checks = {
        "whole period": result["worst_fall"] <= base["worst_fall"] * 0.8
                        and result["yearly_return"] >= base["yearly_return"] - 0.005,
        "each half": all(r["worst_fall"] <= b["worst_fall"] and r["yearly_return"] >= b["yearly_return"] - 0.01
                         for r, b in halves),
    }
    return {"halves": halves, "checks": checks, "passed": all(checks.values())}


def report_trend(days: dict) -> None:
    base = slow_trend(days, None)
    print(f"\nPart 2: slow trend, {base['dates'][0]} to {base['dates'][-1]}, second half from "
          f"{base['dates'][len(base['dates']) // 2]}\n")
    print(f"{'':<26}{'Return/yr':>10}{'$1 became':>11}{'Worst fall':>12}{'Stop sales':>12}{'In SPY':>8}{'1st half':>15}{'2nd half':>15}")
    labels = {None: "No stop", SUPPORT: "Support and resistance", MOVEMENT: "Normal movement"}
    for stop in [None, *TREND_STOPS]:
        r = slow_trend(days, stop)
        verdict = judge_trend(r, base)
        halves = "".join(f"{h['yearly_return']:>8.1%}{-h['worst_fall']:>7.0%}" for h, _ in verdict["halves"])
        ending = "" if stop is None else "  PASS" if verdict["passed"] else "  FAIL"
        print(f"{labels.get(stop) or f'Plain {stop[1]:.0%}':<26}{r['yearly_return']:>10.1%}{r['growth_of_1']:>11.2f}"
              f"{r['worst_fall']:>12.1%}{r['stopped']:>12}{r['held']:>8.0%}{halves}{ending}")
    print("\nEach half shows the return a year and the worst fall.")


# ---------------------------------------------------------------------------

def load_sets(folder: str, period: tuple) -> tuple[dict, list[date]]:
    """The purchases already tested in catalyst_test.py and insider_test.py."""
    start, end = period
    stocks, results, joined, spy = ct.load(folder)
    found = ct.find_signals(stocks, results, joined, spy, ct.MAIN[0], start, end)
    sets = {"Company results": [(stocks[s["symbol"]], s["buy"], ct.MAX_DAYS, s) for s in found]}
    stocks, purchases, joined, left, spy = it.load(folder)
    found = it.find_signals(stocks, purchases, joined, left, it.MAIN["people"], it.MAIN["days"], start, end)
    sets["Bosses' purchases"] = [(stocks[s["symbol"]], s["buy"], it.MAIN["days"], s) for s in found]
    return sets, [d for d in sorted(spy) if start <= d <= end]


def download(folder: str) -> None:
    ct.download_prices(folder, "SPY", date(1993, 1, 1), date.today(), "SPY-long.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test smarter trailing stops")
    parser.add_argument("--data-folder", default="catalyst-data")
    parser.add_argument("--download", action="store_true", help="Download long SPY prices, then stop")
    parser.add_argument("--final", action="store_true", help="Run Part 1 on 2019 to 2025")
    args = parser.parse_args()
    if args.download:
        download(args.data_folder)
    else:
        sets, calendar = load_sets(args.data_folder, ct.FINAL if args.final else ct.FIRST)
        report_shares(sets, calendar, calendar[len(calendar) // 2])
        if not args.final:
            report_trend(ct.prepare(pd.read_csv(os.path.join(args.data_folder, "prices", "SPY-long.csv"))))
        print("\nPast results do not promise future profit.")
