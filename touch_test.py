"""
Test whether repeated touches of support are a warning to sell.
Places no orders and needs no Alpaca keys.

The rules and the pass mark are in TOUCH-RULES.md. This uses the data saved by
insider_test.py, so run that with --download first.

Usage:
    python touch_test.py             # 2010 to 2018
    python touch_test.py --final     # 2019 to 2025; only if the first test passes
"""

import argparse
import random
from collections import defaultdict
from datetime import date

import catalyst_test as ct
import insider_test as it
from stop_test import normal_movement, turning_points

LIFE = 120                   # days a support level is used
APART = 10                   # fewest days between the two lows of a rising line
NEAR = 0.5                   # a touch or a break, in normal days' movement
AWAY = 2.0                   # moved away, or bounced
WINDOW = 20                  # days for a break or a bounce, and for the price change
SIDE = 5                     # days either side of a support low
OTHER_WINDOWS = (10, 60)
OTHER_SIDES = (3, 8)
LONGEST = 60                 # every touch has this many days after it
PICKS = 3                    # ordinary days for each touch
RESHUFFLES = 2000
GROUPS = ("first", "second", "third or later")


# ---------------------------------------------------------------------------
# Finding touches. Everything on day k uses only prices up to day k.
# ---------------------------------------------------------------------------

def find_touches(days: dict, kind: str, side: int = SIDE) -> list[dict]:
    """Every return to a support level. `kind` is "flat" or "rising"."""
    low, close = days["low"], days["close"]
    movement = normal_movement(days)
    lows = turning_points(low, side, min)
    confirmed = {m + side: n for n, m in enumerate(lows)}
    lines, touches = [], []
    for k in range(20, len(close)):
        size = movement[k - 1]
        if not size:
            continue
        kept = []
        for line in lines:
            support = line["start"] + line["slope"] * (k - line["from"])
            broken = close[k] < support - NEAR * size
            if line["away"] and low[k] <= support + NEAR * size:
                line["touches"] += 1
                line["away"] = False
                touches.append({"position": k, "touch": line["touches"], "support": support, "slope": line["slope"],
                                "size": size, "broken_today": broken})
            elif close[k] >= support + AWAY * size:
                line["away"] = True
            if not broken and k - line["known"] < LIFE:
                kept.append(line)
        lines = kept

        if k in confirmed:
            n = confirmed[k]
            m = lows[n]
            slope = 0.0
            if kind == "rising":
                if n == 0 or low[m] <= low[lows[n - 1]] or m - lows[n - 1] < APART:
                    continue
                slope = (low[m] - low[lows[n - 1]]) / (m - lows[n - 1])
            now = low[m] + slope * (k - m)
            same = any(abs(o["start"] + o["slope"] * (k - o["from"]) - now) <= size for o in lines)
            if not same and close[k] >= now - NEAR * size:
                lines.append({"start": low[m], "from": m, "slope": slope, "known": k, "touches": 0,
                              "away": close[k] >= now + AWAY * size})
    return touches


def outcome(close: list[float], k: int, support: float, slope: float, size: float) -> str:
    """What comes first in the 20 days after day k. `support` is its level on day k."""
    for n in range(1, WINDOW + 1):
        level = support + slope * n
        if close[k + n] < level - NEAR * size:
            return "break"
        if close[k + n] >= level + AWAY * size:
            return "bounce"
    return "neither"


# ---------------------------------------------------------------------------
# What happened next
# ---------------------------------------------------------------------------

def growth_index(average_company: dict) -> tuple[dict, dict]:
    """Opening-day growth, and a running total, for the average company."""
    running, value = {}, 1.0
    for d in sorted(average_company):
        value *= average_company[d][1]
        running[d] = value
    return {d: v[0] for d, v in average_company.items()}, running


def lead(days: dict, k: int, window: int, index: tuple) -> float:
    """Price change from the next open to `window` days after day k, against the average company."""
    opening, running = index
    dates, factor = days["dates"], days["factor"]
    share = days["close"][k + window] * factor[k + window] / (days["open"][k + 1] * factor[k + 1])
    average = opening[dates[k + 1]] * running[dates[k + window]] / running[dates[k + 1]]
    return share - average


def usable(days: dict, joined: date, left: date, start: date, end: date) -> list[int]:
    dates = days["dates"]
    return [k for k in range(21, len(dates) - LONGEST)
            if max(start, joined) <= dates[k] < left and dates[k + LONGEST] <= end]


def collect(stocks, joined, left, index, period, kind, side=SIDE, ordinary=True) -> tuple[list, list]:
    """All touches, and the ordinary days picked to go with those that held."""
    found, picked, pick = [], [], random.Random(1)
    for symbol, days in stocks.items():
        allowed = usable(days, joined[symbol], left.get(symbol, date.max), *period)
        by_year = defaultdict(list)
        for k in allowed:
            by_year[days["dates"][k].year].append(k)
        allowed_set, close, movement = set(allowed), days["close"], normal_movement(days)
        for t in find_touches(days, kind, side):
            k = t["position"]
            if k not in allowed_set:
                continue
            t.update(symbol=symbol, day=days["dates"][k], group=GROUPS[min(t["touch"], 3) - 1])
            t["outcome"] = "break" if t["broken_today"] else outcome(close, k, t["support"], t["slope"], t["size"])
            t["leads"] = {w: lead(days, k, w, index) for w in (WINDOW, *OTHER_WINDOWS)}
            found.append(t)
            if t["broken_today"] or not ordinary:
                continue
            below, slope = (close[k] - t["support"]) / t["size"], t["slope"] / t["size"]
            for _ in range(PICKS):
                c = pick.choice(by_year[t["day"].year])
                size = movement[c - 1]
                picked.append({"day": days["dates"][c], "group": t["group"],
                               "outcome": outcome(close, c, close[c] - below * size, slope * size, size),
                               "leads": {WINDOW: lead(days, c, WINDOW, index)}})
    return found, picked


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------

def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def plausible_range(a: list[tuple], b: list[tuple] | None = None) -> tuple[float, float]:
    """Range for the average of `a`, or of `a` minus `b`. Each is a list of (day, value)."""
    def by_quarter(rows):
        quarters = defaultdict(lambda: [0.0, 0])
        for day, value in rows:
            q = quarters[(day.year, (day.month - 1) // 3)]
            q[0] += value
            q[1] += 1
        return quarters
    first, second = by_quarter(a), by_quarter(b or [])
    names, pick, results = sorted(set(first) | set(second)), random.Random(1), []
    empty = (0.0, 0)
    for _ in range(RESHUFFLES):
        chosen = pick.choices(names, k=len(names))
        parts = []
        for quarters in (first, second) if b else (first,):
            rows = [quarters.get(q, empty) for q in chosen]
            count = sum(n for _, n in rows)
            parts.append(sum(t for t, _ in rows) / count if count else 0.0)
        results.append(parts[0] - (parts[1] if b else 0.0))
    results.sort()
    return results[int(RESHUFFLES * 0.025)], results[int(RESHUFFLES * 0.975) - 1]


def leads(rows, group=None, window=WINDOW) -> list[tuple]:
    """(day, lead) for touches that were still holding at the end of the day."""
    return [(r["day"], r["leads"][window]) for r in rows
            if (group is None or r["group"] == group) and not r.get("broken_today")]


def breaks(rows, group=None, held_only=False) -> list[tuple]:
    return [(r["day"], float(r["outcome"] == "break")) for r in rows
            if (group is None or r["group"] == group) and not (held_only and r.get("broken_today"))]


def judge(found, picked, nearby, middle) -> dict:
    second, first, usual = leads(found, "second"), leads(found, "first"), leads(picked, "second")
    average = mean(v for _, v in second)
    against_first, against_usual = plausible_range(second, first), plausible_range(second, usual)
    low, high = plausible_range(second)
    halves = [mean(v for d, v in second if d < middle), mean(v for d, v in second if d >= middle)]
    checks = {
        "Lead below -0.2%, whole plausible range below zero": average < -0.002 and high < 0,
        "Lead below zero in both halves": all(h < 0 for h in halves),
        "Clearly worse than a first touch and than ordinary days": against_first[1] < 0 and against_usual[1] < 0,
        "Below zero for three of four nearby settings": sum(v < 0 for v in nearby.values()) >= 3,
    }
    return {"average": average, "range": (low, high), "halves": halves, "against_first": against_first,
            "against_usual": against_usual, "nearby": nearby, "checks": checks, "passed": all(checks.values())}


def run(stocks, joined, left, period, kind) -> dict:
    average_company = ct.basket(stocks, joined, left)
    index = growth_index(average_company)
    calendar = [d for d in sorted(average_company) if period[0] <= d <= period[1]]
    found, picked = collect(stocks, joined, left, index, period, kind)
    nearby = {f"{w} days next": mean(v for _, v in leads(found, "second", w)) for w in OTHER_WINDOWS}
    for side in OTHER_SIDES:
        other, _ = collect(stocks, joined, left, index, period, kind, side, ordinary=False)
        nearby[f"{side} days either side"] = mean(v for _, v in leads(other, "second"))
    return {"kind": kind, "found": found, "picked": picked,
            **judge(found, picked, nearby, calendar[len(calendar) // 2])}


def report(out: dict) -> None:
    found, picked = out["found"], out["picked"]
    title = {"flat": "Flat support", "rising": "Rising trend line"}[out["kind"]]
    show = lambda r, digits=2: f"{r[0]:+.{digits}%} to {r[1]:+.{digits}%}"
    print(f"\n{title}\n{'Touch':<16}{'Count':>7}{'Broke':>8}{'Bounced':>9}{'Neither':>9}{'Same day':>10}"
          f" | {'Held: broke':>12}{'imaginary':>11}{'Lead 20d':>10}{'ordinary':>10}{'10d':>8}{'60d':>8}")
    for g in GROUPS:
        rows = [r for r in found if r["group"] == g]
        rate = lambda what: mean(r["outcome"] == what for r in rows)
        print(f"{g:<16}{len(rows):>7}{rate('break'):>8.1%}{rate('bounce'):>9.1%}{rate('neither'):>9.1%}"
              f"{mean(r['broken_today'] for r in rows):>10.1%} | {mean(v for _, v in breaks(rows, None, True)):>12.1%}"
              f"{mean(v for _, v in breaks(picked, g)):>11.1%}{mean(v for _, v in leads(rows)):>10.2%}"
              f"{mean(v for _, v in leads(picked, g)):>10.2%}{mean(v for _, v in leads(rows, None, 10)):>8.2%}"
              f"{mean(v for _, v in leads(rows, None, 60)):>8.2%}")
    for g in GROUPS[1:]:
        gap = plausible_range(breaks(found, g), breaks(found, "first"))
        print(f"Breaks after a {g} touch, against a first touch: {show(gap, 1)}")
    for g in GROUPS:
        gap = plausible_range(breaks(found, g, True), breaks(picked, g))
        print(f"Held on the day, {g}: breaks against an imaginary line {show(gap, 1)}; "
              f"lead {show(plausible_range(leads(found, g)))}")
    for g in GROUPS:
        after = [(r["day"], r["leads"][WINDOW]) for r in found if r["group"] == g and r["broken_today"]]
        print(f"Broke on the day, {g}: lead over the next 20 days {mean(v for _, v in after):+.2%}"
              f" ({show(plausible_range(after))}), {len(after)} cases")
    print(f"\nIs a second touch a good reason to sell? Lead {out['average']:+.2%}, range {show(out['range'])}; "
          f"halves {out['halves'][0]:+.2%} and {out['halves'][1]:+.2%}")
    print(f"  against a first touch {show(out['against_first'])}; against ordinary days {show(out['against_usual'])}")
    print("  nearby: " + ", ".join(f"{n} {v:+.2%}" for n, v in out["nearby"].items()))
    for label, ok in out["checks"].items():
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    print(f"  Overall: {'PASS' if out['passed'] else 'FAIL'}", flush=True)


def load_prices(folder: str) -> tuple[dict, dict, dict]:
    """The same companies as insider_test.py, without reading the purchase records."""
    reader, it.read_purchases = it.read_purchases, lambda *_: {}
    try:
        stocks, _, joined, left, _ = it.load(folder)
    finally:
        it.read_purchases = reader
    return stocks, joined, left


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test repeated touches of support")
    parser.add_argument("--data-folder", default="catalyst-data")
    parser.add_argument("--kind", choices=["flat", "rising"], help="Only one kind of support")
    parser.add_argument("--final", action="store_true", help="Run on 2019 to 2025")
    args = parser.parse_args()
    data = load_prices(args.data_folder)
    for kind in [args.kind] if args.kind else ["flat", "rising"]:
        report(run(*data, ct.FINAL if args.final else ct.FIRST, kind))
    print("\nPast results do not promise future profit.")
