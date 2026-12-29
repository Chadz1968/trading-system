"""
Test following large opening gaps and holding for several days. Places no orders.

The rules and the pass mark are in GAP-HOLD-RULES.md. The filters copy
backtest_engine.py; only the way trades are sized and sold is different.

Usage:
    python gap_hold_test.py                        # prices from Alpaca, 2016 onwards
    python gap_hold_test.py --data-folder prices   # saved files, see load_folder()
"""

import argparse
import csv
import os
import random
from collections import defaultdict
from datetime import date

from slow_trend_test import COST, MAX_FALL_RATIO, MAX_RETURN_GAP, load_alpaca, load_csv, measure

START = date(2016, 1, 1)
MAX_PER_DAY = 5
MIN_VOLUME_RATIO = 1.5
MAIN = (5, 0.04)                                         # (days to hold, smallest gap)
NEARBY = [(2, 0.04), (3, 0.04), (5, 0.03), (5, 0.06)]
MIN_NEARBY_PASSES = 3
RESHUFFLES = 5000

# A stock is a list of days: (date, open, close, volume, factor).
# open and close allow for share splits only. factor turns them into prices
# that also include dividends, which is what the profit is worked out from.


def rsi(closes: list[float], period: int = 14) -> float:
    """Same calculation as backtest_engine.py."""
    if len(closes) < period + 1:
        return 50.0
    recent = [b - a for a, b in zip(closes[-period - 1 :], closes[-period:])]
    gain = sum(d for d in recent if d > 0) / period
    loss = sum(-d for d in recent if d < 0) / period
    return 100.0 if loss == 0 else 100 - 100 / (1 + gain / loss)


def find_signals(stocks: dict, joined: dict, smallest_gap: float) -> dict[date, list[dict]]:
    """For each day, the gaps to follow. Uses only what was known at the open."""
    by_day = defaultdict(list)
    for symbol, days in stocks.items():
        for i in range(21, len(days)):
            day, opened, _, _, _ = days[i]
            if day < START or day < joined[symbol]:
                continue
            gap = opened / days[i - 1][2] - 1
            if abs(gap) < smallest_gap:
                continue
            average = sum(d[3] for d in days[i - 21 : i - 1]) / 20
            if not average or days[i - 1][3] / average < MIN_VOLUME_RATIO:
                continue
            strength = rsi([d[2] for d in days[max(0, i - 15) : i]])
            if (gap > 0 and strength > 80) or (gap < 0 and strength < 20):
                continue
            by_day[day].append({"symbol": symbol, "position": i, "gap": gap})
    return {
        day: sorted(found, key=lambda s: abs(s["gap"]), reverse=True)[:MAX_PER_DAY]
        for day, found in by_day.items()
    }


def make_trades(stocks: dict, signals: dict, hold_days: int) -> list[dict]:
    """One trade per signal. `path` is the profit so far at each close, as a share of the stake."""
    trades = []
    for day in sorted(signals):
        for s in signals[day]:
            days, i = stocks[s["symbol"]], s["position"]
            last = i + hold_days - 1
            if last >= len(days):
                continue   # not finished yet
            side = 1 if s["gap"] > 0 else -1
            entry = days[i][1] * days[i][4]
            path = [(days[k][0], side * (days[k][2] * days[k][4] / entry - 1)) for k in range(i, last + 1)]
            cost = COST + COST * (1 + side * path[-1][1])
            trades.append({
                "day": day, "symbol": s["symbol"], "side": side, "gap": s["gap"], "path": path,
                "before_costs": path[-1][1], "after_costs": path[-1][1] - cost,
            })
    return trades


def average(trades: list[dict], key: str = "after_costs") -> float:
    return sum(t[key] for t in trades) / len(trades) if trades else 0.0


def plausible_range(trades: list[dict], key: str = "after_costs") -> tuple[float, float]:
    """Reshuffle whole months, because trades close together tend to move together."""
    months = defaultdict(list)
    for t in trades:
        months[(t["day"].year, t["day"].month)].append(t[key])
    totals = [(sum(m), len(m)) for m in months.values()]
    pick = random.Random(1)
    results = []
    for _ in range(RESHUFFLES):
        chosen = pick.choices(totals, k=len(totals))
        results.append(sum(t for t, _ in chosen) / sum(n for _, n in chosen))
    results.sort()
    return results[int(RESHUFFLES * 0.025)], results[int(RESHUFFLES * 0.975) - 1]


def account(trades: list[dict], calendar: list[date], hold_days: int) -> dict:
    """Follow $1. Each trade's stake is a fixed share of the account at the previous close."""
    share = 1 / (MAX_PER_DAY * hold_days)
    starting = defaultdict(list)
    for t in trades:
        starting[t["day"]].append(t)
    value, curve, open_trades = 1.0, [], []
    for day in calendar:
        before = value
        for t in starting[day]:
            stake = before * share
            value -= stake * COST
            open_trades.append({"stake": stake, "path": dict(t["path"]), "last": t["path"][-1][0], "so_far": 0.0})
        still_open = []
        for o in open_trades:
            now = o["path"].get(day, o["so_far"])
            value += o["stake"] * (now - o["so_far"])
            o["so_far"] = now
            if day >= o["last"]:
                value -= o["stake"] * (1 + now) * COST   # cost of closing, on today's amount
            else:
                still_open.append(o)
        open_trades = still_open
        curve.append(value)
    return measure([(d, 0.0) for d in calendar], curve, len(trades), 0)


def hold_market(prices: list) -> dict:
    curve = [(1 - COST) * p / prices[0][1] for _, p in prices]
    return measure(prices, curve, 1, 0)


def worth_it(result: dict, market: dict) -> bool:
    better = (result["yearly_return"] >= market["yearly_return"]
              and result["worst_fall"] <= market["worst_fall"])
    calmer = (result["worst_fall"] <= market["worst_fall"] * MAX_FALL_RATIO
              and result["yearly_return"] >= market["yearly_return"] - MAX_RETURN_GAP)
    return better or calmer


def run(stocks: dict, joined: dict, market_prices: list) -> dict:
    market_prices = [(d, p) for d, p in market_prices if d >= START]
    calendar = [d for d, _ in market_prices]
    middle = calendar[len(calendar) // 2]

    def trades_for(setting):
        hold_days, gap = setting
        return make_trades(stocks, find_signals(stocks, joined, gap), hold_days)

    main = trades_for(MAIN)
    nearby = {s: trades_for(s) for s in NEARBY}
    halves = [[t for t in main if t["day"] < middle], [t for t in main if t["day"] >= middle]]
    low, high = plausible_range(main)
    result, market = account(main, calendar, MAIN[0]), hold_market(market_prices)
    good = sum(average(t) > 0 for t in nearby.values())
    checks = {
        "Average trade makes money, with the whole plausible range above zero": low > 0,
        "Average trade makes money in both halves": all(average(h) > 0 for h in halves),
        f"Nearby settings making money: {good} of 4 (need {MIN_NEARBY_PASSES})": good >= MIN_NEARBY_PASSES,
        "Worth doing instead of holding SPY": worth_it(result, market),
    }
    return {
        "from": calendar[0], "to": calendar[-1], "middle": middle, "main": main, "nearby": nearby,
        "halves": halves, "range": (low, high), "range_before_costs": plausible_range(main, "before_costs"),
        "account": result, "market": market, "checks": checks, "passed": all(checks.values()),
    }


def report(out: dict) -> None:
    name = lambda s: f"{s[0]} days, {s[1]:.0%} gaps"
    print(f"\nHolding gaps for days, {out['from']} to {out['to']}\n")
    print(f"{'Average per trade':<24}{'Trades':>8}{'Before costs':>14}{'After costs':>13}{'Winners':>9}")
    rows = [(name(MAIN) + " *", out["main"])] + [(name(s), t) for s, t in out["nearby"].items()]
    rows += [(f"* before {out['middle']}", out["halves"][0]), (f"* from {out['middle']}", out["halves"][1])]
    rows += [("* bets on a rise", [t for t in out["main"] if t["side"] > 0]),
             ("* bets on a fall", [t for t in out["main"] if t["side"] < 0])]
    for label, t in rows:
        wins = sum(x["after_costs"] > 0 for x in t) / max(len(t), 1)
        print(f"{label:<24}{len(t):>8}{average(t, 'before_costs'):>14.3%}{average(t):>13.3%}{wins:>9.0%}")
    print("\n* the setting being tested")
    print(f"Plausible range before costs: {out['range_before_costs'][0]:+.3%} to {out['range_before_costs'][1]:+.3%}")
    print(f"Plausible range after costs:  {out['range'][0]:+.3%} to {out['range'][1]:+.3%}\n")
    for label, r in [("Whole account", out["account"]), ("Hold SPY", out["market"])]:
        print(f"{label:<16}{r['yearly_return']:>7.1%} a year, $1 became {r['growth_of_1']:.2f}, worst fall {r['worst_fall']:.1%}")
    print()
    for label, ok in out["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {label}")
    print(f"\nOverall: {'PASS' if out['passed'] else 'FAIL'}. Past results do not promise future profit.")


def load_folder(folder: str) -> tuple[dict, dict, list]:
    """
    Read saved prices:
      members.csv          symbol,joined   (joined is YYYY-MM-DD)
      SPY.csv              date,close      (including dividends)
      stocks/<symbol>.csv  date,open,close,volume,factor
    """
    with open(os.path.join(folder, "members.csv"), newline="") as fh:
        joined = {r["symbol"]: date.fromisoformat(r["joined"]) for r in csv.DictReader(fh)}
    stocks = {}
    for symbol in joined:
        path = os.path.join(folder, "stocks", f"{symbol}.csv")
        if not os.path.exists(path):
            print(f"  No prices for {symbol}, skipped")
            continue
        with open(path, newline="") as fh:
            stocks[symbol] = [
                (date.fromisoformat(r["date"]), float(r["open"]), float(r["close"]),
                 float(r["volume"]), float(r["factor"]))
                for r in csv.DictReader(fh)
            ]
    return stocks, joined, load_csv(os.path.join(folder, "SPY.csv"))


def read_members(html: str) -> dict[str, date]:
    """Current S&P 500 symbols and joining dates, from the Wikipedia page."""
    import io

    import pandas as pd

    table = pd.read_html(io.StringIO(html))[0]
    joined = pd.to_datetime(table["Date added"], errors="coerce")
    return {
        s: (START if pd.isna(d) else d.date())   # no date listed: a long-standing member
        for s, d in zip(table["Symbol"], joined)
    }


def load_from_alpaca() -> tuple[dict, dict, list]:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import requests
    from alpaca.data.enums import Adjustment
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    from config import API_KEY, SECRET_KEY

    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    joined = read_members(requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15).text)
    new_york = ZoneInfo("America/New_York")
    client = StockHistoricalDataClient(API_KEY, SECRET_KEY)

    def fetch(symbol, adjustment):
        bars = client.get_stock_bars(StockBarsRequest(
            symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=START,
            end=datetime.now(new_york).date(), adjustment=adjustment,
        )).data.get(symbol, [])
        return {b.timestamp.astimezone(new_york).date(): b for b in bars}

    stocks = {}
    for n, symbol in enumerate(joined, 1):
        print(f"  Fetching {n} of {len(joined)}: {symbol}      ", end="\r")
        split, full = fetch(symbol, Adjustment.SPLIT), fetch(symbol, Adjustment.ALL)
        stocks[symbol] = [
            (d, b.open, b.close, b.volume, full[d].close / b.close)
            for d, b in sorted(split.items()) if d in full
        ]
    return stocks, joined, load_alpaca()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test following gaps and holding for several days")
    parser.add_argument("--data-folder", help="Folder of saved prices. Default: fetch from Alpaca")
    args = parser.parse_args()
    report(run(*(load_folder(args.data_folder) if args.data_folder else load_from_alpaca())))
