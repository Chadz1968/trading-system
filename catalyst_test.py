"""
Test buying after strong company results and selling with a trailing stop.
Places no orders and needs no keys.

The rules and the pass mark are in CATALYST-RULES.md.

Usage:
    pip install pandas lxml requests
    pip download stocks-earnings-dates==0.1.9 --no-deps -d catalyst-data
    python catalyst_test.py --download    # saves prices in catalyst-data, a few minutes
    python catalyst_test.py               # first test, 2010 to 2018
    python catalyst_test.py --final       # final check; only if the first test passes
"""

import argparse
import glob
import io
import os
import random
import sqlite3
import tempfile
import zipfile
from collections import defaultdict
from datetime import UTC, date, datetime

import pandas as pd

COST = 0.001                 # 0.1% on every buy and every sell
STOP_EXTRA_COST = 0.001      # another 0.1% when the stop is hit
MIN_VOLUME_RATIO = 1.5
MAX_DAYS = 60
SLOTS = 20                   # each trade is 1/20 of the account
MAIN = (0.05, 0.10)          # (smallest reaction, trailing stop)
NEARBY = [(0.05, 0.07), (0.05, 0.15), (0.03, 0.10), (0.08, 0.10)]
MIN_NEARBY_PASSES = 3
RESHUFFLES = 5000
BROWSER = {"User-Agent": "Mozilla/5.0"}
FIRST = (date(2010, 1, 1), date(2018, 12, 31))
FINAL = (date(2019, 1, 1), date(2025, 12, 31))

# Prices are one table per company, indexed by date: open, high, low, close
# (adjusted for share splits), volume, and factor, which adds in dividends.


def find_signals(stocks, results, joined, spy, smallest, start, end) -> list[dict]:
    """Results days with a strong, busy reaction. Uses only what was public before buying."""
    found = []
    for symbol, days in stocks.items():
        dates, close, volume = days["dates"], days["close"], days["volume"]
        for day in results.get(symbol, []):
            i = days["next"](day)                       # results day, or the next trading day
            buy = i + 2
            if i < 21 or buy + MAX_DAYS - 1 >= len(dates):
                continue
            if dates[buy] < start or dates[buy + MAX_DAYS - 1] > end or dates[buy] < joined[symbol]:
                continue
            before, after = dates[i - 1], dates[i + 1]
            if before not in spy or after not in spy:
                continue
            reaction = close[i + 1] / close[i - 1] - spy[after] / spy[before]
            usual = sum(volume[i - 20 : i]) / 20
            busy = usual > 0 and (volume[i] + volume[i + 1]) / 2 >= MIN_VOLUME_RATIO * usual
            if reaction >= smallest and busy:
                found.append({"symbol": symbol, "buy": buy, "day": dates[buy], "reaction": reaction})
    return sorted(found, key=lambda s: (s["day"], -s["reaction"], s["symbol"]))


def make_trade(days: dict, buy: int, stop: float | None, max_days: int = MAX_DAYS) -> dict:
    """Buy at the open. `path` is the value of $1 at each close, before costs."""
    opens, highs, lows, closes, factor = (days[k] for k in ("open", "high", "low", "close", "factor"))
    paid = opens[buy] * factor[buy]
    highest, path, stopped = opens[buy], [], False
    last = buy + max_days - 1
    for k in range(buy, last + 1):
        price = closes[k]
        if stop is not None and lows[k] <= highest * (1 - stop):
            price, stopped = min(opens[k], highest * (1 - stop)), True
        path.append((days["dates"][k], price * factor[k] / paid))
        if stopped:
            break
        highest = max(highest, highs[k])
    selling = COST + (STOP_EXTRA_COST if stopped else 0)
    return {"path": path, "stopped": stopped, "selling_cost": selling,
            "profit": path[-1][1] * (1 - selling) / (1 + COST) - 1}


def basket(stocks: dict, joined: dict, left: dict | None = None) -> dict[date, tuple[float, float]]:
    """Each day's average growth of every company in the index: (open to close, close to close)."""
    left = left or {}
    sums = defaultdict(lambda: [0.0, 0.0, 0])
    for symbol, days in stocks.items():
        for k in range(1, len(days["dates"])):
            if not joined[symbol] <= days["dates"][k] < left.get(symbol, date.max):
                continue
            total = sums[days["dates"][k]]
            total[0] += days["close"][k] / days["open"][k]
            total[1] += days["close"][k] * days["factor"][k] / (days["close"][k - 1] * days["factor"][k - 1])
            total[2] += 1
    return {d: (a / n, b / n) for d, (a, b, n) in sums.items()}


def make_trades(stocks, signals, average_company, stop, max_days=MAX_DAYS) -> list[dict]:
    trades = []
    for s in signals:
        t = {**s, **make_trade(stocks[s["symbol"]], s["buy"], stop, max_days)}
        growth = average_company[t["path"][0][0]][0]
        for d, _ in t["path"][1:]:
            growth *= average_company[d][1]
        t["lead"] = t["profit"] - (growth - 1)
        trades.append(t)
    return trades


def average(trades: list[dict], key: str = "lead") -> float:
    return sum(t[key] for t in trades) / len(trades) if trades else 0.0


def plausible_range(trades: list[dict]) -> tuple[float, float]:
    """Reshuffle whole quarters, because trades close together tend to move together."""
    quarters = defaultdict(list)
    for t in trades:
        quarters[(t["day"].year, (t["day"].month - 1) // 3)].append(t["lead"])
    totals = [(sum(q), len(q)) for q in quarters.values()]
    pick, results = random.Random(1), []
    for _ in range(RESHUFFLES):
        chosen = pick.choices(totals, k=len(totals))
        results.append(sum(t for t, _ in chosen) / sum(n for _, n in chosen))
    results.sort()
    return results[int(RESHUFFLES * 0.025)], results[int(RESHUFFLES * 0.975) - 1]


def measure(calendar: list[date], curve: list[float]) -> dict:
    years = (calendar[-1] - calendar[0]).days / 365.25
    peak, worst = 1.0, 0.0
    for value in curve:
        peak = max(peak, value)
        worst = max(worst, 1 - value / peak)
    return {"yearly_return": curve[-1] ** (1 / years) - 1, "growth_of_1": curve[-1], "worst_fall": worst}


def account(trades: list[dict], calendar: list[date]) -> dict:
    """Follow $1. A place freed by a sale can be used from the next day."""
    starting = defaultdict(list)
    for t in trades:
        starting[t["day"]].append(t)
    cash, held, curve, taken, in_use = 1.0, {}, [], 0, 0.0
    for day in calendar:
        before = curve[-1] if curve else 1.0
        for t in starting[day]:
            stake = min(before / SLOTS, cash / (1 + COST))
            if t["symbol"] in held or len(held) >= SLOTS or stake <= 0:
                continue
            cash -= stake * (1 + COST)
            held[t["symbol"]] = {"stake": stake, "now": 1.0, "path": dict(t["path"]),
                                 "last": t["path"][-1][0], "selling_cost": t["selling_cost"]}
            taken += 1
        for symbol, h in list(held.items()):
            h["now"] = h["path"].get(day, h["now"])
            if day >= h["last"]:
                cash += h["stake"] * h["now"] * (1 - h["selling_cost"])
                del held[symbol]
        invested = sum(h["stake"] * h["now"] for h in held.values())
        curve.append(cash + invested)
        in_use += invested / curve[-1]
    return {**measure(calendar, curve), "taken": taken, "invested": in_use / len(calendar)}


def hold_market(spy: dict, calendar: list[date]) -> dict:
    return measure(calendar, [(1 - COST) * spy[d] / spy[calendar[0]] for d in calendar])


def worth_it(result: dict, market: dict) -> bool:
    better = (result["yearly_return"] >= market["yearly_return"]
              and result["worst_fall"] <= market["worst_fall"])
    calmer = (result["worst_fall"] <= market["worst_fall"] * 0.75
              and result["yearly_return"] >= market["yearly_return"] - 0.02)
    return better or calmer


def run(stocks, results, joined, spy, period) -> dict:
    start, end = period
    calendar = [d for d in sorted(spy) if start <= d <= end]
    middle = calendar[len(calendar) // 2]
    average_company = basket(stocks, joined)
    signals = {r: find_signals(stocks, results, joined, spy, r, start, end)
               for r in sorted({r for r, _ in [MAIN, *NEARBY]})}

    main = make_trades(stocks, signals[MAIN[0]], average_company, MAIN[1])
    no_stop = make_trades(stocks, signals[MAIN[0]], average_company, None)
    nearby = {s: make_trades(stocks, signals[s[0]], average_company, s[1]) for s in NEARBY}
    halves = [[t for t in main if t["day"] < middle], [t for t in main if t["day"] >= middle]]
    low, high = plausible_range(main)
    result, market = account(main, calendar), hold_market(spy, calendar)
    good = sum(average(t) > 0 for t in nearby.values())
    checks = {
        "Average trade beats the average company, whole plausible range above zero": low > 0,
        "Average trade beats the average company in both halves": all(average(h) > 0 for h in halves),
        f"Nearby settings that beat the average company: {good} of 4 (need {MIN_NEARBY_PASSES})":
            good >= MIN_NEARBY_PASSES,
        "Worth doing instead of holding SPY": worth_it(result, market),
    }
    return {"from": calendar[0], "to": calendar[-1], "middle": middle, "main": main, "no_stop": no_stop,
            "nearby": nearby, "halves": halves, "range": (low, high), "no_stop_range": plausible_range(no_stop),
            "account": result, "no_stop_account": account(no_stop, calendar), "market": market,
            "checks": checks, "passed": all(checks.values())}


def report(out: dict) -> None:
    print(f"\nCompany results with a trailing stop, {out['from']} to {out['to']}\n")
    print(f"{'Average per trade':<30}{'Trades':>7}{'Profit':>9}{'Lead*':>9}{'Winners':>9}{'Best':>8}{'Worst':>8}{'Stopped':>9}{'Days':>6}")
    name = lambda s: f"{s[0]:.0%} reaction, {s[1]:.0%} stop"
    rows = [(name(MAIN) + " (main)", out["main"]), ("Same buys, no stop", out["no_stop"])]
    rows += [(name(s), t) for s, t in out["nearby"].items()]
    rows += [(f"Main, before {out['middle']}", out["halves"][0]), (f"Main, from {out['middle']}", out["halves"][1])]
    for label, t in rows:
        n = max(len(t), 1)
        profits = [x["profit"] for x in t] or [0]
        print(f"{label:<30}{len(t):>7}{average(t, 'profit'):>9.2%}{average(t):>9.2%}"
              f"{sum(p > 0 for p in profits) / n:>9.0%}{max(profits):>8.0%}{min(profits):>8.0%}"
              f"{sum(x['stopped'] for x in t) / n:>9.0%}{sum(len(x['path']) for x in t) / n:>6.0f}")
    print("\n* after costs, compared with the average company in the test over the same days")
    print(f"Plausible range of the lead: {out['range'][0]:+.2%} to {out['range'][1]:+.2%}"
          f" (no stop: {out['no_stop_range'][0]:+.2%} to {out['no_stop_range'][1]:+.2%})\n")
    for label, r in [("With trailing stop", out["account"]), ("Same buys, no stop", out["no_stop_account"]),
                     ("Hold SPY", out["market"])]:
        extra = f", {r['taken']} trades, {r['invested']:.0%} invested on average" if "taken" in r else ""
        print(f"{label:<20}{r['yearly_return']:>7.1%} a year, $1 became {r['growth_of_1']:.2f},"
              f" worst fall {r['worst_fall']:.1%}{extra}")
    print()
    for label, ok in out["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {label}")
    print(f"\nOverall: {'PASS' if out['passed'] else 'FAIL'}. Past results do not promise future profit.")


def prepare(table: pd.DataFrame) -> dict:
    """Turn a price table into plain lists, plus a quick way to find a date."""
    from bisect import bisect_left

    dates = [date.fromisoformat(d) for d in table["date"]]
    days = {k: table[k].tolist() for k in ("open", "high", "low", "close", "volume")}
    days["factor"] = (table["adjclose"] / table["close"]).tolist()
    return {**days, "dates": dates, "next": lambda d: bisect_left(dates, d)}


def load(folder: str) -> tuple[dict, dict, dict, dict]:
    members = pd.read_csv(os.path.join(folder, "members.csv"), keep_default_na=False)
    joined = {s: date.fromisoformat(j) if j else date(1957, 3, 4)   # no date listed: a long-standing member
              for s, j in zip(members["symbol"], members["joined"])}
    stocks = {}
    for symbol in joined:
        path = os.path.join(folder, "prices", f"{symbol}.csv")
        if os.path.exists(path):
            stocks[symbol] = prepare(pd.read_csv(path))
    spy = prepare(pd.read_csv(os.path.join(folder, "prices", "SPY.csv")))
    spy = {d: c * f for d, c, f in zip(spy["dates"], spy["close"], spy["factor"])}
    return stocks, load_results(folder), joined, spy


def load_results(folder: str) -> dict[str, list[date]]:
    """Results dates, read straight from the downloaded package without installing it."""
    package = glob.glob(os.path.join(folder, "stocks_earnings_dates-*.whl"))[0]
    results = defaultdict(list)
    with tempfile.TemporaryDirectory() as temp:
        with zipfile.ZipFile(package) as z:
            db = z.extract("stocks_earnings_dates/data/earnings.db", temp)
        connection = sqlite3.connect(db)
        for symbol, day in connection.execute("SELECT DISTINCT Ticker, Earnings_Date FROM earnings ORDER BY 1, 2"):
            results[symbol].append(date.fromisoformat(day))
        connection.close()
    return results


def download(folder: str) -> None:
    """Today's S&P 500 list from Wikipedia and daily prices from Yahoo Finance."""
    import requests

    os.makedirs(os.path.join(folder, "prices"), exist_ok=True)
    page = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=BROWSER, timeout=30).text
    table = pd.read_html(io.StringIO(page))[0]
    joined = pd.to_datetime(table["Date added"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    pd.DataFrame({"symbol": table["Symbol"], "joined": joined}).to_csv(os.path.join(folder, "members.csv"), index=False)
    for symbol in [*table["Symbol"], "SPY"]:
        download_prices(folder, symbol)


def download_prices(folder: str, symbol: str, start: date = date(2009, 1, 1), end: date = date(2026, 1, 1),
                    name: str | None = None) -> None:
    import time

    import requests

    seconds = lambda d: int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp())
    period = {"period1": seconds(start), "period2": seconds(end), "interval": "1d"}
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol.replace('.', '-')}"
    for attempt in range(4):
        reply = requests.get(url, params=period, headers=BROWSER, timeout=30)
        if reply.status_code != 429:
            break
        time.sleep(5 * (attempt + 1))
    if reply.status_code != 200:
        print(f"No prices for {symbol}, skipped")
        return
    data = reply.json()["chart"]["result"][0]
    if "timestamp" not in data:
        print(f"No prices for {symbol}, skipped")
        return
    prices = pd.DataFrame(data["indicators"]["quote"][0])
    prices["adjclose"] = data["indicators"]["adjclose"][0]["adjclose"]
    prices["date"] = [datetime.fromtimestamp(t + data["meta"]["gmtoffset"], UTC).date() for t in data["timestamp"]]
    columns = ["date", "open", "high", "low", "close", "volume", "adjclose"]
    prices.dropna()[columns].to_csv(os.path.join(folder, "prices", name or f"{symbol}.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test company results with a trailing stop")
    parser.add_argument("--data-folder", default="catalyst-data")
    parser.add_argument("--download", action="store_true", help="Download prices, then stop")
    parser.add_argument("--final", action="store_true", help="Run the final check on 2019 to 2025")
    args = parser.parse_args()
    if args.download:
        download(args.data_folder)
    else:
        report(run(*load(args.data_folder), FINAL if args.final else FIRST))
