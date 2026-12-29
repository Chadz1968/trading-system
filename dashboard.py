"""
Dashboard: turns the saved trade records into a page you can open in a browser.

    python dashboard.py            # build dashboard.html and open it
    python dashboard.py --no-open  # build it without opening it

It only reads trade_log.json and daily_summaries.json from this folder. It never
contacts Alpaca or OpenAI, needs no keys, and cannot place or change a trade.
Run it again whenever you want the page to show newer trades.
"""

import argparse
import json
import sys
import webbrowser
from datetime import date, datetime
from pathlib import Path

from config import STRATEGY

HERE = Path(__file__).resolve().parent
TRADE_LOG = "trade_log.json"
SUMMARY_LOG = "daily_summaries.json"
TEMPLATE = HERE / "dashboard_template.html"
OUTPUT = "dashboard.html"
SAMPLE_TODAY = "2026-12-11"  # the day after the last made-up trade


def load_records(path: Path) -> list[dict]:
    """Read one of the saved files. A file that doesn't exist yet means no records."""
    if not path.exists():
        return []
    # Python can save "NaN" for a missing number, which a browser cannot read.
    records = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
    if not isinstance(records, list):
        raise ValueError("expected a list of records")
    return records


def _result(trade: dict, today: str) -> str:
    """'win', 'loss', 'even', 'open' (today's), or 'missing' (an older trade with no result)."""
    pnl = trade.get("pnl")
    if trade.get("strategy") == "slow_trend" and trade.get("outcome") == "open":
        return "open"   # held for months, so an old date is normal
    if trade.get("outcome") == "open" or pnl is None:
        return "open" if trade["date"] >= today else "missing"
    return "win" if pnl > 0 else "loss" if pnl < 0 else "even"


def build_view(trades: list[dict], summaries: list[dict], today: str, strategy: str = STRATEGY) -> dict:
    """
    Work out everything the page shows.

    Totals are added up from the individual trades. A day's saved summary is used
    only when that day has no trades in the log, because a trade's result can be
    filled in after its summary was written.

    "gaps" and "trend" say which strategies' wording the page needs: the one the
    app is set to, plus any other one that has trades in the log.
    """
    rows = [
        {
            "date": t["date"],
            "symbol": t["symbol"],
            "side": t["side"],
            "shares": t["shares"],
            "entry": t["entry_price"],
            "exit": t.get("exit_price"),
            "reason": t.get("exit_reason"),
            "pnl": t.get("pnl"),
            "result": _result(t, today),
            "so_far": t.get("open_pnl"),
            # A trade held for months counts on the day it closed.
            "counts_on": t.get("exit_date") or t["date"],
        }
        for t in trades
    ]
    # If the end-of-day step ran twice, the later review of that day wins.
    reviews = {s["date"]: s for s in summaries}

    days = []
    for day in sorted({r["counts_on"] for r in rows} | set(reviews)):
        review = reviews.get(day, {})
        todays = [r for r in rows if r["counts_on"] == day]
        if todays:
            count = {k: sum(r["result"] == k for r in todays) for k in ("win", "loss", "even")}
            trades_n, wins, losses, even = len(todays), count["win"], count["loss"], count["even"]
            pnl = sum(r["pnl"] for r in todays if r["result"] in count)
        else:
            trades_n = review.get("total_trades", 0)
            wins, losses, even = review.get("wins", 0), review.get("losses", 0), 0
            pnl = review.get("total_pnl", 0)
        days.append({
            "date": day,
            "trades": trades_n,
            "wins": wins,
            "losses": losses,
            "unfinished": trades_n - wins - losses - even,
            "pnl": round(pnl, 2),
            "review": review.get("insights", ""),
        })

    total = {k: sum(d[k] for d in days) for k in ("trades", "wins", "losses", "unfinished")}
    total["pnl"] = round(sum(d["pnl"] for d in days), 2)
    is_trend = [t.get("strategy") == "slow_trend" for t in trades]
    return {
        "total": total, "days": days, "trades": rows[::-1],
        "gaps": strategy == "gaps" or not all(is_trend),
        "trend": strategy == "slow_trend" or any(is_trend),
    }


def sample_records(strategy: str = STRATEGY) -> tuple[list[dict], list[dict]]:
    """Made-up trades and reviews in the same format as the real files."""
    return _gap_sample() if strategy == "gaps" else _trend_sample()


def _trend_sample() -> tuple[list[dict], list[dict]]:
    """
    Slow trend starting with $100,000: buy with 98% of the money on the first
    trading day of a month, sell the same way. DEMO-FUND is not a real fund.
    """
    later = " The trend is judged again after the month ends."
    plan = [  # bought, price, sold, price
        ("2024-03-01", 400.00, "2024-10-01", 432.00),
        ("2025-01-02", 440.00, "2025-04-01", 418.00),
        ("2025-07-01", 425.00, "2026-03-02", 446.25),
        ("2026-06-01", 452.00, None, None),
    ]
    money, trades, notes = 100_000, [], {}
    for bought, entry, sold, exit_price in plan:
        shares = int(money * 0.98 / entry)
        trade = {
            "date": bought, "strategy": "slow_trend", "symbol": "DEMO-FUND", "side": "buy",
            "shares": shares, "entry_price": entry, "exit_price": exit_price,
            "exit_reason": None, "pnl": None, "outcome": "open",
        }
        if sold:
            pnl = round((exit_price - entry) * shares, 2)
            money += pnl
            trade.update(exit_reason="trend", exit_date=sold, pnl=pnl, outcome="win" if pnl > 0 else "loss")
            notes[sold] = f"Holding cash. Sold {shares} DEMO-FUND today for a result of ${pnl:,.2f}."
        else:
            for day, price in ((bought, 451.50), ("2026-12-09", 461.00), ("2026-12-10", 463.00)):
                so_far = round((price - entry) * shares, 2)
                notes[day] = (f"Holding {shares} DEMO-FUND, {'up' if so_far >= 0 else 'down'} "
                              f"${abs(so_far):,.2f} since buying.")
            trade["open_pnl"] = so_far
        trades.append(trade)
    return trades, [{"date": day, "insights": text + later} for day, text in notes.items()]


def _gap_sample() -> tuple[list[dict], list[dict]]:
    """
    Gap trades, following that strategy's rules:
    about $1,000 at risk per trade, stop 2% away, target 4% away. The DEMO names
    are not real stocks.
    """
    plan = [  # day, stock, side, entry price, how it closed, exit price
        ("2026-12-01", "DEMO-A", "buy", 50.00, "target", 52.00),
        ("2026-12-01", "DEMO-B", "buy", 125.00, "stop", 122.50),
        ("2026-12-02", "DEMO-C", "sell", 80.00, "stop", 81.60),
        ("2026-12-02", "DEMO-D", "buy", 40.00, "flatten", 40.22),
        ("2026-12-03", "DEMO-E", "buy", 200.00, "target", 208.00),
        ("2026-12-07", "DEMO-A", "buy", 52.00, "stop", 50.96),
        ("2026-12-07", "DEMO-F", "sell", 100.00, "stop", 102.00),
        ("2026-12-07", "DEMO-G", "buy", 25.00, "flatten", 24.88),
        ("2026-12-08", "DEMO-H", "sell", 160.00, "target", 153.60),
        ("2026-12-08", "DEMO-B", "buy", 120.00, "stop", 117.60),
        ("2026-12-09", "DEMO-C", "buy", 78.00, "stop", 76.44),
        ("2026-12-09", "DEMO-D", "sell", 41.00, "flatten", 40.70),
        ("2026-12-10", "DEMO-E", "buy", 210.00, "flatten", 212.10),
        ("2026-12-10", "DEMO-F", "buy", 98.00, None, None),
    ]
    notes = {
        "2026-12-01": "- DEMO-A kept rising after the open and reached its target.\n"
                      "- DEMO-B turned around early and hit its safety limit.\n"
                      "- One win was worth about two losses, as planned.",
        "2026-12-02": "- Betting on DEMO-C to fall did not work: it climbed all morning.\n"
                      "- DEMO-D barely moved and was closed at the end of the day.",
        "2026-12-03": "- The only trade of the day reached its target.\n"
                      "- One trade is too few to learn much from.",
        "2026-12-04": "No trades today — nothing to analyse.",
        "2026-12-07": "- All three trades lost money.\n"
                      "- The safety limits did their job and kept each loss near $1,000 or less.\n"
                      "- Idea to test: take fewer trades when the whole market is falling.",
        "2026-12-08": "- DEMO-H fell as expected and reached its target.\n"
                      "- DEMO-B lost for the second time this month.",
        "2026-12-09": "- DEMO-C hit its safety limit within the first hour.\n"
                      "- DEMO-D made a small profit by the close.",
        "2026-12-10": "- DEMO-E made a modest gain.\n"
                      "- DEMO-F has no recorded result, so it is left out of the total.",
    }
    trades = []
    for day, symbol, side, entry, reason, exit_price in plan:
        shares = int(1000 / (entry * 0.02))
        pnl = None
        if exit_price is not None:
            pnl = round((exit_price - entry) * shares * (1 if side == "buy" else -1), 2)
        trades.append({
            "date": day, "symbol": symbol, "side": side, "shares": shares,
            "entry_price": entry, "exit_price": exit_price, "exit_reason": reason, "pnl": pnl,
            "outcome": "open" if pnl is None else "win" if pnl > 0 else "loss",
        })
    return trades, [{"date": day, "insights": text} for day, text in notes.items()]


def render(real: dict, sample: dict, built: str, live: bool = False) -> str:
    """Put the numbers into the page template. live means the control screen is showing it."""
    data = json.dumps({"real": real, "sample": sample, "built": built, "live": live}, allow_nan=False)
    # Stops any text in the records from being treated as part of the page's code.
    data = data.replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DASHBOARD_DATA__", data)


def make_page(folder: Path = HERE, live: bool = False) -> str:
    records = []
    for name in (TRADE_LOG, SUMMARY_LOG):
        try:
            records.append(load_records(folder / name))
        except ValueError as e:
            raise ValueError(f"{name} is damaged and could not be read ({e}). Nothing was changed.") from e
    return render(
        build_view(*records, str(date.today())),
        build_view(*sample_records(), SAMPLE_TODAY),
        datetime.now().strftime("%Y-%m-%dT%H:%M"),
        live,
    )


def build(folder: Path = HERE) -> Path:
    try:
        page = make_page(folder)
    except ValueError as e:
        sys.exit(f"[Dashboard] {e}")
    output = folder / OUTPUT
    output.write_text(page, encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a page showing paper trades and profit or loss")
    parser.add_argument("--no-open", action="store_true", help="build the page without opening it")
    args = parser.parse_args()
    path = build()
    print(f"[Dashboard] Page saved to {path}")
    if not args.no_open:
        webbrowser.open(path.as_uri())
