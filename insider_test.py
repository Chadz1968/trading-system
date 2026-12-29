"""
Test buying after several company bosses buy their own shares, and selling with
a trailing stop. Places no orders and needs no Alpaca keys.

The rules and the pass mark are in INSIDER-RULES.md.

Usage:
    pip install pandas lxml requests
    python insider_test.py --download    # needs SEC_CONTACT, see below
    python insider_test.py               # first test, 2010 to 2018
    python insider_test.py --final       # final check; only if the first test passes

The SEC asks download programs to say who is calling. Set the environment
variable SEC_CONTACT to an email address before using --download. It is sent
only to www.sec.gov and is not saved.
"""

import argparse
import glob
import io
import os
import zipfile
from bisect import bisect_right
from collections import defaultdict
from datetime import date, timedelta

import pandas as pd

import catalyst_test as ct

MIN_REPORT = 10_000          # dollars, in one report
MIN_TOTAL = 100_000          # dollars, all bosses together
WINDOW = timedelta(days=30)
MAIN = {"people": 2, "stop": 0.15, "days": 120}
NEARBY = [{**MAIN, "stop": 0.10}, {**MAIN, "stop": 0.20}, {**MAIN, "days": 60}, {**MAIN, "people": 3}]
MIN_NEARBY_PASSES = 3
MIN_TRADES = 100
LONG_AGO = date(1957, 3, 4)
SEC_FOLDER = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/"
# Removed companies whose old ticker now belongs to a different company.
REUSED_TICKERS = {"GR", "EP", "CPWR", "GENZ", "KG"}


def find_signals(stocks, purchases, joined, left, people, hold_days, start, end) -> list[dict]:
    """`purchases` maps a symbol to (day filed, person, dollars). Uses only filed reports."""
    found = []
    for symbol, days in stocks.items():
        dates, reports, free_from = days["dates"], sorted(purchases.get(symbol, [])), 0
        for n, (filed, _, _) in enumerate(reports):
            if n + 1 < len(reports) and reports[n + 1][0] == filed:
                continue                                    # look once a day, after the last report
            recent = [r for r in reports[: n + 1] if r[0] > filed - WINDOW]
            total = sum(r[2] for r in recent)
            if len({r[1] for r in recent}) < people or total < MIN_TOTAL:
                continue
            buy = bisect_right(dates, filed)                # first trading day after filing
            if buy < free_from or buy + hold_days - 1 >= len(dates):
                continue
            if dates[buy] - filed > timedelta(days=7):      # no prices around the report
                continue
            if dates[buy] < start or dates[buy + hold_days - 1] > end:
                continue
            if not joined[symbol] <= dates[buy] < left.get(symbol, date.max):
                continue
            found.append({"symbol": symbol, "buy": buy, "day": dates[buy], "total": total})
            free_from = buy + hold_days
    return sorted(found, key=lambda s: (s["day"], -s["total"], s["symbol"]))


def run(stocks, purchases, joined, left, spy, period) -> dict:
    start, end = period
    calendar = [d for d in sorted(spy) if start <= d <= end]
    middle = calendar[len(calendar) // 2]
    average_company = ct.basket(stocks, joined, left)

    def trades_for(setting):
        found = find_signals(stocks, purchases, joined, left, setting["people"], setting["days"], start, end)
        return ct.make_trades(stocks, found, average_company, setting["stop"], setting["days"])

    main, no_stop = trades_for(MAIN), trades_for({**MAIN, "stop": None})
    nearby = [trades_for(s) for s in NEARBY]
    halves = [[t for t in main if t["day"] < middle], [t for t in main if t["day"] >= middle]]
    spread = lambda trades: ct.plausible_range(trades) if trades else (0.0, 0.0)
    result, market = ct.account(main, calendar), ct.hold_market(spy, calendar)
    good = sum(ct.average(t) > 0 for t in nearby)
    checks = {
        "Average trade beats the average company, whole plausible range above zero": spread(main)[0] > 0,
        "Average trade beats the average company in both halves": all(ct.average(h) > 0 for h in halves),
        f"Nearby settings that beat the average company: {good} of 4 (need {MIN_NEARBY_PASSES})":
            good >= MIN_NEARBY_PASSES,
        "Worth doing instead of holding SPY": ct.worth_it(result, market),
    }
    growth, curve = 1.0, []
    for d in calendar:
        growth *= average_company[d][1]
        curve.append(growth)
    return {"from": calendar[0], "to": calendar[-1], "middle": middle, "main": main, "no_stop": no_stop,
            "nearby": nearby, "halves": halves, "range": spread(main), "no_stop_range": spread(no_stop),
            "account": result, "no_stop_account": ct.account(no_stop, calendar), "market": market,
            "average_company": ct.measure(calendar, curve), "checks": checks,
            "enough": len(main) >= MIN_TRADES, "passed": len(main) >= MIN_TRADES and all(checks.values())}


def report(out: dict) -> None:
    print(f"\nBosses buying their own shares, {out['from']} to {out['to']}\n")
    print(f"{'Average per trade':<28}{'Trades':>7}{'Profit':>9}{'Lead*':>9}{'Winners':>9}{'Best':>8}{'Worst':>8}{'Stopped':>9}{'Days':>6}")
    name = lambda s: f"{s['people']} people, {s['stop']:.0%} stop, {s['days']}d"
    rows = [(name(MAIN) + " **", out["main"]), ("Same buys, no stop", out["no_stop"])]
    rows += [(name(s), t) for s, t in zip(NEARBY, out["nearby"])]
    rows += [(f"** before {out['middle']}", out["halves"][0]), (f"** from {out['middle']}", out["halves"][1])]
    for label, t in rows:
        n, profits = max(len(t), 1), [x["profit"] for x in t] or [0]
        print(f"{label:<28}{len(t):>7}{ct.average(t, 'profit'):>9.2%}{ct.average(t):>9.2%}"
              f"{sum(p > 0 for p in profits) / n:>9.0%}{max(profits):>8.0%}{min(profits):>8.0%}"
              f"{sum(x['stopped'] for x in t) / n:>9.0%}{sum(len(x['path']) for x in t) / n:>6.0f}")
    print("\n*  after costs, compared with the average company in the test over the same days")
    print("** the setting being tested")
    print(f"Plausible range of the lead: {out['range'][0]:+.2%} to {out['range'][1]:+.2%}"
          f" (no stop: {out['no_stop_range'][0]:+.2%} to {out['no_stop_range'][1]:+.2%})\n")
    for label, r in [("With trailing stop", out["account"]), ("Same buys, no stop", out["no_stop_account"]),
                     ("Hold SPY", out["market"]), ("Average company", out["average_company"])]:
        extra = f", {r['taken']} trades, {r['invested']:.0%} invested on average" if "taken" in r else ""
        print(f"{label:<20}{r['yearly_return']:>7.1%} a year, $1 became {r['growth_of_1']:.2f},"
              f" worst fall {r['worst_fall']:.1%}{extra}")
    print()
    for label, ok in out["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {label}")
    verdict = ("PASS" if out["passed"] else "FAIL") if out["enough"] else "NOT ENOUGH EVIDENCE"
    print(f"\nOverall: {verdict}. Past results do not promise future profit.")


def read_purchases(folder: str, companies: pd.DataFrame) -> dict[str, list[tuple]]:
    """Purchases by officers and directors, from the SEC's quarterly files."""
    by_cik = {}
    for symbol, cik in zip(companies["symbol"], companies["cik"]):
        if cik:
            by_cik.setdefault(int(cik), symbol)          # one share class is enough
    by_ticker = {s.replace(".", "-"): s for s in companies["symbol"]
                 if s in by_cik.values() or not companies.set_index("symbol").at[s, "cik"]}
    dates = {r.symbol: (date.fromisoformat(r.joined) if r.joined else LONG_AGO,
                        date.fromisoformat(r.left) if r.left else date.max) for r in companies.itertuples()}
    purchases = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(folder, "insiders", "*_form345.zip"))):
        with zipfile.ZipFile(path) as z:
            read = lambda name, columns: pd.read_csv(z.open(name), sep="\t", dtype=str, usecols=columns, quoting=3)
            trades = read("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES",
                                                 "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"])
            trades = trades[(trades["TRANS_CODE"] == "P") & (trades["TRANS_ACQUIRED_DISP_CD"] == "A")]
            dollars = (pd.to_numeric(trades["TRANS_SHARES"], errors="coerce")
                       * pd.to_numeric(trades["TRANS_PRICEPERSHARE"], errors="coerce"))
            dollars = dollars.groupby(trades["ACCESSION_NUMBER"]).sum()
            dollars = dollars[dollars >= MIN_REPORT]
            owners = read("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
            role = owners["RPTOWNER_RELATIONSHIP"].fillna("").str.upper()
            owners = owners[role.str.contains("OFFICER|DIRECTOR")].drop_duplicates("ACCESSION_NUMBER")
            forms = read("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE",
                                            "ISSUERCIK", "ISSUERTRADINGSYMBOL"])
        forms = forms[forms["DOCUMENT_TYPE"] == "4"].merge(owners, on="ACCESSION_NUMBER")
        forms = forms[forms["ACCESSION_NUMBER"].isin(dollars.index)]
        filed_days = pd.to_datetime(forms["FILING_DATE"], format="%d-%b-%Y").dt.date
        for number, filed, cik, ticker, person in zip(forms["ACCESSION_NUMBER"], filed_days, forms["ISSUERCIK"],
                                                      forms["ISSUERTRADINGSYMBOL"], forms["RPTOWNERCIK"]):
            symbol = by_cik.get(int(cik))
            if symbol is None:
                symbol = by_ticker.get(str(ticker).strip().upper().replace(".", "-"))
                if symbol is None or not dates[symbol][0] <= filed < dates[symbol][1]:
                    continue
            purchases[symbol].append((filed, person, float(dollars[number])))
    return purchases


def load(folder: str, include_removed: bool = True) -> tuple:
    companies = pd.read_csv(os.path.join(folder, "companies.csv"), dtype=str, keep_default_na=False)
    if not include_removed:
        companies = companies[companies["left"] == ""]
    joined, left, stocks = {}, {}, {}
    for r in companies.itertuples():
        path = os.path.join(folder, "prices", f"{r.symbol}.csv")
        if not os.path.exists(path):
            continue
        days = ct.prepare(pd.read_csv(path))
        if r.left:
            gone = date.fromisoformat(r.left)
            if r.symbol in REUSED_TICKERS or not days["dates"] or days["dates"][0] > max(gone - timedelta(days=365), date(2009, 1, 31)):
                continue                                 # these prices belong to a newer company
            left[r.symbol] = gone
        joined[r.symbol] = date.fromisoformat(r.joined) if r.joined else LONG_AGO
        stocks[r.symbol] = days
    spy = ct.prepare(pd.read_csv(os.path.join(folder, "prices", "SPY.csv")))
    spy = {d: c * f for d, c, f in zip(spy["dates"], spy["close"], spy["factor"])}
    print(f"{len(stocks)} of {len(companies)} companies have usable prices, {len(left)} of them since removed from the index")
    return stocks, read_purchases(folder, companies), joined, left, spy


def list_companies() -> pd.DataFrame:
    """Today's S&P 500 companies plus those removed since 2010, from Wikipedia."""
    import requests

    page = lambda name: pd.read_html(io.StringIO(requests.get(
        f"https://en.wikipedia.org/wiki/{name}", headers=ct.BROWSER, timeout=30).text))[0]
    now = page("List_of_S%26P_500_companies")
    text = lambda days: pd.to_datetime(days, errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    current = pd.DataFrame({"symbol": now["Symbol"], "joined": text(now["Date added"]), "left": "", "cik": now["CIK"].astype(str)})
    changes = page("Historical_components_of_the_S%26P_500")
    changes.columns = ["day", "added", "added_name", "removed", "removed_name", "reason", "refs"]
    changes["day"] = text(changes["day"])
    rows = []
    for r in changes[changes["removed"].notna() & (changes["day"] >= "2010-01-01")].itertuples():
        if r.removed in set(current["symbol"]) or r.removed in {x["symbol"] for x in rows}:
            continue                                     # listed newest first, so keep the latest removal
        added = changes[(changes["added"] == r.removed) & (changes["day"] < r.day)]["day"]
        rows.append({"symbol": r.removed, "joined": max(added, default=""), "left": r.day, "cik": ""})
    return pd.concat([current, pd.DataFrame(rows)], ignore_index=True)


def download(folder: str) -> None:
    import time

    import requests

    contact = os.environ.get("SEC_CONTACT")
    if not contact:
        raise SystemExit("Set SEC_CONTACT to an email address first. The SEC asks programs to say who is calling.")
    os.makedirs(os.path.join(folder, "prices"), exist_ok=True)
    os.makedirs(os.path.join(folder, "insiders"), exist_ok=True)
    for quarter in ["2009q4"] + [f"{y}q{q}" for y in range(2010, 2026) for q in range(1, 5)]:
        path = os.path.join(folder, "insiders", f"{quarter}_form345.zip")
        if os.path.exists(path):
            continue
        reply = requests.get(f"{SEC_FOLDER}{quarter}_form345.zip", headers={"User-Agent": f"Personal research {contact}"},
                             timeout=60, allow_redirects=False)
        reply.raise_for_status()
        with open(path, "wb") as fh:
            fh.write(reply.content)
        time.sleep(0.5)
    companies = list_companies()
    companies.to_csv(os.path.join(folder, "companies.csv"), index=False)
    for symbol in [*companies["symbol"], "SPY"]:
        if not os.path.exists(os.path.join(folder, "prices", f"{symbol}.csv")):
            ct.download_prices(folder, symbol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test buying after company bosses buy")
    parser.add_argument("--data-folder", default="catalyst-data")
    parser.add_argument("--download", action="store_true", help="Download the data, then stop")
    parser.add_argument("--final", action="store_true", help="Run the final check on 2019 to 2025")
    parser.add_argument("--without-removed", action="store_true", help="Leave out companies since removed from the index")
    args = parser.parse_args()
    if args.download:
        download(args.data_folder)
    else:
        report(run(*load(args.data_folder, not args.without_removed), ct.FINAL if args.final else ct.FIRST))
