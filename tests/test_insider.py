"""Checks for insider_test.py using made-up data. No internet or keys needed."""

import os
import sys
import zipfile
from datetime import date, timedelta

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import insider_test as it
from test_catalyst import weekdays

DAYS = weekdays(300)
PERIOD = (date(2010, 1, 1), date(2018, 12, 31))
FLAT = {k: [100.0] * 300 for k in ("open", "high", "low", "close", "volume")}
STOCK = {**FLAT, "factor": [1.0] * 300, "dates": DAYS}


def signals(reports, people=2, joined=it.LONG_AGO, left=None):
    return it.find_signals({"A": STOCK}, {"A": reports}, {"A": joined}, left or {}, people, 120, *PERIOD)


def test_buys_the_day_after_the_second_boss_reports():
    found = signals([(DAYS[30], "x", 60_000), (DAYS[40], "y", 60_000)])
    assert [s["day"] for s in found] == [DAYS[41]]


def test_one_person_twice_small_totals_and_old_reports_do_not_count():
    assert not signals([(DAYS[30], "x", 60_000), (DAYS[40], "x", 60_000)])
    assert not signals([(DAYS[30], "x", 20_000), (DAYS[40], "y", 20_000)])
    assert not signals([(DAYS[30], "x", 60_000), (DAYS[60], "y", 60_000)])


def test_later_reports_do_not_change_an_earlier_signal():
    early = [(DAYS[30], "x", 60_000), (DAYS[40], "y", 60_000)]
    assert signals(early + [(DAYS[45], "z", 900_000)]) == signals(early)


def test_only_while_in_the_index():
    reports = [(DAYS[30], "x", 60_000), (DAYS[40], "y", 60_000)]
    assert not signals(reports, joined=DAYS[42])
    assert not signals(reports, left={"A": DAYS[41]})
    assert signals(reports, left={"A": DAYS[42]})


def write_quarter(folder, rows):
    os.makedirs(folder / "insiders")
    forms, owners, trades = [], [], []
    for n, r in enumerate(rows):
        forms.append([str(n), "05-FEB-2010", r.get("form", "4"), r.get("cik", "0000000001"), r.get("ticker", "AAA")])
        owners.append([str(n), f"p{n}", r.get("role", "Director")])
        trades.append([str(n), r.get("code", "P"), "1000", "50", r.get("way", "A")])
    tables = {
        "SUBMISSION": (["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERTRADINGSYMBOL"], forms),
        "REPORTINGOWNER": (["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"], owners),
        "NONDERIV_TRANS": (["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE",
                            "TRANS_ACQUIRED_DISP_CD"], trades),
    }
    with zipfile.ZipFile(folder / "insiders" / "2010q1_form345.zip", "w") as z:
        for name, (columns, data) in tables.items():
            z.writestr(f"{name}.tsv", pd.DataFrame(data, columns=columns).to_csv(sep="\t", index=False))


def test_reads_only_real_purchases_by_bosses(tmp_path):
    write_quarter(tmp_path, [
        {}, {"role": "Officer,TenPercentOwner"}, {"role": "TenPercentOwner"}, {"code": "S", "way": "D"},
        {"code": "A"}, {"form": "4/A"}, {"cik": "9", "ticker": "gone"}, {"cik": "9", "ticker": "LATE"},
        {"cik": "9", "ticker": "NOPE"},
    ])
    companies = pd.DataFrame([
        {"symbol": "AAA", "joined": "", "left": "", "cik": "1"},
        {"symbol": "GONE", "joined": "", "left": "2012-01-01", "cik": ""},
        {"symbol": "LATE", "joined": "2011-01-01", "left": "2012-01-01", "cik": ""},
    ])
    found = it.read_purchases(str(tmp_path), companies)
    assert {s: [(d, p, v) for d, p, v in r] for s, r in found.items()} == {
        "AAA": [(date(2010, 2, 5), "p0", 50_000.0), (date(2010, 2, 5), "p1", 50_000.0)],
        "GONE": [(date(2010, 2, 5), "p6", 50_000.0)],
    }


def test_full_run_on_made_up_data():
    reports = {"A": [(DAYS[30], "x", 60_000), (DAYS[40], "y", 60_000)]}
    end = (DAYS[0], DAYS[-1])
    out = it.run({"A": STOCK}, reports, {"A": it.LONG_AGO}, {}, dict.fromkeys(DAYS[1:], 100.0), end)
    assert len(out["main"]) == 1 and not out["enough"] and not out["passed"]
    assert out["main"][0]["lead"] == pytest.approx(0.999 / 1.001 - 1)
