"""
Checks for the control screen. Made-up data only: nothing contacts Alpaca and no
orders are placed. The start and stop checks run the real scheduler in a spare
folder with no keys, so it can't reach an account or disturb one that is running.
"""

import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import control_screen as screen
import run_state
import scheduler

UP = {"hold": True, "price": 730.0, "average": 700.0, "month_end": "2026-11-30"}
DOWN = {**UP, "hold": False, "price": 690.0}
FINE = {"limit": 0.3, "drop": 0.01, "hit": False}


def wait_for(check, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.2)
    return False


# --- What it says the app will do -------------------------------------------

@pytest.mark.parametrize("held, signal, limit, waiting, words", [
    (0, UP, FINE, False, "Buy SPY"),
    (10, UP, FINE, False, "Keep holding"),
    (10, DOWN, FINE, False, "Sell all SPY and move"),
    (0, DOWN, FINE, False, "Stay in cash. No"),
    (10, UP, {**FINE, "hit": True}, False, "Sell all SPY, because the loss limit"),
    (0, UP, {**FINE, "hit": True}, False, "Stay in cash, because the loss limit"),
    (0, UP, {"limit": 0.3, "unreadable": True}, False, "Not buy"),
    (0, UP, FINE, True, "still waiting"),
    (-5, UP, FINE, False, "never does"),
    (0, None, FINE, False, "can read the trend"),
])
def test_plan_matches_the_apps_rules(held, signal, limit, waiting, words):
    assert words in screen.plan(held, signal, limit, waiting, None)


def test_plan_warns_when_a_new_month_comes_first():
    assert "could change" in screen.plan(0, UP, FINE, False, {"new_month": True})


def test_loss_limit_only_reads_the_saved_peak(monkeypatch, tmp_path):
    peak = tmp_path / "peak_equity.json"
    monkeypatch.setattr(screen.risk_agent, "PEAK_FILE", peak)
    monkeypatch.setattr(screen.config, "STRATEGY", "slow_trend")
    monkeypatch.setattr(screen.config, "TREND_MAX_DRAWDOWN", 0.30)
    assert screen.loss_limit(100.0, 100.0)["drop"] == 0
    assert not peak.exists()
    peak.write_text('{"peak_equity": 200}')
    found = screen.loss_limit(140.0, 141.0)
    assert found["hit"] and found["sell_at"] == pytest.approx(140)
    assert json.loads(peak.read_text()) == {"peak_equity": 200}
    peak.write_text("damaged")
    assert screen.loss_limit(100.0, 100.0)["unreadable"]


def test_next_check_skips_finished_days(monkeypatch):
    monkeypatch.setattr(screen.config, "STRATEGY", "slow_trend")
    monkeypatch.setattr(scheduler, "_SCHEDULE", scheduler._SCHEDULES["slow_trend"])
    days = [SimpleNamespace(date=d, open=datetime(d.year, d.month, d.day, 9, 30),
                            close=datetime(d.year, d.month, d.day, 16, 0))
            for d in (date(2026, 12, 31), date(2027, 1, 4))]
    client = SimpleNamespace(get_calendar=lambda request: days)
    at = lambda h: datetime(2026, 12, 31, h, 0, tzinfo=scheduler._ET)
    assert screen.next_check(client, at(10)) == {"at": "2026-12-31T15:50:00-05:00", "new_month": False}
    assert screen.next_check(client, at(17)) == {"at": "2027-01-04T15:50:00-05:00", "new_month": True}


# --- Compared with just holding the fund -------------------------------------

def trade(**more):
    return {"strategy": "slow_trend", "date": "2026-12-29", "outcome": "open", "entry_price": 501.0,
            "pnl": None, "account_value": 100_000.0, **more}


def held(shares, paid, now):
    return SimpleNamespace(avg_entry_price=str(paid), current_price=str(now), unrealized_pl=str(shares * (now - paid)))


def no_price():
    pytest.fail("asked for a price it already had")


def test_compare_while_holding_uses_the_real_buying_price():
    # 196 shares at $500 leaves $2,000 in cash. The fund then falls 10%.
    found = screen.compare([trade()], 90_200.0, held(196, 500, 450), no_price)
    assert found["fund"] == pytest.approx(90_000)
    assert found["account_change"] == pytest.approx(-0.098)
    assert found["fund_change"] == pytest.approx(-0.10)


def test_compare_after_moving_to_cash_keeps_following_the_fund():
    sold = trade(outcome="loss", entry_price=500.0, pnl=-9_800.0)
    found = screen.compare([sold], 90_200.0, None, lambda: 400.0)
    assert found["fund"] == pytest.approx(80_000) and found["account"] == 90_200.0


def test_compare_works_out_the_start_for_a_buy_made_before_it_was_saved():
    old = trade()
    del old["account_value"]
    assert screen.compare([old], 90_200.0, held(196, 500, 450), no_price)["start"] == pytest.approx(100_000)
    sold = {**old, "outcome": "loss", "entry_price": 500.0, "pnl": -9_800.0}
    again = trade(entry_price=410.0)    # a second buy: 200 shares at $400, now $420
    found = screen.compare([sold, again], 94_200.0, held(200, 400, 420), no_price)
    assert found["start"] == pytest.approx(100_000) and found["fund"] == pytest.approx(84_000)


def test_compare_waits_for_the_first_buy():
    gap_trade = {"date": "2026-04-21", "outcome": "win", "entry_price": 10.0, "pnl": 5.0}
    assert screen.compare([], 100_000.0, None, no_price) is None
    assert screen.compare([gap_trade], 100_000.0, None, no_price) is None
    assert screen.compare([trade()], 100_000.0, None, no_price) is None


# --- Safety -----------------------------------------------------------------

def test_only_starts_with_paper_money_and_keys(monkeypatch):
    monkeypatch.setattr(screen, "_launch", lambda: pytest.fail("started"))
    monkeypatch.setattr(run_state, "is_running", lambda: False)
    monkeypatch.setattr(screen.config, "API_KEY", "")
    assert "keys are missing" in screen.Runner().start()
    monkeypatch.setattr(screen.config, "TRADING_MODE", "live")
    assert "paper money" in screen.Runner().start()


def test_keys_are_hidden_from_notes(monkeypatch, tmp_path):
    monkeypatch.setattr(scheduler, "API_KEY", "PKSECRET1")
    monkeypatch.setattr(screen, "LOG_FILE", tmp_path / "scheduler.log")
    screen.LOG_FILE.write_text("error for PKSECRET1\n")
    assert screen.recent_activity() == ["error for [hidden]"]


def test_errors_are_explained_without_the_details():
    assert "PKSECRET1" not in screen.explain(RuntimeError("PKSECRET1"))


@pytest.fixture
def server(monkeypatch, tmp_path):
    s = screen.Server(0)
    s.pressed = []
    s.runner = SimpleNamespace(state=lambda: {"state": "stopped"},
                               start=lambda: s.pressed.append("start"), stop=lambda: s.pressed.append("stop"))
    s.figures = SimpleNamespace(view=lambda: {"no_keys": True})
    monkeypatch.setattr(screen, "LOG_FILE", tmp_path / "scheduler.log")
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


def ask(server, method, path, **headers):
    port = server.server_address[1]
    link = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    link.request(method, path, headers={"Host": f"127.0.0.1:{port}", **headers})
    reply = link.getresponse()
    return reply.status, reply.read().decode("utf-8")


def test_only_its_own_page_can_press_the_buttons(server):
    assert server.server_address[0] == "127.0.0.1"
    assert ask(server, "POST", "/api/start")[0] == 403
    assert ask(server, "POST", "/api/start", **{"X-Token": "guess"})[0] == 403
    assert ask(server, "POST", "/api/start", **{"X-Token": server.token, "Host": "bad.example"})[0] == 403
    assert ask(server, "GET", "/", Host="bad.example")[0] == 403
    assert server.pressed == []
    assert ask(server, "POST", "/api/start", **{"X-Token": server.token})[0] == 200
    assert server.pressed == ["start"]


def test_pages_open(server):
    assert server.token in ask(server, "GET", "/")[1]
    assert json.loads(ask(server, "GET", "/api/status")[1])["app"]["state"] == "stopped"
    assert '"live": true' in ask(server, "GET", "/results")[1]


# --- Starting and stopping the real scheduler, with no keys -------------------

@pytest.fixture
def spare(monkeypatch, tmp_path):
    """A copy of the app in a spare folder, with the control screen pointed at it."""
    for f in ROOT.glob("*.py"):
        shutil.copy(f, tmp_path)
    for name in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "")     # blank wins over any .env file
    for name in ("LOCK_FILE", "STATUS_FILE", "STOP_FILE"):
        monkeypatch.setattr(run_state, name, tmp_path / getattr(run_state, name).name)
    monkeypatch.setattr(screen, "HERE", tmp_path)
    monkeypatch.setattr(screen, "LOG_FILE", tmp_path / "scheduler.log")
    monkeypatch.setattr(screen.config, "API_KEY", "made-up")      # only this screen sees these
    monkeypatch.setattr(screen.config, "SECRET_KEY", "made-up")
    yield tmp_path
    run_state.ask_to_stop()
    wait_for(lambda: not run_state.is_running())


def test_start_stop_and_never_two_at_once(spare):
    runner = screen.Runner()
    state = lambda: runner.state()["state"]
    assert state() == "stopped"
    assert runner.start() is None
    first = runner.process
    assert runner.start() is None and runner.process is first      # a double click
    assert wait_for(lambda: state() == "running" and run_state.read_status().get("run_id"))

    # Another control screen sees it running and doesn't start a second.
    other = screen.Runner()
    assert other.state()["state"] == "running"
    other.start()
    assert other.process is None
    # Neither does starting it by hand.
    by_hand = subprocess.run([sys.executable, "scheduler.py"], cwd=spare, capture_output=True, text=True,
                             timeout=60, env={**os.environ, "PYTHONUTF8": "1"})
    assert by_hand.returncode == 1 and "Already running" in by_hand.stderr

    assert other.stop() is None
    assert wait_for(lambda: state() == "stopped")
    assert first.wait(30) == 0
    assert "Stopped from the control screen" in (spare / "scheduler.log").read_text(encoding="utf-8")

    # The old stop request must not stop a new run.
    old = run_state.read_status()["run_id"]
    runner.start()
    assert wait_for(lambda: run_state.read_status().get("run_id") != old)
    time.sleep(3)
    assert state() == "running"


def test_app_keeps_running_after_the_screen_is_gone(spare):
    code = ("import control_screen as s; s.config.API_KEY = s.config.SECRET_KEY = 'made-up';"
            "assert s.Runner().start() is None")
    subprocess.run([sys.executable, "-c", code], cwd=spare, check=True, timeout=60)
    assert wait_for(run_state.is_running)
    time.sleep(3)
    assert run_state.is_running()


def test_a_crash_is_shown(spare):
    (spare / "scheduler.py").write_text("raise SystemExit('made-up fault')")
    runner = screen.Runner()
    runner.start()
    assert wait_for(lambda: runner.state()["state"] == "failed")
    assert screen.recent_activity() == ["made-up fault"]
