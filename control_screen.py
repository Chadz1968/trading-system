"""
Control screen: a page in your browser to start and stop the paper trading app
and see what it holds, what the trend says and how close the loss limit is.

    Double-click "Open control screen.bat", or run: python control_screen.py

- Start runs scheduler.py in the background. It keeps running if this screen or
  its window is closed, until you press Stop or turn the computer off.
- Only this computer can open the page. It never shows your keys.
- Paper money only. This screen itself can't place, change or cancel an order.
"""

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from alpaca.common.exceptions import APIError
from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetCalendarRequest, GetOrdersRequest

import config
import dashboard
import risk_agent
import run_state
import scheduler
import slow_trend_agent

HERE = Path(__file__).resolve().parent
PAGE = HERE / "control_screen.html"
LOG_FILE = HERE / "scheduler.log"
PORTS = range(8765, 8770)
REFRESH_SECONDS = 60      # how often to ask Alpaca for new figures while the page is open
GIVE_UP_SECONDS = 120     # stop waiting for an answer after this long, and ask again
FOLDER_ID = hashlib.sha256(str(HERE).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Starting and stopping
# ---------------------------------------------------------------------------

class Runner:
    """Starts and stops scheduler.py as a separate program."""

    def __init__(self):
        self.guard = threading.Lock()
        self.process = None
        self.stopping_run = None

    def state(self) -> dict:
        """What the app is doing: stopped, starting, running, stopping or failed."""
        if run_state.is_running():
            status = run_state.read_status()
            stopping = self.stopping_run and self.stopping_run == status.get("run_id")
            return {"state": "stopping" if stopping else "running",
                    "started": status.get("started"), "last_check": status.get("last_check")}
        if self.process is not None:
            code = self.process.poll()
            if code is None and self.stopping_run is None:
                return {"state": "starting"}
            if code:
                return {"state": "failed"}
        return {"state": "stopped"}

    def start(self) -> str | None:
        """Start the app unless it is already going. Returns a problem in words, or None."""
        with self.guard:
            if config.TRADING_MODE != "paper":
                return "This screen only starts the app with paper money. Set TRADING_MODE to \"paper\" in config.py."
            if self.state()["state"] in ("running", "starting", "stopping"):
                return None
            if not (config.API_KEY and config.SECRET_KEY):
                return "Your Alpaca paper keys are missing from the .env file, so the app can't start."
            self.stopping_run = None
            self.process = _launch()
        return None

    def stop(self) -> str | None:
        with self.guard:
            if not run_state.is_running():
                return None
            run_id = run_state.read_status().get("run_id")
            if not run_state.ask_to_stop():
                return "The stop request couldn't be saved. Please try again."
            self.stopping_run = run_id
        return None


def _launch() -> subprocess.Popen:
    if LOG_FILE.exists() and LOG_FILE.stat().st_size > 1_000_000:
        os.replace(LOG_FILE, LOG_FILE.with_name("scheduler-older.log"))
    options = {}
    if os.name == "nt":
        # Its own hidden window, so closing the control screen's window leaves it running.
        options["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    with open(LOG_FILE, "ab") as log:
        return subprocess.Popen(
            [sys.executable, "-u", "scheduler.py"], cwd=HERE,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUTF8": "1"}, **options)


def recent_activity(lines: int = 40) -> list[str]:
    try:
        with open(LOG_FILE, "rb") as f:
            f.seek(max(0, LOG_FILE.stat().st_size - 20_000))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    kept = [line.rstrip() for line in scheduler.hide_keys(text).splitlines()]
    return [line for line in kept if line.strip(" =")][-lines:]


# ---------------------------------------------------------------------------
# Figures from Alpaca. Reading only: nothing below sends an order or saves a file.
# ---------------------------------------------------------------------------

def explain(error: Exception) -> str:
    """Plain words for a failure. Never the raw error, which could hold private details."""
    if isinstance(error, APIError):
        try:
            code = error.status_code
        except AttributeError:
            code = None
        if code in (401, 403):
            return "Alpaca didn't accept your paper keys. Check the .env file."
        return "Alpaca answered with an error. This screen will keep trying."
    return "Couldn't reach Alpaca. Check your internet connection. This screen will keep trying."


def loss_limit(equity: float, last_equity: float) -> dict:
    """The same sum the app does, but without saving a new highest value."""
    limit = config.TREND_MAX_DRAWDOWN if config.STRATEGY == "slow_trend" else config.MAX_DRAWDOWN
    saved = 0.0
    if risk_agent.PEAK_FILE.exists():
        try:
            saved = float(json.loads(risk_agent.PEAK_FILE.read_text())["peak_equity"])
        except (ValueError, KeyError, TypeError):
            return {"limit": limit, "unreadable": True, "file": risk_agent.PEAK_FILE.name}
    peak = max(saved, equity, last_equity)
    drop = (peak - equity) / peak if peak > 0 else 0
    return {"limit": limit, "peak": peak, "drop": drop, "sell_at": peak * (1 - limit),
            "hit": drop >= limit, "file": risk_agent.PEAK_FILE.name}


def next_check(client, now: datetime) -> dict | None:
    """The next time the app would look at the market and maybe trade."""
    wanted = scheduler.TREND_CHECK if config.STRATEGY == "slow_trend" else scheduler.MORNING
    days = client.get_calendar(GetCalendarRequest(start=now.date(), end=now.date() + timedelta(days=10)))
    for day in sorted(days, key=lambda d: d.date):
        hours = tuple(t.replace(tzinfo=scheduler._ET) for t in (day.open, day.close))
        for start, end, label, _ in scheduler._stages(hours):
            if label == wanted and now < end:
                return {"at": start.isoformat(), "new_month": (start.year, start.month) != (now.year, now.month)}
    return None


def plan(held: float, signal: dict | None, limit: dict, waiting: bool, check: dict | None) -> str:
    """What slow_trend_agent.run() would do if it ran with these figures."""
    symbol = config.TREND_SYMBOL
    if waiting:
        return f"An order for {symbol} is still waiting to go through, so the app won't send another yet."
    if held < 0:
        return f"The account is betting on {symbol} falling, which this app never does. Close that by hand on Alpaca first."
    if limit.get("hit"):
        action = f"Sell all {symbol}" if held else "Stay in cash"
        return f"{action}, because the loss limit has been reached. It won't buy again until you reset it."
    if signal is None:
        return "Nothing until it can read the trend."
    if signal["hold"] and not held:
        if limit.get("unreadable"):
            return "Not buy, because the loss limit can't be checked."
        text = f"Buy {symbol} with about {slow_trend_agent.SPEND:.0%} of the paper cash."
    elif not signal["hold"] and held:
        text = f"Sell all {symbol} and move to cash."
    else:
        text = f"Keep holding {symbol}. No trade needed." if held else "Stay in cash. No trade needed."
    if check and check["new_month"]:
        text += " This could change, because a new month will have started and the trend is judged again."
    return text


def compare(trades: list[dict], equity: float, position, latest_price) -> dict | None:
    """
    The account against putting the same money in the fund at the app's first buy
    and never selling. None until that first buy has gone through.

    Both start at the same moment and price. Dividends are left out of both,
    because Alpaca's paper accounts don't pay them.
    """
    ours = [t for t in trades if t.get("strategy") == "slow_trend"]
    if not ours:
        return None
    first = ours[0]
    still_open = first["outcome"] == "open"
    if still_open and position is None:
        return None     # not bought yet, or sold today and not recorded yet
    # The log holds an estimate until the end of the day. Alpaca has the real price.
    start_price = float(position.avg_entry_price) if still_open else first["entry_price"]

    start_value = first.get("account_value")
    if start_value is None:
        # Bought before the app saved this, so take the app's own results back off.
        if any(t.get("pnl") is None for t in ours if t["outcome"] != "open"):
            return None
        start_value = equity - sum(t["pnl"] for t in ours if t["outcome"] != "open")
        if position is not None:
            start_value -= float(position.unrealized_pl or 0)

    # While the app holds the fund, use the price Alpaca values the account with.
    price = float(position.current_price) if position is not None else latest_price()
    fund = start_value * price / start_price
    return {"since": first["date"], "start": start_value, "account": equity, "fund": fund,
            "account_change": equity / start_value - 1, "fund_change": price / start_price - 1}


class Figures:
    """Remembers the latest figures and fetches new ones without holding up the page."""

    def __init__(self):
        self.guard = threading.Lock()
        self.latest: dict = {}
        self.problem: str | None = None
        self.asked = float("-inf")
        self.busy = False
        self.signal_day, self.signal = None, None

    def view(self) -> dict:
        with self.guard:
            waited = time.monotonic() - self.asked
            if waited > (GIVE_UP_SECONDS if self.busy else REFRESH_SECONDS):
                self.asked, self.busy = time.monotonic(), True
                threading.Thread(target=self.refresh, args=(self.asked,), daemon=True).start()
            return {**self.latest, "problem": self.problem}

    def refresh(self, ticket: float) -> None:
        try:
            latest, problem = self.fetch(), None
        except Exception as e:
            latest, problem = None, explain(e)
        with self.guard:
            if ticket != self.asked:
                return      # a newer request has taken over
            self.busy, self.problem = False, problem
            if latest:
                self.latest = latest

    def fetch(self) -> dict:
        if not (config.API_KEY and config.SECRET_KEY):
            return {"no_keys": True}
        client = config.get_trading_client()
        now = datetime.now(scheduler._ET)
        slow = config.STRATEGY == "slow_trend"
        account = client.get_account()
        positions = client.get_all_positions()
        orders = client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
        equity = float(account.equity)
        limit = loss_limit(equity, float(account.last_equity))
        check = next_check(client, now)

        signal = self.trend(now.date()) if slow else None
        held = sum(float(p.qty) for p in positions if p.symbol == config.TREND_SYMBOL)
        waiting = any(o.symbol == config.TREND_SYMBOL for o in orders)
        return {
            "as_of": now.isoformat(),
            "market_open": bool(client.get_clock().is_open),
            "equity": equity,
            "cash": float(account.cash),
            "holdings": [{
                "symbol": p.symbol,
                "shares": float(p.qty),
                "value": float(p.market_value or 0),
                "paid": float(p.avg_entry_price),
                "so_far": float(p.unrealized_pl or 0),
                "ours": not slow or p.symbol == config.TREND_SYMBOL,
            } for p in positions],
            "limit": limit,
            "signal": signal,
            "next": check,
            "plan": plan(held, signal, limit, waiting, check) if slow else None,
            "compare": self.comparison(equity, positions) if slow else None,
        }

    def comparison(self, equity: float, positions: list) -> dict:
        position = next((p for p in positions if p.symbol == config.TREND_SYMBOL), None)
        try:
            trades = dashboard.load_records(HERE / dashboard.TRADE_LOG)
            return {"result": compare(trades, equity, position, slow_trend_agent._latest_price)}
        except Exception:
            return {"problem": True}    # the other figures are still worth showing

    def trend(self, today) -> dict | None:
        """The trend only changes once a month, so work it out once a day."""
        if self.signal_day != today:
            try:
                s = slow_trend_agent.decide(slow_trend_agent._get_closes(today), today)
            except Exception:
                return None      # the account figures are still worth showing
            self.signal = {"hold": bool(s["hold"]), "price": s["price"], "average": s["average"],
                           "month_end": s["month_end"].isoformat()}
            self.signal_day = today
        return self.signal


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, "reuse" would let two control screens share one address.
    allow_reuse_address = os.name != "nt"

    def __init__(self, port: int):
        super().__init__(("127.0.0.1", port), Handler)   # this computer only
        self.runner, self.figures = Runner(), Figures()
        self.token = secrets.token_urlsafe(32)
        self.session = secrets.token_hex(8)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, *args):
        pass

    def _send(self, code: int, body, kind: str = "application/json") -> None:
        data = (json.dumps(body) if kind == "application/json" else body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")     # no other site can put this page inside its own
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def _is_local(self) -> bool:
        """Refuse a website that has pointed its own name at this computer."""
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self._is_local():
            return self._send(403, {"problem": "Not allowed."})
        if self.path == "/":
            page = PAGE.read_text(encoding="utf-8").replace("__TOKEN__", self.server.token)
            return self._send(200, page, "text/html")
        if self.path == "/results":
            try:
                return self._send(200, dashboard.make_page(live=True), "text/html")
            except (ValueError, OSError):
                return self._send(500, "Your saved trades couldn't be read just now. Wait a few seconds and "
                                       "reload this page. Nothing was changed.", "text/plain")
        if self.path == "/api/hello":
            return self._send(200, {"folder": FOLDER_ID})
        if self.path == "/api/status":
            return self._send(200, {
                "session": self.server.session,
                "app": self.server.runner.state(),
                "account": self.server.figures.view(),
                "activity": recent_activity(),
                "strategy": config.STRATEGY,
                "symbol": config.TREND_SYMBOL,
                "months": config.TREND_MONTHS,
            })
        self._send(404, {"problem": "Not found."})

    def do_POST(self):
        # Only a page this program made knows the token, so another website can't press the buttons.
        sent = self.headers.get("X-Token", "").encode()
        if not self._is_local() or not secrets.compare_digest(sent, self.server.token.encode()):
            return self._send(403, {"problem": "This page is out of date. Reload it and try again."})
        action = {"/api/start": self.server.runner.start, "/api/stop": self.server.runner.stop}.get(self.path)
        if action is None:
            return self._send(404, {"problem": "Not found."})
        try:
            problem = action()
        except OSError:
            problem = "That didn't work. Close the control screen, open it again and retry."
        self._send(200, {"problem": problem, "app": self.server.runner.state()})


def already_open() -> str | None:
    """The address of a control screen already open for this folder, if there is one."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for port in PORTS:
        url = f"http://127.0.0.1:{port}"
        try:
            with opener.open(f"{url}/api/hello", timeout=1) as reply:
                if json.loads(reply.read(1000)).get("folder") == FOLDER_ID:
                    return url
        except (OSError, ValueError, AttributeError):
            continue
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Control screen for the paper trading app")
    parser.add_argument("--no-open", action="store_true", help="don't open the browser")
    args = parser.parse_args()

    if url := already_open():
        print(f"The control screen is already open at {url}")
        if not args.no_open:
            webbrowser.open(url)
        return

    server = None
    for port in PORTS:
        try:
            server = Server(port)
            break
        except OSError:
            continue
    if server is None:
        sys.exit("Couldn't open the control screen, because other programs are using its addresses. "
                 "Restart the computer and try again.")

    print(f"\n  Control screen: {server.url}\n")
    print("  Keep this window open while you use the screen.")
    print("  Closing it closes the screen only. If the trading app is running, it carries on.\n", flush=True)
    if not args.no_open:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
