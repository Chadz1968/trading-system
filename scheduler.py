"""
Scheduler: Automatically fires the trading pipeline on US market days.

Keep this process running during the trading day. It checks the time every
30 seconds and fires each pipeline stage once per day at the right moment.

Each day it asks Alpaca for the market's opening and closing times. It does
nothing on market holidays, and runs the closing stages earlier on the few days
the market shuts early (13:00 ET).

All internal logic uses US Eastern Time (ET) so it self-corrects for DST on
both sides of the Atlantic — no manual time adjustments needed when clocks change.

STRATEGY in config.py decides which schedule runs. On a normal 09:30–16:00 ET
day (UK times are shown at startup):

Slow trend:
  15:50 ET  — 10 minutes before closing: trend check, and any trade it needs
  16:05 ET  — 5 minutes after closing: record results

Gaps:
  09:31 ET  — 1 minute after opening: morning scan + order placement
  15:55 ET  — 5 minutes before closing: flatten all open positions
  16:05 ET  — 5 minutes after closing: end-of-day reflector + post-mortem

Run with the Start button on the control screen (control_screen.py), or with:
    python scheduler.py

Only one can run at a time. Stop with the Stop button, or Ctrl+C. Finished stages are only remembered while this is running, so
restarting within a few minutes of a stage can run it again. Neither strategy
places extra trades if that happens.
"""

import sys
import time
import uuid
import zoneinfo
from datetime import date, datetime, timedelta

from alpaca.trading.requests import GetCalendarRequest

import main as trading_main
import run_state
from config import API_KEY, OPENAI_KEY, SECRET_KEY, STRATEGY, get_trading_client

_ET = zoneinfo.ZoneInfo("America/New_York")
_UK = zoneinfo.ZoneInfo("Europe/London")

MORNING = "MORNING SCAN"
FLATTEN = "FLATTEN POSITIONS"
END_OF_DAY = "END OF DAY"
TREND_CHECK = "SLOW TREND CHECK"

# (measured from, offset in minutes, window in minutes, label, function)
_SCHEDULES: dict[str, list[tuple[str, int, int, str, callable]]] = {
    "gaps": [
        ("open",   1,  5, MORNING,    trading_main.morning_run),
        ("close", -5,  4, FLATTEN,    trading_main.flatten_run),
        ("close",  5, 10, END_OF_DAY, trading_main.eod_run),
    ],
    # The trend is checked daily, not monthly, so a day when the computer was off
    # is caught up on the next one. The answer only changes once a month.
    "slow_trend": [
        ("close", -10, 8, TREND_CHECK, trading_main.trend_run),
        ("close",  5, 10, END_OF_DAY,  trading_main.eod_run),
    ],
}
_SCHEDULE = _SCHEDULES[STRATEGY]


def _now_et() -> datetime:
    return datetime.now(_ET)


def _now_uk() -> datetime:
    return datetime.now(_UK)


def _fmt_time() -> str:
    et = _now_et()
    uk = _now_uk()
    return f"{et.strftime('%H:%M ET')}  /  {uk.strftime('%H:%M %Z')}"


def _market_hours(day: date) -> tuple[datetime, datetime] | None:
    """Return the market's (open, close) in ET, or None if it is shut all day."""
    if day.weekday() >= 5:
        return None
    # Alpaca's calendar lists trading days only, so a holiday is simply missing.
    days = get_trading_client().get_calendar(GetCalendarRequest(start=day, end=day))
    for d in days:
        if d.date == day:
            return d.open.replace(tzinfo=_ET), d.close.replace(tzinfo=_ET)
    return None


def _stages(hours: tuple[datetime, datetime]) -> list[tuple[datetime, datetime, str, callable]]:
    """Turn market hours into (start, end of window, label, function) for each stage."""
    base = dict(zip(("open", "close"), hours))
    stages = []
    for anchor, offset, window, label, fn in _SCHEDULE:
        start = base[anchor] + timedelta(minutes=offset)
        stages.append((start, start + timedelta(minutes=window), label, fn))
    return stages


class DailySchedule:
    """Looks up each day's market hours once and fires each stage once."""

    def __init__(self):
        self.fired: set[tuple[date, str]] = set()
        self.known_hours: dict[date, tuple[datetime, datetime] | None] = {}
        self.warned: set[date] = set()

    def stages_for(self, day: date) -> list[tuple[datetime, datetime, str, callable]]:
        if day not in self.known_hours:
            try:
                self.known_hours[day] = _market_hours(day)
            except Exception as exc:
                # Don't open trades without knowing the market is open, but still
                # close any at the usual time. The lookup is retried every check.
                if day not in self.warned:
                    self.warned.add(day)
                    print(f"[Scheduler] Can't get market hours, so no new trades until I can: {exc}")
                usual = (datetime(day.year, day.month, day.day, 9, 30, tzinfo=_ET),
                         datetime(day.year, day.month, day.day, 16, 0, tzinfo=_ET))
                return [s for s in _stages(usual) if s[2] not in (MORNING, TREND_CHECK)]
            if self.known_hours[day] is None:
                print(f"[Scheduler] US market is closed on {day:%A %d %b %Y}. Nothing to run.")
        hours = self.known_hours[day]
        return _stages(hours) if hours else []

    def run_due(self, now: datetime) -> None:
        """Run any stage whose time window includes `now` and hasn't run yet."""
        today = now.date()
        for start, end, label, fn in self.stages_for(today):
            if start <= now < end and (today, label) not in self.fired:
                self.fired.add((today, label))
                print(f"\n{'='*60}")
                print(f"  {_fmt_time()}  —  {label}")
                print(f"{'='*60}")
                try:
                    fn()
                except Exception as exc:
                    print(f"[Scheduler] ERROR in {label}: {exc}")


class HideKeys:
    """Passes printed text on with any key blanked out, because it may go to a log file."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text: str) -> int:
        self.stream.write(hide_keys(text))
        return len(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def hide_keys(text: str) -> str:
    for key in (API_KEY, SECRET_KEY, OPENAI_KEY):
        if key:
            text = text.replace(key, "[hidden]")
    return text


def main() -> None:
    sys.stdout, sys.stderr = HideKeys(sys.stdout), HideKeys(sys.stderr)
    lock = run_state.claim()
    if lock is None:
        sys.exit("[Scheduler] Already running, so this second one has closed. Only one can run at a time.")
    with lock:
        _run()


def _run() -> None:
    run_id, started = uuid.uuid4().hex, _now_et().isoformat()
    run_state.write_status(run_id, started, started)
    et = _now_et()
    uk = _now_uk()
    print("=" * 60)
    print("  TRADING SYSTEM SCHEDULER")
    print("=" * 60)
    print(f"  Started:     {et.strftime('%A %d %b %Y')}")
    print(f"  Current ET:  {et.strftime('%H:%M')}")
    print(f"  Current UK:  {uk.strftime('%H:%M %Z')}")
    print()

    schedule = DailySchedule()
    stages = schedule.stages_for(et.date())
    if stages:
        print("  Today's schedule:")
        for start, _, label, _ in stages:
            print(f"    {start:%H:%M} ET  ({start.astimezone(_UK):%H:%M %Z})  —  {label}")
    print()
    print("  To stop: the Stop button on the control screen, or Ctrl+C here.\n")

    while True:
        schedule.run_due(_now_et())
        run_state.write_status(run_id, started, _now_et().isoformat())
        for _ in range(30):
            if run_state.stop_asked(run_id):
                print(f"[Scheduler] Stopped from the control screen at {_fmt_time()}.")
                return
            time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n[Scheduler] Stopped at {_fmt_time()}.")
