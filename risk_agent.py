"""
Risk Agent: Enforces position sizing (1% account risk per trade) and
the 5% total account drawdown hard stop.

For each approved candidate it:
  1. Pulls current account equity from Alpaca
  2. Stops if equity is MAX_DRAWDOWN or more below its highest recorded value
  3. Calculates share quantity using a fixed-stop model:
       stop_distance = today_open * STOP_PCT  (default 2% below open for longs)
       shares = floor((equity * RISK_PER_TRADE) / stop_distance)
  4. Returns a trade order dict ready for execution, or rejects if risk rules fail.
"""

import json
import math
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest, StopLossRequest, TakeProfitRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, OrderClass, QueryOrderStatus, TimeInForce

from config import get_trading_client, RISK_PER_TRADE, MAX_DRAWDOWN

STOP_PCT    = 0.02  # stop placed 2% from entry
TARGET_MULT = 2.0   # take-profit at 2:1 reward-to-risk (4% from entry)

# Remembers the account's highest value between runs. Delete this file to start
# measuring again from today's value, for example after a loss-limit stop.
PEAK_FILE = Path(__file__).resolve().parent / "peak_equity.json"

_ET = ZoneInfo("America/New_York")


def symbols_traded_today() -> list[str]:
    """
    Return the symbol of every trade this app has sent to Alpaca today (ET).

    Asks Alpaca rather than trade_log.json, so the count is right even if a
    trade was sent but not logged. Only bracket orders count: every entry is
    one, and the orders that close positions are not.
    """
    midnight = datetime.now(_ET).replace(hour=0, minute=0, second=0, microsecond=0)
    orders = get_trading_client().get_orders(
        filter=GetOrdersRequest(
            status=QueryOrderStatus.ALL,
            after=midnight,
            limit=500,
            nested=True,   # exit legs sit inside their entry, so aren't counted twice
        )
    )
    return [o.symbol for o in orders if o.order_class == OrderClass.BRACKET]


def _get_account(client: TradingClient) -> dict:
    account = client.get_account()
    return {
        "equity": float(account.equity),
        "last_equity": float(account.last_equity),
        "portfolio_value": float(account.portfolio_value),
    }


def _update_peak(account: dict) -> float:
    """
    Return the highest account value seen so far, saving it if it has risen.

    An unreadable file raises an error, which stops trading. Starting again from
    today's value instead would silently forget earlier losses.
    """
    saved = 0.0
    if PEAK_FILE.exists():
        try:
            saved = float(json.loads(PEAK_FILE.read_text())["peak_equity"])
        except (ValueError, KeyError, TypeError) as e:
            raise RuntimeError(
                f"Can't read {PEAK_FILE.name}, so the loss limit can't be checked. "
                "Delete the file to start measuring from today's account value."
            ) from e
    else:
        print("[Risk] No saved peak yet. Measuring the overall loss limit from now on.")

    peak = max(saved, account["equity"], account["last_equity"])
    if peak > saved:
        # Write to a spare file first, so a crash can't leave a half-written one.
        spare = PEAK_FILE.with_suffix(".tmp")
        spare.write_text(json.dumps({"peak_equity": peak}))
        os.replace(spare, PEAK_FILE)
    return peak


def _size_position(equity: float, entry_price: float, is_long: bool) -> tuple[int, float]:
    """
    Calculate share quantity and stop price.
    Dollar risk = equity * RISK_PER_TRADE
    Stop distance = entry_price * STOP_PCT
    Shares = floor(dollar_risk / stop_distance)
    """
    dollar_risk = equity * RISK_PER_TRADE
    stop_distance = entry_price * STOP_PCT
    shares = math.floor(dollar_risk / stop_distance)
    stop_price = round(entry_price * (1 - STOP_PCT) if is_long else entry_price * (1 + STOP_PCT), 2)
    return max(shares, 1), stop_price


def evaluate(candidates: list[dict]) -> list[dict]:
    """
    Evaluate each candidate against risk rules.

    Returns a list of approved trade dicts with order parameters attached.
    Stops ALL trading if drawdown limit is hit.
    """
    print("[Risk] Evaluating position sizes and drawdown...")

    client = get_trading_client()
    account = _get_account(client)
    equity = account["equity"]

    peak = _update_peak(account)
    drawdown = (peak - equity) / peak if peak > 0 else 0
    print(
        f"[Risk] Equity=${equity:,.2f} | {drawdown*100:.2f}% below peak of ${peak:,.2f} "
        f"(limit {MAX_DRAWDOWN*100:g}%)"
    )

    if drawdown >= MAX_DRAWDOWN:
        print(
            f"[Risk] HARD STOP — account is {drawdown*100:.2f}% below its peak. No new trades. "
            f"To resume, review the losses, then delete {PEAK_FILE.name}."
        )
        return []

    approved = []
    for stock in candidates:
        symbol = stock["symbol"]
        entry = stock["today_open"]
        is_long = stock["gap_pct"] > 0
        shares, stop_price = _size_position(equity, entry, is_long)

        trade = {
            **stock,
            "side": "buy" if is_long else "sell",
            "shares": shares,
            "entry_price": entry,
            "stop_price": stop_price,
            "dollar_risk": round(shares * abs(entry - stop_price), 2),
            "account_equity": equity,
        }
        approved.append(trade)
        print(
            f"[Risk]   {symbol:6s} {'LONG' if is_long else 'SHORT'} "
            f"{shares} shares @ ${entry} | stop ${stop_price} | risk ${trade['dollar_risk']}"
        )

    return approved


def place_order(trade: dict) -> dict:
    """
    Submit a bracket order to Alpaca paper trading.
    A bracket order submits the entry market order plus two exit legs in one
    request: a stop-loss leg and a take-profit limit leg.  Alpaca monitors both
    legs; whichever fills first cancels the other.

    Returns a minimal dict with order ID and calculated target price so the
    caller can persist them in the trade log.
    """
    client = get_trading_client()
    is_long = trade["side"] == "buy"
    side    = OrderSide.BUY if is_long else OrderSide.SELL
    entry   = trade["entry_price"]
    stop    = trade["stop_price"]   # pre-calculated by _size_position
    target  = round(
        entry * (1 + STOP_PCT * TARGET_MULT) if is_long else entry * (1 - STOP_PCT * TARGET_MULT),
        2,
    )

    order_request = MarketOrderRequest(
        symbol=trade["symbol"],
        qty=trade["shares"],
        side=side,
        time_in_force=TimeInForce.DAY,
        order_class=OrderClass.BRACKET,
        stop_loss=StopLossRequest(stop_price=stop),
        take_profit=TakeProfitRequest(limit_price=target),
    )
    order = client.submit_order(order_request)
    direction = "LONG" if is_long else "SHORT"
    print(
        f"[Risk] Bracket order {order.id} — {direction} {trade['shares']} {trade['symbol']} "
        f"| stop=${stop}  target=${target}"
    )
    return {"id": str(order.id), "target_price": target}
