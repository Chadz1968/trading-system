"""
Slow Trend Agent: holds SPY while it is above its 10-month average, else cash.

The rule matches SLOW-TREND-RULES.md. At the end of each month, compare SPY's
price with the average of its last 10 month-end prices, including that one.
Above: hold SPY. Not above: hold cash. Trade near the close of the next day.

run() can safely be called every day, or several times a day. It works out what
the account should hold, looks at what it does hold, and only trades if they
differ. close_day() records prices and results after the market closes.
"""

import calendar
import math
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestTradeRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.enums import OrderSide, OrderStatus, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest

import reflector_agent
import risk_agent
from config import API_KEY, SECRET_KEY, TREND_MAX_DRAWDOWN, TREND_MONTHS, TREND_SYMBOL, get_trading_client

_ET = ZoneInfo("America/New_York")
SPEND = 0.98   # keep 2% back, so a small price rise can't make the order too big
# Orders that ended without buying or selling anything
_DEAD = {OrderStatus.CANCELED, OrderStatus.EXPIRED, OrderStatus.REJECTED}


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------

def decide(closes: dict[date, float], today: date, months: int = TREND_MONTHS) -> dict:
    """
    Decide whether to hold, from daily closing prices that include dividends.

    Only uses months that have finished. Raises an error if any month is missing,
    because a wrong average could trigger a wrong trade.
    """
    ends: dict[tuple[int, int], date] = {}
    for day in sorted(closes):
        if (day.year, day.month) < (today.year, today.month):
            ends[(day.year, day.month)] = day

    wanted, year, month = [], today.year, today.month
    for _ in range(months):
        year, month = (year, month - 1) if month > 1 else (year - 1, 12)
        wanted.append((year, month))
    for key in wanted:
        last_day = calendar.monthrange(*key)[1]
        # The last trading day is never more than a few days before the month ends.
        if key not in ends or last_day - ends[key].day > 5:
            raise ValueError(f"Prices for the end of {key[0]}-{key[1]:02d} are missing")

    prices = [closes[ends[key]] for key in wanted]
    average = sum(prices) / months
    return {"hold": prices[0] > average, "price": prices[0], "average": average, "month_end": ends[wanted[0]]}


def _get_closes(today: date) -> dict[date, float]:
    client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
    request = StockBarsRequest(
        symbol_or_symbols=TREND_SYMBOL,
        timeframe=TimeFrame.Day,
        start=today - timedelta(days=31 * (TREND_MONTHS + 2)),
        end=today,                   # midnight UTC, so finished days only
        adjustment=Adjustment.ALL,   # include dividends, as in the test
    )
    bars = client.get_stock_bars(request).data.get(TREND_SYMBOL, [])
    return {b.timestamp.astimezone(_ET).date(): b.close for b in bars}


def _latest_price() -> float:
    client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
    # IEX, because Alpaca's free plan refuses all-exchange prices this recent.
    request = StockLatestTradeRequest(symbol_or_symbols=TREND_SYMBOL, feed=DataFeed.IEX)
    return float(client.get_stock_latest_trade(request)[TREND_SYMBOL].price)


# ---------------------------------------------------------------------------
# Trading
# ---------------------------------------------------------------------------

def _loss_limit_hit(account: dict) -> bool:
    """True if the account is too far below its highest value."""
    peak = risk_agent._update_peak(account)
    drawdown = (peak - account["equity"]) / peak if peak > 0 else 0
    print(f"[Trend] Account ${account['equity']:,.2f}, {drawdown:.1%} below its highest value "
          f"(limit {TREND_MAX_DRAWDOWN:.0%})")
    return drawdown >= TREND_MAX_DRAWDOWN


def _held_shares(client) -> float:
    """Shares of SPY held now. Also points out anything else in the account."""
    held = 0.0
    for p in client.get_all_positions():
        if p.symbol == TREND_SYMBOL:
            held = float(p.qty)
        else:
            print(f"[Trend] Note: the account also holds {p.symbol}. Slow trend leaves it alone.")
    return held


def run() -> str:
    """Make the account match the trend. Returns what was done, in one word."""
    client = get_trading_client()
    if not client.get_clock().is_open:
        print("[Trend] The market is closed, so nothing was traded. Run this while it is open.")
        return "closed"

    pending = client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[TREND_SYMBOL]))
    if pending:
        print(f"[Trend] An earlier {TREND_SYMBOL} order is still waiting, so nothing new was sent.")
        return "waiting"

    held = _held_shares(client)
    if held < 0:
        print(f"[Trend] The account is betting on {TREND_SYMBOL} falling, which slow trend never does. "
              "Close that position by hand first.")
        return "blocked"

    # Without a working loss limit, selling is still allowed but buying is not.
    account = risk_agent._get_account(client)
    try:
        limit_hit, limit_known = _loss_limit_hit(account), True
    except RuntimeError as e:
        print(f"[Trend] {e}")
        limit_hit, limit_known = False, False

    if limit_hit:
        print("[Trend] LOSS LIMIT reached. Selling anything held and not buying again. To resume, "
              f"review the losses, then delete {risk_agent.PEAK_FILE.name}.")
        if held:
            return _sell(client, "limit")
        return "stopped"

    today = datetime.now(_ET).date()
    signal = decide(_get_closes(today), today)
    print(f"[Trend] {TREND_SYMBOL} ended {signal['month_end']:%B %Y} at {signal['price']:.2f}. "
          f"Its {TREND_MONTHS}-month average is {signal['average']:.2f}.")
    print(f"[Trend] The rule says: {'hold ' + TREND_SYMBOL if signal['hold'] else 'hold cash'}.")

    if signal["hold"] and not held:
        if not limit_known:
            print("[Trend] Not buying, because the loss limit can't be checked.")
            return "blocked"
        return _buy(client, account["equity"], signal)
    if not signal["hold"] and held:
        return _sell(client, "trend")
    print("[Trend] The account already matches. Nothing to do.")
    return "unchanged"


def _buy(client, equity: float, signal: dict) -> str:
    # Never more than the cash in the account, so nothing is ever borrowed.
    money = min(equity, float(client.get_account().cash)) * SPEND
    price = _latest_price()
    shares = math.floor(money / price)
    if shares < 1:
        print(f"[Trend] Not enough cash to buy one share of {TREND_SYMBOL}.")
        return "blocked"
    order = client.submit_order(MarketOrderRequest(
        symbol=TREND_SYMBOL, qty=shares, side=OrderSide.BUY, time_in_force=TimeInForce.DAY))
    log = reflector_agent._load_json(reflector_agent.TRADE_LOG)
    log.append({
        "date": str(datetime.now(_ET).date()),
        "timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "strategy": "slow_trend",
        "symbol": TREND_SYMBOL,
        "side": "buy",
        "shares": shares,
        "entry_price": price,   # replaced by the real price in close_day()
        "account_value": equity,   # before buying, so results can be compared with just holding
        "trend_price": round(signal["price"], 2),
        "trend_average": round(signal["average"], 2),
        "order_id": str(order.id),
        "exit_price": None,
        "exit_reason": None,
        "pnl": None,
        "outcome": "open",
    })
    reflector_agent._save_json(reflector_agent.TRADE_LOG, log)
    print(f"[Trend] Sent an order to buy {shares} {TREND_SYMBOL} at about ${price:,.2f}.")
    return "bought"


def _sell(client, reason: str) -> str:
    order = client.close_position(TREND_SYMBOL)
    log = reflector_agent._load_json(reflector_agent.TRADE_LOG)
    for entry in _open_trades(log):
        entry["exit_order_id"], entry["planned_exit"] = str(order.id), reason
    reflector_agent._save_json(reflector_agent.TRADE_LOG, log)
    print(f"[Trend] Sent an order to sell all {TREND_SYMBOL}.")
    return "sold"


# ---------------------------------------------------------------------------
# End of day
# ---------------------------------------------------------------------------

def _open_trades(log: list[dict]) -> list[dict]:
    return [t for t in log if t.get("strategy") == "slow_trend" and t["outcome"] == "open"]


def _record_fills(client, log: list[dict]) -> None:
    """Replace estimates with the real prices Alpaca reports."""
    for entry in _open_trades(log):
        bought = client.get_order_by_id(entry["order_id"])
        if bought.filled_avg_price and float(bought.filled_qty or 0):
            entry["entry_price"] = float(bought.filled_avg_price)
            entry["shares"] = float(bought.filled_qty)
            if entry["shares"].is_integer():
                entry["shares"] = int(entry["shares"])
        elif bought.status in _DEAD:
            print(f"[Trend] The order from {entry['date']} never went through, so it was removed from the log.")
            log.remove(entry)
            continue

        exit_id, reason = entry.get("exit_order_id"), entry.get("planned_exit")
        sold = client.get_order_by_id(exit_id) if exit_id else None
        if sold is not None and sold.status in _DEAD:
            entry.pop("exit_order_id"), entry.pop("planned_exit")   # will be tried again
            sold = None
        if sold is None:
            sold, reason = _sold_by_hand(client, entry), "manual"
        if sold is not None and sold.status == OrderStatus.FILLED:
            price = float(sold.filled_avg_price)
            entry.update(
                exit_price=price, exit_reason=reason,
                exit_date=str(sold.filled_at.astimezone(_ET).date()),
                pnl=round((price - entry["entry_price"]) * entry["shares"], 2),
            )
            entry["outcome"] = "win" if entry["pnl"] > 0 else "loss"
            entry.pop("open_pnl", None)


def _sold_by_hand(client, entry: dict):
    """Find a sale this agent didn't make, such as --flatten or the Alpaca website."""
    if any(p.symbol == TREND_SYMBOL for p in client.get_all_positions()):
        return None
    bought_at = datetime.fromisoformat(entry["timestamp"]).replace(tzinfo=timezone.utc)
    orders = client.get_orders(filter=GetOrdersRequest(
        status=QueryOrderStatus.CLOSED, symbols=[TREND_SYMBOL], side=OrderSide.SELL, after=bought_at, limit=500))
    return next((o for o in orders if o.status == OrderStatus.FILLED), None)


def close_day() -> dict:
    """Record real prices and results, and save a short summary. Uses no AI."""
    client = get_trading_client()

    # Finish recording any gap trades left over from before the switch.
    leftovers = [t for t in reflector_agent._load_json(reflector_agent.TRADE_LOG)
                 if t["outcome"] == "open" and t.get("strategy") != "slow_trend"]
    if leftovers:
        for order_id, (price, reason) in reflector_agent._fetch_exit_fills(client, leftovers).items():
            reflector_agent.update_exit(order_id, price, reason)

    log = reflector_agent._load_json(reflector_agent.TRADE_LOG)
    _record_fills(client, log)

    today = str(datetime.now(_ET).date())
    position = next((p for p in client.get_all_positions() if p.symbol == TREND_SYMBOL), None)
    if position is None:
        note = "Holding cash."
    else:
        note = f"Holding {float(position.qty):g} {TREND_SYMBOL}."
        for entry in _open_trades(log):
            entry["open_pnl"] = round(
                (float(position.current_price) - entry["entry_price"]) * entry["shares"], 2)
            sign = "up" if entry["open_pnl"] >= 0 else "down"
            note = f"Holding {entry['shares']:g} {TREND_SYMBOL}, {sign} ${abs(entry['open_pnl']):,.2f} since buying."
    closed = [t for t in log if t.get("strategy") == "slow_trend" and t.get("exit_date") == today]
    for t in closed:
        note += f" Sold {t['shares']:g} {TREND_SYMBOL} today for a result of ${t['pnl']:,.2f}."
    reflector_agent._save_json(reflector_agent.TRADE_LOG, log)

    wins = sum(t["outcome"] == "win" for t in closed)
    summary = {
        "date": today,
        "total_trades": len(closed),
        "wins": wins,
        "losses": len(closed) - wins,
        "win_rate": round(wins / len(closed), 2) if closed else 0,
        "total_pnl": round(sum(t["pnl"] for t in closed), 2),
        "insights": note + " The trend is judged again after the month ends.",
    }
    summaries = [s for s in reflector_agent._load_json(reflector_agent.SUMMARY_LOG) if s.get("date") != today]
    reflector_agent._save_json(reflector_agent.SUMMARY_LOG, summaries + [summary])
    return summary
