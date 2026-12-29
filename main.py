"""
Main orchestrator. STRATEGY in config.py decides what it runs.

With "slow_trend":
  python main.py                   # check the trend, and buy or sell SPY if needed
  python main.py --eod             # record results (run after the market closes)
  python main.py --flatten --force # sell everything now

With "gaps", the full agent pipeline:
  Finder → Filter → Risk → (place orders) → Reflector log
  python main.py           # run morning scan + place trades
  python main.py --flatten # cancel open orders and close all positions (run ~15:55 ET)
  python main.py --eod     # run end-of-day reflector + post-mortem (run ~16:05 ET)
"""

import argparse
import sys

import finder_agent
import filter_agent
import risk_agent
import reflector_agent
import slow_trend_agent
from config import get_trading_client, MAX_TRADES_PER_DAY, STRATEGY


def trend_run():
    print("=" * 60)
    print("  TRADING SYSTEM — SLOW TREND CHECK")
    print("=" * 60)
    slow_trend_agent.run()


def morning_run():
    print("=" * 60)
    print("  TRADING SYSTEM — MORNING RUN")
    print("=" * 60)

    # Count trades already sent today, so a second run can't go past the daily cap
    try:
        already_traded = risk_agent.symbols_traded_today()
    except Exception as e:
        print(f"[Main] Could not check today's trades, so placing none: {e}")
        return
    if len(already_traded) >= MAX_TRADES_PER_DAY:
        print(f"[Main] Daily trade cap ({MAX_TRADES_PER_DAY}) already reached. Done.")
        return

    # 1. Find gap candidates, leaving out stocks already traded today
    candidates = [c for c in finder_agent.run() if c["symbol"] not in already_traded]
    if not candidates:
        print("\n[Main] No gap candidates found. Done.")
        return

    # 2. Filter by technical quality
    filtered = filter_agent.run(candidates, trades_today=len(already_traded))
    if not filtered:
        print("\n[Main] No candidates survived filtering. Done.")
        return

    # 3. Risk-size and drawdown check
    approved = risk_agent.evaluate(filtered)
    if not approved:
        print("\n[Main] No trades approved by risk agent. Done.")
        return

    # 4. Place orders and log each trade
    print(f"\n[Main] Placing {len(approved)} order(s)...")
    for trade in approved:
        try:
            order = risk_agent.place_order(trade)
            reflector_agent.log_trade(trade, order)
        except Exception as e:
            print(f"[Main] Failed to place order for {trade['symbol']}: {e}")

    print("\n[Main] Morning run complete.")


def flatten_run():
    """Sell everything. The gap strategy does this daily; slow trend never does."""
    print("=" * 60)
    print("  TRADING SYSTEM — FLATTEN POSITIONS")
    print("=" * 60)
    client = get_trading_client()
    try:
        # cancel_orders=True cancels the open bracket legs before closing
        responses = client.close_all_positions(cancel_orders=True)
        if responses:
            for r in responses:
                print(f"[Flatten] Closed {r.symbol} — status {r.status}")
        else:
            print("[Flatten] No open positions to close.")
    except Exception as e:
        print(f"[Flatten] Error: {e}")


def eod_run():
    print("=" * 60)
    print("  TRADING SYSTEM — END OF DAY")
    print("=" * 60)
    summary = (slow_trend_agent if STRATEGY == "slow_trend" else reflector_agent).close_day()
    print("\n--- Daily Summary ---")
    for k, v in summary.items():
        if k != "insights":
            print(f"  {k}: {v}")
    print("\n--- Insights ---")
    print(summary.get("insights", ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Agent Trading System")
    parser.add_argument("--flatten", action="store_true", help="Cancel open orders and close all positions (~15:55 ET)")
    parser.add_argument("--eod",     action="store_true", help="Run end-of-day reflector + post-mortem (~16:05 ET)")
    parser.add_argument("--force",   action="store_true", help="With --flatten: sell even though slow trend is meant to hold")
    args = parser.parse_args()

    if args.flatten and STRATEGY == "slow_trend" and not args.force:
        print("Slow trend holds for months, so it has no daily sell-everything step.")
        print("To sell everything anyway, run: python main.py --flatten --force")
    elif args.flatten:
        flatten_run()
    elif args.eod:
        eod_run()
    elif STRATEGY == "slow_trend":
        trend_run()
    else:
        morning_run()
