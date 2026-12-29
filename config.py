import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")
OPENAI_KEY = os.getenv("OPENAI_API_KEY")

# "paper" only — live mode is not supported yet. Change here when ready.
TRADING_MODE = "paper"

# Which strategy the app trades:
#   "slow_trend" - hold SPY while it is above its 10-month average, else cash
#   "gaps"       - follow large opening gaps and sell the same day
STRATEGY = "slow_trend"

# Slow trend settings. The rule and its test are in SLOW-TREND-RULES.md.
TREND_SYMBOL = "SPY"         # a fund that tracks the S&P 500
TREND_MONTHS = 10            # compare the price with this many month-end prices
TREND_MAX_DRAWDOWN = 0.30    # sell and stop 30% below the account's highest value

# Gap settings. Only used when STRATEGY is "gaps".
GAP_THRESHOLD = 0.02        # 2% minimum gap to qualify
MAX_TRADES_PER_DAY = 5      # filter agent cap
RISK_PER_TRADE = 0.01       # 1% of account per trade
MAX_DRAWDOWN = 0.05         # stop trading 5% below the account's highest value


def get_trading_client():
    from alpaca.trading.client import TradingClient
    return TradingClient(API_KEY, SECRET_KEY, paper=(TRADING_MODE == "paper"))
