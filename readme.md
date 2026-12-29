# Multi-Agent S&P 500 Day Trading System

## Project Goal
Build a self-improving, modular multi-agent system for S&P 500 day trading using a Gap & Momentum strategy, running on Alpaca Paper Trading.

---

## Strategy

The app trades **one** strategy, chosen by `STRATEGY` in `config.py`.

### Slow trend (on now)
- **The rule:** once a month, hold SPY (a fund that tracks the S&P 500) if it ended the month above its 10-month average. Otherwise hold cash.
- **How often it trades:** about once or twice a year. It never bets on a fall and never borrows.
- **Loss limit:** if the account falls 30% below its highest value, the app sells and stops buying. To resume, review the losses, then delete `peak_equity.json`.
- **What to expect:** in past prices it had smaller falls than holding SPY, but it also made less money. See `SLOW-TREND-RESULTS.md`.
- **Running it:** press Start on the control screen, or leave `python scheduler.py` running, or run `python main.py` yourself while the US market is open on the first trading day of each month, then `python main.py --eod` after it closes. Running it more often is safe: it only trades when the account doesn't match the rule.
- It does not use OpenAI.

### Gaps (off)
Switched off after losing money in the saved tests. See `FINDINGS-CORRECTED.md` and `GAP-HOLD-RESULTS.md`. To turn it back on, set `STRATEGY = "gaps"`. If the app is holding SPY, sell it first with `python main.py --flatten --force`. The pipeline described below is for this strategy.
- **Market:** S&P 500 Equities
- **Edge:** Gap & Momentum — trade stocks with significant overnight gaps backed by news catalysts and volume confirmation
- **Risk Parameters:**
  - Max account drawdown: 5% below its highest value (hard stop — no new trades until reset)
  - Risk per trade: 1% of account equity
  - Max trades per day: 5

---

## Tech Stack
| Tool | Purpose |
|---|---|
| Python 3.14 | Core runtime |
| alpaca-py | Paper trading API + market data |
| OpenAI API (gpt-4o-mini) | LLM catalyst analysis + post-mortems |
| pandas | Data handling |
| python-dotenv | Secret management |
| VS Code | IDE |

---

## Project Structure
```
trading-system/
├── .env                    ← your secrets (never committed)
├── .env.example            ← template
├── .gitignore
├── config.py               ← loads env vars + global constants
├── requirements.txt
├── slow_trend_agent.py     ← the slow trend strategy
├── finder_agent.py         ← scans S&P 500 for gap candidates
├── filter_agent.py         ← validates technicals, enforces trade cap
├── risk_agent.py           ← sizes positions, enforces drawdown stop
├── reflector_agent.py      ← logs trades, runs LLM post-mortems
├── Open control screen.bat ← double-click to open the control screen
├── control_screen.py       ← runs the control screen
├── control_screen.html     ← layout of the control screen
├── scheduler.py            ← runs each stage at the right time
├── run_state.py            ← lets the screen and scheduler find each other
├── dashboard.py            ← builds the results page (dashboard.html)
├── dashboard_template.html ← layout of the results page
├── main.py                 ← orchestrates the full pipeline
├── trade_log.json          ← created at runtime
└── daily_summaries.json    ← created at runtime
```

---

## Control screen

On Windows, double-click **Open control screen.bat**. On other computers, run `python control_screen.py`. A page opens in your browser where you can:

- **Start and stop the app.** It keeps running if you close the page or its window. It stops when you press Stop or the computer shuts down, so press Start again after a restart. The computer must be on and awake at the time of the daily check.
- **See** the account value, what it holds, the trend signal, how close the loss limit is, and what it would do at its next check.
- **Compare** the account with putting the same money into SPY at the app's first buy and leaving it there. Dividends are left out of both, because Alpaca's paper accounts don't pay them.
- **Open your trades and results,** always up to date.

Good to know:
- **Stopping doesn't sell anything.** What the app holds stays in the account, and the loss limit isn't checked until you start it again.
- Only one copy of the app can run, whether you start it here or with `python scheduler.py`.
- The page works only on this computer, never shows your keys, and only starts the app with paper money.
- The app's notes are kept in `scheduler.log`.

---

## Agent Pipeline (gaps strategy)

```
Finder → Filter → Risk → Place Orders → Reflector Log
                                              ↓
                                     End-of-Day Post-Mortem (LLM)
```

### Finder Agent (`finder_agent.py`)
- Fetches live S&P 500 ticker list from Wikipedia
- Pulls daily bars from Alpaca in batches of 100
- Flags stocks with `abs(gap%) >= 2%` vs previous close
- Calls `gpt-4o-mini` to hypothesize news catalysts and rate each setup

### Filter Agent (`filter_agent.py`)
- Rejects if yesterday's volume < 1.5x the 20-day average before it
- Rejects longs with RSI > 80 or shorts with RSI < 20
- Stops passing new candidates once `MAX_TRADES_PER_DAY` is reached, counting trades already sent to Alpaca today

### Risk Agent (`risk_agent.py`)
- Checks account equity and triggers a **hard stop** if it is 5% or more below its highest value
- Keeps that highest value in `peak_equity.json`, starting from the first run. To resume after a hard stop, review the losses, then delete the file
- Sizes each position: `shares = floor((equity × 1%) / (entry × 2%))`
- Sets stop price 2% from entry
- Submits market orders via Alpaca paper trading

### Reflector Agent (`reflector_agent.py`)
- Logs every trade immediately after submission with full agent reasoning
- At end of day, reconciles fills from Alpaca and calculates P&L
- Runs an LLM post-mortem and appends insights to `daily_summaries.json`

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure secrets
```bash
cp .env.example .env
# Edit .env and add your keys
```

```
ALPACA_API_KEY=...
ALPACA_SECRET_KEY=...
OPENAI_API_KEY=...
```

### 3. Run
```bash
# Slow trend: check the trend and trade if needed. Gaps: morning scan and trades
python main.py

# End of day: record results (gaps also gets an AI review)
python main.py --eod

# Or run every stage automatically on US market days
python scheduler.py

# Check the code with made-up data (needs: pip install pytest)
python -m pytest tests

# See your trades, profit or loss, and daily reviews in your browser
python dashboard.py
```

The results page only reads the saved files. It needs no keys and never contacts Alpaca. Until there are real trades it opens on example data, marked in yellow.

---

## Project Rules
1. **Security first** — all secrets via `.env` through `config.py`. Never hardcode keys.
2. **Modularity** — each agent is a standalone script; debug them independently.
3. **Feedback loop** — every trade is logged with the agent's reasoning at entry time.
4. **No live trading** — Alpaca paper trading only until the system proves consistent.

---

## Completed Milestones
- [x] Project structure, `.env` security, `.gitignore`
- [x] `config.py` with all global constants
- [x] Finder Agent — gap scan + LLM catalyst analysis
- [x] Filter Agent — volume ratio, RSI validation, trade cap
- [x] Risk Agent — position sizing, drawdown hard stop, order submission
- [x] Reflector Agent — trade logging, P&L reconciliation, LLM post-mortem
- [x] `main.py` orchestrator with `--eod` flag

## Next Steps
- [ ] Backtest gap-and-momentum signals on historical data
- [ ] Add bracket orders (take-profit target at 2:1 R/R)
- [ ] Feed prior day's Reflector insights into the Finder prompt
- [x] Results page (`dashboard.py`)
- [x] Control screen (`control_screen.py`)
- [ ] Daily email summary
