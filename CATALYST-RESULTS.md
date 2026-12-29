# Company results with a trailing stop: the results

Run on 29 December 2026 with the rules and pass mark in `CATALYST-RULES.md`, which were saved to GitHub before the test was run.

## Verdict

**It failed all four checks in the first test, 2010 to 2018.** Buying after strong results was no better than owning the average company in the test, and the trailing stop lowered the profit without making the worst fall much smaller. The app should not switch to this strategy.

As the rules require, the final check on 2019 to 2025 was **not run**. Those years stay unused by this strategy.

## The whole account

| 2010 to 2018 | Return a year | $1 became | Worst fall |
|---|---|---|---|
| **Buy after strong results, 10% trailing stop** | **8.9%** | **$2.15** | **21.4%** |
| Same buying rule, no stop, sell on day 60 | 15.3% | $3.59 | 23.7% |
| Hold SPY, the S&P 500 fund | 11.4% | $2.64 | 19.3% |

**The 15.3% without a stop is not a hidden success.** The test only includes companies that are in the S&P 500 today, so it is tilted towards winners. Simply spreading money evenly across that same list made about 14.9% a year, before costs.

## The average trade

"Lead" is the profit after costs compared with the average company in the test over the same days. A useful signal needs a lead that is clearly above zero.

| | Trades | Profit after costs | Lead | Winners | Stopped out |
|---|---|---|---|---|---|
| **5-point reaction, 10% stop** | **1,132** | **+1.94%** | **-0.14%** | **51%** | **55%** |
| Same purchases, no stop | 1,132 | +4.03% | +0.33% | 67% | none |
| 5-point reaction, 7% stop | 1,132 | +1.35% | -0.15% | 46% | 78% |
| 5-point reaction, 15% stop | 1,132 | +2.98% | +0.04% | 61% | 27% |
| 3-point reaction, 10% stop | 1,923 | +1.83% | -0.27% | 53% | 51% |
| 8-point reaction, 10% stop | 428 | +2.23% | +0.10% | 52% | 60% |

| Check | Result |
|---|---|
| Average trade beats the average company, plausible range all above zero | **Fail:** -0.14%, range -0.67% to +0.40% |
| Average trade beats the average company in both halves | **Fail:** -0.15% and -0.13% |
| Three of four nearby settings beat the average company | **Fail:** two did, by 0.10 points or less |
| Worth doing instead of holding SPY | **Fail:** lower return and a bigger worst fall |

## What it means

- **The signal did not help.** By the time the results and the reaction are public, large companies' prices seem to have adjusted already. This agrees with the published research. Without a stop the lead was +0.33%, but its plausible range (-0.31% to +0.99%) includes zero.
- **The trailing stop limited single losses but cost more than it saved.** It cut the worst trade from -46% to -16%. It also sold 55% of trades early, many of which would have recovered, and winners fell from 67% to 51%.
- **Tighter was worse.** Of the three stops tested, profit per trade was lowest with the tightest (7%) and highest with the loosest (15%).

## Limits

- Companies that have left the S&P 500 are missing, and about 40 current ones have no results dates in the free list.
- The list gives the day of the results, not the hour, so buying waits until both possible reaction days are over. This test says nothing about buying within minutes of the news.
- The share price reaction stood in for "strong results". Forecasts, news articles and smaller companies were not tested.

## How it was checked

A second, separately written program found the same 1,132 trades and the same average profit and lead, with and without the stop. The automated checks in `tests/test_catalyst.py` cover the buying day, the stop, overnight jumps, dividends and costs.

## Run it yourself

This places no orders and needs no keys. The prices come from Yahoo Finance and the results dates from the free `stocks-earnings-dates` package, which collects them from SEC notices.

```
pip install pandas lxml requests
pip download stocks-earnings-dates==0.1.9 --no-deps -d catalyst-data
python catalyst_test.py --download
python catalyst_test.py
```
