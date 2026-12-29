# Holding gaps for days: the results

Run on 29 December 2026 with the rules and pass mark in `GAP-HOLD-RULES.md`, which were saved to GitHub before the test was run. Prices are Yahoo Finance's daily prices for the 503 shares in the S&P 500 list on Wikipedia that day.

## Verdict

**It failed all four checks.** Holding for five days instead of one does not rescue the strategy of following gaps. $1 became $0.84 over eleven years, while the same dollar in the S&P 500 fund became $4.38.

## January 2016 to December 2026

| | Trades | Average trade before costs | Average trade after costs |
|---|---|---|---|
| **Hold 5 days, gaps of 4% or more** | **3,047** | **+0.08%** | **-0.12%** |
| Hold 2 days, 4% gaps | 3,047 | -0.12% | -0.32% |
| Hold 3 days, 4% gaps | 3,047 | 0.00% | -0.20% |
| Hold 5 days, 3% gaps | 4,198 | -0.06% | -0.26% |
| Hold 5 days, 6% gaps | 1,744 | -0.08% | -0.28% |

| | Return a year | $1 became | Worst fall |
|---|---|---|---|
| Following gaps for 5 days | -1.5% | $0.84 | 24.8% |
| Hold SPY | 14.4% | $4.38 | 33.7% |

| Check | Result |
|---|---|
| Average trade makes money, plausible range all above zero | **Fail:** average -0.12%, range -0.45% to +0.20% |
| Average trade makes money in both halves | **Fail:** +0.08% before July 2021, -0.25% since |
| Three of four nearby settings make money | **Fail:** none did |
| Worth doing instead of holding SPY | **Fail** |

## What it means

- **There is no clear signal, even before costs.** The average trade gained 0.08% before costs, and the plausible range (-0.25% to +0.40%) includes zero. That is what guessing would look like.
- **Bets on a rise and bets on a fall both lost** after costs.
- **The losses look smaller than in the old tests mainly because the bets were smaller:** 4% of the account per trade here, against about 50% there.
- **This is a second warning about the app's current strategy.** The app follows the same kind of gaps, but sells the same day. Neither version has shown a profit in any test here.

## Limits

- Companies that have left the S&P 500 are missing. This could push the result either way.
- Real opening prices after a big gap are often worse than the recorded ones, and fees for betting on a fall are not counted. Both would make the result worse.
- The app's use of news and its smallest gap of 2% were not tested.

## How it was checked

- The main figures were recalculated with a second, separately written program, and they matched.
- The gaps found were compared with the old saved 2023-2025 test, which used Alpaca's prices. 1,133 of its 1,220 trades were also found here. Of the 87 that were not, 48 were in companies no longer in the index list.

## Run it yourself

With your Alpaca keys set up, this downloads prices from 2016 onwards and runs the test. It places no orders. It makes about 1,000 downloads, so expect it to take a while. The Alpaca download has not been tried yet, and it needs one extra package: `pip install lxml`.

```
python gap_hold_test.py
```
