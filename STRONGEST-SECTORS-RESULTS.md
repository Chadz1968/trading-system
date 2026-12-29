# Strongest sectors test: the results

Run on 29 December 2026 with the rules and pass mark in `STRONGEST-SECTORS-RULES.md`, which were saved to GitHub before the test was run. Prices are Yahoo Finance's daily prices including dividends.

## Verdict

**It failed.** Over 26 years it earned about the same as simply holding the S&P 500 fund, for a lot more trading. Picking the strongest sectors also did worse than holding all nine equally, so the picking itself added nothing.

## April 2000 to December 2026 (the period that decides the verdict)

| | Return a year | $1 became | Worst fall |
|---|---|---|---|
| Hold SPY | 7.99% | $7.81 | 55.2% |
| **Top 3 sectors, ranked over 12 months** | **8.04%** | **$7.91** | **46.1%** |
| Top 3, 9 months | 8.4% | $8.56 | 46.7% |
| Top 3, 15 months | 7.6% | $7.02 | 49.0% |
| Top 2, 12 months | 8.2% | $8.15 | 47.7% |
| Top 4, 12 months | 8.9% | $9.84 | 47.0% |
| All nine sectors equally | 8.9% | $9.75 | 53.3% |

| Check | Result |
|---|---|
| At least 1 point a year better than SPY | **Fail:** 0.05 points better |
| Worst fall no bigger than SPY's | Pass |
| At least as good as SPY in both halves | **Fail:** see below |
| Three of four nearby settings beat SPY | Pass: exactly three |

All four checks were needed.

| Half | Sectors | SPY |
|---|---|---|
| April 2000 to August 2013 | 4.0% a year | 2.7% a year |
| August 2013 to December 2026 | 12.2% a year | 13.6% a year |

Costs are not the main reason. The strategy bought and sold about 5.5 times the account's value each year, which cost roughly half a point a year. Without any costs it would still have missed the 1-point mark.

## January 2016 to December 2026 (shown for information)

Sectors returned 13.4% a year against 14.4% for SPY, with a worst fall of 30% against 34%. All four nearby settings also returned less than SPY.

## Limits

- This is one set of rules on one set of funds. It does not prove that every sector strategy fails.
- The top-four setting looks better, but it only matched holding all nine equally. Switching to it now would be choosing a winner after seeing the answer.
- Taxes are not included, and frequent trading usually makes them worse.
- The main figures were recalculated with a second, separately written program, and they matched.

## Run it yourself

With your Alpaca keys set up, this downloads prices from 2016 onwards and runs the test. It places no orders.

```
python strongest_sectors_test.py
```

The figures will differ from those above, because Alpaca's history starts in 2016.
