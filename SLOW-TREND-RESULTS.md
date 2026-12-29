# Slow trend test: the results

Run on 29 December 2026 with the rules and pass mark in `SLOW-TREND-RULES.md`, which were saved to GitHub before the test was run. Prices are Yahoo Finance's daily SPY prices including dividends.

## Verdict

**It passed, but only just, and it would have failed on the years since 2016.** It cut the largest losses about in half over 33 years. It made less money than simply holding the fund. It is a way to have a smoother ride, not a way to beat the market.

## January 1994 to December 2026 (the period that decides the verdict)

| | Return a year | $1 became | Worst fall | Trades |
|---|---|---|---|---|
| Hold SPY | 10.7% | $28.39 | 55.2% | 1 |
| **Slow trend, 10 months** | **8.9%** | **$16.75** | **27.9%** | **47** |
| 8 months | 9.4% | $19.50 | 27.9% | 50 |
| 9 months | 9.5% | $20.12 | 27.9% | 44 |
| 11 months | 9.1% | $17.54 | 27.9% | 43 |
| 12 months | 9.8% | $21.93 | 21.2% | 37 |

- **Pass:** the worst fall was about half the size. At least a quarter smaller was needed.
- **Pass, narrowly:** the return was 1.8 points a year lower. The limit was 2.0.
- **Pass:** all four nearby settings met both checks. Three were needed.

## January 2016 to December 2026 (shown for information)

| | Return a year | $1 became | Worst fall | Trades |
|---|---|---|---|---|
| Hold SPY | 14.4% | $4.38 | 33.7% | 1 |
| **Slow trend, 10 months** | **7.8%** | **$2.27** | **27.9%** | **23** |

On these years alone it **fails** both main checks, and so do all four nearby settings. The return was 6.6 points a year lower, for a worst fall that was only slightly smaller.

## Why the two periods differ

The rule helps in long, slow declines and hurts when prices drop and bounce back quickly.

| Period | Hold SPY | Slow trend |
|---|---|---|
| 2000-2002 decline | -47% | -10% |
| 2007-2009 decline | -55% | -7% |
| 2022 decline | -24% | -18% |
| Rest of 2020 after the March low | +70% | +24% |
| Rest of 2025 after the April low | +39% | +16% |

Nearly all of the benefit came from two large declines, both before 2010. Nobody knows whether the next one will be slow or quick.

## Limits

- Two big declines is a very small sample. This cannot show that the rule will work in future.
- Cash was assumed to earn nothing. The strategy was in cash about 22% of the time, so real results could have been somewhat better.
- Taxes are not included.
- The 12-month setting looks best here, but switching to it now would be choosing a winner after seeing the answer.
- The main figures were recalculated with a second, separately written program, and they matched.

## Run it yourself

With your Alpaca keys set up, this downloads prices from 2016 onwards and runs the test. It places no orders.

```
python slow_trend_test.py
```

Expect that run to say FAIL, because Alpaca's history leaves out the two large declines. The figures may differ slightly from those above, because Alpaca's history starts in 2016 and the test needs a year of prices to warm up.
