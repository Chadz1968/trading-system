# Better trailing stops: the results

Run on 29 December 2026 with the rules and pass mark in `STOP-RULES.md`, which were saved to GitHub before the test was run.

## Verdict

- **Support and resistance: failed, but it was the better of the two new stops.** It earned more per trade than a plain stop with the same starting distance, but its worst trades lost more, and the improvement could be luck.
- **Normal movement: failed all four checks.** It sold too early even more often.
- **Slow trend: no stop helped.** All four lowered the return, and none made the worst fall smaller. The app should keep slow trend as it is.

As the rules require, 2019 to 2025 was **not** used.

## Part 1: single shares, 2010 to 2018

| Company results, 1,132 trades | Average profit | Worst 5% of trades | Stopped | Sold too soon* |
|---|---|---|---|---|
| No stop | +4.03% | -23.2% | none | |
| Plain 10% | +1.94% | -10.8% | 55% | 62% |
| Plain 15% | +2.98% | -14.8% | 27% | 60% |
| Plain 20% | +3.52% | -19.2% | 13% | 60% |
| **Support and resistance** | **+3.06%** | **-16.9%** | **46%** | **60%** |
| Its matching plain stop, 13.8% | +2.86% | -14.0% | 32% | 60% |
| **Normal movement** | **+1.03%** | **-9.7%** | **96%** | **64%** |
| Its matching plain stop, 7.4% | +1.43% | -8.0% | 74% | 63% |

| Bosses' purchases, 348 trades | Average profit | Worst 5% of trades | Stopped | Sold too soon* |
|---|---|---|---|---|
| No stop | +8.48% | -38.8% | none | |
| Plain 10% | +2.21% | -10.6% | 83% | 68% |
| Plain 15% | +4.34% | -16.3% | 57% | 68% |
| Plain 20% | +5.40% | -20.1% | 39% | 67% |
| **Support and resistance** | **+2.72%** | **-15.3%** | **82%** | **66%** |
| Its matching plain stop, 8.6% | +1.57% | -8.9% | 89% | 68% |
| **Normal movement** | **+1.04%** | **-12.0%** | **100%** | **69%** |
| Its matching plain stop, 9.1% | +1.91% | -9.4% | 87% | 68% |

\* of the trades that were stopped, how many would have made more by waiting for the last day.

| Check, against the matching plain stop | Support and resistance | Normal movement |
|---|---|---|
| Higher profit in both sets, plausible range all above zero | **Fail:** +0.42%, range -0.19% to +1.14% | **Fail:** -0.51%, range -1.19% to +0.26% |
| Better in both halves | Pass: +0.25% and +0.56% | **Fail:** -0.90% and -0.20% |
| Worst 5% of trades no more than 1 point worse | **Fail:** 2.9 and 6.4 points worse | **Fail:** 1.7 and 2.6 points worse |
| Both nearby settings also better | Pass: +0.05% and +0.59% | **Fail:** -0.50% and -0.27% |

## Part 2: slow trend, 1994 to 2026

| | Return a year | $1 became | Worst fall | Times the stop sold |
|---|---|---|---|---|
| **No stop, as the app works now** | **8.9%** | **$16.75** | **27.9%** | **0** |
| Plain 10% | 6.3% | $7.40 | 35.0% | 27 |
| Plain 15% | 8.5% | $14.55 | 27.9% | 5 |
| Support and resistance | 3.7% | $3.36 | 34.5% | 99 |
| Normal movement | 1.0% | $1.40 | 29.8% | 206 |

A stop can make the worst fall **bigger** here. It sells after a drop, the price recovers while the money waits in cash, and the next drop starts from a lower amount. Slow trend already has its own exit, the monthly decision, and a second, faster exit mostly got in its way.

## What it means

- **No stop avoided selling too soon.** With every stop tested, between 60% and 69% of the stopped trades would have done better by waiting. The type of stop hardly changed that.
- **What mattered most was how much room the stop gave.** More room meant more profit and bigger losses. Support and resistance also followed this pattern: it earned more partly because it moved up later and let losses run further.
- **A stop is a choice about risk, not a way to earn more.** In these tests, having no stop earned the most on average, and also had the worst losses.
- **If the app trades single shares again,** a plain stop of 15% to 20% was the simplest reasonable choice here. A smaller amount in each trade is another way to limit losses, without being forced to sell. That was not tested.

## Limits

- These purchases and years had been looked at before, so this is weaker evidence than a test on fresh data. That matters most for a pass, and nothing passed.
- Support and resistance were turned into one fixed rule. A person drawing lines by eye might choose differently, but that can't be tested fairly.
- The matching plain stop has the same average distance on the first day only. After that, the stops move up at different speeds.
- Profits here are flattered by missing companies, as explained in the two earlier results. This affects all the stops, though not necessarily equally, because the missing companies include some that collapsed.
- Slow trend was tested with money waiting until the next monthly decision after a stop. Other ways of buying back were not tested.

## How it was checked

A second, separately written version of the stops gave the same average profits, starting distances and slow trend figures. The automated checks are in `tests/test_stop.py`, including one that changes later prices to prove that no stop can see the future.

## Run it yourself

This places no orders and needs no Alpaca keys. It uses the data from the two earlier tests, so follow the download steps in `CATALYST-RESULTS.md` and `INSIDER-RESULTS.md` first.

```
python stop_test.py --download
python stop_test.py
```
