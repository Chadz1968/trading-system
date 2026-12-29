# What the tests really show, and what to test next

Written 29 December 2026. This corrects `FINDINGS.md` and `gap-fade-archive/FINDINGS.md`, which are left unchanged.
Every number in the first three sections comes from the saved result files in this repository.

## The short version

1. **Neither gap strategy has shown a dependable profit.** Following gaps lost heavily in every saved test. Betting against gaps roughly broke even at best in 2024, and lost heavily in the longer tests.
2. **The app follows gaps, but the old findings are about betting against them.** They never mention the saved test of following gaps, which turned $100,000 into $16,477 over 2023-2025, a loss of 84%.
3. **The best next test is a slow, simple one:** hold a fund that tracks the S&P 500 while it is above its 10-month average, and hold cash otherwise. It may reduce large losses. It will probably not beat simply holding the fund.

### Words used here

- **Gap:** a stock opens well above or below the previous day's closing price.
- **Following a gap** (the code says *momentum*): betting the move continues.
- **Betting against a gap** (the code says *fade*): betting the move reverses.
- **Stop / target:** prices at which a trade is closed automatically, at a loss or a profit.
- **Profit factor:** total won divided by total lost. 1.00 is break-even; below 1.00 loses money.
- **Costs:** the tests assume each buy or sell happens at a price 0.1% worse than the one shown.

## The saved tests

Each test started with $100,000 of simulated money, used gaps of at least 4% unless noted, and included costs unless noted.

### Following gaps (what the app does)

| Years | How trades ended | Trades | Result | Profit factor |
|---|---|---|---|---|
| 2023-2025 | 2% stop, 4% target, out by 10:30 | 1,220 | **-83.5%** | 0.75 |
| 2024 | 1.5% stop that follows the price, out by close | 425 | -61.4% | 0.38 |
| 2024 | 2% stop, no target, out by close | 425 | -57.5% | 0.69 |

In the 2023-2025 test, all three years lost money, and so did bets in both directions. Costs were about $54,700 of the $83,500 lost. The other $28,800 was lost **before** costs, so cheaper trading would not have rescued it.

**This is not an exact copy of the app.** The test used 4% gaps and sold by 10:30. The app accepts 2% gaps and holds until 15:55. The test also ignored the 5% loss limit, which would have stopped it in January 2023. There is no saved test of the app's exact rules. Even so, nothing saved here supports expecting them to make money.

### Betting against gaps

| Years | How trades ended | Trades | Result | Profit factor |
|---|---|---|---|---|
| 2023-2025 | 4% stop, 2% target, out by close | 1,232 | **-81.1%** | 0.63 |
| 2023-2025 | Same, but out by 10:30 | 1,232 | -46.0% | 0.83 |
| 2023-2025 | Same, out by 10:30, **no costs** | 1,232 | +2.2% | 1.01 |
| 2024 | 2% stop, no target | 434 | +1.0% | 1.00 |
| 2024 | 2% stop, no target, gaps of 5% or more | 366 | +11.2% | 1.04 |
| 2024 | 2% stop, no target, gaps of 6% or more | 306 | +6.7% | 1.03 |
| 2024 | 2% stop, target at previous close | 434 | -11.7% | 0.96 |
| 2024 | 2% stop, target at previous close, gaps of 6% or more | 306 | -0.5% | 1.00 |

The small gains in 2024 are too uncertain to rely on. For the +11.2% test, the average trade made 0.09%, but the plausible range runs from about -0.27% to +0.47%. That includes losing money. Its account also fell 25% from its high point along the way.

A repeat run of the first test, and a stray 15-trade run covering only January 2024, are left out of this table.

## Corrections to the old findings

| The old findings say | The files show |
|---|---|
| Nothing about following gaps, except that it had no top-10 result | Three saved tests, losing 58% to 84% |
| Nothing about the 2023-2025 tests of betting against gaps | Losses of 81% and 46% after costs |
| Settings were chosen on 2023 and checked on the first half of 2024 | Chosen on **2022** and checked on **2023** |
| Nine of the top ten settings used a 1% target | Those nine aimed for the **previous day's close**. The 1% setting was switched off |
| The 2024 break-even test used a 4% stop and 2% target | It used a **2% stop and no target** |
| Profit factor was about 1.26 for 4% gaps, 4% stop and 2% target in 2022 | No saved test has those settings for 2022. The 1.261 belongs to 6% gaps, a 2% stop and the previous close as target |
| Results on unseen data ranged from 1.00 to 1.16 | They ranged from **0.77** to 1.16, and two of ten lost money |
| Only 8.5% of gaps filled | 8.5% of trades **reached the target before being counted as stopped out**. Gaps that filled after a stop were not counted, so the true fill rate is unknown |
| Failed bets against gaps are a sign that following gaps works | Following gaps lost 58% and 61% in the same year |
| 2022-2024 was a strong rising market | 2022 was a falling year: the S&P 500 fund lost about 18% |
| The research took place in April 2025 | The saved runs are dated April **2026** and include data to December 2025 |
| The live system is "production-ready" | Faults were found later. The morning scan used the wrong day's gap and trade results were not recorded. Both are fixed, but not yet tried with real market data |

**What still holds:** betting against gaps got weaker over time. The setting that did best on 2023 scored 1.26 in 2022, 1.16 in 2023 and 1.00 in 2024. The old conclusion, that this is not worth trading, stands.

### Weak spots in the tests themselves

- **Some trades were scored wrongly.** Most tests only know each day's high and low, not which came first, and assume the loss came first. Checking the same 1,232 trades minute by minute showed at least 73 "losses" had really hit their profit target first. That makes some results look too bad. Fixing it still left a 46% loss.
- **The bets were large.** With a 2% stop, each trade used about half the account. Five trades at once meant holding 2.5 times the account's value, which magnifies losses and costs. The app sizes its trades the same way.
- **The stock list is today's S&P 500.** Companies that were dropped are missing, which can distort results.
- **2024 was tested many times.** The more often you try settings on one year, the likelier it is that something looks good by luck.

## Three strategies to consider testing

No new market tests had been run when this comparison was written. All three were tested afterwards: see `SLOW-TREND-RESULTS.md` (narrow pass), `STRONGEST-SECTORS-RESULTS.md` (fail) and `GAP-HOLD-RESULTS.md` (fail). The outside results below were done by other people and have not been checked here.

| | A. Slow trend | B. Strongest sectors | C. Hold gaps for days |
|---|---|---|---|
| **The idea** | Once a month, hold an S&P 500 fund if it is above its 10-month average. Otherwise hold cash | Once a month, hold the three industry funds that rose most over the past year | Follow large gaps, but hold for 2 to 5 days instead of selling the same day |
| **Trading** | At most one switch a month | Up to three swaps a month | Potentially hundreds of trades a year |
| **Effect of costs** | Low | Low to medium | High |
| **Outside evidence** | Smaller falls, usually lower returns | Mixed | Weak for large companies |
| **Work needed** | Smallest: one fund, a short new test program | Small to medium: nine to eleven funds | Medium: change the test program to hold overnight |
| **Main worry** | Falls behind when markets rebound quickly | Results change a lot with small rule changes | A close relative of what already failed |
| **Suggested order** | **First** | Second | Last |

**A. Slow trend.** In [one test of a similar daily rule from 1993 to 2026](https://eodhd.com/financial-academy/technical-analysis-examples/sp-500-sma200-trading-strategy), the worst fall was 30%, against 55% for holding the fund. The price was a lower return: 7.8% a year against 10.7%. The [author of a well-known paper on the monthly version](https://allocatortraining.com/wp-content/uploads/2023/06/A-Quantitative-Approach-to-Tactical-Asset-Allocation.pdf) describes it as a way to reduce risk, not to raise returns.

**B. Strongest sectors.** [One test from 2011 to 2026](https://github.com/stevejames115/sector-momentum-backtest) returned 12.9% a year against 13.9% for the S&P 500, with a slightly smaller worst fall. [Another from 2000 to 2026](https://paperswithbacktest.com/strategies/sector-rotation-strategy) came out about 1.3 points a year ahead before costs, but fell behind from 2010 to 2019. A shorter look-back did worse than the index.

**C. Hold gaps for days.** Large gaps often follow company results. Research finds that the slow drift in prices after results [disappeared for large companies by about 2006](https://ideas.repec.org/a/now/jnlcfr/104.00000122.html), and [later work](https://anderson-review.ucla.edu/is-post-earnings-announcement-drift-a-thing-again) points the same way outside very small companies. This app trades large companies.

### Why A first

It has the fewest settings to get wrong, costs matter least, and using one fund avoids the missing-companies problem. It is also the easiest to check by hand. A working, trustworthy test program is useful whatever the answer is.

### How to keep the test honest

Write these down **before** running it, and do not change them afterwards:

1. **Compare with doing nothing clever.** The benchmark is buying the same S&P 500 fund and holding it, dividends included.
2. **Include costs** of 0.1% on every buy and sell.
3. **Suggested pass mark:** the worst fall is at least a quarter smaller than holding the fund, and the return is no more than 2 percentage points a year lower.
4. **Check nearby settings.** 8, 9, 11 and 12 months should give similar results. If only 10 works, it was probably luck.
5. **If it fails, stop.** Do not adjust it until it passes.

The pass mark is a suggestion, and a choice about how much return is worth giving up for smaller falls.

**The main limit:** [Alpaca's price history starts in 2016](https://docs.alpaca.markets/us/docs/about-market-data-api). That covers only a few large market falls, so a pass would mean "worth running with simulated money", not "proven". None of these strategies can be promised to make a profit, and all of this is for simulated money only.
