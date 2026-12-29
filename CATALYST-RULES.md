# Company results with a trailing stop: the rules, fixed in advance

Written 29 December 2026, **before** running the strategy on any real prices. These should not be changed after seeing the result.

**The question:** if we buy a company after strong results, confirmed by heavy trading, and sell with a trailing stop, do we do better than simply owning shares?

A **trailing stop** is a selling price that follows the share price up but never moves down. With a 10% trailing stop, a share that climbs from $100 to $130 is sold if it then falls to $117.

## Why company results

A catalyst can only be tested if we know the day it became public, going back years.

| Catalyst | Dated history | Decision |
|---|---|---|
| Company results | Free. Taken from the official notices companies file with the US regulator (SEC), one per quarter, 2004 to November 2025 | **Test this one** |
| News headlines | Alpaca offers past articles, but deciding which ones are "good news" needs another layer that could itself be wrong | Later, if at all |
| Results compared with forecasts | Reliable history is mostly sold by data companies | Not used. The share price reaction stands in for it |

Before writing these rules, the dates were checked against trading volume. Volume is normally about 1.8 times usual on the listed date and 1.7 times the day after, then fades, which is what real results days look like. Nothing about later price moves was looked at.

## The rules

1. **Which companies:** today's S&P 500 companies, each only from the date it joined the index.
2. **Signal:** from the close before the results date to the close after it, the share beats SPY, the S&P 500 fund, by at least **5 percentage points**. The list gives the day but not the hour, so this window covers results published before the market opens or after it closes.
3. **Confirmation:** average volume over those two days is at least **1.5 times** the average of the 20 days before.
4. **Buy** at the next day's opening price, when all of this is already public. There are no bets on a fall.
5. **Sell** when the price drops **10%** below its highest point since buying, or at the close of the 60th trading day, which is about when the next results arrive.
6. **Overnight jumps:** if the share opens below the stop, the sale happens at that worse opening price, not at the stop.
7. **Size:** 5% of the account per trade and at most 20 trades at once, biggest reaction first. The account never borrows. Unused cash earns nothing.
8. **Costs:** 0.1% to buy and 0.1% to sell, plus another 0.1% when the stop is hit, because those sales often get a worse price.

## Two separate periods

- **First test:** 2010 to 2018.
- **Final check:** 2019 to 2025. This is run **only if the first test passes**, once, with the same rules. If the first test fails, these years stay unused, so they can still give an honest check of some future idea.

## The pass mark

All four must be true, in each period:

1. The average trade, after costs, beats the **average company in the test over the same days**, and the plausible range of that lead is entirely above zero. The range comes from reshuffling whole quarters of trades 5,000 times and keeping the middle 95%.
2. That lead is above zero in **both halves** of the period.
3. That lead is above zero for at least three of four nearby settings: a 7% stop, a 15% stop, a 3-point reaction and an 8-point reaction.
4. It is **worth doing instead of holding SPY**. Either the yearly return is at least as high with a worst fall no bigger, or the worst fall is at least a quarter smaller with a yearly return no more than 2 percentage points lower.

**Does the trailing stop help?** This is answered separately. The same purchases are also sold on day 60 with no stop, and the two are compared.

If it fails, the answer is "it failed". The rules are not adjusted until something passes.

## Known problems, accepted in advance

- **Missing companies.** Companies that have left the S&P 500 are not in the test, which flatters any strategy that buys shares. Comparing with the average company in the same list, instead of only with SPY, removes much of this. The comparison of the whole account with SPY is still flattered.
- **Missing dates.** About 40 of the 503 companies have no results dates in the free list.
- **Daily prices.** We can see each day's high and low, but not which came first. The stop therefore only moves up using earlier days' highs.

## What was already known

Shares used to keep drifting up for weeks after good results. [Martineau's study](https://cfr.ivo-welch.org/forthcoming/papers/martineau2021rest.pdf) finds that this disappeared for larger companies around 2006. A fail would not be a surprise.
