# Slow trend test: the rules, fixed in advance

Written 29 December 2026, **before** running the test on any real prices. These should not be changed after seeing the result.

**The question:** does stepping out of the market when prices are below their recent average reduce large losses, without giving up too much return?

## The rules

1. **What is traded:** SPY, a fund that tracks the S&P 500. Prices include dividends.
2. **When to decide:** at the close on the last trading day of each month.
3. **The decision:** take the average of the last 10 month-end prices, including this one. If today's price is above it, hold SPY. If not, hold cash.
4. **When to trade:** at the close of the **next** trading day, so the test never trades on a price before it could have been known.
5. **Costs:** 0.1% on every buy and every sell.
6. **Cash earns nothing.** This is slightly harsh on the strategy.
7. **The comparison:** buying SPY on the same first day, paying the same cost, and holding it.

## The pass mark

All three must be true:

1. The worst fall from a high point is **at least a quarter smaller** than when holding SPY.
2. The yearly return is **no more than 2 percentage points lower** than when holding SPY.
3. At least three of the four nearby settings (8, 9, 11 and 12 months) also pass both checks above.

The verdict uses the longest price history available. The period from 2016, which is all Alpaca offers, is also shown separately, but does not change the verdict.

If it fails, the answer is "it failed". The rules are not adjusted until something passes.

## What was already known

Published tests of similar rules were read before writing this. They suggest smaller falls and lower returns, so this is a check on a known idea and not a discovery.
