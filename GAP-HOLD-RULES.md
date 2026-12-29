# Holding gaps for days: the rules, fixed in advance

Written 29 December 2026, **before** running the test on any real prices. These should not be changed after seeing the result.

**The question:** the app follows large opening gaps and sells the same day, which lost heavily in the saved tests. Does it work if the trades are held for five days instead?

## The rules

1. **Which companies:** today's S&P 500 companies, each only from the date it joined the index. Without that date check, the test would "know" in advance which companies were going to do well enough to join.
2. **Which gaps:** the stock opens at least 4% above or below the previous close, as in the saved tests.
3. **The app's own filters are kept:** the previous day's volume was at least 1.5 times its average over the 20 days before. Bets on a rise are skipped if the stock has already climbed very fast (RSI above 80), and bets on a fall if it has already dropped very fast (RSI below 20).
4. **At most five trades a day,** largest gaps first.
5. **The trade:** follow the gap. Buy if it opened up, bet on a fall if it opened down. Enter at the opening price.
6. **When to sell:** at the close of the fifth trading day, counting the entry day as day one. There is no stop or target, because a 2% stop would end most trades on the first day.
7. **Size:** each trade uses 4% of the account. Even with five new trades every day, the account never borrows money.
8. **Costs:** 0.1% on the way in and 0.1% on the way out. Unused cash earns nothing.
9. **Period:** January 2016 to now. Going further back would make the missing-companies problem below much worse.

## The pass mark

All four must be true:

1. The average trade makes money after costs, and its **plausible range is entirely above zero**. The range comes from reshuffling whole months of trades 5,000 times and keeping the middle 95%.
2. The average trade makes money after costs in **both halves** of the period.
3. At least three of four nearby settings make money on the average trade after costs: holding 2 days, holding 3 days, gaps of 3% or more, and gaps of 6% or more.
4. It is **worth doing instead of holding SPY**, the S&P 500 fund. Either the yearly return is at least as high with a worst fall no bigger, or the worst fall is at least a quarter smaller with a yearly return no more than 2 percentage points lower.

If it fails, the answer is "it failed". The rules are not adjusted until something passes.

## Known problems, accepted in advance

- **Missing companies.** Companies that have left the S&P 500 are not in the test. Many left because they did badly or were bought. This could push the result either way, so a narrow pass should not be trusted.
- **Opening prices.** Real trades at the open after a big gap often get a worse price than the one recorded.
- **Bets on a fall** have extra borrowing fees that are not counted.

## What was already known

The saved tests of following gaps within a day lost money even before costs in 2023-2025. Published research finds that the drift after company results has mostly disappeared for large companies. A fail would not be a surprise.
