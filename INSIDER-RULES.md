# Company bosses buying their own shares: the rules, fixed in advance

Written 29 December 2026, **before** the purchase records were downloaded or the strategy was run. These should not be changed after seeing the result.

**The question:** when several of a company's bosses spend their own money on its shares, do we do better by buying after them and selling with a trailing stop?

US company officers and directors must report these purchases to the regulator (SEC), normally within two business days. The SEC publishes the reports free, with the day each was filed.

## The rules

1. **Which companies:** S&P 500 companies, only while they were in the index. Unlike the first catalyst test, this includes companies that were **later removed**, where Yahoo Finance still has their prices.
2. **Which purchases count:** ordinary purchases on the open market (code P on Form 4) by an officer or director, worth at least $10,000 in one report. Share awards, options and big outside investors do not count.
3. **Signal:** at least **two different** officers or directors report purchases within 30 days, worth at least **$100,000** together.
4. **Buy** at the opening price on the first trading day after the report that completes the signal is filed. Reports can be filed in the evening, so buying the same day would be cheating.
5. **Sell** when the price drops **15%** below its highest point since buying, or at the close of the 120th trading day, about six months later. Further signals for the same company in those 120 days are ignored.
6. **Overnight jumps:** if the share opens below the stop, the sale happens at that worse opening price.
7. **Size:** 5% of the account per trade and at most 20 trades at once, largest total purchase first. Unused cash earns nothing.
8. **Costs:** 0.1% to buy and 0.1% to sell, plus another 0.1% when the stop is hit.

The stop is looser and the holding time longer than in the company results test. Bosses often buy after a fall, when prices swing widely, and research describes this as a slow effect. The first test also showed tighter stops doing worse.

## Two separate periods

- **First test:** 2010 to 2018.
- **Final check:** 2019 to 2025, run once with the same rules, and **only if the first test passes**.

## The pass mark

All four must be true, in each period:

1. The average trade, after costs, beats the **average company in the test over the same days**, and the plausible range of that lead is entirely above zero. The range comes from reshuffling whole quarters of trades 5,000 times and keeping the middle 95%.
2. That lead is above zero in **both halves** of the period.
3. That lead is above zero for at least three of four nearby settings: a 10% stop, a 20% stop, selling after 60 days, and needing three bosses instead of two.
4. It is **worth doing instead of holding SPY**. Either the yearly return is at least as high with a worst fall no bigger, or the worst fall is at least a quarter smaller with a yearly return no more than 2 percentage points lower.

With fewer than 100 trades, the answer is "not enough evidence", whatever the numbers say.

**Does the trailing stop help?** The same purchases are also sold on day 120 with no stop, and the two are compared.

## Known problems, accepted in advance

- **Some companies are still missing.** Yahoo has no prices for most companies that were bought by others or went bankrupt. Adding the removed companies that still trade puts back many that did badly, but not all. The result will say how many are missing, and also show the figures without the removed companies, so the size of the tilt is visible.
- **Changed ticker symbols.** Removed companies are matched to their reports by ticker, so a few reports filed under an older ticker may be missed.
- **Daily prices.** We can see each day's high and low, but not which came first. The stop only moves up using earlier days' highs.
