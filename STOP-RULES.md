# Better trailing stops: the rules, fixed in advance

Written 29 December 2026, **before** running any of these stops on real prices. These should not be changed after seeing the result.

**The question:** the trailing stops tested so far often sold shares that later recovered. Can a stop based on support and resistance, or on how much a share normally moves in a day, avoid that without taking more risk?

## The two new stops

**1. Support and resistance**

- **Support** is a recent low that the price bounced from: a day whose low is the lowest of the 5 days before and the 5 days after it. It is only used once those 5 later days have passed. **Resistance** is the same idea for highs.
- The stop starts just under the latest support level that is below the purchase price, looking back up to 60 days. "Just under" means half a normal day's movement. If there is no such level, it starts three normal days' movement below the purchase price.
- Each time the share closes above the latest resistance level, the stop moves up to just under the latest support level. It never moves down.

This is a fixed version of drawing trend lines on a chart. Lines drawn by eye can't be tested fairly, because people draw them knowing what happened next.

**2. Normal movement**

- The stop stays three normal days' movement below the highest price since buying. A normal day's movement is the average over the last 20 days of the gap between each day's high and low, including overnight jumps (known as ATR).
- Calm shares get a tight stop and jumpy shares get a loose one. It never moves down.

## A fair comparison

Any looser stop triggers less often, so "it triggered less" proves nothing. Each new stop is therefore compared with a **plain percentage stop with the same average starting distance** on the same purchases. The distance is worked out from what was known on the day of purchase, not from results.

## Part 1: single shares

- **Purchases:** the same ones already tested, company results (sold by day 60) and bosses' purchases (sold by day 120), from 2010 to 2018. Costs and overnight jumps are treated as before.
- **"Sold too soon"** means the stop sold for less profit than simply waiting for the last day would have made.

A new stop passes only if all four are true, against its matching plain stop:

1. The average profit per trade is higher for both sets of purchases, and the plausible range of the improvement, with all trades together, is entirely above zero. The range comes from reshuffling whole quarters 5,000 times and keeping the middle 95%.
2. The improvement is above zero in both halves of the period.
3. The average of the worst 5% of trades is no more than 1 percentage point worse in either set.
4. Both nearby settings also beat their own matching plain stops, with all trades together. For support these are 3 and 8 days either side instead of 5. For normal movement they are 2 and 4 days' movement instead of 3.

**Final check:** if a stop passes, it is run once on 2019 to 2025, which neither purchase test has used, and must pass again. If it fails, those years stay unused.

## Part 2: slow trend

Slow trend holds SPY, the S&P 500 fund, or cash, and decides once a month. Four stops are added to it: plain 10%, plain 15%, support and resistance, and normal movement. After a stop sells, the money waits in cash until the next monthly decision says hold. The period is January 1994 to December 2026, the same as the original slow trend test.

A stop is worth adding only if both are true, compared with slow trend without one:

1. Its worst fall is at least a fifth smaller, and its yearly return is no more than 0.5 percentage points lower.
2. In each half of the period, its worst fall is no bigger, and its yearly return is no more than 1 percentage point lower.

## How much this can prove

- **These purchases and years have been looked at before.** We already know that looser stops did better on them. The matching plain stops remove most of that advantage, but a pass would still be weaker evidence than a pass on fresh data. That is why the final check exists.
- **Slow trend has no unused years left**, so even a pass in Part 2 would only be a reason to watch it with practice money.
- **Six results are being judged,** two stops in Part 1 and four in Part 2, so one could pass by luck.
- Neither purchase signal worked. A better stop can improve how trades end, but it cannot make those signals good.
- Results use daily prices, so the stop only moves using earlier days.

## What was already known

[A New York Fed study](https://www.newyorkfed.org/medialibrary/media/research/epr/00v06n2/0007osle.html) found that currency prices bounced at published support and resistance levels 60.8% of the time, compared with 56.2% at arbitrary levels. The effect was real but small, and the study did not test whether it made money.
