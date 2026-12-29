# Repeated touches of support: the results

Run on 29 December 2026 with the rules and pass mark in `TOUCH-RULES.md`, which were saved to GitHub before the test was run.

## Verdict

**No, a second touch was not a good reason to sell.** It failed all four checks, for flat support and for rising trend lines. Support did not break more often after a second touch than after a first, and shares did no worse afterwards.

As the rules require, 2019 to 2025 was **not** used.

## How often support broke

S&P 500 companies, 2010 to 2018. A break or a bounce is counted within 20 trading days of the touch.

| Flat support | Touches | Broke | Bounced | Neither |
|---|---|---|---|---|
| First touch | 16,889 | 52.2% | 45.8% | 2.0% |
| **Second touch** | **5,261** | **51.5%** | **46.4%** | **2.1%** |
| Third or later | 1,880 | 53.9% | 43.4% | 2.7% |

| Rising trend line | Touches | Broke | Bounced | Neither |
|---|---|---|---|---|
| First touch | 9,043 | 67.7% | 30.5% | 1.8% |
| **Second touch** | **2,460** | **64.1%** | **33.7%** | **2.2%** |
| Third or later | 857 | 66.9% | 31.4% | 1.8% |

- **Flat support:** the difference between a first and a second touch could easily be chance (plausible range -2.9 to +1.2 points).
- **Rising lines:** a second touch broke slightly **less** often than a first (-6.0 to -1.6 points).
- Rising lines break more often than flat ones partly because the line keeps moving up towards the price.
- These rates depend on the definitions. A bounce needs a bigger move than a break does, so "about half" does not mean support is a coin toss in general.

## What the price did next

"Lead" is the price change over about 20 trading days compared with the average company, for touches where support was still holding at the end of the day.

| | Flat support | Plausible range | Rising trend line | Plausible range |
|---|---|---|---|---|
| First touch | -0.01% | -0.14% to +0.12% | -0.08% | -0.25% to +0.09% |
| **Second touch** | **+0.23%** | **-0.00% to +0.48%** | **+0.05%** | **-0.17% to +0.28%** |
| Third or later | -0.22% | -0.58% to +0.11% | -0.38% | -0.92% to +0.17% |

| Is a second touch a good reason to sell? | Flat support | Rising trend line |
|---|---|---|
| Lead below -0.2%, plausible range all below zero | **Fail** | **Fail** |
| Below zero in both halves | **Fail:** +0.29% and +0.18% | **Fail:** +0.13% and -0.04% |
| Clearly worse than a first touch and than ordinary days | **Fail** | **Fail** |
| Below zero for three of four nearby settings | **Fail:** none | **Fail:** one |

## What it means

- **Selling on a second touch would have given up a small gain on average,** not avoided a loss. For flat support, the lead after a second touch was slightly positive.
- **It is not a good reason to buy either.** A lead of 0.23% is about the cost of buying and selling (0.2%), and its plausible range reaches zero.
- **The "support wears out" idea has only a hint behind it.** After three or more touches the leads were negative, but both ranges include zero. The rules set no pass mark for this, so it is not something to act on.
- **Waiting for a break did not help either.** When support broke on the day of a second touch, the lead over the next 20 days was +0.06% for flat support and -0.49% for rising lines. Both ranges include zero.

## Was real support better than an imaginary line?

Slightly, at best. For touches that were holding at the end of the day, support was compared with an imaginary line the same distance below the price on random days for the same share.

| Held on the day, then broke | Real support | Imaginary line | Plausible range of the difference |
|---|---|---|---|
| Flat, first touch | 47.0% | 48.8% | -4.0 to +0.6 points |
| Flat, second touch | 46.2% | 50.1% | -6.6 to -0.9 points |
| Flat, third or later | 49.3% | 49.7% | -4.0 to +3.2 points |
| Rising, first touch | 64.3% | 65.4% | -2.8 to +0.5 points |
| Rising, second touch | 60.6% | 61.0% | -2.9 to +2.1 points |
| Rising, third or later | 63.4% | 62.8% | -3.4 to +5.0 points |

Only one of the six differences is clearly different from zero. With six comparisons, one could appear by luck.

## Limits

- This tests one fixed way of finding support, on daily prices of large US companies. A person drawing lines by eye may choose differently, but that can't be tested fairly.
- The random days come from the same share and year as each touch. Shares with many touches of flat support tended to have weak years, so their random days are weak too. The comparison with the average company is the more reliable one.
- Many companies that were bought or went bankrupt have no prices, so the real break rate is probably a little higher.

## How it was checked

A second, separately written program found the same number of touches, break rates and leads for every row in the first three tables. One automated check failed when the test was first run. The mistake was in the check's expected answer, not in the test program, which was not changed. All the checks in `tests/test_touch.py` now pass.

## Run it yourself

This places no orders and needs no Alpaca keys. It uses the data from the bosses' purchases test, so follow the download steps in `INSIDER-RESULTS.md` first.

```
python touch_test.py
```
