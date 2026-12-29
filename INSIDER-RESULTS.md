# Company bosses buying their own shares: the results

Run on 29 December 2026 with the rules and pass mark in `INSIDER-RULES.md`, which were saved to GitHub before the purchase records were downloaded.

## Verdict

**It failed all four checks in the first test, 2010 to 2018.** Buying after bosses bought did no better than owning the average company in the test. The app should not switch to this strategy.

As the rules require, the final check on 2019 to 2025 was **not run**.

## The whole account

| 2010 to 2018 | Return a year | $1 became | Worst fall |
|---|---|---|---|
| **Buy after bosses buy, 15% trailing stop** | **8.0%** | **$1.99** | **15.2%** |
| Same buying rule, no stop, sell on day 120 | 10.9% | $2.54 | 24.4% |
| Hold SPY, the S&P 500 fund | 11.4% | $2.64 | 19.3% |
| Average company in the test, before costs | 13.3% | $3.07 | 22.2% |

The smaller worst fall came with only 60% of the money invested on average. It was also not small enough to pass: the return was 3.4 points a year below SPY, and the rules allow 2.

## The average trade

"Lead" is the profit after costs compared with the average company in the test over the same days.

| | Trades | Profit after costs | Lead | Winners | Stopped out |
|---|---|---|---|---|---|
| **2 bosses, 15% stop, 120 days** | **348** | **+4.34%** | **-0.08%** | **53%** | **57%** |
| Same purchases, no stop | 348 | +8.48% | +0.19% | 69% | none |
| 10% stop | 348 | +2.21% | -0.47% | 44% | 83% |
| 20% stop | 348 | +5.40% | -0.81% | 57% | 39% |
| Sell after 60 days | 384 | +2.68% | -0.30% | 57% | 38% |
| 3 bosses | 140 | +2.22% | -1.58% | 46% | 67% |

| Check | Result |
|---|---|
| Average trade beats the average company, plausible range all above zero | **Fail:** -0.08%, range -1.41% to +1.45% |
| Average trade beats the average company in both halves | **Fail:** -0.01% and -0.14% |
| Three of four nearby settings beat the average company | **Fail:** none did |
| Worth doing instead of holding SPY | **Fail** |

## What it means

- **The signal did not help.** The trades made money because shares in general rose, not because the bosses' purchases picked better ones. Needing three bosses made it worse, not better.
- **The trailing stop reduced big losses and profit together.** The worst trade improved from -76% to -27%, and the account's worst fall from 24.4% to 15.2%. The price was about 3 points of return a year.
- The plausible range is wide, so a small benefit or a small harm could both be hiding in it. There is no evidence of a benefit to act on.

## How much missing companies matter

This test includes 97 companies that have since left the S&P 500. Leaving them out shows how much the choice of companies can mislead:

| | With removed companies | Today's companies only |
|---|---|---|
| Average company, return a year | 13.3% | 15.0% |
| Lead of the average trade | -0.08% | +0.38% |
| Lead with no stop | +0.19% | +0.74% |

Using only today's companies would have made the signal look better than it was, though it would still have failed.

The tilt is reduced, not gone. Another 230 of the 827 companies have no usable prices, mostly because they were bought by others or went bankrupt. They would have given about 125 more trades. Takeovers could have raised the result and bankruptcies lowered it.

## Limits

- Only large companies were tested. Some research finds bigger effects in very small companies, but those are harder and more expensive to trade.
- Buying waits until the day after the report is filed, so any jump on the filing day itself is missed.

## How it was checked

A second, separately written program read the SEC files from scratch. It found the same 348 trades and the same average profit and lead, with and without the stop. The automated checks are in `tests/test_insider.py`.

## Run it yourself

This places no orders and needs no Alpaca keys. The SEC asks download programs for a contact email, so set `SEC_CONTACT` first. This is for PowerShell in VS Code:

```
pip install pandas lxml requests
$env:SEC_CONTACT = "your email address"
python insider_test.py --download
python insider_test.py
```

The download is about 700 MB.
