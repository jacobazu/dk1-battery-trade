# Bid curves instead of fixed volumes

4 December 2026.

## Question

The battery sends fixed volumes to the day-ahead auction, made from the price forecast. The auction also takes curves:
sell more if the price clears high, buy more if it clears low. Do curves made from the price scenarios earn more after
all costs, on the same days?

## Battery and costs

- 1 MW / 2 MWh, 90% round trip, at most one cycle a day, empty at the start and end of each day, never charging and
  discharging at once.
- Nord Pool fee 0.055 €/MWh on what clears, wear 20 €/MWh delivered, eSett 0.133 €/MWh out of balance (2026).

## The curves

- Scenarios: the ensemble forecast of dk1-price-forecasting plus each 24-hour error curve from the 250 days before,
  scaled to tomorrow's expected error size (`risk.py`). A day needs errors for at least 48 of the 60 days before it.
- One curve per hour: net sale between -1 and +1 MW at the 5%, 10% ... 95% quantiles of that hour's scenario prices,
  flat out to -600 and 4,000 €/MWh, never falling as the price rises, read linearly between prices.
- The curves earn the most on average over the scenarios after fee and wear, and what clears in every scenario is a
  schedule the battery can run. Solved with scipy `milp` (0.01% gap or 10 minutes). No solution: the fixed volumes of A.

## What a day earns

- Each quarter-hour clears at its own price (Energi Data Service `DayAheadPrices`) on its hour's curve.
- If the battery can't run what cleared, it runs the closest schedule; MWh off are settled at the imbalance price
  (`ImbalancePrice`, the day-ahead price if missing).

## Compared on the same days and costs

- A: fixed volumes from the forecast, as the battery trades today
- B: fixed volumes from the scenarios' average
- C: the curves
- D: fixed volumes from the real prices (perfect foresight)

## Tests

- The 327 days in `results/cost_daily.csv`, 18 Nov 2025 to 10 Oct 2026.
- Main: C minus A in € a day. Second: C minus B. Newey-West (7 lags), Holm over the two. The curves win if C minus A
  is above zero with Holm p below 0.05.
- Also shown: the share of the gap from A to D that C closes, imbalance days and cost, worst day, worst 5% of days,
  max drawdown and Sharpe.

## Left out

Nord Pool's 0.1 MW lots, block orders, intraday, reserves, and the battery's own effect on the price.
