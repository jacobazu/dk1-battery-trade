# Bid curves instead of fixed volumes

4 December 2026.

## Question

Each day the battery sends fixed volumes to the day-ahead auction, made from the price forecast. The auction also
takes curves: sell more if the price clears high, buy more if it clears low. Do curves made from the price scenarios
earn more after all costs, on the same days?

## Battery and costs

- As in the rest of the repo: 1 MW / 2 MWh, 90% round trip (split evenly between charging and discharging), at most
  2 MWh taken out of storage a day (one cycle), empty at the start and end of each day, never charging and
  discharging in the same step.
- Nord Pool's day-ahead fee is 0.055 €/MWh on what clears, bought or sold (fee schedule 2026).
- Wear is 20 €/MWh on what the battery delivers to the grid.
- eSett charges 0.133 €/MWh on each MWh out of balance, short or long (Denmark, 2026).

## The curves

- The forecast is the ensemble of dk1-price-forecasting (mean of bmtx, learx and xgbx), as in the rest of the repo.
- Scenarios: tomorrow's forecast plus each 24-hour error curve from the 250 calendar days before, scaled to the error
  size expected for tomorrow (`risk.py`, the same scenarios as the loss limit). A day needs complete errors for at
  least 48 of the 60 days before it, or it is left out. All scenarios weigh the same.
- One curve per hour, the same for its four quarter-hours: net sale (plus sells, minus buys) between -1 and +1 MW at
  19 prices. The prices are the 5%, 10% ... 95% quantiles of that hour's scenario prices (numpy's default), rounded
  to cents, each at least 0.01 € above the one below. Beyond the first and last price the curve is flat out to Nord
  Pool's floor and cap (-600 and 4,000 €/MWh). Sale never falls as the price rises, and the auction reads the curve
  linearly between prices.
- The curves are the ones with the highest average earnings over the scenarios, after fee and wear, where what clears
  in every scenario is a schedule the battery can run. A cost of 0.001 € per MW of each curve's range (top volume
  minus bottom volume) picks the flatter curve when two earn the same.
- Solved with scipy `milp` to within 0.01% of the best, or the best found after 10 minutes. The gap is saved with the
  curves. If no curves are found, that day bids the fixed volumes of A.

## What a day earns

- Each quarter-hour clears at its own price (Energi Data Service, `DayAheadPrices`) on its hour's curve.
- The battery runs what cleared, quarter by quarter. If it can't, it runs the schedule with the fewest MWh off what
  cleared. Among equally close schedules it takes the one where the MWh off are worth most at the day-ahead price:
  short in the cheapest quarters, long in the dearest.
- MWh off are settled at that quarter's imbalance price (Energi Data Service, `ImbalancePrice`): a shortfall is bought
  at it, a surplus sold at it. A quarter without an imbalance price uses the day-ahead price.
- An hour without four quarters (clock change) uses the hourly price the rest of this repo uses.
- A version with hourly prices instead of quarter-hour prices is shown but not tested.

## Compared, on the same days and costs

- A: fixed volumes made from the forecast, as the battery trades today (`battery.py`, fee and wear in the plan)
- B: fixed volumes made from the scenarios' average, hour by hour
- C: the curves
- D: fixed volumes made from the real hourly prices (perfect foresight)

## Tests

- Backtest: the 327 days in `results/cost_daily.csv`, 18 Nov 2025 to 10 Oct 2026.
- Main: C minus A in € a day, after all costs. Second: C minus B. Both two-sided, with Newey-West standard errors
  (7 lags) and a normal p, Holm-adjusted over the two. The curves win only if the mean of C minus A is above zero
  and its Holm-adjusted p is below 0.05.
- Shown with them: the share of the gap from A to D that C closes (on the totals), days and MWh out of balance, what
  they cost, the worst day, the mean of the worst 5% of days, max drawdown (largest fall of the running total from a
  high) and Sharpe (mean over standard deviation of € a day, times √365).

## Live

- Each morning after the price forecast, the curves for tomorrow are saved in `bids/live_curves.csv` with the time
  they were made, and never changed. In time means before 12:00 Danish time the day before delivery (the auction's
  gate closure). Live days start with the first day saved in time on or after 5 December 2026.
- A day saved late, and the days from 13 October 2026 (the battery's first live day) up to the first live day, are
  made afterwards and kept in `bids/live_curves_backfill.csv`. They are starred and not counted in the live test.
- Days are scored when their prices are out. Not shown until 1 June 2027, then judged with the tests above on all
  live days scored by then.

## Left out

Rounding to Nord Pool's 0.1 MW lots, block orders, intraday trading, reserves, and any effect of the battery's bids
on the price.

## Changed 4 Dec 2026: no live test

The bid curves are judged on the backtest only. Nothing is judged on 1 June 2027 and the live run stops. The curves
already saved stay in `bids/`.
