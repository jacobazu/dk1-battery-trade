# DK1 battery

A simulated 1 MW / 2 MWh battery in DK1, traded three ways on the same days, each using only what is known when it
decides:

- Day-ahead only: buys and sells on my [DK1 price forecast](https://codeberg.org/jacobazu/dk1-price-forecasting).
- Energinet only: each day the reserve (FCR, aFRR up or mFRR up) that paid most the day before.
- Day-ahead + Energinet: at 07:30 the day before, capacity for Energinet hour by hour, then day-ahead in what is
  left. Runs live every day.

Page: [jacobq.dk/dk1-battery-trade](https://jacobq.dk/dk1-battery-trade/)

## Backtest

2 Oct 2025 to 8 Dec 2026, 418 days at quarter-hours, after fees and wear
([results/backtest_summary.csv](results/backtest_summary.csv)):

| | € a day | Of perfect foresight |
|---|---|---|
| Day-ahead only | 170 | 21% |
| Energinet only | 521 | 65% |
| Day-ahead + Energinet | 605 | 75% |
| Perfect foresight | 802 | |

Day-ahead alone made 12% of what day-ahead + Energinet made in late 2025 and 44% in summer 2026, as reserve prices fell.

## Live

Day-ahead only since 13 Oct 2026, day-ahead + Energinet since 15 Nov 2026. Each plan is saved before the auction it is for.
Days made afterwards are in their own files and starred on the page.

## Assumptions

- The battery takes the market price and doesn't move it.
- Reserves pay the clearing price for capacity. Energy from activations isn't counted; the backtest has it as a range
  ([backtest.py](backtest.py)).
- Back at the charge it started with by midnight, at most one full cycle a day.
- Left out: an aggregator's fee, Energinet's prequalification and the grid company's approval it waits on, bids that
  don't clear.

## Costs

- Nord Pool fee: 0.055 €/MWh bought or sold ([fee schedule 2026](https://www.nordpoolgroup.com/4a7ad8/globalassets/trading-and-services/nord-pool-fee-schedule-2026-nordic-and-baltic-market.pdf)).
- Wear: 20 €/MWh sold, my assumption. A system cost about $177/kWh in Europe in 2025 ([BNEF](https://www.energy-storage.news/?p=92133)); over about 6,000 full cycles that is about $30/MWh. Pricing wear per MWh is how [Modo Energy](https://ercotforecastdocs.modoenergy.com/docs/battery-degradation) does it.
- No grid tariffs or taxes. DKK to EUR at 7.46.

## License

Code: [MIT](LICENSE). Not trading advice.

Prices from [Energi Data Service](https://www.energidataservice.dk) (Energinet), used under "Conditions for use of Danish public-sector data". Not covered by the MIT License or endorsed by Energinet.
