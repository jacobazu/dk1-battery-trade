# DK1 battery

A simulated 1 MW / 2 MWh battery in DK1, traded three ways on the same days, each using only what is known when it
decides:

- Day-ahead only: buys and sells on my [DK1 price forecast](https://github.com/jacobazu/dk1-price-forecasting).
- Reserves only: held for Energinet, each day in the reserve (FCR, aFRR up or mFRR up) that would have paid it most
  the day before.
- Mix: at 07:30 the day before, capacity for Energinet hour by hour, then day-ahead in what is left.

Page: [jacobq.dk/dk1-battery-trade](https://jacobq.dk/dk1-battery-trade/)

## Backtest

3 Oct 2025 to 9 Dec 2026, 421 days at quarter-hours, after fees and wear
([results/backtest_summary.csv](results/backtest_summary.csv)). Each against its own perfect foresight: the same
strategy planned on the real prices.

| | € a day | Of perfect foresight |
|---|---|---|
| Day-ahead only | 170 | 85% |
| Reserves only | 477 | 84% |
| Mix | 550 | 74% |
| Reserves only, with activations | 593 | 81% |
| Mix, with activations | 633 | 66% |

## Live

Day-ahead only since 13 Oct 2026, the mix since 15 Nov 2026, reserves only from 11 Dec 2026.
Days made afterwards are kept in their own files.

## Assumptions

- The battery takes the market price and doesn't move it.
- Reserves pay the clearing price for capacity. Energy from activations is counted apart, as "with activations"
  ([activation.py](activation.py)): the battery's share of each call pro rata to Energinet's activated volumes, paid
  the activation price, bought back at the same quarter-hour's day-ahead price with the loss and wear. FCR is taken as
  energy-neutral.
- Back at the charge it started with by midnight, at most one full cycle a day.
- Sells at most 0.8 MW of FCR, with half an hour of charge kept each way: Energinet's
  [limits](https://en.energinet.dk/media/fm1pgsez/prequalification-of-units-and-agggegated-portfolios-november-2025.pdf)
  for a battery this small (section 10.1). A full MW of aFRR or mFRR takes a recharging plan Energinet has approved,
  with the same power kept free to buy the energy back.
- Left out: an aggregator's fee, getting those approvals and the grid company's, bids that don't clear.

## Costs

- Nord Pool fee: 0.055 €/MWh bought or sold ([fee schedule 2026](https://www.nordpoolgroup.com/4a7ad8/globalassets/trading-and-services/nord-pool-fee-schedule-2026-nordic-and-baltic-market.pdf)).
- Wear: 20 €/MWh sold, my assumption. A system cost about $177/kWh in Europe in 2025 ([BNEF](https://www.energy-storage.news/?p=92133)); over about 6,000 full cycles that is about $30/MWh. Pricing wear per MWh is how [Modo Energy](https://ercotforecastdocs.modoenergy.com/docs/battery-degradation) does it.
- No grid tariffs or taxes. DKK to EUR at 7.46.

## License

Code: [MIT](LICENSE). Not trading advice.

Prices from [Energi Data Service](https://www.energidataservice.dk) (Energinet), used under "Conditions for use of Danish public-sector data". Not covered by the MIT License or endorsed by Energinet.
