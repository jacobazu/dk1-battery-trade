# DK1 battery trading

Python on top of my [DK1 price forecasts](https://github.com/jacobazu/dk1-price-forecasting) (R). It plans a 2 MWh / 1 MW battery from each day's forecast and measures the risk of the plan. On the dashboard you pick the forecast: the ensemble (the default) or one of the three models alone, to compare.

Dashboard: [jacobazu.github.io/dk1-battery-trade](https://jacobazu.github.io/dk1-battery-trade/)

Methods: [one page (PDF)](notes/method.pdf)

## Live first

The dashboard's main page shows only the paper P&L since 13 Oct 2026, planned on forecasts saved before each auction. The backtest is on its own page, and is probably a bit flattering since I built the plan with that period in view.

## Day-ahead or Energinet's reserves

Instead of trading, the battery can keep power free for Energinet (FCR, aFRR, mFRR) and be paid for standing ready. Rules in
[opportunity/RULES.md](opportunity/RULES.md). Backtest, 1 MW, 19 Nov 2025 to
10 Oct 2026, a day after fees and wear:

| Rule | € a day |
|---|---|
| Day-ahead trading only | 177 |
| The whole day in the market that paid most yesterday | 521 |
| Split hour by hour: capacity chosen at 07:15, before Energinet's auctions, day-ahead in the rest | 634 |

- The split beats one market a day by 112 € a day (Newey-West t = 6.5).
- Holding power for Energinet is cheap in the evening peak and dear in the morning: the day-ahead profit given up for
  1 MW of aFRR is about 40 € an hour at 08:00–10:00 and under 15 € at 17:00–20:00, when aFRR pays 30–40 €.
- A first version chose the capacity on the 10:30 price forecast, which isn't out before the 07:30 auctions. It gave
  650 € a day. The corrected rule is the one that counts.
- Price taker: DK1's reserve markets are small, and activation energy isn't counted.
- Runs live as a paper trade from 14 Nov 2026: the capacity is saved each morning before the auctions and scored when
  the day is over (the Helping Energinet tab on the dashboard).

## A better guess of tomorrow's reserve prices

The split day picks its capacity on yesterday's reserve prices. Two other guesses
([reserve_forecast/RULES.md](reserve_forecast/RULES.md)), 415 days from 2 Oct 2025 to 25 Nov 2026, € a day:

| Guess | € a day |
|---|---|
| Yesterday (now) | 606 |
| Median of the last 7 days | 575 |
| A small ridge model | 586 |
| Knowing the real prices | 744 |

Neither beats yesterday. The median is off by less on aFRR and mFRR but smooths away the spikes that pay most. Both
keep running live next to the split day, judged 1 Mar 2027.

## Are batteries eating their own prices?

What 1 MW earns in each market, month by month since Jul 2023 ([cannibal/results/monthly.csv](cannibal/results/monthly.csv)),
€ a day:

| | Oct 2024 | Oct 2025 | Oct 2026 |
|---|---|---|---|
| aFRR up | 2,079 | 449 | 180 |
| FCR | 341 | 373 | 386 |
| mFRR up | 28 | 222 | 187 |
| Day-ahead, best cycle with hindsight | 185 | 174 | 231 |

- aFRR up fell about 90% in two years while Energinet buys the same 90-100 MW. That is what new batteries
  competing for a fixed need looks like, but nothing here says who bid.
- FCR has no trend, only summer highs. Most of DK1's FCR is bought abroad, so the price is set in a much bigger market.
  The share bought inside DK1 went from about 10% to 30-40% since Apr 2025.
- Day-ahead spreads grew, mostly in summer.
- No public month-by-month count of DK1 batteries, so this is the price side only.

## Bid curves instead of fixed volumes

The battery bids fixed volumes in the day-ahead auction. It could bid a curve for each hour instead: sell more if the
price clears higher. I pick the curves with a two-stage stochastic program over up to 250 price scenarios, as Fleten
and Kristoffersen (2007) did for a Nordic hydropower producer. One curve per hour has to work in every scenario:
whatever clears, the battery must be able to deliver it and be empty at the start and end of the day. Rules:
[bids/RULES.md](bids/RULES.md).

Backtest, 327 days from 18 Nov 2025 to 10 Oct 2026, scored per quarter-hour, € a day after fees and wear:

| Bid | € a day |
|---|---|
| Fixed volumes, today's plan | 176.64 |
| Fixed volumes, planned on the average of the scenarios | 176.90 |
| Curves | 176.88 |
| Perfect foresight | 188.72 |

- Every curve came out flat, all 7,848 hours, so the curves were the same as fixed volumes. They don't beat today's
  plan (+0.24 € a day, Holm-adjusted p = 0.62).
- A sloped curve sells more, or buys less, when its hour clears high. Then the charge left at midnight depends on the
  prices, but the battery has to be empty at midnight in every scenario. The program chose flat curves every time.
- A hydro producer can keep water for the next day, so its curves can slope.
- Left out: a value for charge left at midnight, Nord Pool's block and linked orders, intraday.

## What the battery is worth in 2027

I valued the same battery for 2027 from the DK1 forward prices of 3 Dec 2026
([page](https://jacobazu.github.io/dk1-battery-trade/value.html), [code](value/)). 500 price paths: each month moves
around its forward, and each day is a real day from the two years before. The gaps between hours grow 0.65 as fast as
the price level, measured on DK1 since 2015. € a day after fees and wear:

| | € a day |
|---|---|
| On the forward curve | 236 |
| On the paths, prices known each day | 236 |
| Spreads keep growing, about 24% every two years | 293 |
| Plus reserves, on the days they paid most the day before | 484 |

- Reacting to prices adds almost nothing over the forward curve. The battery is empty at midnight, so each day stands
  alone.
- Selling month and quarter forwards removes 53% of the variance of day-ahead income. With reserves, only 11%.
- In 6 of 8 years from 2019 to 2026 the real spread and profit fell inside the paths' 5-95% range if spreads keep
  growing, and in 5 of 8 if not. The misses are 2020 and the 2021-22 gas crisis.
- Reserves assume their prices stay as in Dec 2025 to Nov 2026. At half those prices the value is 274 € a day. Below
  30% it is day-ahead only.
- FCR days deliver the energy the grid frequency asked for, about 0.9 MWh a day out and 1.0 back in. With wear that
  costs about 5 € a FCR day. For aFRR and mFRR the energy isn't public, so each MWh a day is shown to take about
  12 € a day off.

Could be improved: the paths' month levels are tested starting from the last month, not from forward prices, because
there is no free history of DK1 forward prices. A year of saved daily settlements would allow that test.

## Where the costs come from

- Nord Pool fee: 0.055 €/MWh bought or sold ([fee schedule 2026](https://www.nordpoolgroup.com/4a7ad8/globalassets/trading-and-services/nord-pool-fee-schedule-2026-nordic-and-baltic-market.pdf)). The yearly fee is left out.
- Wear: 20 €/MWh sold, my assumption. A system cost about $177/kWh in Europe in 2025 ([BNEF](https://www.energy-storage.news/?p=92133)). Over about 6,000 full cycles, also my assumption, that is about $30/MWh. The backtest also tries 10 and 40. Pricing wear per MWh in the plan is how [Modo Energy](https://ercotforecastdocs.modoenergy.com/docs/battery-degradation) does it.
- Energinet's tariffs, side case only: 11.5 øre/kWh charging, 1.03 øre/kWh discharging ([tariff catalogue 2026](https://www.energinet.dk/media/ikylsqle/energinets-tarifkatalog-2026.pdf)). It isn't clear a battery like this pays them. Local grid tariffs and taxes are left out.
- DKK to EUR at 7.46.

## License

Code: [MIT](LICENSE). Not trading advice.

Prices from [Energi Data Service](https://www.energidataservice.dk) (Energinet), used under "Conditions for use of Danish public-sector data". Not covered by the MIT License or endorsed by Energinet.

Grid frequency from [netztransparenz.de](https://www.netztransparenz.de) (the German grid operators), used only to
work out the daily FCR energy in [value/inputs/fcr_energy.csv](value/inputs/fcr_energy.csv); the frequency itself is
not in this repo.

Energinet changed DK1's past aFRR prices for 4 Jul 2025 to 16 Jan 2026 in early December 2026. They no longer match
ENTSO-E's, and it is reported to Energinet. Until it's fixed, this repo uses those hours as they were on 26 Nov
([afrr_fix.py](afrr_fix.py)).
