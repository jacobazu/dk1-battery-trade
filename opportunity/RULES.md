# What does it cost a battery to help Energinet?

Written and committed before anything was run (12 November 2026).

## Question

A DK1 battery can keep power free for Energinet (FCR, aFRR up, mFRR up) and be paid for the capacity, or use that power
in the day-ahead market. Holding capacity costs day-ahead profit: the battery must keep power and charge free. How
much, in which hours, and does splitting the day between the two beat both of today's rules?

## Battery

1 MW / 2 MWh, 90% round trip, at most one full cycle a day, fees and 20 €/MWh wear on each MWh sold (the main case in
this repo). Day-ahead only starts and ends the day empty, as in the rest of the repo. Holding capacity at midnight needs
charge, so in the split day the battery ends the day with at least the charge it started with (added before any run,
12 November 2026).

## Holding capacity, per hour

Energinet's limits for a battery that can run empty ([prequalification document, November
2025](https://en.energinet.dk/media/fm1pgsez/prequalification-of-units-and-agggegated-portfolios-november-2025.pdf), section 10.1):

- Power: each MW of FCR takes 1.25 MW, so at most 0.8 MW is sold. Day-ahead discharge plus what is held ≤ 1 MW.
  Day-ahead charging plus what is held ≤ 1 MW too: FCR works both ways, and aFRR and mFRR need the same power free to
  buy back the energy they deliver.
- Charge: at the start of an hour the battery holds enough to deliver aFRR up and mFRR up for the full hour, and FCR for
  half an hour. For FCR it also keeps room to take in half an hour of charging.
- aFRR and mFRR: up to 1 MW, with a recharging plan that Energinet has approved. Without one, 2 MWh is enough for 0.5 MW of
  aFRR (4 hours) or 0.25 MW of mFRR (8 hours).
- Up to the end of December 2026 the plans sold up to 1 MW of FCR and kept 15 minutes. Those saved choices stay as they
  are, and are scored cut down to the limits above.
- Price taker: capacity is paid the hourly clearing price. Activation energy is not paid or counted.

## Information, in two steps (corrected 12 November 2026, see below)

- 07:15 the day before, capacity: Energinet's capacity auctions close around 07:30 (FCR 08:00), before the price
  forecast is out. So the capacity for day D is chosen on what is known then: D-1's day-ahead prices as D's, and D-1's
  reserve prices.
- About 10:30, the day-ahead plan: with the capacity fixed, the price repo's ensemble forecast plans day-ahead
  trading in the power and charge that are left.
- Both are then paid at the real prices of day D.

Correction: the first run (early on 12 November) chose the capacity on the 10:30 price forecast, which doesn't exist at 07:15.
It gave 650 € a day. It stays in results/daily.csv as "split, forecast at 07:15 (not possible)", but the test uses the
corrected rule.

Exception from 23 November 2026: Energinet's FCR prices (FcrDK1) stopped after 21 November. A day whose morning has no
price at all for a product is still saved, with no capacity in that product and the product named in the column
"missing". Those days are scored as they are and marked on the page. When the prices come back, the days are made
again as they would have been with them, saved apart as backfilled, and the live days stay as saved.

## Compared

1. Day-ahead only (this repo's plan).
2. Whole day in the market that paid most on D-1.
3. Split day: the two steps above.

Main test: 3 against 2, € per day, Newey-West t with 7 lags. Split day wins only if t > 2.

## The opportunity cost

For each day and hour: the day-ahead profit lost by holding 1 MW of aFRR up in that hour alone, everything else as in
rule 1. Both plans are made on the real prices, so the number is what the hour is worth, not a forecast error. Shown by hour of day, next to the aFRR up price for that hour.

## Left out, said on the page

Activation energy and its pay, wear from activations, bids that don't clear, intraday trading.
