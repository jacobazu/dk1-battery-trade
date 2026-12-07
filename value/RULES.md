# What is the battery worth? Rules for the check against history

5 December 2026. Changes go in a new dated section below; this one is not edited.

## The price paths

- Valuation date 3 December 2026. Prices are DK1 day-ahead prices from Energi Data Service, per hour (quarter-hours
  averaged), in days of 24 hours, Danish time. The 23-hour day fills its missing hour from the hours on each side; the
  25-hour day averages its double hour.
- Each hour of a past day is written as a share of its calendar month's average price.
- A path is made of whole weeks, Monday to Sunday. Each week is drawn at random from the weeks of the two years before
  the period, starting within 21 days of the same day of the year. A day takes the hours of the same weekday.
- Each month of a path is its month level times those shares. Then every month is scaled so that its average over all
  paths is the month's target price.

## The check

- Period: 1 December 2025 to 30 November 2026. Weeks are drawn from 1 December 2023 to 30 November 2025 only.
- Month level and target: each month's real average price. 200 paths, numpy seed 1.
- Three measures, each over the 365 days of a path and over the real days:
  1. the daily highest minus lowest price, averaged over the days
  2. the share of hours with a price below zero
  3. the battery's best possible profit per day, averaged over the days: as in `battery.py` (1 MW / 2 MWh, 90% round
     trip, at most one cycle a day, empty at the start and end of the day), with that day's prices known, after the
     Nord Pool fee and wear in `costs.py` (no tariffs)
- A measure passes if the real value lies between the 5% and 95% points of the 200 paths.

## What it means

- If all three pass, the paths are used for the 2027 value.
- If one fails, the value is still worked out, but the page says which measure failed and that the value is not
  trusted.

## Changed 5 December 2026: wording

Where this file says the value is not trusted, the page says instead that the value rests on an assumption, and names
it: that the gaps between hours grow with the price level, as in the weeks the paths are drawn from. It also says
which measure failed.

## Changed 6 December 2026: the gaps between hours

The first attempt above failed the check on all three measures. This is a second attempt; the page shows both.

- Each hour of a past day is kept as its gap to its calendar month's average price.
- In a path, an hour is the path's month level plus that gap times (month level / old month average) to the power b,
  times the path's spread factor.
- b is how much the daily spread grows when the price level grows. For every month from January 2015 to November
  2026: the month's average daily highest minus lowest price and its average price, against the same month two years
  before. b is the slope of the change in log spread on the change in log price.
- The spread factor is one number per path, lognormal with mean 1. Its standard deviation in logs is that of the
  yearly averages of what the slope leaves unexplained, by the year of the later month.
- Then each month of a path is shifted, not scaled, so that its average over all paths is the month's target price.
- The check is the same as above: period, pool, 200 paths, seed 1, the three measures and when one passes. The first
  attempt's results are kept.
- The 2027 value and the hedge use the second attempt. The page names the assumption: the gaps between hours grow b as
  fast as the price level, the same in every year, plus a yearly spread factor; in the 2021-22 gas crisis they grew
  fully with the level.

## Changed 7 December 2026: drift, eight years, reserves

- With drift: as the second attempt, but the gaps between hours also grow with time at the same price level, by
  exp(c / 2) a year from the middle of the pool to each day. c is the constant in the fit for b: the log change in
  spread over two years when the level stays the same. The 2027 value is shown with and without it.
- Hours below zero stay as in the second attempt. Most of the 2027 hours below zero come from the month levels, which
  spread wide by the end of the year. To show it, the paths are also made with every month at its forward price.
- Eight years: the check above is also run for each 12 months from December 2018 to November 2026, the two years
  before as the pool, b, c and the spread factor from earlier months only, 100 paths, seed 1, for the second attempt
  and with drift. For each measure the page counts the years where the real value lies between the 5% and 95% points
  (about 7 of 8 if the paths are right) and between the 25% and 75% points (about 4 of 8).
- Reserves: each day of a path the battery either trades day-ahead, at the share of perfect foresight above, or sells
  1 MW of FCR, aFRR up or mFRR up, whichever paid most the day before (as in `reserves.py`; day-ahead on 1 January).
  A day's reserve prices are those of its pool day, or of the same weekday a year later, so all from December 2025 to
  November 2026. aFRR from 4 July 2025 to 16 January 2026 as on 26 November (`afrr_fix.py`). The page names the
  assumption: 2027 reserve prices look like those 12 months, the battery is paid the clearing price, and activation
  energy and wear while holding reserves are left out.
- The hedge is also worked out for the income with reserves.

## Changed 7 December 2026: month levels and falling reserve prices

- Month levels, how wide: for each 12 months from December 2017 to November 2026, the month-level model fitted on
  earlier months only, started at the last month, 4,000 draws, seed 0 (`levels.py`). The page shows the share of
  months whose real average lies between the 5% and 95% points. The model is not changed.
- Reserve prices: the 2027 value with reserves is also worked out with every reserve price times 0, 0.1 ... 1.2, and
  with each market's change from December 2024 - November 2025 to December 2025 - November 2026 applied once more.
  Same paths and the same pick of market the day before.

## Changed 7 December 2026: energy on reserve days

DK1's public activation data ends in 2024 for aFRR and March 2025 for mFRR, and there is none for FCR. So the value
with reserves is also worked out with 0, 0.5, 1, 1.5, 2 and 3 MWh delivered on each reserve day. Each MWh costs wear
(`costs.py`) and the 10% round-trip loss bought back at the day's average price. What the energy is paid is left out.
The cost also counts in the pick of market the day before.

## Changed 7 December 2026: FCR energy from the grid frequency

- FCR days now pay for their energy. For each day from December 2025 to November 2026, 1 MW of FCR delivers -(f - 50
  Hz) / 0.2 Hz MW, between -1 and 1, and nothing within 10 mHz of 50 Hz, from the continental European frequency at
  netztransparenz.de (one to four seconds). Summed per Danish day in `inputs/fcr_energy.csv`: MWh delivered (up) and
  taken (down). A FCR day costs wear on what it delivers plus up / 0.9 - down MWh at the path day's average price.
- The 0 to 3 MWh scale above now applies to aFRR and mFRR days only.
