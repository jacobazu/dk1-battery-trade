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
