"""Reserves only, live: the battery held for Energinet all day in one reserve, nothing else.

Morning, before the capacity auctions close (07:30): tomorrow goes to the reserve (FCR, aFRR up or mFRR up) that paid
most today, every hour as much as it may sell (battery.MOST). Saved to reserves_only/live_choice.csv once and never changed; a run after 07:25
saves nothing. Every run also scores the days whose prices are out: the chosen reserve's real hourly prices, added up.
    python reserves_only/live.py
    python reserves_only/live.py --backfill     days from 13 Oct 2026 not saved live, made afterwards, own file
"""
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "opportunity"))
from battery import MOST  # noqa: E402
from opportunity import PRODUCTS, reserve_prices  # noqa: E402

CHOICE, SCORED = HERE / "live_choice.csv", HERE / "live_scored.csv"
CHOICE_BF, SCORED_BF = HERE / "live_choice_backfill.csv", HERE / "live_scored_backfill.csv"
FIRST = pd.Timestamp("2026-10-13")   # the day-ahead trader's first live day


def day_totals(res, d):
    """€ for 1 MW held all day in each reserve on day d; nan where energinet published nothing"""
    g = res[res.date == d].set_index("hour").reindex(range(24))[PRODUCTS]
    return {k: (g[k].sum() if g[k].notna().any() else np.nan) for k in PRODUCTS}


def choose(res, d, made):
    """the row saved for day d, from what was known on the morning of d-1"""
    paid = day_totals(res, d - pd.Timedelta(days=1))
    known = {k: v for k, v in paid.items() if not np.isnan(v)}
    if not known:
        return None
    return {"made_utc": made, "date": d, "reserve": max(known, key=lambda k: known[k] * MOST[k]),
            **{f"{k} yesterday": round(v, 2) for k, v in paid.items()}}


def save(rows, path):
    old = pd.read_csv(path, parse_dates=["date"]) if path.exists() else pd.DataFrame()
    new = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).sort_values("date")
    new.to_csv(path, index=False, date_format="%Y-%m-%d")


def score(choice_file, out_file, res):
    """every saved day whose chosen reserve has prices: what it earned all day"""
    if not choice_file.exists():
        return
    ch = pd.read_csv(choice_file, parse_dates=["date"])
    rows = []
    for r in ch.itertuples():
        paid = day_totals(res, r.date)[r.reserve] * MOST[r.reserve]
        if not np.isnan(paid):
            rows.append({"date": r.date, "reserve": r.reserve, "paid": round(paid, 2)})
    old = pd.read_csv(out_file, parse_dates=["date"]) if out_file.exists() else pd.DataFrame(columns=["date"])
    new = [x for x in rows if x["date"] not in set(old["date"])]   # scored days stay as they are
    if new:
        out = pd.concat([old, pd.DataFrame(new)], ignore_index=True)
        out["date"] = pd.to_datetime(out["date"])
        out.sort_values("date").to_csv(out_file, index=False, date_format="%Y-%m-%d")
        print(out_file.name, len(new), "days scored")


def main():
    now = datetime.now(ZoneInfo("Europe/Copenhagen"))
    today = pd.Timestamp(now.date()); tomorrow = today + pd.Timedelta(days=1)
    backfill = "--backfill" in sys.argv
    start = FIRST - pd.Timedelta(days=1) if backfill else today - pd.Timedelta(days=10)
    res = reserve_prices(start=start.strftime("%Y-%m-%d"))
    made = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    live = pd.read_csv(CHOICE, parse_dates=["date"]) if CHOICE.exists() else pd.DataFrame(columns=["date"])

    if backfill:
        bf = pd.read_csv(CHOICE_BF, parse_dates=["date"]) if CHOICE_BF.exists() else pd.DataFrame(columns=["date"])
        have = set(live["date"]) | set(bf["date"])
        # tomorrow too once its morning is gone
        last = tomorrow if now.hour * 100 + now.minute >= 725 else today
        rows = [choose(res, d, "backfilled " + made) for d in pd.date_range(FIRST, last) if d not in have]
        rows = [r for r in rows if r]
        if rows:
            save(rows, CHOICE_BF)
        print(len(rows), "days made afterwards")
    elif now.hour * 100 + now.minute >= 725:
        print(f"{now:%H:%M}: after 07:25, the capacity auctions close at 07:30. nothing saved for {tomorrow:%d %b}")
    elif tomorrow in set(live["date"]):
        print(f"reserve for {tomorrow:%d %b} already saved")
    else:
        row = choose(res, tomorrow, made)
        if row is None:
            print(f"no reserve prices today, nothing saved for {tomorrow:%d %b}")
        else:
            save([row], CHOICE)
            print(f"saved {row['reserve']} for {tomorrow:%d %b}")

    score(CHOICE, SCORED, res)
    score(CHOICE_BF, SCORED_BF, res)


if __name__ == "__main__":
    main()
