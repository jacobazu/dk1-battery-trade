"""2027 forward curve per hour from one day's DK1 forward prices (inputs/forwards.csv). Writes
results/forward_months.csv and results/forward_curve.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

from prices import TZ, hourly

HERE = Path(__file__).parent
OUT = HERE / "results"
YEAR = 2027
FROM, TO = "2015-01-01", "2026-12-01"  # price history, up to the valuation date's month
SHAPE_FROM = "2023-12-01"              # hourly shape from the last three years


def kind(r):
    days = (r["end"] - r["start"]).days
    return "month" if days <= 31 else "quarter" if days <= 92 else "year"


def months_of(r):
    return list(range(r["start"].month, r["end"].month if r["end"].year == YEAR else 13))


f = pd.read_csv(HERE / "inputs/forwards.csv", parse_dates=["start", "end"])
f["kind"] = f.apply(kind, axis=1)
day = f["trade_date"].iloc[0]

hist = hourly(FROM, TO)
loc = hist.index.tz_convert(TZ)
h = pd.DataFrame({"p": hist.to_numpy(), "year": loc.year, "month": loc.month, "we": loc.dayofweek >= 5,
                  "hour": loc.hour})
print(f"history: {len(h)} hours, {loc[0]:%Y-%m-%d} to {loc[-1]:%Y-%m-%d}")

# how a month sits inside its quarter: month average over quarter average, median of 2015-2025
h["q"] = (h["month"] - 1) // 3
mm = h.groupby(["year", "month", "q"])["p"].mean().rename("m").reset_index()
qq = h.groupby(["year", "q"])["p"].mean().rename("qm").reset_index()
mm = mm.merge(qq, on=["year", "q"])
pattern = mm[mm["year"] <= 2025].assign(r=lambda x: x["m"] / x["qm"]).groupby("month")["r"].median()

# 2027 in danish time
idx = pd.date_range(f"{YEAR}-01-01", f"{YEAR + 1}-01-01", freq="h", tz=TZ, inclusive="left")
n = pd.Series(1, index=idx).groupby(idx.month).sum()

price = pd.Series(np.nan, index=range(1, 13))
how = pd.Series("", index=range(1, 13))
for _, r in f[(f["kind"] == "month") & f["price"].notna()].iterrows():
    price[r["start"].month], how[r["start"].month] = r["price"], "month"
for _, r in f[f["kind"] == "quarter"].iterrows():
    ms = months_of(r)
    free = [m for m in ms if np.isnan(price[m])]
    if not free:
        continue
    known = [m for m in ms if m not in free]
    # the free months together make up the rest of the quarter
    rest = (r["price"] * n[ms].sum() - (price[known] * n[known]).sum()) / n[free].sum()
    price[free] = rest * pattern[free] * n[free].sum() / (pattern[free] * n[free]).sum()
    how[free] = f"{r['contract']}, split by month pattern"

# hourly shape: price over its month's average, by month, weekday or weekend, and hour
s = h[loc >= pd.Timestamp(SHAPE_FROM, tz=TZ)].copy()
s["mu"] = s.groupby(["year", "month"])["p"].transform("mean")
t = s.groupby(["month", "we", "hour"])[["p", "mu"]].sum()
shape = t["p"] / t["mu"]

c = pd.DataFrame({"month": idx.month, "we": idx.dayofweek >= 5, "hour": idx.hour}, index=idx)
c["shape"] = shape.reindex(pd.MultiIndex.from_frame(c[["month", "we", "hour"]])).to_numpy()
assert c["shape"].notna().all()
c["price"] = price.reindex(c["month"]).to_numpy() * c["shape"] / c.groupby("month")["shape"].transform("mean")

OUT.mkdir(exist_ok=True)
eex = {r["start"].month: r["eex"] for _, r in f[f["kind"] == "month"].iterrows()}
months = pd.DataFrame({"trade_date": day, "month": range(1, 13), "hours": n.to_numpy(),
                       "price": price.round(2).to_numpy(), "how": how.to_numpy()})
months["eex"] = months["month"].map(eex)  # eex's own dk1 month, where it lists one
months.to_csv(OUT / "forward_months.csv", index=False)
pd.DataFrame({"time_utc": idx.tz_convert("UTC").strftime("%Y-%m-%d %H:%M"), "time_dk": idx.strftime("%Y-%m-%d %H:%M"),
              "price": c["price"].round(2).to_numpy()}).to_csv(OUT / "forward_curve.csv", index=False)

print(f"forward prices of {day}")
print(months.to_string(index=False))
for _, r in f[f["kind"].isin(["quarter", "year"])].iterrows():
    ms = months_of(r)
    print(f"{r['contract']}: contract {r['price']:.2f}, months {(price[ms] * n[ms]).sum() / n[ms].sum():.2f}")
spread = c.groupby(c.index.date)["price"].agg(lambda x: x.max() - x.min())
print("daily max minus min, median by month:",
      spread.groupby(pd.to_datetime(spread.index).month).median().round(1).to_dict())
print(f"hours below zero: {(c['price'] < 0).sum()}, curve average {c['price'].mean():.2f}")
