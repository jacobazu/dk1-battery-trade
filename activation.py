"""Energy from activations: what the capacity held for Energinet delivers when Energinet calls on it, and what that
earns. Counted afterwards on the saved plans, next to them; the saved files stay as they are.

- The battery's share of each call is pro rata: for aFRR up, activated MW / MW Energinet bought that hour; for
  mFRR up, DK1's activated up bids / DK1's offered up bids that quarter-hour.
- Paid the activation price: aFRR up's volume-weighted price, mFRR up's marginal price.
- The energy is bought back at the same quarter-hour's day-ahead price, with the round-trip loss, and wear is counted
  on it. Holding up reserve already keeps charge for a full hour and the battery can charge while holding it, so it
  never runs dry. FCR is taken as energy-neutral.
Writes results/activations_live.csv for the live and made-afterwards days of the mix and reserves only.
    python store.py && python activation.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import store
from battery import MOST, SETUP, allowed
from costs import costs
from opportunity.opportunity import PRODUCTS

HERE = Path(__file__).parent
OUT = HERE / "results" / "activations_live.csv"
C = costs()
WEAR = C["sell"] - C["buy"]


def quarters(d, col):
    """date -> 96 values, danish days with all 96 quarters only"""
    t = d["TimeUTC"].dt.tz_convert("Europe/Copenhagen")
    x = pd.DataFrame({"date": t.dt.tz_localize(None).dt.normalize(), "q": t.dt.hour * 4 + t.dt.minute // 15,
                      "v": pd.to_numeric(d[col], errors="coerce").to_numpy()})
    return {day: g.sort_values("q")["v"].to_numpy(float) for day, g in x.groupby("date")
            if len(g) == 96 and g["q"].nunique() == 96}


def inputs():
    """per day: the battery's share of each call and its price, for aFRR up and mFRR up, and the day-ahead price"""
    im = store.load("ImbalancePrice")
    mf = store.load("MfrrEnergyActivationMarket")
    af = store.load("AfrrReservesNordic")
    t = af["TimeUTC"].dt.tz_convert("Europe/Copenhagen")
    af = pd.DataFrame({"date": t.dt.tz_localize(None).dt.normalize(), "h": t.dt.hour, "v": af["UpProcuredMW"]})
    bought = {d: g.groupby("h")["v"].mean().reindex(range(24)).to_numpy(float) for d, g in af.groupby("date")}
    a_mw, a_pr = quarters(im, "aFRRUpMW"), quarters(im, "aFRRVWAUpEUR")
    m_pr = quarters(im, "mFRRMarginalPriceUpEUR")
    m_used, m_offered = quarters(mf, "mFRRLocalUpMW"), quarters(mf, "mFRROfferedUpMW")
    da = quarters(store.load("DayAheadPrices"), "DayAheadPriceEUR")
    out = {}
    for d in a_mw:
        if not all(d in x for x in (a_pr, m_pr, m_used, m_offered, da, bought)):
            continue
        hb = np.repeat(bought[d], 4)
        a = np.nan_to_num(np.clip(np.nan_to_num(a_mw[d]) / np.where(hb > 0, hb, np.nan), 0, 1))
        m = np.nan_to_num(np.clip(np.nan_to_num(m_used[d]) / np.where(m_offered[d] > 0, m_offered[d], np.nan), 0, 1))
        out[d] = {"a": a, "a_price": np.nan_to_num(a_pr[d]), "m": m, "m_price": np.nan_to_num(m_pr[d]),
                  "da": np.nan_to_num(da[d])}
    return out


def settle(cap, x, eff_rt=SETUP["eff_rt"], wear=WEAR):
    """€ from the activations of one day: cap is the hourly capacity held (24 x 3, FCR, aFRR up, mFRR up)"""
    c = np.repeat(np.clip(np.asarray(cap, float), 0, None), 4, axis=0)
    e_a = c[:, PRODUCTS.index("aFRR up")] * x["a"] * 0.25        # MWh delivered
    e_m = c[:, PRODUCTS.index("mFRR up")] * x["m"] * 0.25
    e = e_a + e_m
    pay = float(e_a @ x["a_price"] + e_m @ x["m_price"])
    back = float(e @ x["da"]) / eff_rt
    worn = wear * float(e.sum())
    return {"MWh": float(e.sum()), "paid": pay, "bought back": back, "wear": worn, "activations": pay - back - worn}


def held(folder):
    """the capacity each saved day held, live and made afterwards: date -> (24 x 3, kind)"""
    out = {}
    if folder == "opportunity":
        for tail, kind in (("", "live"), ("_backfill", "backfill")):
            f = HERE / "opportunity" / f"live_capacity{tail}.csv"
            if not f.exists():
                continue
            c = pd.read_csv(f, parse_dates=["date"])
            if "remake" in c:
                c = c[~c["remake"].fillna(False).astype(bool)]
            for d, g in c.groupby("date"):
                out.setdefault(d, (allowed(g.sort_values("hour")[PRODUCTS]), kind))
    else:
        for tail, kind in (("", "live"), ("_backfill", "backfill")):
            f = HERE / "reserves_only" / f"live_choice{tail}.csv"
            if not f.exists():
                continue
            for r in pd.read_csv(f, parse_dates=["date"]).itertuples():
                cap = np.zeros((24, 3)); cap[:, PRODUCTS.index(r.reserve)] = MOST[r.reserve]
                out.setdefault(r.date, (cap, kind))
    return out


def main():
    x = inputs()
    rows = []
    for name, folder in (("mix", "opportunity"), ("reserves only", "reserves_only")):
        for d, (cap, kind) in sorted(held(folder).items()):
            if d in x:
                rows.append({"date": d, "strategy": name, "kind": kind, **settle(cap, x[d])})
    out = pd.DataFrame(rows)
    num = ["MWh", "paid", "bought back", "wear", "activations"]
    out[num] = out[num].round(2)
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False, date_format="%Y-%m-%d")
    print(out.groupby("strategy")[num].mean().round(1).to_string())


if __name__ == "__main__":
    main()
