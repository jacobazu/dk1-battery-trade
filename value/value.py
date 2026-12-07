"""2027 value of the battery: intrinsic on the forward curve, total over the price paths with each day's prices known.
With drift: the same paths with gaps that grow with time. With reserves: each day the market that paid most the day
before, day-ahead or 1 MW in FCR, aFRR up or mFRR up (7 Dec 2026). Writes results/value.csv, value_months.csv,
value_paths.csv and value_markets.csv. Reserve prices scaled, and each market's change over the last year once more:
value_reserve_prices.csv (7 Dec 2026). FCR days pay wear on the energy they deliver and buy back what they lose at the
day's average price, from the grid frequency (inputs/fcr_energy.csv, 7 Dec 2026). aFRR and mFRR days with 0 to 3 MWh
delivered: value_reserve_costs.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from paths import paths_2027
from prices import days
from solve import solve
from battery import SETUP  # noqa: E402  (parent folder, added by solve)
from costs import WEAR  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "results"
N = 500
RATE = 0.056                         # a year, as in ppa
VALUED = pd.Timestamp("2026-12-03")
RESERVES = ["FCR", "aFRR up", "mFRR up"]
LAST = ("2025-12-01", "2026-12-01")  # reserve prices from the last 12 months
CACHE = HERE / "cache" / "reserves.csv"
FCR = HERE / "inputs" / "fcr_energy.csv"     # MWh a day 1 MW of FCR delivers (up) and takes (down), from frequency


def reserve_cache():
    if not CACHE.exists():
        sys.path.append(str(HERE.parent))
        from reserves import reserves
        r = reserves()
        r.index = pd.to_datetime(r.index)
        CACHE.parent.mkdir(exist_ok=True)
        r.to_csv(CACHE)
    return pd.read_csv(CACHE, index_col=0, parse_dates=True)


def reserve_trend():
    """each market: last 12 months' average over the 12 months before"""
    r = reserve_cache()
    a = r.loc[(r.index >= LAST[0]) & (r.index < LAST[1]), RESERVES].mean()
    b = r.loc[(r.index >= "2024-12-01") & (r.index < LAST[0]), RESERVES].mean()
    return (a / b).to_numpy()


def reserve_prices():
    """€ a day for 1 MW in each reserve market, by danish date (reserves.py, aFRR as in afrr_fix.py)"""
    r = reserve_cache()
    return r.loc[(r.index >= LAST[0]) & (r.index < LAST[1]), RESERVES]


def reserve_dates(pool_days):
    """each path day's reserve day: its pool day, or the same weekday a year later"""
    d = pd.DatetimeIndex(pool_days.ravel())
    d = d.where(d >= LAST[0], d + pd.Timedelta(days=364))
    return d.where(d >= LAST[0], d + pd.Timedelta(days=7))


def fcr_cost(pool_days, price):
    """€ per path day on FCR: wear on the MWh delivered, and the energy lost bought back at the day's average price"""
    f = pd.read_csv(FCR, index_col=0, parse_dates=True).reindex(reserve_dates(pool_days))
    up, down = (f[c].to_numpy().reshape(pool_days.shape) for c in ["up_mwh", "down_mwh"])
    assert not np.isnan(up).any()
    return WEAR * up + price * (up / SETUP["eff_rt"] - down)


def with_reserves(da, pool_days, fcr, scale=1.0, other=0.0):
    """per path day: income from the market that paid most the day before (day-ahead on 1 Jan), and which.
    fcr: FCR's energy cost per path day; other: the same for aFRR and mFRR"""
    r = reserve_prices()
    res = r.reindex(reserve_dates(pool_days)).to_numpy().reshape(pool_days.shape + (len(RESERVES),)) * scale
    assert not np.isnan(res).any()
    res = res - np.stack([fcr, *np.broadcast_to(other, (2,) + fcr.shape)], axis=2)
    opt = np.concatenate([da[..., None], res], axis=2)        # paths x days x markets
    pick = np.zeros(da.shape, dtype=int)
    pick[:, 1:] = opt[:, :-1].argmax(axis=2)
    return np.take_along_axis(opt, pick[..., None], axis=2)[..., 0], pick


def main():
    curve = pd.read_csv(OUT / "forward_curve.csv")
    c = days(pd.Series(curve["price"].to_numpy(), index=pd.to_datetime(curve["time_utc"], utc=True)))
    assert len(c) == 365
    intr = solve(c.to_numpy())[0]

    p, dates, pool_days = paths_2027(n=N)
    prof, gross, swing, net = solve(p)
    drift = solve(paths_2027(n=N, drift=True)[0])[0]
    month = dates.month.to_numpy()
    disc = (1 + RATE) ** -((dates - VALUED).days.to_numpy() / 365)

    # share of perfect foresight the battery's own plan reaches, after costs (bid curve backtest, hourly scoring)
    s = pd.read_csv(HERE.parent / "bids/results/summary.csv")
    s = s[s["scoring"] == "hour"].set_index("arm")["per_day"]
    share = s["A"] / s["D"]

    year = prof.sum(axis=1)
    fcr = fcr_cost(pool_days, p.mean(axis=2))
    mix, pick = with_reserves(share * prof, pool_days, fcr)
    ymix, ydrift = mix.sum(axis=1), drift.sum(axis=1)
    rows = [
        ("intrinsic", intr.mean(), intr.sum(), (intr * disc).sum()),
        ("total", year.mean() / 365, year.mean(), (prof * disc).sum(axis=1).mean()),
        (f"total at {share:.0%} of perfect foresight", share * year.mean() / 365, share * year.mean(),
         share * (prof * disc).sum(axis=1).mean()),
    ]
    rows.append(("extrinsic", rows[1][1] - rows[0][1], rows[1][2] - rows[0][2], rows[1][3] - rows[0][3]))
    rows.append(("total with drift", ydrift.mean() / 365, ydrift.mean(), (drift * disc).sum(axis=1).mean()))
    rows.append((f"with reserves, day-ahead at {share:.0%}", ymix.mean() / 365, ymix.mean(),
                 (mix * disc).sum(axis=1).mean()))
    v = pd.DataFrame(rows, columns=["value", "per_day", "year", "present_value"])
    v["year_p5"] = [np.nan, np.quantile(year, 0.05), share * np.quantile(year, 0.05), np.nan,
                    np.quantile(ydrift, 0.05), np.quantile(ymix, 0.05)]
    v["year_p95"] = [np.nan, np.quantile(year, 0.95), share * np.quantile(year, 0.95), np.nan,
                     np.quantile(ydrift, 0.95), np.quantile(ymix, 0.95)]
    v.round(2).to_csv(OUT / "value.csv", index=False)

    by = pd.DataFrame({"month": range(1, 13)})
    by["intrinsic"] = [intr[month == m].sum() for m in range(1, 13)]
    mon = np.stack([prof[:, month == m].sum(axis=1) for m in range(1, 13)], axis=1)  # paths x months
    by["total"], by["p5"], by["p95"] = mon.mean(axis=0), np.quantile(mon, 0.05, axis=0), np.quantile(mon, 0.95, axis=0)
    by["with_reserves"] = [mix[:, month == m].sum(axis=1).mean() for m in range(1, 13)]
    by.round(1).to_csv(OUT / "value_months.csv", index=False)

    mk = ["day-ahead"] + RESERVES
    pd.DataFrame({"market": mk, "share_of_days": [(pick == k).mean() for k in range(len(mk))],
                  "income": [(mix * (pick == k)).sum(axis=1).mean() for k in range(len(mk))],
                  "last_year_change": [np.nan, *(reserve_trend() - 1)],
                  "energy_cost_a_day": [np.nan, fcr[pick == 1].mean(), np.nan, np.nan]}
                 ).round(3).to_csv(OUT / "value_markets.csv", index=False)

    # reserve prices times k, and each market's last-year change once more
    rs = [(f"{k:.1f}", k) for k in np.arange(0, 1.21, 0.1)] + [("trend", reserve_trend())]
    out = []
    for name, k in rs:
        x, pk = with_reserves(share * prof, pool_days, fcr, k)
        out.append({"reserve_prices": name, "per_day": x.sum(axis=1).mean() / 365,
                    "year_p5": np.quantile(x.sum(axis=1), 0.05), "reserve_days": (pk > 0).mean()})
    pd.DataFrame(out).round(3).to_csv(OUT / "value_reserve_prices.csv", index=False)

    # aFRR and mFRR days: MWh delivered, with wear and the loss bought back at the day's average price
    per_mwh = WEAR + (1 / SETUP["eff_rt"] - 1) * p.mean(axis=2)
    out = []
    for mwh in [0, 0.5, 1, 1.5, 2, 3]:
        x, pk = with_reserves(share * prof, pool_days, fcr, other=mwh * per_mwh)
        out.append({"mwh_a_day": mwh, "per_day": x.sum(axis=1).mean() / 365, "reserve_days": (pk > 0).mean()})
    pd.DataFrame(out).round(3).to_csv(OUT / "value_reserve_costs.csv", index=False)

    # per path and month, for the hedge: income, price times sale, swings times sale, net sale, average price
    cols = {"path": np.arange(N), "year": year, "year_with_reserves": ymix}
    for m in range(1, 13):
        sel = month == m
        cols[f"income_{m}"] = prof[:, sel].sum(axis=1)
        cols[f"gross_{m}"] = gross[:, sel].sum(axis=1)
        cols[f"swing_{m}"] = swing[:, sel].sum(axis=1)
        cols[f"net_{m}"] = net[:, sel].sum(axis=1)
        cols[f"reserves_{m}"] = mix[:, sel].sum(axis=1)
        cols[f"price_{m}"] = p[:, sel, :].mean(axis=(1, 2))
    pd.DataFrame(cols).round(2).to_csv(OUT / "value_paths.csv", index=False)

    print(f"{N} paths, share of perfect foresight {share:.3f}")
    print(v.round(1).to_string(index=False))
    print(by.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
