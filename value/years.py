"""The check against history over eight years, Dec 2018 to Nov 2026 (7 Dec 2026). Each 12 months, at their real
monthly averages, weeks from the two years before, b, c and the spread factor from the months before only. Second
attempt and the same with drift. Writes results/years.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

from paths import draw, growth, measures, month_avg, resize, shift_to_target, spread_model
from prices import days, history
from solve import solve

OUT = Path(__file__).parent / "results"
N, SEED = 100, 1
YEARS = range(2019, 2027)  # 12 months to the end of November


def paths(w, real, start, drift):
    b, sd, *_, c = spread_model(w, before=pd.Period(start, "M"))
    month = real.index.month.to_numpy()
    target = real.mean(axis=1).groupby(month).mean()
    pool = (w.index >= start - pd.DateOffset(years=2)) & (w.index < start)
    r, m = w[pool], month_avg(w)[pool]
    rng = np.random.default_rng(SEED)
    idx = draw(r.index, real.index, N, rng)
    level = np.broadcast_to(target.reindex(month).to_numpy()[None, :], idx.shape)
    factor = np.exp(rng.normal(0, sd, N) - sd ** 2 / 2)
    grow = growth(real.index, r.index, c) if drift else 1.0
    p = resize(r.to_numpy()[idx], m.to_numpy()[idx], level, b, factor, grow)
    return shift_to_target(p, month, target), b, c


if __name__ == "__main__":
    w = days(history())
    rows = []
    for y in YEARS:
        start = pd.Timestamp(f"{y - 1}-12-01")
        real = w[(w.index >= start) & (w.index < pd.Timestamp(f"{y}-12-01"))]
        (p1, b, c), (p2, _, _) = paths(w, real, start, False), paths(w, real, start, True)
        prof = solve(np.concatenate([p1, p2]))[0].mean(axis=1)
        rs, rn = measures(real.to_numpy()[None])
        rp = solve(real.to_numpy()[None])[0].mean()
        for model, p, pr in [("Second attempt", p1, prof[:N]), ("With drift", p2, prof[N:])]:
            spread, neg = measures(p)
            for label, sim, x in [("daily high minus low, €/MWh", spread, rs[0]),
                                  ("share of hours below zero", neg, rn[0]),
                                  ("best battery profit, € a day", pr, rp)]:
                q = np.quantile(sim, [0.05, 0.25, 0.5, 0.75, 0.95])
                rows.append({"year": y, "model": model, "b": b, "two_year_drift": c, "measure": label, "real": x,
                             "p5": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p95": q[4],
                             "in_90": bool(q[0] <= x <= q[4]), "in_50": bool(q[1] <= x <= q[3]),
                             "below_real": float((sim < x).mean())})
        print(y, f"b {b:.2f} drift {c:.2f}", flush=True)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "years.csv", index=False)
    print(res.groupby(["model", "measure"])[["in_90", "in_50"]].sum().to_string())
