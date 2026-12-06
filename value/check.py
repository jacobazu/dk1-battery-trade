"""The check against history in RULES.md: the last 12 months at their real monthly averages, weeks from the two years
before. First attempt: shares of the month average, scaled (results/check.csv, check_paths.csv). Second attempt, 6 Dec
2026: gaps that grow with the level to the power b and a yearly spread factor (check2.csv, check2_paths.csv)."""
from pathlib import Path

import numpy as np
import pandas as pd

from paths import draw, measures, month_avg, resize, shares, shift_to_target, spread_model, to_target
from prices import days, history
from solve import solve

OUT = Path(__file__).parent / "results"
N, SEED = 200, 1
PERIOD = ("2025-12-01", "2026-12-01")
POOL = ("2023-12-01", "2025-12-01")


def first(w, real, month, target):
    r = shares(w[(w.index >= POOL[0]) & (w.index < POOL[1])])
    idx = draw(r.index, real.index, N, np.random.default_rng(SEED))
    return to_target(r.to_numpy()[idx] * target.reindex(month).to_numpy()[None, :, None], month, target)


def second(w, real, month, target):
    b, sd = spread_model(w)[:2]
    pool = (w.index >= POOL[0]) & (w.index < POOL[1])
    r, m = w[pool], month_avg(w)[pool]
    rng = np.random.default_rng(SEED)
    idx = draw(r.index, real.index, N, rng)
    level = np.broadcast_to(target.reindex(month).to_numpy()[None, :], idx.shape)
    factor = np.exp(rng.normal(0, sd, N) - sd ** 2 / 2)
    return shift_to_target(resize(r.to_numpy()[idx], m.to_numpy()[idx], level, b, factor), month, target)


def run(p, real, name):
    spread, neg = measures(p)
    prof = solve(p)[0].mean(axis=1)
    rs, rn = measures(real.to_numpy()[None])
    rp = solve(real.to_numpy()[None])[0].mean()
    rows = []
    for label, sim, x in [("daily high minus low, €/MWh", spread, rs[0]), ("share of hours below zero", neg, rn[0]),
                         ("best battery profit, € a day", prof, rp)]:
        lo, mid, hi = np.quantile(sim, [0.05, 0.5, 0.95])
        rows.append({"measure": label, "real": x, "p5": lo, "p50": mid, "p95": hi, "passed": bool(lo <= x <= hi)})
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / f"{name}.csv", index=False)
    pd.DataFrame({"spread": spread, "below_zero": neg, "profit": prof}).round(4).to_csv(OUT / f"{name}_paths.csv",
                                                                                     index=False)
    print(name)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    w = days(history())
    real = w[(w.index >= PERIOD[0]) & (w.index < PERIOD[1])]
    month = real.index.month.to_numpy()
    target = real.mean(axis=1).groupby(month).mean()
    print(f"{len(real)} real days, {N} paths")
    run(first(w, real, month, target), real, "check")
    run(second(w, real, month, target), real, "check2")
