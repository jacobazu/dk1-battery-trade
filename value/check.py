"""The check against history in RULES.md: the last 12 months at their real monthly averages, weeks from the two years
before. Writes results/check.csv and results/check_paths.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

from paths import draw, measures, shares, to_target
from prices import days, history
from solve import solve

OUT = Path(__file__).parent / "results"
N, SEED = 200, 1
PERIOD = ("2025-12-01", "2026-12-01")
POOL = ("2023-12-01", "2025-12-01")


if __name__ == "__main__":
    w = days(history())
    real = w[(w.index >= PERIOD[0]) & (w.index < PERIOD[1])]
    r = shares(w[(w.index >= POOL[0]) & (w.index < POOL[1])])
    month = real.index.month.to_numpy()
    target = real.mean(axis=1).groupby(month).mean()
    rng = np.random.default_rng(SEED)
    idx = draw(r.index, real.index, N, rng)
    p = to_target(r.to_numpy()[idx] * target.reindex(month).to_numpy()[None, :, None], month, target)
    print(f"{len(real)} real days, {len(r)} pool days, {N} paths")

    spread, neg = measures(p)
    prof = solve(p)[0].mean(axis=1)
    rs, rn = measures(real.to_numpy()[None])
    rp = solve(real.to_numpy()[None])[0].mean()
    rows = []
    for name, sim, x in [("daily high minus low, €/MWh", spread, rs[0]), ("share of hours below zero", neg, rn[0]),
                         ("best battery profit, € a day", prof, rp)]:
        lo, mid, hi = np.quantile(sim, [0.05, 0.5, 0.95])
        rows.append({"measure": name, "real": x, "p5": lo, "p50": mid, "p95": hi, "passed": bool(lo <= x <= hi)})
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "check.csv", index=False)
    pd.DataFrame({"spread": spread, "below_zero": neg, "profit": prof}).round(4).to_csv(OUT / "check_paths.csv",
                                                                                     index=False)
    print(res.round(3).to_string(index=False))
