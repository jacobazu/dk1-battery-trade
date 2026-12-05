"""The check against history in RULES.md: the last 12 months at their real monthly averages, weeks from the two years
before. Writes results/check.csv and results/check_paths.csv."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from battery import battery_schedule  # noqa: E402
from costs import cost_of, costs  # noqa: E402
from paths import draw, measures, shares, to_target  # noqa: E402
from prices import days, history  # noqa: E402

OUT = Path(__file__).parent / "results"
N, SEED = 200, 1
PERIOD = ("2025-12-01", "2026-12-01")
POOL = ("2023-12-01", "2025-12-01")
C = costs()


def best(day):
    """best profit of one day with its prices known, after fee and wear"""
    x = battery_schedule(day, costs=C)
    return float(day @ x) - cost_of(x, C)


def bests(block):
    return [best(d) for d in block]


def profit(days_x24):
    """best profit for every day, spread over the cores"""
    flat = days_x24.reshape(-1, 24)
    chunks = np.array_split(flat, max(1, len(flat) // 1000))
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        out = [x for part in ex.map(bests, chunks) for x in part]
    return np.array(out).reshape(days_x24.shape[:-1])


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
    prof = profit(p).mean(axis=1)
    rs, rn = measures(real.to_numpy()[None])
    rp = profit(real.to_numpy()[None]).mean()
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
