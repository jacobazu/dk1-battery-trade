"""Checks and timing for the bid curves on the backtest days. Prints no profit of the curves."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from battery import battery_schedule  # noqa: E402
from bids.curves import bid_curves, clear, runs  # noqa: E402
from bids.prices import day, quarters  # noqa: E402
from costs import cost_of, costs  # noqa: E402
from data import load_backtest, wide  # noqa: E402
from risk import error_matrix, error_scenarios, ewma_vol, has_history  # noqa: E402

C = costs()
fails = []

fc = load_backtest()
dates, E = error_matrix(fc)
sig = ewma_vol(E)
F, A = wide(fc, "ensemble"), wide(fc, "actual")
days = [i for i in range(len(dates)) if has_history(dates, E, i)]
first, last = pd.Timestamp(dates[days[0]]), pd.Timestamp(dates[days[-1]])
print(f"{len(days)} days, {first:%d %b %Y} to {last:%d %b %Y}")

# the fixed plan, as in results/cost_summary.csv
net = []
for i in days:
    q = battery_schedule(F[i], costs=C)
    net.append(A[i] @ q - cost_of(q, C))
cs = pd.read_csv(ROOT / "results" / "cost_summary.csv")
ref = cs.loc[(cs["case"] == "main") & (cs["plan"] == "in the plan"), "net_per_day"].iloc[0]
print(f"fixed plan: {np.mean(net):.2f} € a day after costs, cost_summary.csv says {ref:.2f}")
if abs(np.mean(net) - ref) > 0.05:
    fails.append("fixed plan")

# quarter-hour prices, and their hourly means against the price repo's prices
q = quarters(f"{first:%Y-%m-%d}", f"{last + pd.Timedelta(days=1):%Y-%m-%d}")
gaps, no_da, no_imb, odd = [], 0, 0, []
for i in days:
    D = pd.Timestamp(dates[i])
    p, m = day(q, D, A[i])
    no_da += int(np.isnan(p).sum())
    no_imb += int(np.isnan(m).sum())
    if (q["date"] == D).sum() != 96:
        odd.append(f"{D:%d %b %Y}")
    gaps.append(np.nanmax(np.abs(p.reshape(24, 4).mean(axis=1) - A[i])))
gaps = np.array(gaps)
print(f"quarter-hours: {len(q)}; days not 96 quarters: {', '.join(odd) or 'none'}; "
      f"no day-ahead price: {no_da}, no imbalance price: {no_imb}")
print(f"hourly mean of the quarters vs the price repo: largest gap {np.nanmax(gaps):.2f} €/MWh, "
      f"days with a gap over 0.05: {int((gaps > 0.05).sum())}")
if no_da:
    fails.append("day-ahead prices missing")

# one scenario: the curves give the fixed plan's profit on that scenario
i = days[len(days) // 2]
one = bid_curves(F[i][None, :], costs=C, gap=0)
q1 = battery_schedule(F[i], costs=C)
diff = abs(one["expected"] - (F[i] @ q1 - cost_of(q1, C)))
print(f"one scenario vs the fixed plan, on the forecast: {diff:.1e} €")
if diff > 1e-3:
    fails.append("one scenario")

# timing on six days across the backtest: exact battery model and the relaxed one
for i in np.array(days)[np.linspace(0, len(days) - 1, 6).round().astype(int)]:
    S = F[i] + error_scenarios(dates, E, sig, i)
    t0 = time.time()
    ex = bid_curves(S, costs=C, exact=True, time_limit=600)
    t1 = time.time()
    lp = bid_curves(S, costs=C, exact=False)
    t2 = time.time()
    rising = bool(np.all(np.diff(ex["x"], axis=1) >= -1e-7))
    every = all(runs(clear(ex["x"], ex["points"], s)) for s in S)
    lp_runs = sum(runs(clear(lp["x"], lp["points"], s)) for s in S)
    print(f"{pd.Timestamp(dates[i]):%d %b %Y}: {len(S)} scenarios | exact {t1 - t0:.0f} s, status {ex['status']}, "
          f"gap {ex['gap']:.1e}, curves rise {rising}, every scenario runs {every} | relaxed {t2 - t1:.1f} s, "
          f"switching {lp['switching']:.4f} MWh a scenario, {lp_runs} of {len(S)} scenarios run without it, "
          f"above exact by {(lp['expected'] - ex['expected']) / max(abs(ex['expected']), 1):.3%}")
    if not (rising and every):
        fails.append(f"{pd.Timestamp(dates[i]):%d %b %Y}")

if fails:
    sys.exit("failed: " + ", ".join(fails))
print("all checks passed")
