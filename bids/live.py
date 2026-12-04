"""Live bid curves, rules in bids/RULES.md.
    python bids/live.py tomorrow   saves tomorrow's curves if it is before the auction
    python bids/live.py rest       days made afterwards, and scores for days whose prices are out
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from battery import battery_schedule  # noqa: E402
from bids.curves import LEVELS, bid_curves, price_points  # noqa: E402
from bids.prices import day, quarters  # noqa: E402
from bids.score import C, day_rows  # noqa: E402
from data import load_all, wide  # noqa: E402
from risk import error_matrix, error_scenarios, ewma_vol, has_history  # noqa: E402

TZ = "Europe/Copenhagen"
FIRST = pd.Timestamp("2026-10-13")      # the battery's first live day
LIVE_FROM = pd.Timestamp("2026-12-05")  # live days start here, if saved in time
CURVES = {"live": HERE / "live_curves.csv", "backfill": HERE / "live_curves_backfill.csv"}
SCORED = {"live": HERE / "live_scored.csv", "backfill": HERE / "live_scored_backfill.csv"}
P_COLS = [f"p{k + 1:02d}" for k in range(len(LEVELS))]
V_COLS = [f"v{k + 1:02d}" for k in range(len(LEVELS))]


def read(path):
    return pd.read_csv(path, parse_dates=["date"]) if path.exists() else pd.DataFrame()


def append(path, rows):
    old = read(path)
    pd.concat([old, *rows] if len(old) else rows, ignore_index=True).to_csv(path, index=False)


def gate(D):
    """12:00 danish time the day before delivery."""
    return (D - pd.Timedelta(days=1) + pd.Timedelta(hours=12)).tz_localize(TZ)


def curve_rows(D, f, S):
    try:
        b = bid_curves(S, costs=C, time_limit=600)
        x, P, status, gap = b["x"], b["points"], b["status"], b["gap"]
    except RuntimeError:  # no curves: the fixed volumes of A at every price
        x = np.repeat(battery_schedule(f, costs=C)[:, None], len(LEVELS), axis=1)
        P, status, gap = price_points(S), -1, np.nan
    rows = pd.DataFrame({"date": D, "hour": range(24), "scenarios": len(S), "status": status,
                         "gap": gap, "forecast": np.round(f, 2), "scen_mean": np.round(S.mean(axis=0), 2)})
    return pd.concat([rows, pd.DataFrame(P.round(2), columns=P_COLS), pd.DataFrame(x.round(4), columns=V_COLS)],
                     axis=1)


def save(only_tomorrow):
    fc = load_all()
    dates, E = error_matrix(fc)
    sig = ewma_vol(E)
    F = wide(fc, "ensemble")
    done = set()
    for path in CURVES.values():
        done |= set(read(path).get("date", []))
    for i in reversed(range(len(dates))):  # newest first
        D = pd.Timestamp(dates[i])
        in_time = D >= LIVE_FROM and pd.Timestamp.now(tz=TZ) < gate(D)
        if (only_tomorrow and not in_time) or D < FIRST or D in done or np.isnan(F[i]).any() \
                or not has_history(dates, E, i):
            continue
        rows = curve_rows(D, F[i], F[i] + error_scenarios(dates, E, sig, i))
        made = pd.Timestamp.now(tz=TZ)  # the time the curves exist
        kind = "live" if D >= LIVE_FROM and made < gate(D) else "backfill"
        rows.insert(2, "made_utc", made.tz_convert("UTC").strftime("%Y-%m-%d %H:%M"))
        append(CURVES[kind], [rows])  # saved at once, one day at a time
        print(f"{D:%d %b %Y}: curves saved ({kind}), made {made:%d %b %H:%M} danish time")


def score():
    """Days with curves whose day-ahead prices are all out, and their imbalance prices too (or a week has passed)."""
    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()
    todo = []
    for kind in CURVES:
        cur, sc = read(CURVES[kind]), read(SCORED[kind])
        have = set(sc.get("date", []))
        todo += [(kind, D, g.sort_values("hour")) for D, g in cur.groupby("date") if D not in have and D < today] \
            if len(cur) else []
    if not todo:
        return
    fc = load_all()
    A = wide(fc, "actual")
    index = {pd.Timestamp(d): i for i, d in enumerate(np.sort(fc["date"].unique()))}
    q = quarters(f"{min(t[1] for t in todo):%Y-%m-%d}", f"{today:%Y-%m-%d}")
    for kind, D, g in sorted(todo, key=lambda t: t[1]):
        i = index.get(D)
        if i is None or np.isnan(A[i]).any():
            continue
        n = int(((D + pd.Timedelta(days=1)).tz_localize(TZ) - D.tz_localize(TZ)) / pd.Timedelta(minutes=15))
        x = q[q["date"] == D]
        if x["price"].notna().sum() < n or (x["imbalance"].notna().sum() < n and D > today - pd.Timedelta(days=7)):
            continue
        price, imb = day(q, D, A[i])
        rows = day_rows(D, g["forecast"].to_numpy(), g["scen_mean"].to_numpy(), A[i], g[V_COLS].to_numpy(),
                        g[P_COLS].to_numpy(), price, imb)
        append(SCORED[kind], [pd.DataFrame(rows)])
        print(f"{D:%d %b %Y}: scored ({kind})")


if __name__ == "__main__":
    if sys.argv[1:] == ["tomorrow"]:
        save(only_tomorrow=True)
    else:
        save(only_tomorrow=False)
        score()
