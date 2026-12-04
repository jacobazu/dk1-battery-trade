"""Bid curves for the day-ahead auction from price scenarios, as Fleten & Kristoffersen (2007): the curves are
chosen first, then what clears in each scenario has to be a schedule the battery can run."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from battery import SETUP
from costs import FEE, WEAR

LEVELS = np.round(np.arange(1, 20) * 0.05, 2)  # price points: 5% to 95% of the hour's scenario prices
FLOOR, CAP = -600.0, 4000.0                     # nord pool's price limits, the two ends of a curve
TICK = 0.01                                     # price steps must differ
ESETT = 0.133                                   # esett imbalance fee, €/MWh, denmark 2026
FLAT = 1e-3                                     # € per MW of a curve's range: a tie goes to the flatter curve


def price_points(S, levels=LEVELS):
    """Per hour, the scenario prices' quantiles at the levels, inside the price limits and rising. Hours x points."""
    P = np.clip(np.quantile(np.asarray(S, float), levels, axis=0).T, FLOOR + TICK, CAP - TICK).round(2)
    for k in range(1, P.shape[1]):
        P[:, k] = np.maximum(P[:, k], P[:, k - 1] + TICK)
    return P


def weights(prices, points):
    """Volume at each price = weights @ volumes at the points. Linear between points, flat beyond the ends."""
    prices = np.atleast_1d(np.asarray(prices, float))
    j = np.clip(np.searchsorted(points, prices) - 1, 0, len(points) - 2)
    lo, hi = points[j], points[j + 1]
    a = np.clip((hi - prices) / (hi - lo), 0, 1)
    W = np.zeros((len(prices), len(points)))
    W[np.arange(len(prices)), j] = a
    W[np.arange(len(prices)), j + 1] += 1 - a
    return W


def clear(x, points, prices, hours=None):
    """Net sale in MW where each price meets its hour's curve. Prices per hour, or per quarter with their hours."""
    prices = np.asarray(prices, float)
    hours = np.arange(len(prices)) if hours is None else np.asarray(hours)
    return np.array([weights(p, points[h])[0] @ x[h] for p, h in zip(prices, hours)])


def bid_curves(S, setup=SETUP, costs=None, exact=True, gap=1e-4, time_limit=600):
    """Curves (net sale in MW at each price point, hours x points) with the best average profit over the scenarios S
    (scenarios x hours, equal weights), where what clears in every scenario is a schedule the battery can run.
    exact=False lets the battery charge and discharge in the same hour (switching within it): a linear program."""
    S = np.asarray(S, float)
    M, n = S.shape
    P = price_points(S)
    K = P.shape[1]
    eff = np.sqrt(setup["eff_rt"])
    cap, power = setup["cap_mwh"], setup["power_mw"]
    buy, sell = (costs["buy"], costs["sell"]) if costs is not None else (0.0, 0.0)

    # curve x per hour and point, then per scenario and hour: charge c, discharge d, stored s, charging flag u
    x = np.arange(n * K).reshape(n, K)
    c = n * K + np.arange(M * n).reshape(M, n)
    d, s, u = c + M * n, c + 2 * M * n, c + 3 * M * n
    nv = n * K + (4 if exact else 3) * M * n

    rows, cols, vals, lo, hi = [], [], [], [], []

    def add(terms, a, b):
        r = len(lo)
        for i, v in terms:
            rows.append(r)
            cols.append(i)
            vals.append(v)
        lo.append(a)
        hi.append(b)

    for h in range(n):
        for k in range(K - 1):
            add([(x[h, k], 1), (x[h, k + 1], -1)], -np.inf, 0)  # sale never falls as the price rises
    for m in range(M):
        for h in range(n):
            w = weights(S[m, h], P[h])[0]
            add([(d[m, h], 1), (c[m, h], -1)] + [(x[h, k], -w[k]) for k in np.flatnonzero(w)], 0, 0)  # runs what cleared
            before = [(s[m, h - 1], -1)] if h else []
            add([(s[m, h], 1), (c[m, h], -eff), (d[m, h], 1 / eff)] + before, 0, 0)  # storage, starts empty
            if exact:
                add([(c[m, h], 1), (u[m, h], -power)], -np.inf, 0)     # charge only if u = 1
                add([(d[m, h], 1), (u[m, h], power)], -np.inf, power)  # discharge only if u = 0
            else:
                add([(c[m, h], 1), (d[m, h], 1)], -np.inf, power)
        add([(d[m, h], 1 / eff) for h in range(n)], -np.inf, cap * setup["max_cycle"])  # cycle limit
    if exact:  # a lower price charges whenever a higher one does (the curve rises), helps the solver
        for h in range(n):
            o = np.argsort(S[:, h], kind="stable")
            for a, b in zip(o[:-1], o[1:]):
                add([(u[a, h], 1), (u[b, h], -1)], 0, np.inf)

    lower, upper = np.zeros(nv), np.full(nv, np.inf)
    lower[x], upper[x] = -power, power
    upper[c], upper[d], upper[s] = power, power, cap
    upper[s[:, -1]] = 0  # empty at midnight
    integrality = np.zeros(nv)
    if exact:
        upper[u] = 1
        integrality[u] = 1

    cost = np.zeros(nv)  # milp minimises
    cost[c] = (S + buy) / M
    cost[d] = -(S - sell) / M
    cost[x[:, -1]] += FLAT
    cost[x[:, 0]] -= FLAT

    A = coo_array((vals, (rows, cols)), shape=(len(lo), nv)).tocsc()
    res = milp(cost, constraints=LinearConstraint(A, lo, hi), integrality=integrality, bounds=Bounds(lower, upper),
               options={"mip_rel_gap": gap, "time_limit": time_limit})
    if res.x is None:
        raise RuntimeError(f"no curves: {res.message}")
    v = res.x
    gap_found = getattr(res, "mip_gap", None)
    return {"x": v[x], "points": P, "scenarios": M, "status": res.status,
            "gap": np.nan if gap_found is None else gap_found,
            "expected": float(((S - sell) * v[d] - (S + buy) * v[c]).sum() / M),
            "switching": float(np.minimum(v[c], v[d]).sum() / M)}  # MWh a scenario charged and discharged at once


def runs(q, setup=SETUP, dt=1.0, tol=1e-5):
    """Can the battery run net sale q (MW, steps of dt hours) exactly, starting and ending empty?"""
    eff = np.sqrt(setup["eff_rt"])
    e = np.asarray(q, float) * dt
    soc = np.cumsum(np.where(e < 0, -e * eff, -e / eff))
    return bool(np.all(np.abs(q) <= setup["power_mw"] + tol) and soc.min() >= -tol
                and soc.max() <= setup["cap_mwh"] + tol and abs(soc[-1]) <= tol
                and e[e > 0].sum() / eff <= setup["cap_mwh"] * setup["max_cycle"] + tol)


def deliver(target, setup=SETUP, dt=0.25, price=None):
    """The schedule nearest target (net sale, MWh per step of dt hours) that the battery can run: fewest MWh off,
    and where it has a choice, short where the day-ahead price is lowest. Returns delivered and off, MWh per step,
    off = delivered - target."""
    t = np.asarray(target, float)
    n = len(t)
    eff = np.sqrt(setup["eff_rt"])
    cap, step = setup["cap_mwh"], setup["power_mw"] * dt
    c = np.arange(n)
    d, s, u, up, dn = (c + i * n for i in range(1, 6))
    nv = 6 * n

    rows, cols, vals, lo, hi = [], [], [], [], []

    def add(terms, a, b):
        r = len(lo)
        for i, v in terms:
            rows.append(r)
            cols.append(i)
            vals.append(v)
        lo.append(a)
        hi.append(b)

    for h in range(n):
        add([(d[h], 1), (c[h], -1), (up[h], -1), (dn[h], 1)], t[h], t[h])  # delivered - off = target
        before = [(s[h - 1], -1)] if h else []
        add([(s[h], 1), (c[h], -eff), (d[h], 1 / eff)] + before, 0, 0)
        add([(c[h], 1), (u[h], -step)], -np.inf, 0)
        add([(d[h], 1), (u[h], step)], -np.inf, step)
    add([(d[h], 1 / eff) for h in range(n)], -np.inf, cap * setup["max_cycle"])

    lower, upper = np.zeros(nv), np.full(nv, np.inf)
    upper[c], upper[d], upper[s], upper[u] = step, step, cap, 1
    upper[s[-1]] = 0
    integrality = np.zeros(nv)
    integrality[u] = 1
    cost = np.zeros(nv)
    cost[up] = cost[dn] = 1
    if price is not None:  # tie-break only: worth less than any MWh off
        p = np.nan_to_num(np.asarray(price, float))
        w = 1e-3 / (1 + np.abs(p).max())
        cost[up] -= w * p
        cost[dn] += w * p
    A = coo_array((vals, (rows, cols)), shape=(len(lo), nv)).tocsc()
    res = milp(cost, constraints=LinearConstraint(A, lo, hi), integrality=integrality, bounds=Bounds(lower, upper),
               options={"mip_rel_gap": 0})
    if res.x is None:
        raise RuntimeError(f"no schedule: {res.message}")
    v = res.x
    return v[d] - v[c], v[up] - v[dn]


def settle(target, price, imbalance, setup=SETUP, dt=0.25):
    """One day in €: what cleared at the day-ahead prices, the gaps at the imbalance prices, fees and wear.
    target = what cleared, MWh per step."""
    t = np.asarray(target, float)
    price = np.asarray(price, float)
    imbalance = np.asarray(imbalance, float)
    imbalance = np.where(np.isnan(imbalance), price, imbalance)  # no imbalance price: the day-ahead price
    if runs(t / dt, setup, dt):
        got, off = t, np.zeros_like(t)
    else:
        got, off = deliver(t, setup, dt, price)
    out = {"market": float(price @ t), "fee": FEE * float(np.abs(t).sum()), "imbalance": float(imbalance @ off),
           "esett": ESETT * float(np.abs(off).sum()), "wear": WEAR * float(got[got > 0].sum()),
           "off_mwh": float(np.abs(off).sum()),
           "off_vs_dayahead": float((imbalance - price) @ off)}  # what the gaps cost against the day-ahead price
    out["net"] = out["market"] - out["fee"] + out["imbalance"] - out["esett"] - out["wear"]
    return out
