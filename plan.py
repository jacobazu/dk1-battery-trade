"""One plan for every strategy: the battery's day at hours or quarter-hours, with day-ahead trades, capacity held for
Energinet, the energy that capacity delivers when activated, and an imbalance position.

Turned off, the new parts give back the two old plans: battery.battery_schedule (day-ahead, ends empty, one cycle)
and opportunity.plan (day-ahead and capacity, back to the start charge).
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from battery import FCR_HOURS, FCR_POWER, MOST, SETUP
from costs import costs

PRODUCTS = ["FCR", "aFRR up", "mFRR up"]
F, A, M = range(3)
C = costs()


def plan(da, res=None, *, steps=None, end="empty", start=None, end_value=0.0, cycles=1, act=None, act_price=None,
         imb=None, imb_fee=0.0, da_plan=None, fix=None, force=None, setup=SETUP, c=C):
    """The day that earns the most.

    da         day-ahead price per step, € per MWh (24 hours or 96 quarter-hours; None: no day-ahead trading)
    res        capacity price per hour and product, 24 x 3, € per MW and hour (None: no capacity)
    end        "empty": empty at midnight. "start": back to the charge it started with. "free": anything, each MWh
               left valued at end_value
    start      charge at the start, MWh. None: 0, or free with end="start"
    cycles     most full cycles a day; None: no limit, wear is the only brake
    act        share of the held MW activated in each step, n x 3 (+ delivers energy, - takes it in), None: none
    act_price  € per MWh activated, n x 3
    imb        imbalance price per step: the battery may run off its day-ahead plan and be paid this. Needs the
               day-ahead plan already made (da_plan, MWh per step, + = sell), as it is at the auction
    fix        capacity already sold, 24 x 3. force=(product, hour): the most it may sell there and no other capacity

    Returns a dict: day-ahead and imbalance MWh per step (+ = sell), capacity 24 x 3 in MW, charge at the end of each
    step (start first), activated MWh per step, and the planned value in €."""
    n = len(da) if da is not None else len(imb)
    k = n // 24                       # steps per hour
    dt = 1 / k
    hr = np.arange(n) // k
    eff, cap, P = np.sqrt(setup["eff_rt"]), setup["cap_mwh"], setup["power_mw"]
    fee, wear = c["buy"], c["sell"] - c["buy"]
    act = np.zeros((n, 3)) if act is None else np.asarray(act, float)
    act_price = np.zeros((n, 3)) if act_price is None else np.nan_to_num(np.asarray(act_price, float))

    # per step: charge, discharge (MW), charging flag, charge at the end (MWh), day-ahead buy and sell, imbalance
    # buy and sell (MW). per hour and product: capacity. one more: the charge at the start. per step: charging that
    # buys back activated energy (MW)
    ch, dis, u, s, dab, das, imb_b, imb_s = (np.arange(n) + i * n for i in range(8))
    r = 8 * n + np.arange(24 * 3).reshape(24, 3)
    s0 = 8 * n + 72
    back = s0 + 1 + np.arange(n)
    nv = s0 + 1 + n
    rows, lo, hi = [], [], []

    def add(terms, a, b):
        row = np.zeros(nv)
        for i, v in terms:
            row[i] += v
        rows.append(row); lo.append(a); hi.append(b)

    # activated energy out of (or into) the battery, per step and product, as a share of the capacity held
    out = np.where(act > 0, act * dt / eff, act * dt * eff)    # MWh off the charge per MW held
    for t in range(n):
        h, prev = hr[t], (s[t - 1] if t else s0)
        add([(s[t], 1), (prev, -1), (ch[t], -dt * eff), (dis[t], dt / eff)]
            + [(r[h, p], out[t, p]) for p in range(3)], 0, 0)
        add([(dis[t], 1), (ch[t], -1), (das[t], -1), (dab[t], 1), (imb_s[t], -1), (imb_b[t], 1)], 0, 0)
        add([(ch[t], 1), (u[t], -P)], -np.inf, 0)
        add([(dis[t], 1), (u[t], P)], -np.inf, P)
        held = [(r[h, F], FCR_POWER), (r[h, A], 1), (r[h, M], 1)]
        add([(dis[t], 1), *held], -np.inf, P)                  # power left for discharging
        add([(ch[t], 1), (back[t], -1), *held], -np.inf, P)    # and for charging: what is held only buys back
        # charge to deliver up for a full hour (fcr half an hour), after this step's own discharge
        add([(prev, 1), (dis[t], -dt / eff), (r[h, A], -1 / eff), (r[h, M], -1 / eff), (r[h, F], -FCR_HOURS / eff)],
            0, np.inf)
        # room to take in half an hour of fcr down
        add([(prev, 1), (ch[t], dt * eff), (r[h, F], FCR_HOURS * eff)], -np.inf, cap)
        if (out > 0).any():   # never buys back more than has been delivered
            add([(back[i], dt * eff) for i in range(t + 1)]
                + [(r[hr[i], p], -out[i, p]) for i in range(t + 1) for p in range(3) if out[i, p] > 0], -np.inf, 0)
    if cycles is not None:
        add([(dis[t], dt / eff) for t in range(n)] + [(r[hr[t], p], max(out[t, p], 0)) for t in range(n) for p in range(3)],
            -np.inf, cap * cycles)
    if end == "empty":
        add([(s[n - 1], 1)], 0, 0)
    elif end == "start":
        add([(s[n - 1], 1), (s0, -1)], 0, np.inf)
    elif end != "free":
        raise ValueError(end)

    lower, upper = np.zeros(nv), np.full(nv, np.inf)
    upper[[*ch, *dis, *dab, *das, *imb_b, *imb_s]] = P
    upper[s], upper[s0], upper[u], upper[r] = cap, cap, 1, P
    upper[back] = P if (out > 0).any() else 0
    if start is not None:
        lower[s0] = upper[s0] = start
    elif end != "start":
        upper[s0] = 0
    if da is None:
        upper[dab] = upper[das] = 0
    if imb is None:
        upper[imb_b] = upper[imb_s] = 0
    elif da is not None and da_plan is None:
        raise ValueError("imbalance needs the day-ahead plan made first (da_plan)")
    if da_plan is not None:
        q = np.asarray(da_plan, float) / dt
        lower[das] = upper[das] = q.clip(0)
        lower[dab] = upper[dab] = (-q).clip(0)
    if res is None and force is None:
        upper[r] = 0
    if force is not None:
        upper[r] = 0
        prod, h = force
        lower[r[h, PRODUCTS.index(prod)]] = upper[r[h, PRODUCTS.index(prod)]] = MOST[prod]
    if fix is not None:
        lower[r] = upper[r] = np.asarray(fix, float)

    obj = np.zeros(nv)   # milp minimises the cost
    if da is not None:
        da = np.asarray(da, float)
        obj[dab], obj[das] = dt * (da + fee), dt * (-da + fee)
    if imb is not None:
        imb = np.asarray(imb, float)
        obj[imb_b], obj[imb_s] = dt * (imb + imb_fee), dt * (-imb + imb_fee)
    obj[dis] += dt * wear
    for t in range(n):
        for p in range(3):
            # paid for activated energy, wear on what comes out
            obj[r[hr[t], p]] -= act[t, p] * dt * act_price[t, p] - wear * max(act[t, p], 0) * dt
    if res is not None:
        obj[r] -= np.nan_to_num(np.asarray(res, float))
    if end == "free":
        obj[s[n - 1]] -= end_value

    integer = np.zeros(nv); integer[u] = 1
    sol = milp(obj, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integer,
               bounds=Bounds(lower, upper), options={"mip_rel_gap": 1e-6})
    if not sol.success:
        raise RuntimeError("lp did not solve")
    x = sol.x
    capacity = x[r]
    return {"da": dt * (x[das] - x[dab]), "imb": dt * (x[imb_s] - x[imb_b]), "cap": capacity,
            "soc": np.r_[x[s0], x[s]], "act": dt * (act * capacity[hr]).sum(axis=1), "value": -sol.fun}


def hourly_to_steps(x, k=4):
    """an hourly price (24) as quarter-hours (96)"""
    return np.repeat(np.asarray(x, float), k)
