import numpy as np
import pandas as pd
from battery import battery_schedule
from bids.curves import bid_curves, clear, deliver, price_points, runs, settle, weights
from bids.score import compare, day_rows
from costs import cost_of, costs

C = costs()
DAY = np.r_[np.full(6, 40.0), np.full(4, 80.0), np.full(6, 30.0), np.full(5, 150.0), np.full(3, 60.0)]


def scenarios(m=12, seed=1):
    rng = np.random.default_rng(seed)
    return DAY + rng.normal(0, 25, (m, 1)) + rng.normal(0, 15, (m, 24))


def test_curve_is_linear_between_points_and_flat_beyond():
    W = weights([-5, 0, 5, 10, 15, 20, 30], np.array([0.0, 10.0, 20.0]))
    assert np.allclose(W @ [-1.0, 0.0, 1.0], [-1, -1, -0.5, 0, 0.5, 1, 1])


def test_price_points_rise():
    assert np.all(np.diff(price_points(np.full((3, 24), 50.0)), axis=1) > 0)


def test_one_scenario_is_the_plan():
    S = scenarios(1)
    q = battery_schedule(S[0], costs=C)
    assert abs(bid_curves(S, costs=C, gap=0)["expected"] - (S[0] @ q - cost_of(q, C))) < 1e-4


def test_curves_rise_and_every_scenario_runs():
    S = scenarios()
    b = bid_curves(S, costs=C)
    assert np.all(np.diff(b["x"], axis=1) >= -1e-9)
    assert all(runs(clear(b["x"], b["points"], s)) for s in S)


def test_flat_prices_no_trade():
    assert np.allclose(bid_curves(np.full((5, 24), 50.0), costs=C)["x"], 0, atol=1e-7)


def test_a_plan_it_can_run_is_delivered_as_cleared():
    q = np.repeat(battery_schedule(DAY, costs=C), 4) * 0.25
    assert np.allclose(deliver(q)[1], 0, atol=1e-7)


def test_cannot_sell_from_empty():
    t = np.zeros(96)
    t[:4] = 0.25
    got, off = deliver(t)
    assert np.allclose(got, 0, atol=1e-7) and np.isclose(off.sum(), -1)


def test_a_flat_curve_at_the_plan_earns_what_the_plan_earns():
    S = scenarios()
    q = battery_schedule(DAY, costs=C)
    P = price_points(S)
    x = np.repeat(q[:, None], P.shape[1], axis=1)
    price = np.repeat(DAY, 4) + np.tile([-5.0, 0.0, 3.0, 2.0], 24)
    net = {(r["arm"], r["scoring"]): r["net"] for r in day_rows("d", DAY, S.mean(axis=0), DAY, x, P, price, price + 10)}
    assert np.isclose(net[("C", "quarter")], net[("A", "quarter")]) and np.isclose(net[("C", "hour")], net[("A", "hour")])


def test_no_difference_gives_p_one():
    a = np.random.default_rng(2).normal(100, 20, 40)
    rows = [{"date": i, "arm": arm, "scoring": "quarter", "net": v + add, "off_mwh": 0.0, "off_vs_dayahead": 0.0,
             "esett": 0.0} for i, v in enumerate(a) for arm, add in {"A": 0, "B": 3, "C": 3, "D": 10}.items()]
    _, t = compare(pd.DataFrame(rows))
    assert t.loc[t["test"] == "C - B", "p"].iloc[0] == 1.0 and np.isclose(t.loc[0, "gap_closed"], 0.3)


def test_the_gap_is_paid_at_the_imbalance_price():
    t = np.zeros(96)
    t[:4] = 0.25
    r = settle(t, np.full(96, 50.0), np.full(96, 80.0))
    assert np.isclose(r["imbalance"], -80) and np.isclose(r["net"], 50 - 0.055 - 80 - 0.133)
