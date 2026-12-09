import numpy as np
import pytest

from battery import SETUP, battery_schedule
from costs import cost_of, costs
from opportunity.opportunity import da_value, plan as old_plan
from plan import hourly_to_steps, plan

C = costs()
rng = np.random.default_rng(3)
# a day-ahead shape with a cheap night and two peaks, plus noise, and reserve prices
DAYS = [60 + 40 * np.sin(np.arange(24) / 24 * 4 * np.pi) + rng.normal(0, 15, 24) for _ in range(6)]
RES = [np.abs(rng.normal([6, 10, 12], [3, 8, 10], (24, 3))) for _ in range(6)]


@pytest.mark.parametrize("i", range(6))
def test_day_ahead_only_is_the_old_battery_plan(i):
    p = DAYS[i]
    old = battery_schedule(p, costs=C)
    new = plan(p)
    assert np.isclose(new["value"], p @ old - cost_of(old, C), atol=1e-4)
    assert np.isclose(da_value(new["da"], p), new["value"], atol=1e-4)


@pytest.mark.parametrize("i", range(6))
def test_with_capacity_is_the_old_split_plan(i):
    p, R = DAYS[i], RES[i]
    q, cap = old_plan(p, R)
    new = plan(p, R, end="start")
    old_value = da_value(q, p) + float((cap * R).sum())
    assert np.isclose(new["value"], old_value, rtol=1e-5)
    # capacity sold first, then day-ahead in what is left: the same as the old
    q2, _ = old_plan(p, None, fix=cap)
    assert np.isclose(plan(p, None, end="start", fix=cap)["value"], da_value(q2, p), rtol=1e-5)


def test_quarter_hours_with_hourly_prices_change_nothing():
    p = DAYS[0]
    assert np.isclose(plan(hourly_to_steps(p))["value"], plan(p)["value"], rtol=1e-6)


def test_quarter_hours_can_earn_more():
    p = hourly_to_steps(DAYS[1]) + np.tile([8, -8, 8, -8], 24)
    assert plan(p)["value"] >= plan(hourly_to_steps(DAYS[1]))["value"] - 1e-6


def test_end_of_day():
    p = DAYS[2].clip(5)
    assert plan(p, end="free", end_value=500)["soc"][-1] == pytest.approx(SETUP["cap_mwh"])
    assert plan(p, end="free", end_value=0)["soc"][-1] == pytest.approx(0, abs=1e-6)
    # a battery that starts full and may stay full earns at least what an empty one does
    assert plan(p, end="free", start=2)["value"] >= plan(p)["value"] - 1e-6


def test_free_cycles_earn_at_least_one_cycle():
    p = np.tile([10.0, 10, 10, 150, 150, 150], 4)
    one, free = plan(p), plan(p, cycles=None)
    eff = np.sqrt(SETUP["eff_rt"])
    assert free["value"] > one["value"] + 1
    assert one["da"].clip(0).sum() <= SETUP["cap_mwh"] * eff + 1e-6


def test_activations_take_charge_and_pay():
    p = np.full(24, 60.0)
    R = np.zeros((24, 3)); R[:, 1] = 15
    act = np.zeros((24, 3)); act[:, 1] = 0.1
    none = plan(p, R, end="start")
    paid = plan(p, R, end="start", act=act, act_price=np.full((24, 3), 200.0))
    assert paid["act"].sum() > 0
    assert paid["value"] > none["value"]
    # what comes out is matched by what is bought back on the day-ahead
    assert paid["da"].sum() < 0


def test_imbalance_runs_off_the_day_ahead_plan():
    p = np.r_[np.full(6, 20.0), np.full(12, 60.0), np.full(6, 110.0)]
    first = plan(p)
    with pytest.raises(ValueError):
        plan(p, imb=p)
    # imbalance dear at night and cheap at noon: it skips the night charge and charges at noon instead
    imb = np.r_[np.full(6, 60.0), np.full(6, 5.0), np.full(12, 60.0)]
    x = plan(p, imb=imb, da_plan=first["da"], cycles=None)
    assert np.allclose(x["da"], first["da"])
    assert x["imb"][:6].sum() > 0 and x["imb"][6:12].sum() < 0
    assert x["value"] > first["value"]
    # never more than the battery's power, so never a bet without the battery behind it
    assert np.all(np.abs(x["da"] + x["imb"]) <= SETUP["power_mw"] + 1e-6)
    # the same imbalance prices as day-ahead: nothing to add
    assert plan(p, imb=p, da_plan=first["da"])["value"] == pytest.approx(first["value"], rel=1e-6)
