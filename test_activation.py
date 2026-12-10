import numpy as np
import pytest

from activation import settle

Z = np.zeros(96)


def day(a=0.0, m=0.0, a_price=0.0, m_price=0.0, da=0.0):
    f = lambda v: np.full(96, float(v))
    return {"a": f(a), "a_price": f(a_price), "m": f(m), "m_price": f(m_price), "da": f(da)}


def test_nothing_held_nothing_delivered():
    out = settle(np.zeros((24, 3)), day(a=1, m=1, a_price=500, m_price=500, da=100))
    assert out["MWh"] == 0 and out["activations"] == 0


def test_afrr_share_price_buyback_and_wear():
    cap = np.zeros((24, 3)); cap[:, 1] = 1                      # 1 MW of aFRR up all day
    out = settle(cap, day(a=0.1, a_price=300, da=100), eff_rt=0.9, wear=20)
    e = 96 * 0.1 * 0.25                                           # 2.4 MWh
    assert out["MWh"] == pytest.approx(e)
    assert out["paid"] == pytest.approx(e * 300)
    assert out["bought back"] == pytest.approx(e * 100 / 0.9)
    assert out["activations"] == pytest.approx(e * (300 - 100 / 0.9 - 20))


def test_only_the_held_product_is_called():
    cap = np.zeros((24, 3)); cap[:, 2] = 0.5                    # half a MW of mFRR up
    out = settle(cap, day(a=1, m=0.2, a_price=900, m_price=400, da=50), eff_rt=0.9, wear=20)
    assert out["MWh"] == pytest.approx(96 * 0.5 * 0.2 * 0.25)
    assert out["paid"] == pytest.approx(out["MWh"] * 400)


def test_fcr_is_energy_neutral():
    cap = np.zeros((24, 3)); cap[:, 0] = 1
    assert settle(cap, day(a=1, m=1, a_price=500, m_price=500, da=100))["MWh"] == 0


def test_an_activation_can_lose_money():
    cap = np.zeros((24, 3)); cap[:, 1] = 1
    assert settle(cap, day(a=0.5, a_price=80, da=100), eff_rt=0.9, wear=20)["activations"] < 0
