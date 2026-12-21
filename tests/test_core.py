"""Quick tests on synthetic data (no dataset needed): python -m pytest"""
import numpy as np

from ice_aprons.lliboutry import decompose
from ice_aprons.runout import route
from ice_aprons.topo import dh_grid, plan_blocks
from ice_aprons.budgets import column_volume


def test_lliboutry_recovers_a_repeated_pattern():
    rng = np.random.default_rng(0)
    alpha = rng.normal(0, 1, 300)
    beta = np.array([-1.0, 0.5, 0.5])
    D = alpha[:, None] + beta[None, :] + rng.normal(0, 0.3, (300, 3))
    r = decompose(D)
    assert np.allclose(r["beta"], beta - beta.mean(), atol=0.1)
    assert r["repeated_share"] > 0.85                       # 1 / (1 + 0.09) expected
    assert np.corrcoef(r["alpha"], alpha)[0, 1] > 0.95


def test_lliboutry_no_pattern():
    D = np.random.default_rng(1).normal(0, 1, (400, 4))
    assert decompose(D)["repeated_share"] < 0.1


def test_runout_stops_on_the_flat():
    # 40 m slope at 45 deg then a flat: with alpha = 28 deg the energy line of a source at 39 m meets the flat
    # about 39 / tan(28) = 73 m downslope; the mass spreads sideways and stops on the flat, before that
    ny, nx = 120, 81
    y = np.arange(ny, dtype=float)
    z = np.where(y < 40, 40 - y, 0.0)[:, None] * np.ones((1, nx)) + 0.001 * (ny - y)[:, None]
    src = np.zeros((ny, nx))
    src[1, 40] = 10.0
    T, dep = route(z, src, 28.0, 6.0)
    assert abs(dep.sum() - 10.0) < 1e-6                      # mass conserved
    mean_row = (np.arange(ny) * dep.sum(1)).sum() / dep.sum()
    assert dep[:40].sum() == 0 and 60 < mean_row < 75


def test_blocks_and_grids():
    xy = np.c_[np.repeat(np.arange(20.0), 20), np.tile(np.arange(20.0), 20)] + 0.5
    v = xy[:, 0] * 0 + 2.0
    (m,) = plan_blocks(xy, v, block=10.0)
    assert len(m) == 4 and np.allclose(m, 2.0)
    g, x0, y1 = dh_grid(xy, v)
    assert g.shape == (20, 20) and x0 == 0 and y1 == 20


def test_column_volume_on_a_slope():
    # 100 m2 in plan, dh = -1 m along a normal tilted by 60 deg: vertical column of -2 m
    xy = np.c_[np.repeat(np.arange(10.0), 10), np.tile(np.arange(10.0), 10)] + 0.5
    xyz = np.c_[xy, np.zeros(100)]
    assert abs(column_volume(xyz, -np.ones(100), np.full(100, 0.5)) + 200) < 1e-9
