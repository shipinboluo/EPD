"""CPU smoke test on 3 cached slides (no WSIs, no model): scripted episodes on the virtual microscope and the
verified-target projection. Run: python -m pytest tests"""
from pathlib import Path

import numpy as np
import pytest

from epd.data import c16_split, c16_stages
from epd.policy import script_action
from epd.targets import kl_projection, smooth_target, verified_target
from epd.world import N_ACTIONS, Episode, SlideTree, field_label

CACHE = Path(__file__).resolve().parents[1] / "cache"


@pytest.fixture(scope="module")
def trees():
    tr, _, _ = c16_split(CACHE)
    stages = c16_stages(CACHE)
    fit = [SlideTree(s, stages.get(s.sid)) for s in tr if s.label is not None and s.zok.any()]
    pos, neg = [t for t in fit if t.y == 1], [t for t in fit if t.y == 0]
    return pos[:2] + neg[:1]


@pytest.mark.parametrize("B", [16, 64])
def test_scripted_episode(trees, B):
    for T in trees:
        e = Episode(T, B)
        while True:
            if e.pend is not None:                  # F turn: privileged score stands in for the field reader
                e.finding(2.0 if field_label(T, e.pend) == 1 else -2.0)
            if e.done:
                break
            ok = e.valid()
            a = script_action(e)
            assert ok[a], (T.sid, e.path(), a)
            e.apply(a)
            assert e.stack[0] == T.root
        assert e.used <= B and e.turns <= 4 * B
        assert len(e.read) == e.used + 1                # root is read for free
        assert len(e.fnd) == len(e.read)
        d, k = e.measure()
        assert d >= 0 and k >= 0
        if T.y == 0:
            assert e.score() < 0


def test_kl_projection():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.dirichlet(np.ones(8))
        A = rng.normal(size=8)
        for eps in (0.05, 0.3):
            q = kl_projection(p, A, eps)
            kl = float(np.sum(q * np.log(q / p)))
            assert abs(q.sum() - 1) < 1e-9
            assert kl <= eps + 1e-6
            assert q @ A >= p @ A - 1e-9


def test_verified_target():
    class Args:
        baseline_mix, delta = 0.2, 0.02
    m = np.zeros(N_ACTIONS)
    m[[0, 3, 5]] = [0.6, 0.3, 0.1]
    C, r = [0, 3, 5], np.array([-1.0, 0.0, 2.0])
    q0, _ = verified_target(m, C, r, Args, 0.0)
    assert np.array_equal(q0, m)
    q, A = verified_target(m, C, r, Args, 0.3)
    assert abs(q.sum() - 1) < 1e-9 and q[5] > m[5] and q[0] < m[0]
    assert (q[m == 0] == 0).all()
    assert np.argmax(A) == 2


def test_smooth_target():
    ok = np.zeros(N_ACTIONS, bool)
    ok[[1, 4, 30]] = True
    q = smooth_target(ok, 4, 0.1)
    assert abs(q.sum() - 1) < 1e-12 and q[4] > 0.9 and (q[~ok] == 0).all()
