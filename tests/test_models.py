"""Statistical building blocks: cointegration tests, FDR, OU, hedge ratios."""
import numpy as np

from statarb.config import SignalConfig
from statarb.hedge import fit_ou, kalman, rolling_ols
from statarb.selection import benjamini_hochberg, eg_pvalue, half_life, ols
from statarb.signals import SpreadPath, SpreadState


def _ou(n, hl, sd, seed=0):
    rng = np.random.default_rng(seed)
    phi = 0.5 ** (1 / hl)
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = phi * s[t - 1] + rng.normal(0, sd * np.sqrt(1 - phi**2))
    return s


def test_engle_granger_separates_cointegrated_from_random_walks():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0, 0.02, 600))
    y = 0.3 + 1.2 * x + _ou(600, 8, 0.04)
    z = np.cumsum(rng.normal(0, 0.02, 600))
    assert eg_pvalue(ols(y, x)[2]) < 0.01
    assert eg_pvalue(ols(z, x)[2]) > 0.05


def test_benjamini_hochberg():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert benjamini_hochberg(p, 0.05).sum() == 2


def test_ou_fit_recovers_half_life():
    s = _ou(20000, 10, 0.05, seed=3)
    ou = fit_ou(s)
    assert ou.valid and abs(ou.half_life - 10) < 1.0
    assert abs(ou.sigma_eq - 0.05) < 0.005
    assert abs(half_life(s) - 10) < 1.0


def test_hedge_estimates_use_only_past_data():
    rng = np.random.default_rng(2)
    x = np.cumsum(rng.normal(0, 0.02, 400))
    y = 1.1 * x + _ou(400, 6, 0.03)
    y2 = y.copy()
    y2[300:] += 5.0                      # shock the future
    a1, b1, *_ = kalman(y, x, obs_var=0.001, init=(0, 1))
    a2, b2, *_ = kalman(y2, x, obs_var=0.001, init=(0, 1))
    assert np.allclose(b1[:301], b2[:301]) and np.allclose(a1[:301], a2[:301])
    r1 = rolling_ols(y, x, 120)[1]
    r2 = rolling_ols(y2, x, 120)[1]
    assert np.allclose(r1[:301], r2[:301], equal_nan=True)


def test_state_machine_triggers():
    cfg = SignalConfig()
    z = np.array([0.0, 2.1, 1.0, -0.1, -2.2, -3.6, 0, 0])
    path = SpreadPath(S=z, z=z, beta=np.ones((len(z), 2)))
    st, rule = SpreadState(), {"type": "z", "entry": 2.0}
    side, ev = st.decide(1, path, rule, True, cfg)
    assert (side, ev) == (-1, "entry")                    # z >= +2 -> short spread
    st.side, st.entry_day = side, 1
    assert st.decide(2, path, rule, True, cfg) == (-1, None)
    assert st.decide(3, path, rule, True, cfg)[1] == "converged"   # crossed zero
    st = SpreadState()
    side, ev = st.decide(4, path, rule, True, cfg)
    assert (side, ev) == (1, "entry")
    st.side, st.entry_day = side, 4
    assert st.decide(5, path, rule, True, cfg)[1] == "stop_loss"   # |z| >= 3.5
    st = SpreadState()
    assert st.decide(4, path, rule, False, cfg) == (0, None)        # risk engine veto


def test_time_stop():
    cfg = SignalConfig()
    z = np.full(40, -1.0)
    path = SpreadPath(S=z, z=z, beta=np.ones((40, 2)))
    st = SpreadState()
    st.side, st.entry_day = 1, 0
    assert st.decide(cfg.max_holding_days, path, {"type": "z", "entry": 2}, True, cfg)[1] == "time_stop"
