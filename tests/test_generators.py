"""Step 7 unit tests: closed forms vs Monte Carlo (10^6 draws).

Run from the repo root:  python -m pytest tests -q
"""
import numpy as np
import pytest

from data.generators import (KINDS, Noise, lognormal_optima, make_data,
                             monte_carlo_answers, true_answers, true_coefs)


@pytest.mark.parametrize("mu,sigma", [(0.0, 0.5), (1.0, 0.8), (-0.5, 1.0)])
def test_lognormal_check_case(mu, sigma):
    """Guide check case: e^(mu+s^2/2), e^mu, e^(mu-s^2)."""
    closed = lognormal_optima(mu, sigma)
    # Y = s * L with s = e^mu is the same as LogNormal(mu, sigma^2);
    # in our model that is m = s * E[L], i.e. k = E[L].
    s = np.exp(mu)
    m = s * np.exp(sigma**2 / 2)
    ours = true_answers(np.array([0.0]), dict(b0=m, b1=0, a=s, c=0),
                        Noise("lognormal", sigma))
    mc = monte_carlo_answers(m, s, Noise("lognormal", sigma))
    for key in ("mean", "median", "mape_opt"):
        assert ours[key][0] == pytest.approx(closed[key], rel=1e-3)
        assert mc[key] == pytest.approx(closed[key], rel=1e-2)


@pytest.mark.parametrize("kind", ["symmetric", "skewed", "hetero"])
def test_truth_matches_monte_carlo(kind):
    X, y, t = make_data(kind, 50, seed=1)
    p, noise = t["params"], Noise(t["noise"], t["params"].get("sigma", 0.6))
    for i in (0, 25, 49):
        x = X[i, 0]
        mc = monte_carlo_answers(p["b0"] + p["b1"] * x, p["a"] + p["c"] * x, noise)
        for key in ("mean", "median", "mape_opt"):
            assert t[key][i] == pytest.approx(mc[key], rel=1e-2, abs=1e-2)


def test_proportional_defaults_are_linear():
    """Default symmetric/skewed: all three truths are straight lines."""
    for kind in ("symmetric", "skewed"):
        for key, c in true_coefs(kind).items():
            assert c["max_nonlinearity"] < 1e-3, (kind, key)


@pytest.mark.parametrize("kind", KINDS)
def test_shapes_and_seed(kind):
    X1, y1, t1 = make_data(kind, 300, seed=7)
    X2, y2, _ = make_data(kind, 300, seed=7)
    assert X1.shape == (300, 1) and y1.shape == (300,)
    assert np.array_equal(y1, y2)                       # reproducible
    for key in ("mean", "median", "mape_opt"):
        assert t1[key].shape == (300,)


def test_skewed_noise_has_mean_zero():
    eps = Noise("lognormal", 0.8).sample(np.random.default_rng(0), 2_000_000)
    assert abs(eps.mean()) < 5e-3


def test_outliers_fraction_and_clean_truth():
    X, y, t = make_data("outliers", 1000, dict(frac=0.2), seed=0)
    assert t["is_outlier"].sum() == 200
    _, _, t0 = make_data("outliers", 1000, dict(frac=0.0), seed=0)
    assert np.allclose(t["mean"], t0["mean"])          # truth = clean process


def test_near_zero_flags_unusable_mape():
    _, _, t_ok = make_data("near_zero", 500, dict(shift=0.0), seed=0)
    _, _, t_bad = make_data("near_zero", 500, dict(shift=6.0), seed=0)
    assert not np.isnan(t_ok["mape_opt"]).all()
    assert np.isnan(t_bad["mape_opt"]).any()
    assert t_bad["p_nonpos"].max() > t_ok["p_nonpos"].max()
