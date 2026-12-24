"""InducingGPOptimizer: needs an fvgp with fvgp.InducingGP."""
import pickle

import numpy as np
import pytest

from gpcam import AutoOptimizer, GPOptimizer, InducingGPOptimizer

pytest.importorskip("fvgp.inducing_gp", reason="this fvgp has no InducingGP")
from fvgp.smooth_kernels import AdditiveKernel  # noqa: E402

BOUNDS = np.array([[0., 1.]] * 3)
HPS = np.array([.5, 1., 1., 1., .5, .8, .8, .8])


def _hill(x): return 2. - ((x - .6) ** 2).sum(axis=1)


def test_all_points_inducing_score_like_gpoptimizer():
    noise, x = np.full(60, 1e-3), np.random.default_rng(0).random((60, 3))
    args = {"a": 1.5, "b": 2.}
    gp = InducingGPOptimizer(x, _hill(x), HPS, noise_variances=noise, inducing_points=60, args=args)
    dense = GPOptimizer(x, _hill(x), HPS, noise_variances=noise, kernel_function=AdditiveKernel(np.inf), args=args)
    x = np.random.default_rng(1).random((20, 3))
    for name in ("variance", "ucb", "lcb", "maximum", "minimum", "expected improvement",
                 "probability of improvement", "target probability", "knowledge gradient",
                 "noisy expected improvement"):
        ours, theirs = (g.evaluate_acquisition_function(x, acquisition_function=name) for g in (gp, dense))
        assert np.allclose(ours, theirs, atol=2e-2 * np.max(np.abs(theirs))), name
    ours, theirs = gp.posterior_covariance(x, add_noise=True), dense.posterior_covariance(x, add_noise=True)
    assert set(ours) == set(theirs) and np.allclose(ours["S_flat"], theirs["S_flat"], atol=1e-5)
    ours, theirs = gp.posterior_mean(x), dense.posterior_mean(x)
    assert set(ours) == set(theirs) and np.allclose(ours["m(x)_flat"], theirs["m(x)_flat"], atol=1e-4)
    with pytest.raises(ValueError, match="InducingGPOptimizer has one output"):
        gp.posterior_mean(x, x_out=np.array([0]))
    with pytest.raises(NotImplementedError, match="InducingGPOptimizer has no"): gp.gp_mutual_information(x)


def test_ask_tell_train():
    gp = InducingGPOptimizer(inducing_points=30, seed=3)
    assert gp.x_data is None and gp.hyperparameters is None
    x = np.random.default_rng(0).random((40, 3))
    gp.tell(x, _hill(x))
    before = gp.log_likelihood()
    with pytest.warns(UserWarning, match="InducingGPOptimizer.train ignores \\['method'\\]"): gp.train(method="mcmc")
    assert gp.log_likelihood() > before and gp.model.inducing_points == 30
    for _ in range(3):
        new = gp.ask(BOUNDS, acquisition_function="expected improvement")["x"]
        gp.tell(new, _hill(new))
    assert len(gp.y_data) == 43 and np.max(gp.y_data) > 1.99
    # the batch is chosen on a copy
    assert gp.ask(BOUNDS, n=3, acquisition_function="ucb")["x"].shape == (3, 3)
    assert len(gp.y_data) == 43 and gp.model.prior_mean is None
    again = pickle.loads(pickle.dumps(gp))
    assert np.array_equal(again.posterior_mean(x)["m(x)"], gp.posterior_mean(x)["m(x)"])
    # above the cap, the reference points of the knowledge gradient are ranked by the mean
    gp.set_args({"kg_reference_set_size": 20})
    assert np.all(gp.evaluate_acquisition_function(x[:3], acquisition_function="knowledge gradient") >= 0)


def test_by_name():
    x = np.random.default_rng(0).random((40, 3))
    gp = AutoOptimizer(x, _hill(x), model="inducing", inducing_points=20)
    gp.train()
    assert isinstance(gp.optimizer, InducingGPOptimizer) and gp.ask(BOUNDS)["x"].shape == (1, 3)
