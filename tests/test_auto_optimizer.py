"""gpcam.AutoOptimizer. It needs an fvgp with fvgp.choose_model."""
import copy
import pickle

import numpy as np
import pytest

from fvgp import GP
from gpcam import AutoOptimizer, GPOptimizer, InducingGPOptimizer

model_choice = pytest.importorskip("fvgp.model_choice", reason="this fvgp has no choose_model")
InducingGP = pytest.importorskip("fvgp.inducing_gp", reason="this fvgp has no InducingGP").InducingGP
pytestmark = [pytest.mark.filterwarnings("ignore:No noise function"), pytest.mark.filterwarnings("ignore:Hyperparam")]
BOUNDS = np.array([[0.0, 1.0], [0.0, 1.0]])


def _hill(x): return np.sin(5 * x[:, 0]) * np.cos(4 * x[:, 1])


def _data(n=60, seed=0):
    x = np.random.default_rng(seed).random((n, 2))
    return x, _hill(x) + 1e-3 * np.random.default_rng(seed + 1).standard_normal(n)




def _cost(origin, x): return np.ones(len(x))


@pytest.fixture
def small(monkeypatch):
    """The dense GP up to 50 points, so that its replacement can be watched."""
    monkeypatch.setattr(model_choice, "DENSE_MAX_POINTS", 50)


def test_loop_replaces_the_model(small):
    x, y = _data(45)
    gp = AutoOptimizer(cost_function=_cost, args={"a": 0.5, "b": 1.0})
    assert gp.x_data is None and gp.model_name is None
    gp.tell(x, y)
    assert isinstance(gp.optimizer, GPOptimizer) and gp.model_name == "additive" and gp.choice is None
    gp.train()
    assert set(gp.choice.scores) == {"additive", "gp", "tabular"} and gp.model_name == "additive"
    new = gp.ask(BOUNDS, n=10)["x"]
    gp.tell(new, _hill(new))
    assert gp.model_name == "additive"                              # nothing changes outside train()
    gp.train()
    assert isinstance(gp.optimizer, InducingGPOptimizer) and gp.model_name == "inducing"
    assert set(gp.choice.scores) == {"vecchia", "vecchia52", "inducing"}
    assert len(gp.x_data) == 55 and np.allclose(gp.y_data[-10:], _hill(new))
    assert gp.cost_function is _cost and gp.args == {"a": 0.5, "b": 1.0}
    assert np.abs(gp.posterior_mean(x)["m(x)"] - y).max() < 0.05
    for acquisition in ("ucb", "target probability", lambda x, gpo: gpo.posterior_mean(x)["m(x)"]):
        assert gp.ask(BOUNDS, acquisition_function=acquisition)["x"].shape == (1, 2)


def test_training_goes_on_from_the_comparison(small, monkeypatch):
    if not hasattr(model_choice.Choice, "trained"): pytest.skip("this fvgp has no Choice.trained")
    for n in (45, 60):                                        # the model stays, or is replaced
        x, y = _data(n)
        gp = AutoOptimizer(x[:45], y[:45])
        if n > 45: gp.tell(x[45:], y[45:])
        started = []
        for cls in (GP, InducingGP):
            monkeypatch.setattr(cls, "_resume", lambda self, trained, old=cls._resume:
                                started.append(self.hyperparameters.copy()) or old(self, trained))
        gp.train()
        assert np.array_equal(started[-1], gp.choice.trained.hyperparameters)
        monkeypatch.undo()
        monkeypatch.setattr(model_choice, "DENSE_MAX_POINTS", 50)


def test_compares_again_only_with_half_as_many_points_more(small):
    x, y = _data(100)
    gp = AutoOptimizer(x[:60], y[:60], noise_variances=np.full(60, 1e-6))
    gp.train()
    first = gp.choice
    assert first.scores
    gp.tell(x[60:80], y[60:80], noise_variances=np.full(20, 1e-6))
    gp.train()
    assert gp.choice is first
    gp.tell(x[80:], y[80:], noise_variances=np.full(20, 1e-6))
    gp.train()
    assert gp.choice is not first and np.array_equal(gp.noise_variances, np.full(100, 1e-6))
    gp.tell(x[:20], y[:20], noise_variances=np.full(20, 1e-6), append=False)
    gp.train()                                                      # other data, few of them
    assert gp.model_name == "gp" and "too few" in gp.choice.reason


def test_by_hand(small):
    x, y = _data()
    gp = AutoOptimizer(x, y, model="vecchia", neighbors=20)
    gp.train()
    assert gp.model_name == "vecchia" and gp.optimizer.model.neighbors == 20 and gp.choice is None
    gp = AutoOptimizer(x, y, kernel_function="matern")              # an argument of GPOptimizer
    gp.train()
    assert isinstance(gp.optimizer, GPOptimizer) and gp.choice is None
    with pytest.raises(ValueError, match="no optimizer"): AutoOptimizer(model="grid")
    with pytest.raises(ValueError, match="no model"): AutoOptimizer(model="forest")


def test_bounds_keep_the_model(small):
    x, y = _data()
    gp = AutoOptimizer(x, y)
    assert gp.model_name == "vecchia52"                               # the first that the rules allow
    gp.train(hyperparameter_bounds=gp.optimizer.model.get_hyperparameter_bounds())
    assert gp.model_name == "vecchia52" and gp.choice is None


def test_several_outputs_and_other_inputs_stay_with_the_dense_gp(small):
    x, y = _data()
    gp = AutoOptimizer(x, np.stack([y, 2 * y], axis=1))
    gp.train()
    assert gp.model_name == "gp" and gp.posterior_mean(x[:3])["m(x)"].shape == (3, 2)


def test_optimize():
    def measure(x): return _hill(np.asarray(x).reshape(-1, 2)), np.full(len(np.asarray(x).reshape(-1, 2)), 1e-4)
    gp = AutoOptimizer()
    found = gp.optimize(func=measure, search_space=BOUNDS, max_iter=3, train_at=(12,))
    assert len(found["trace x"]) == 13 and gp.model_name == "gp"


def test_settings_copies_and_pickles():
    x, y = _data()
    gp = AutoOptimizer(x, y)
    gp.cost_function, gp.args = _cost, {"a": 1}
    assert gp.optimizer.cost_function is _cost and gp.optimizer.args == {"a": 1}
    for other in (copy.deepcopy(gp), pickle.loads(pickle.dumps(gp))):
        assert other.optimizer is not gp.optimizer and other.model_name == "additive"
        assert np.allclose(other.posterior_mean(x)["m(x)"], gp.posterior_mean(x)["m(x)"])
    with pytest.raises(AttributeError): gp.no_such_thing
