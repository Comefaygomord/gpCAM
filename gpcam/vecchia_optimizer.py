import copy
import inspect
import warnings

import numpy as np
from fvgp import GP

from .gp_optimizer_base import GPOptimizerBase

try:
    from fvgp.vecchia_gp import VecchiaGP
except ImportError:  # pragma: no cover - depends on the installed fvgp
    VecchiaGP = None


class VecchiaGPOptimizer(GPOptimizerBase):
    """
    ``ask()``, ``tell()`` and ``train()`` for many data points in any number of dimensions.

    It is used like :py:class:`gpcam.GPOptimizer`, but the Gaussian process behind it is a
    :py:class:`fvgp.VecchiaGP`: every point is conditioned on its nearest neighbors only, so training takes
    seconds where the dense GP takes minutes or runs out of memory. From a few thousand points on it is the faster
    choice; below that, and for anything not listed here, use ``GPOptimizer``.

    Fixed: one output, an array of inputs, a Matern kernel (nu = 3/2 or 5/2) with one length scale per dimension, a
    constant prior mean. The acquisition functions ``variance``, ``ucb``, ``lcb``, ``maximum``, ``minimum``,
    ``expected improvement``, ``probability of improvement``, ``target probability``, ``knowledge gradient``,
    ``noisy expected improvement`` and callables work, with cost functions and greedy batches. ``gradient``,
    ``relative information entropy`` and ``total correlation`` do not: they need the full covariance matrix.
    Methods of ``GP`` that do raise a ``NotImplementedError``.

    Parameters
    ----------
    x_data : np.ndarray, optional
        The input point positions, shape (V, D). Without data, the first ``tell()`` builds the GP.
    y_data : np.ndarray, optional
        The values of the data points, shape (V) or (V, 1).
    init_hyperparameters : np.ndarray, optional
        [signal variance, one length scale per dimension, noise variance], without the last one if
        ``noise_variances`` are given. The default is a rough guess from the data, meant to be trained.
    noise_variances : np.ndarray, optional
        Known noise variances, shape (V). By default, one variance is a hyperparameter, learned by ``train()``.
    neighbors : int, optional
        Neighbors per point in the likelihood. The default is 30.
    prediction_neighbors : int, optional
        Data points each prediction is conditioned on. The default is 200. ``ask()`` spends its time there.
    cost_function : Callable, optional
        As for ``GPOptimizer``.
    logging : bool, optional
        If True, logging is enabled.
    args : dict, optional
        Settings of the acquisition functions, as for ``GPOptimizer``.
    seed : int, optional
        Seed of the random order in which the points are conditioned on each other.
    nu : float, optional
        Smoothness of the Matern kernel, 1.5 (default) or 2.5, for smooth functions.

    Attributes
    ----------
    model : fvgp.VecchiaGP or None
        The Gaussian process, once there are data.
    """

    def __init__(self, x_data=None, y_data=None, init_hyperparameters=None, noise_variances=None, neighbors=30,
                 prediction_neighbors=200, cost_function=None, logging=False, args=None, seed=0, nu=1.5):
        if VecchiaGP is None:  # pragma: no cover - depends on the installed fvgp
            raise ImportError("VecchiaGPOptimizer needs a version of fvgp with fvgp.VecchiaGP.")
        self.model = None
        self._settings = dict(neighbors=neighbors, prediction_neighbors=prediction_neighbors, seed=seed, nu=nu)
        super().__init__(x_data, y_data, init_hyperparameters=init_hyperparameters,
                         noise_variances=noise_variances, cost_function=cost_function, logging=logging, args=args)

    def _initializeGP(self, x_data, y_data, noise_variances=None):
        self.model = VecchiaGP(x_data, y_data, init_hyperparameters=self.init_hyperparameters,
                               noise_variances=noise_variances, **self._settings)
        self.gp = True

    # ---- what ask() and the acquisition functions read ---------------------------------------------------
    @property
    def x_data(self): return self.model.x_data if self.gp else None

    @property
    def y_data(self): return self.model.y_data if self.gp else None

    @property
    def noise_variances(self): return self.model.noise_variances if self.gp else None

    @property
    def hyperparameters(self): return self.model.hyperparameters if self.gp else None

    @property
    def args(self): return self._args

    @args.setter
    def args(self, a): self._args = a

    @property
    def multi_task_mode(self): return None

    @property
    def input_space_dimension(self): return self.model.x_data.shape[1] if self.gp else None

    input_set_dim = index_set_dim = input_space_dimension

    @property
    def output_num(self): return 1

    @property
    def gp2Scale(self): return False

    def get_data(self):
        """The data and settings as a dict, with the keys of :py:meth:`gpcam.GPOptimizer.get_data`."""
        if not self.gp: return "GP not yet initialized; tell() data!"
        noise = self.noise_variances
        return {
            "input dim": self.input_space_dimension,
            "multi-task mode": None,
            "x data": self.x_data,
            "y data": self.y_data,
            "original y data": self.y_data,
            "measurement variances": np.full(len(self.y_data), self.hyperparameters[-1]) if noise is None else noise,
            "hyperparameters": self.hyperparameters,
            "cost function": self.cost_function}

    # ---- the Gaussian process ----------------------------------------------------------------------------
    def _model(self):
        assert self.gp, "GP not yet initialized; tell() data!"
        return self.model

    def train(self, hyperparameter_bounds=None, max_iter=50, **ignored):
        """
        Train the hyperparameters on the log marginal likelihood; see :py:meth:`fvgp.VecchiaGP.train`.

        It has one method of its own. Other arguments of ``GPOptimizer.train`` (``method``, ``n_restarts``, ...)
        are accepted, so that scripts run unchanged, and ignored with a warning.
        """
        if ignored: warnings.warn(f"VecchiaGPOptimizer.train ignores {sorted(ignored)}.", stacklevel=2)
        return self._model().train(hyperparameter_bounds=hyperparameter_bounds, max_iter=max_iter)

    def get_hyperparameters(self): return self._model().get_hyperparameters()

    def set_hyperparameters(self, hps): self._model().set_hyperparameters(hps)

    def set_args(self, args): self._args = args

    def log_likelihood(self, hyperparameters=None): return self._model().log_likelihood(hyperparameters)

    def update_gp_data(self, x_new, y_new, noise_variances_new=None, append=True, rank_n_update=None):
        """See :py:meth:`fvgp.VecchiaGP.update_gp_data`; there is no factorization ``rank_n_update`` could spare."""
        self._model().update_gp_data(x_new, y_new, noise_variances_new, append=append)

    def posterior_mean(self, x_pred, x_out=None, exact=False):
        """
        See :py:meth:`fvgp.VecchiaGP.posterior_mean`. ``exact=True`` uses all the data, for a final map of the function;
        ``ask()`` uses the nearest points.
        """
        self._single_output(x_out)
        found = self._model().posterior_mean(x_pred, exact=exact)
        return dict(found, x_out=None, **{"m(x)_flat": found["m(x)"]})

    def posterior_covariance(self, x_pred, x_out=None, variance_only=False, add_noise=False):
        """See :py:meth:`fvgp.VecchiaGP.posterior_covariance`."""
        self._single_output(x_out)
        found = self._model().posterior_covariance(x_pred, variance_only=variance_only, add_noise=add_noise)
        return dict(found, x_out=None, **{"v_flat": found["v(x)"], "S_flat": found["S"]})

    @staticmethod
    def _single_output(x_out):
        if x_out is not None: raise ValueError("x_out is for multi-task GPs; VecchiaGPOptimizer has one output.")

    def _posterior_blocks(self, x_ref, x_cand):
        """For ``knowledge gradient`` and ``noisy expected improvement``; see ``surrogate_model._scalarized_blocks``."""
        return self._model().posterior_blocks(x_ref, x_cand)

    def _ranking_mean(self, x):
        """A cheaper posterior mean, good enough to say which data points are among the best."""
        return self._model()._predict(np.asarray(x, dtype=float), self.model.neighbors)[0]

    def _copy_for_batch(self):
        """A copy whose prior mean stays when ``ask()`` adds pseudo-points."""
        work = copy.copy(self)
        work.model = copy.deepcopy(self.model)
        if work.model.prior_mean is None: work.model.prior_mean = float(np.mean(self.y_data))
        return work

    # ---- pickling ----------------------------------------------------------------------------------------
    def __getstate__(self): return dict(self.__dict__)

    def __setstate__(self, state): self.__dict__.update(state)


# methods of GP that only call posterior_mean and posterior_covariance, or no GP at all
_FROM_THE_POSTERIOR = {"rmse", "nrmse", "mae", "mape", "crps", "nlpd", "msll", "r2", "picp", "mpiw", "interval_score",
                       "coverage_curve", "plot_observed_vs_predicted", "make_1d_x_pred", "make_2d_x_pred",
                       "gaussian_1d"}


def _unavailable(name):
    def method(self, *args, **kwargs):
        raise NotImplementedError(f"VecchiaGPOptimizer has no {name}; it needs the full covariance matrix or a "
                                  "feature of GPOptimizer. Use GPOptimizer.")
    method.__name__ = name
    method.__doc__ = "Not available here; use :py:class:`gpcam.GPOptimizer`."
    return method


# the methods of GP rest on its covariance matrix, which does not exist here: say so instead of failing inside
for _name, _member in inspect.getmembers(GP):
    if _name.startswith("_") or _name in _FROM_THE_POSTERIOR or _name in vars(VecchiaGPOptimizer): continue
    if isinstance(_member, property): setattr(VecchiaGPOptimizer, _name, property(_unavailable(_name)))
    elif _name not in vars(GPOptimizerBase): setattr(VecchiaGPOptimizer, _name, _unavailable(_name))
del _name, _member
