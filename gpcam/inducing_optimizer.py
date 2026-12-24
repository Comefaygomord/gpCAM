import numpy as np

from .vecchia_optimizer import VecchiaGPOptimizer

try:
    from fvgp.inducing_gp import InducingGP
except ImportError:  # pragma: no cover - depends on the installed fvgp
    InducingGP = None


class InducingGPOptimizer(VecchiaGPOptimizer):
    """
    ``ask()``, ``tell()`` and ``train()`` for many data points of a smooth function, in few or many dimensions.

    It is used like :py:class:`gpcam.GPOptimizer`, but the Gaussian process behind it is a
    :py:class:`fvgp.InducingGP`: a smooth function of all inputs, described by its values at some hundred inducing
    points, plus one smooth function per input. Every prediction uses all the data and costs the same for any number of
    them. For functions with jumps, kinks or fine detail take :py:class:`gpcam.VecchiaGPOptimizer`; up to a few thousand
    points ``GPOptimizer(x, y, kernel_function="additive")`` is a very similar model without the approximation.

    One output, an array of inputs and a constant prior mean. The acquisition functions are those of
    ``VecchiaGPOptimizer``.

    Parameters
    ----------
    x_data : np.ndarray, optional
        The input point positions, shape (V, D). Without data, the first ``tell()`` builds the GP.
    y_data : np.ndarray, optional
        The values of the data points, shape (V) or (V, 1).
    init_hyperparameters : np.ndarray, optional
        [variance, one length scale per dimension, variance of the functions of one input, one length scale for each,
        noise variance], without the last one if ``noise_variances`` are given. The default is a rough guess from
        the data, meant to be trained.
    noise_variances : np.ndarray, optional
        Known noise variances, shape (V). By default, one variance is a hyperparameter, learned by ``train()``.
    inducing_points : int, optional
        The default is 500. More are more accurate and slower.
    cost_function : Callable, optional
        As for ``GPOptimizer``.
    logging : bool, optional
        If True, logging is enabled.
    args : dict, optional
        Settings of the acquisition functions, as for ``GPOptimizer``.
    seed : int, optional
        Seed of the choice of the inducing points.

    Attributes
    ----------
    model : fvgp.InducingGP or None
        The Gaussian process, once there are data.
    """

    def __init__(self, x_data=None, y_data=None, init_hyperparameters=None, noise_variances=None,
                 inducing_points=500, cost_function=None, logging=False, args=None, seed=0):
        if InducingGP is None:  # pragma: no cover - depends on the installed fvgp
            raise ImportError("InducingGPOptimizer needs a version of fvgp with fvgp.InducingGP.")
        self._inducing_points = inducing_points
        super().__init__(x_data, y_data, init_hyperparameters=init_hyperparameters, noise_variances=noise_variances,
                         cost_function=cost_function, logging=logging, args=args, seed=seed)

    def _initializeGP(self, x_data, y_data, noise_variances=None):
        self.model = InducingGP(x_data, y_data, init_hyperparameters=self.init_hyperparameters,
                                noise_variances=noise_variances, inducing_points=self._inducing_points,
                                seed=self._settings["seed"])
        self.gp = True

    def train(self, hyperparameter_bounds=None, max_iter=100, **ignored):
        """Train the hyperparameters; see :py:meth:`fvgp.InducingGP.train`. Arguments of other optimizers are ignored
        with a warning."""
        return super().train(hyperparameter_bounds=hyperparameter_bounds, max_iter=max_iter, **ignored)

    def posterior_mean(self, x_pred, x_out=None):
        """See :py:meth:`fvgp.InducingGP.posterior_mean`."""
        self._single_output(x_out)
        found = self._model().posterior_mean(x_pred)
        return dict(found, x_out=None, **{"m(x)_flat": found["m(x)"]})

    def _ranking_mean(self, x):
        """The posterior mean is as cheap as it gets."""
        return self._model().posterior_mean(np.asarray(x, dtype=float))["m(x)"]
