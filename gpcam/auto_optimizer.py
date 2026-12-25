import numpy as np
from fvgp import GP

from .gp_optimizer import GPOptimizer
from .gp_optimizer_base import GPOptimizerBase
from .inducing_optimizer import InducingGP, InducingGPOptimizer
from .vecchia_optimizer import VecchiaGP, VecchiaGPOptimizer

try:
    from fvgp.model_choice import candidates, choose_model, named_model
except ImportError:  # pragma: no cover - depends on the installed fvgp
    choose_model = None

# The optimizer for each class of model. A model of fvgp.model_choice is a candidate if its class is listed here.
OPTIMIZERS = {GP: GPOptimizer, VecchiaGP: VecchiaGPOptimizer, InducingGP: InducingGPOptimizer}

COMPARE_AGAIN = 1.5     # compare the models again once there are this many times more points


class AutoOptimizer:
    """
    ``ask()``, ``tell()`` and ``train()`` with the model that suits the data.

    It stands in front of a :py:class:`gpcam.GPOptimizer` or one for more points (``.optimizer``),
    passes everything on to it, and replaces it when another model suits the data better. That happens
    only in ``train()``: the rules and the comparison on held-out data of :py:func:`fvgp.choose_model` run when the
    data have grown by half since the last time, or when the present model is no longer meant for so many points.
    ``.choice`` tells what was chosen and why.

    To choose by hand, name the model: ``AutoOptimizer(x, y, model="vecchia")``; then nothing is ever replaced. So it is
    with any argument that only ``GPOptimizer`` has (a kernel, a noise function, gp2Scale, ...), which means the
    model "gp". ``train()`` with ``hyperparameter_bounds`` or ``init_hyperparameters`` keeps the present
    model, because they are written for its hyperparameters. For positive or bounded observations take
    :py:class:`gpcam.LogGPOptimizer` or :py:class:`gpcam.LogitGPOptimizer`.

    Parameters
    ----------
    x_data, y_data, noise_variances, cost_function, logging, args
        As for :py:class:`gpcam.GPOptimizer`. Without data, the first ``tell()`` builds the model.
    model : str, optional
        "auto" (default), or the name of a model: "gp", the dense GP; "gp_gpu", the same on a CUDA GPU; "additive", a
        dense GP with a kernel for smooth functions and many inputs; "tabular", one with a kernel for irregular data;
        "inducing", inducing points, for many points of a smooth function; "vecchia" or "vecchia52", nearest neighbors,
        with a Matern kernel of smoothness 3/2 or 5/2; "sle", a GP with the sparse SLE kernel; or another one from
        ``fvgp.model_choice.MODELS`` whose class has an optimizer in ``gpcam.auto_optimizer.OPTIMIZERS``.
    kwargs
        Further arguments of the optimizer of that model.

    Attributes
    ----------
    optimizer : GPOptimizer or VecchiaGPOptimizer or InducingGPOptimizer
        The optimizer at work. Acquisition functions that are callables get it as their second argument.
    model_name : str or None
        The name of its model; None before there are data.
    choice : fvgp.model_choice.Choice or None
        The last automatic choice: ``model``, ``reason`` and the ``scores`` of the comparison.
    """

    def __init__(self, x_data=None, y_data=None, noise_variances=None, model="auto", cost_function=None,
                 logging=False, args=None, **kwargs):
        if choose_model is None:  # pragma: no cover - depends on the installed fvgp
            raise ImportError("AutoOptimizer needs a version of fvgp with fvgp.choose_model.")
        if model == "auto" and kwargs: model = "gp"
        if model != "auto" and named_model(model).cls not in OPTIMIZERS:
            raise ValueError(f"The model {model!r} has no optimizer in gpCAM.")
        self.model = model
        self.choice = self.model_name = None
        self._kwargs = kwargs
        self._compared_at = 0
        settings = dict(cost_function=cost_function, logging=logging, args=args)
        if x_data is None or y_data is None: self.optimizer = GPOptimizer(**settings)
        else: self._build(self._first_model(x_data, y_data), x_data, y_data, noise_variances, settings)

    def _first_model(self, x, y):
        """The named model, or the first one that the rules allow; ``train()`` compares."""
        return candidates(x, y, OPTIMIZERS)[0] if self.model == "auto" else named_model(self.model)

    def _build(self, model, x, y, noise_variances, settings=None, trained=None):
        if settings is None:
            settings = {name: getattr(self.optimizer, name) for name in ("cost_function", "logging", "args")}
        if trained is not None: settings["init_hyperparameters"] = trained.hyperparameters
        self.optimizer = OPTIMIZERS[model.cls](x, y, noise_variances=noise_variances,
                                               **{**model.kwargs, **self._kwargs, **settings})
        self.model_name = model.name
        if trained is not None: getattr(self.optimizer, "model", self.optimizer)._resume(trained)

    def tell(self, x, y, noise_variances=None, append=True, **kwargs):
        """See :py:meth:`gpcam.GPOptimizer.tell`."""
        if not append: self._compared_at = 0
        if self.optimizer.gp: self.optimizer.tell(x, y, noise_variances=noise_variances, append=append, **kwargs)
        else: self._build(self._first_model(x, y), x, y, noise_variances)

    def ask(self, *args, **kwargs):
        """See :py:meth:`gpcam.GPOptimizer.ask`."""
        return self.optimizer.ask(*args, **kwargs)

    def train(self, **kwargs):
        """Choose the model, if it is time to, then train it; see :py:meth:`gpcam.GPOptimizer.train`."""
        fixed = any(kwargs.get(name) is not None for name in ("hyperparameter_bounds", "init_hyperparameters"))
        if self.model == "auto" and not fixed and self.optimizer.gp: self._choose()
        return self.optimizer.train(**kwargs)

    def _choose(self):
        x, y, noise_variances = self.optimizer.x_data, self.optimizer.y_data, self.optimizer.noise_variances
        allowed = [model.name for model in candidates(x, y, OPTIMIZERS)]
        if len(x) < COMPARE_AGAIN * self._compared_at and self.model_name in allowed: return
        self.choice = choose_model(x, y, noise_variances, classes=OPTIMIZERS)
        self._compared_at = len(x)
        # more than one output is only for the class at work, which holds such data in a form of its own
        trained = getattr(self.choice, "trained", None)     # where the comparison ended: training goes on from there
        if self.choice.model.name != self.model_name:
            self._build(self.choice.model, x, np.reshape(y, -1), noise_variances, trained=trained)
        elif trained is not None:
            gp = getattr(self.optimizer, "model", self.optimizer)
            gp.set_hyperparameters(trained.hyperparameters)
            gp._resume(trained)

    optimize = GPOptimizerBase.optimize     # the loop of tell(), ask() and train() above

    @property
    def cost_function(self): return self.optimizer.cost_function

    @cost_function.setter
    def cost_function(self, f): self.optimizer.cost_function = f

    @property
    def args(self): return self.optimizer.args

    @args.setter
    def args(self, a): self.optimizer.args = a

    def __getattr__(self, name):
        # only called for what is not found here; "optimizer" itself is missing while an object is unpickled
        if name == "optimizer" or name.startswith("__"): raise AttributeError(name)
        return getattr(self.optimizer, name)
