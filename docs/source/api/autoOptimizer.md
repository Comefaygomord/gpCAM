# AutoOptimizer

`ask()`, `tell()` and `train()` with the model that suits the data. Use it when you do not want to choose:

```python
from gpcam import AutoOptimizer

gpo = AutoOptimizer(x_data, y_data)
gpo.train()                                       # chooses the model, then trains it
new = gpo.ask(bounds, acquisition_function="ucb")["x"]
gpo.tell(new, measure(new))

gpo.model_name                                    # "additive", "tabular", "vecchia52", ...
gpo.choice.reason                                 # why
```

The choice has two steps. Rules exclude what does not fit the number of points, dimensions and outputs or the
memory of the computer. If several models are left, each is trained on a part of the data and predicts the
rest; the one with the best predictive density wins. As the data grow, `train()` repeats
this and may replace the model: a loop that starts with 20 points and a dense GP continues with
inducing points beyond 2500 points if the function is smooth, with nearest neighbors beyond 5000, or beyond 20 000 with a CUDA GPU, where the dense GP moves from 2000 points on.
[Which model?](https://github.com/Comefaygomord/fvGP/blob/HEAD/docs/source/api/choosing.md) in the
documentation of fvGP has the rules and the measurements behind them.

By hand:

```python
gpo = AutoOptimizer(x_data, y_data, model="vecchia52")      # by name, never replaced
gpo = AutoOptimizer(x_data, y_data, kernel_function=f)      # an argument of GPOptimizer means a GPOptimizer
gpo = GPOptimizer(x_data, y_data)                           # or take the class itself
```

A model that `fvgp.register_model` adds to the list takes part here as well if its class is a key of
`gpcam.auto_optimizer.OPTIMIZERS`.

`"total correlation"`, `"relative information entropy"` and `"gradient"` need the full covariance matrix and so
`model="gp"` or `"tabular"` once there are more than 2500 points. AutoOptimizer needs an fvgp newer than 4.11.1.

```{eval-rst}
.. autoclass:: gpcam.AutoOptimizer
    :members: ask, tell, train
```
