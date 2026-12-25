# InducingGPOptimizer

`ask()`, `tell()` and `train()` for thousands to a hundred thousand points of a smooth function, in few or
many dimensions. It is used like
[GPOptimizer](gpOptimizer.md):

```python
from gpcam import InducingGPOptimizer

gpo = InducingGPOptimizer(x_data, y_data)          # the noise variance is learned
gpo.train()
new = gpo.ask(bounds, acquisition_function="ucb")["x"]
gpo.tell(new, measure(new))
```

It needs an fvgp newer than 4.11.1. With an older one, the constructor raises an `ImportError`.
The model behind it is `fvgp.InducingGP`. Up to a few thousand points take
`GPOptimizer(x_data, y_data, kernel_function="additive")`, a very similar model without the approximation and with every
feature. For functions with jumps, kinks or fine detail take [VecchiaGPOptimizer](vecchiaOptimizer.md).

```{eval-rst}
.. autoclass:: gpcam.InducingGPOptimizer
    :members: ask, tell, train, posterior_mean, posterior_covariance, get_data
```
