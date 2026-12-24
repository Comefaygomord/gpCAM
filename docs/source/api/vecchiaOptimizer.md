# VecchiaGPOptimizer

`ask()`, `tell()` and `train()` for thousands to tens of thousands of points in any number of dimensions. It is used like
[GPOptimizer](gpOptimizer.md):

```python
from gpcam import VecchiaGPOptimizer

gpo = VecchiaGPOptimizer(x_data, y_data)          # the noise variance is learned
gpo.train()
new = gpo.ask(bounds, acquisition_function="ucb")["x"]
gpo.tell(new, measure(new))
```

It needs an fvgp newer than 4.11.1. With an older one, the constructor raises an `ImportError`.
Below a few thousand points `GPOptimizer` is as fast or faster, exact, and has every feature.

```{eval-rst}
.. autoclass:: gpcam.VecchiaGPOptimizer
    :members: ask, tell, train, posterior_mean, posterior_covariance, get_data
```
