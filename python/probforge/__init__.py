# python/probforge/__init__.py
import os
from importlib.metadata import PackageNotFoundError, version as _pkg_version

from . import _probforge
from ._probforge import seed, seed_from_entropy
from .distributions import (
    Bernoulli, Beta, Binomial, ChiSquare, DiscreteUniform,
    Exponential, Gamma, Geometric, Hypergeometric,
    NegativeBinomial, Normal, Poisson, Uniform, Utils
)

# A forked child inherits its parent's engine state, so without this every
# multiprocessing worker would draw the same samples. The stdlib does the same.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=seed_from_entropy)

try:
    __version__ = _pkg_version("probforge")
except PackageNotFoundError:  # running from an uninstalled source checkout
    __version__ = "0.0.0+unknown"

__all__ = ["__version__",
           "Bernoulli", "Beta", "Binomial", "ChiSquare",
           "DiscreteUniform", "Exponential", "Gamma",
           "Geometric", "Hypergeometric", "NegativeBinomial",
           "Normal", "Poisson", "Uniform", "Utils",
           "seed", "seed_from_entropy"]