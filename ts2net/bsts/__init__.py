"""
Structural time series decomposition, and networks of what it leaves over.

The model is the one behind Bayesian structural time series (BSTS), fitted here
by maximum likelihood.
"""

from .decompose import BSTSSpec, decompose
from .features import features, FeaturesResult

__all__ = ['BSTSSpec', 'decompose', 'features', 'FeaturesResult']
