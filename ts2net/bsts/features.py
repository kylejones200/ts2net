"""
Extract features from time series with optional BSTS decomposition.

Combines structural decomposition with network analysis of residuals.
"""

from dataclasses import dataclass
from typing import Optional, List, Dict, Any
import numpy as np
from numpy.typing import NDArray

from .decompose import BSTSSpec, decompose, DecompositionResult
from ..api import HVG, NVG, TransitionNetwork
from ..stats import hvg_expected_edges


@dataclass
class FeaturesResult:
    """Result of feature extraction with BSTS decomposition.
    
    Attributes
    ----------
    raw_stats : dict
        Basic statistics of raw series (mean, std, min, max, etc.)
    structural_stats : dict
        Structural component statistics (variances, seasonal strength, etc.)
    residual_network_stats : dict
        Network statistics of the innovations, the one-step-ahead errors of the
        model (HVG, NVG, transition), or of the raw series without a model. For
        HVG, ``expected_avg_degree`` is the mean degree of the same values in
        random order, which is what a model that misses nothing gives.
    """
    raw_stats: Dict[str, Any]
    structural_stats: Dict[str, Any]
    residual_network_stats: Dict[str, Any]


def _compute_raw_stats(series: NDArray[np.float64]) -> Dict[str, float]:
    """Compute basic statistics of raw series."""
    return {
        'mean': float(np.mean(series)),
        'std': float(np.std(series)),
        'min': float(np.min(series)),
        'max': float(np.max(series)),
        'median': float(np.median(series)),
        'q25': float(np.percentile(series, 25)),
        'q75': float(np.percentile(series, 75)),
        'n_points': len(series)
    }


def _compute_structural_stats(decomp: DecompositionResult) -> Dict[str, Any]:
    """Compute statistics of structural components."""
    steps = decomp.innovations[np.isfinite(decomp.innovations)]
    lag1 = np.corrcoef(steps[:-1], steps[1:])[0, 1]
    stats = {
        'level_variance': decomp.level_variance,
        'error_variance': decomp.error_variance,
        # Near zero if the model captures the dependence between samples.
        'innovation_lag1_autocorr': float(np.nan_to_num(lag1)),
    }
    if decomp.trend_variance is not None:
        stats['trend_variance'] = decomp.trend_variance
    if decomp.seasonal_variance:
        stats['seasonal_variance'] = decomp.seasonal_variance
        stats['seasonal_strength'] = decomp.seasonal_strength
    return stats


def _compute_network_stats(
    residual: NDArray[np.float64],
    methods: List[str],
    nvg_limit: Optional[int] = None
) -> Dict[str, Any]:
    """Compute network statistics on residual."""
    unknown = set(methods) - {'hvg', 'nvg', 'transition'}
    if unknown:
        raise ValueError(f"unknown methods {sorted(unknown)}")
    stats = {}
    if 'hvg' in methods:
        stats['hvg'] = _pick(HVG(output='stats').build(residual))
        stats['hvg']['expected_avg_degree'] = (
            2 * hvg_expected_edges(residual) / len(residual)
        )
    if 'nvg' in methods:
        stats['nvg'] = _pick(NVG(output='stats', limit=nvg_limit or 3000).build(residual))
    if 'transition' in methods:
        found = TransitionNetwork(symbolizer='ordinal', order=3, output='stats')
        stats['transition'] = _pick(found.build(residual))
        del stats['transition']['density']
    return stats


def _pick(graph: Any) -> dict[str, Any]:
    found = graph.stats()
    return {k: found.get(k) for k in ('n_nodes', 'n_edges', 'avg_degree', 'density')}


def features(
    series: NDArray[np.float64],
    methods: List[str] = None,
    bsts: Optional[BSTSSpec] = None,
    window: Optional[int] = None,
    nvg_limit: Optional[int] = None
) -> FeaturesResult:
    """
    Extract features from time series with optional BSTS decomposition.
    
    If BSTS is enabled, decomposes series and analyzes its innovations.
    If BSTS is disabled, analyzes raw series.
    
    Parameters
    ----------
    series : array
        Input time series
    methods : list of str, optional
        Network methods to apply: 'hvg', 'nvg', 'transition'
        Default: ['hvg', 'transition']
    bsts : BSTSSpec, optional
        BSTS decomposition specification. If None, analyzes raw series.
    window : int, optional
        Window size for windowed analysis. If None, analyzes full series.
    nvg_limit : int, optional
        Horizon limit for NVG (default: 3000)
    
    Returns
    -------
    FeaturesResult
        Three blocks: raw_stats, structural_stats, residual_network_stats
    
    Examples
    --------
    >>> from ts2net.bsts import features, BSTSSpec
    >>> spec = BSTSSpec(level=True, seasonal_periods=[24, 168])
    >>> result = features(x, methods=['hvg', 'transition'], bsts=spec)
    >>> print(result.structural_stats['seasonal_strength'])
    >>> print(result.residual_network_stats['hvg']['avg_degree'])
    """
    if methods is None:
        methods = ['hvg', 'transition']
    
    # Compute raw statistics
    raw_stats = _compute_raw_stats(series)
    
    # If no BSTS, analyze raw series
    if bsts is None:
        network_stats = _compute_network_stats(series, methods, nvg_limit)
        return FeaturesResult(
            raw_stats=raw_stats,
            structural_stats={},
            residual_network_stats=network_stats
        )
    
    decomp = decompose(series, bsts)
    # The smoothed residual is autocorrelated even under the right model, so
    # structure left in it proves nothing. The innovations are white.
    left = decomp.innovations[np.isfinite(decomp.innovations)]
    
    # Compute structural statistics
    structural_stats = _compute_structural_stats(decomp)
    
    if window is None:
        residual_network_stats = _compute_network_stats(left, methods, nvg_limit)
    else:
        # Windowed analysis - aggregate across windows
        window_stats = []
        for i in range(0, len(left) - window + 1, window):
            window_residual = left[i:i + window]
            if np.std(window_residual) > 0:  # Skip constant windows
                window_stat = _compute_network_stats(window_residual, methods, nvg_limit)
                window_stats.append(window_stat)
        
        # Aggregate window statistics (median, IQR)
        if window_stats:
            residual_network_stats = {}
            for method in methods:
                if method in window_stats[0]:
                    method_stats = [ws[method] for ws in window_stats if method in ws]
                    if method_stats:
                        # Aggregate key metrics
                        avg_degrees = [ms['avg_degree'] for ms in method_stats]
                        n_edges = [ms['n_edges'] for ms in method_stats]
                        residual_network_stats[method] = {
                            'avg_degree_median': float(np.median(avg_degrees)),
                            'avg_degree_q25': float(np.percentile(avg_degrees, 25)),
                            'avg_degree_q75': float(np.percentile(avg_degrees, 75)),
                            'n_edges_median': float(np.median(n_edges)),
                            'n_windows': len(method_stats)
                        }
        else:
            residual_network_stats = {}
    
    return FeaturesResult(
        raw_stats=raw_stats,
        structural_stats=structural_stats,
        residual_network_stats=residual_network_stats
    )
