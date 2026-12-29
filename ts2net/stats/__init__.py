"""
Statistical functions for time series and network analysis.

This module provides statistical functions for analyzing time series data
and networks, including correlation analysis, surrogate data generation,
recurrence analysis, and network motif analysis.
"""

from .stats import (
    permutation_entropy,
    cao_e1_e2,
    false_nearest_neighbors,
    rqa_full,
    corr_sig,
    ccf_sig,
    ccf_perm_pvalue,
    corr_perm_pvalue,
    effective_sample_size,
    fdr_bh,
    fisher_z_ci,
    surrogate_phase,
    surrogate_circular,
    iaaft,
    iaaft_legacy,
    motif_zscore,
    rqa_measures,
    partial_corr,
    partial_corr_sig,
)

from .null_models import (
    generate_surrogate,
    compute_network_metric_significance,
    compute_multiple_metrics_significance,
    compute_zscore,
    NetworkSignificanceResult,
)

from .visibility_inference import (
    CouplingTest,
    VisibilityTest,
    coupling_test,
    degree_exponent,
    hvg_expected_edges,
    visibility_test,
)

from .threshold_sensitivity import threshold_sensitivity_sweep

__all__ = [
    'permutation_entropy',
    'cao_e1_e2', 
    'false_nearest_neighbors',
    'rqa_full',
    'corr_sig',
    'ccf_sig',
    'ccf_perm_pvalue',
    'corr_perm_pvalue',
    'effective_sample_size',
    'fdr_bh',
    'fisher_z_ci',
    'surrogate_phase',
    'surrogate_circular',
    'iaaft',
    'iaaft_legacy',
    'motif_zscore',
    'rqa_measures',
    'partial_corr',
    'partial_corr_sig',
    # Null models and significance testing
    'generate_surrogate',
    'compute_network_metric_significance',
    'compute_multiple_metrics_significance',
    'compute_zscore',
    'NetworkSignificanceResult',
    'threshold_sensitivity_sweep',
    'visibility_test',
    'VisibilityTest',
    'coupling_test',
    'CouplingTest',
    'hvg_expected_edges',
    'degree_exponent',
]
