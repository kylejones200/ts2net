"""
Visualization module for ts2net.

Clean, scalable plotting functions for time series network analysis.
All functions return (fig, ax) for further customization.
"""

from .draw import draw_tsgraph
from .graph import (
    TSGraph,
    build_ordinal_partition_graph,
    build_recurrence_graph,
    build_visibility_graph,
    optimal_dim,
    optimal_lag,
)
from .plots import (
    plot_degree_ccdf,
    plot_degree_profile,
    plot_hvg_small,
    plot_method_comparison,
    plot_recurrence_matrix,
    plot_series_with_events,
    plot_window_feature_map,
)

__all__ = [
    "plot_series_with_events",
    "plot_degree_profile",
    "plot_degree_ccdf",
    "plot_method_comparison",
    "plot_window_feature_map",
    "plot_hvg_small",
    "plot_recurrence_matrix",
    "TSGraph",
    "build_visibility_graph",
    "build_recurrence_graph",
    "build_ordinal_partition_graph",
    "optimal_lag",
    "optimal_dim",
    "draw_tsgraph",
]
