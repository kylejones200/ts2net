"""
Time series to networks, and tests of what the networks show.

Names are loaded the first time they are used, so importing ts2net is quick and
an optional dependency is only needed by the functions that use it.
"""

from __future__ import annotations

import sys as _sys
from importlib import import_module as _import_module
from importlib.util import find_spec as _find_spec
from pkgutil import iter_modules as _iter_modules
from typing import TYPE_CHECKING

# The compiled extension ships inside the package. Alias it as top-level
# ``ts2net_rs`` before anything else is imported, since that is how the package
# refers to it. Without a built extension, fall back to whatever top-level
# ts2net_rs is installed, or none.
try:
    from . import ts2net_rs as _ts2net_rs

    _sys.modules.setdefault("ts2net_rs", _ts2net_rs)
except ImportError:
    pass

# The function has the name of its module, so it cannot wait. Whichever came
# first, the module or the name, would otherwise decide what ts2net.ccm is.
from .ccm import ccm as ccm
from .ccm import ccm_test as ccm_test

if TYPE_CHECKING:
    from .api import HVG as HVG
    from .api import NVG as NVG
    from .api import RecurrenceNetwork as RecurrenceNetwork
    from .api import TransitionNetwork as TransitionNetwork
    from .api import build_network as build_network
    from .api_windows import WindowFeatures as WindowFeatures
    from .api_windows import build_windows as build_windows
    from .api_windows import window_features as window_features
    from .bsts import BSTSSpec as BSTSSpec
    from .bsts import decompose as decompose
    from .bsts import features as features
    from .causal import CausalAnalysisResult as CausalAnalysisResult
    from .causal import CausalWorkflowSpec as CausalWorkflowSpec
    from .causal import FCIResult as FCIResult
    from .causal import PCResult as PCResult
    from .causal import VisibilityAsymmetryResult as VisibilityAsymmetryResult
    from .causal import causal_network_metrics as causal_network_metrics
    from .causal import causal_strength as causal_strength
    from .causal import conditional_transfer_entropy as conditional_transfer_entropy
    from .causal import directed_visibility_analysis as directed_visibility_analysis
    from .causal import directionality_index as directionality_index
    from .causal import fci_algorithm as fci_algorithm
    from .causal import fci_timeseries_network as fci_timeseries_network
    from .causal import granger_causality as granger_causality
    from .causal import granger_causality_network as granger_causality_network
    from .causal import pc_algorithm as pc_algorithm
    from .causal import pc_timeseries_network as pc_timeseries_network
    from .causal import run_causal_analysis as run_causal_analysis
    from .causal import search_granger_lag as search_granger_lag
    from .causal import search_te_lag as search_te_lag
    from .causal import time_lagged_causality_network as time_lagged_causality_network
    from .causal import transfer_entropy as transfer_entropy
    from .causal import transfer_entropy_network as transfer_entropy_network
    from .causal import visibility_irreversibility as visibility_irreversibility
    from .config import (
        PipelineConfig as PipelineConfig,
    )
    from .core import (
        graph_summary as graph_summary,
    )
    from .core.graph import (
        Graph as Graph,
    )
    from .dynamic import DynamicAnalysisResult as DynamicAnalysisResult
    from .dynamic import DynamicWorkflowSpec as DynamicWorkflowSpec
    from .dynamic import community_labels as community_labels
    from .dynamic import detect_regime_changes as detect_regime_changes
    from .dynamic import edge_transition_anomalies as edge_transition_anomalies
    from .dynamic import node_role_evolution as node_role_evolution
    from .dynamic import node_roles as node_roles
    from .dynamic import run_dynamic_analysis as run_dynamic_analysis
    from .dynamic import track_communities as track_communities
    from .dynamic import window_anomaly_scores as window_anomaly_scores
    from .exceptions import NotBuiltError as NotBuiltError
    from .exceptions import Ts2NetError as Ts2NetError
    from .exceptions import ValidationError as ValidationError
    from .factory import build_graph_from_config as build_graph_from_config
    from .factory import create_graph_builder as create_graph_builder
    from .graphs import MultiplexGraph as MultiplexGraph
    from .graphs import RollingGraphSequence as RollingGraphSequence
    from .graphs import adaptive_recurrence_network as adaptive_recurrence_network
    from .graphs import correlation_matrix as correlation_matrix
    from .graphs import correlation_network as correlation_network
    from .graphs import cross_recurrence_network as cross_recurrence_network
    from .graphs import edge_birth_death as edge_birth_death
    from .graphs import edge_persistence as edge_persistence
    from .graphs import entropy_max_symbolize as entropy_max_symbolize
    from .graphs import event_sequence_network as event_sequence_network
    from .graphs import event_sync_network as event_sync_network
    from .graphs import graph_churn as graph_churn
    from .graphs import multiplex_graph as multiplex_graph
    from .graphs import multiplex_visibility_graph as multiplex_visibility_graph
    from .graphs import partial_correlation_matrix as partial_correlation_matrix
    from .graphs import partial_correlation_network as partial_correlation_network
    from .graphs import recurrence_matrix as recurrence_matrix
    from .graphs import recurrence_quantification as recurrence_quantification
    from .graphs import rolling_correlation_matrix as rolling_correlation_matrix
    from .graphs import rolling_correlation_network as rolling_correlation_network
    from .graphs import sax_symbolize as sax_symbolize
    from .graphs import sax_transition_network as sax_transition_network
    from .graphs import similarity_matrix as similarity_matrix
    from .graphs import similarity_network as similarity_network
    from .io_adapters import from_pandas as from_pandas
    from .io_adapters import from_polars as from_polars
    from .io_polars import (
        load_series_from_parquet_polars as load_series_from_parquet_polars,
    )
    from .multiscale import MultiscaleGraphs as MultiscaleGraphs
    from .multiscale import coarse_grain as coarse_grain
    from .protocols import (
        NetworkBuilder as NetworkBuilder,
    )
    from .reports import DecisionPackage as DecisionPackage
    from .reports import DynamicChangeReport as DynamicChangeReport
    from .reports import EdgeExplanation as EdgeExplanation
    from .reports import GraphReport as GraphReport
    from .reports import NodeRoleSummary as NodeRoleSummary
    from .reports import Provenance as Provenance
    from .reports import build_decision_package as build_decision_package
    from .reports import build_dynamic_change_report as build_dynamic_change_report
    from .reports import build_graph_report as build_graph_report
    from .reports import explain_edge_from_graph as explain_edge_from_graph
    from .reports import explain_edges_from_causal as explain_edges_from_causal
    from .scale import AppendResult as AppendResult
    from .scale import IncrementalHVG as IncrementalHVG
    from .scale import PerformanceContract as PerformanceContract
    from .scale import approximate_knn_network as approximate_knn_network
    from .scale import approximate_knn_panel as approximate_knn_panel
    from .scale import build_windows_streaming as build_windows_streaming
    from .scale import edges_to_csr as edges_to_csr
    from .scale import estimate_window_job_memory_mb as estimate_window_job_memory_mb
    from .scale import get_performance_contract as get_performance_contract
    from .scale import has_pynndescent as has_pynndescent
    from .scale import iter_arrow_value_chunks as iter_arrow_value_chunks
    from .scale import iter_parquet_value_chunks as iter_parquet_value_chunks
    from .scale import iter_series_chunks as iter_series_chunks
    from .scale import iter_windows as iter_windows
    from .scale import list_performance_contracts as list_performance_contracts
    from .scale import should_use_approximate as should_use_approximate
    from .scale import stream_chunk_stats as stream_chunk_stats
    from .scale import to_sparse_csr as to_sparse_csr
    from .sindy import SINDyResult as SINDyResult
    from .sindy import SINDySpec as SINDySpec
    from .sindy import fit_sindy as fit_sindy
    from .sindy import sindy_coupling_network as sindy_coupling_network
    from .sindy import sindy_jacobian_network as sindy_jacobian_network
    from .sklearn import NetworkFeatureExtractor as NetworkFeatureExtractor
    from .sklearn import NetworkFeatureSelector as NetworkFeatureSelector
    from .sklearn import (
        RollingNetworkFeatureExtractor as RollingNetworkFeatureExtractor,
    )
    from .sklearn import compare_feature_sets as compare_feature_sets
    from .sklearn import features_to_dataframe as features_to_dataframe
    from .sklearn import statistical_baseline_features as statistical_baseline_features
    from .state import StateSpace as StateSpace
    from .state import reconstruct as reconstruct
    from .viz import plot_degree_ccdf as plot_degree_ccdf
    from .viz import plot_degree_profile as plot_degree_profile
    from .viz import plot_hvg_small as plot_hvg_small
    from .viz import plot_method_comparison as plot_method_comparison
    from .viz import plot_recurrence_matrix as plot_recurrence_matrix
    from .viz import plot_series_with_events as plot_series_with_events
    from .viz import plot_window_feature_map as plot_window_feature_map

__version__ = "0.10.0"

_EXPORTS = {
    "api": (
        "build_network",
        "HVG",
        "NVG",
        "RecurrenceNetwork",
        "TransitionNetwork",
    ),
    "api_windows": (
        "build_windows",
        "window_features",
        "WindowFeatures",
    ),
    "bsts": (
        "BSTSSpec",
        "decompose",
        "features",
    ),
    "causal": (
        "causal_network_metrics",
        "causal_strength",
        "CausalAnalysisResult",
        "CausalWorkflowSpec",
        "conditional_transfer_entropy",
        "directed_visibility_analysis",
        "directionality_index",
        "fci_algorithm",
        "fci_timeseries_network",
        "FCIResult",
        "granger_causality",
        "granger_causality_network",
        "pc_algorithm",
        "pc_timeseries_network",
        "PCResult",
        "run_causal_analysis",
        "search_granger_lag",
        "search_te_lag",
        "time_lagged_causality_network",
        "transfer_entropy",
        "transfer_entropy_network",
        "visibility_irreversibility",
        "VisibilityAsymmetryResult",
    ),
    "config": ("PipelineConfig",),
    "core": ("graph_summary",),
    "core.graph": ("Graph",),
    "dynamic": (
        "community_labels",
        "detect_regime_changes",
        "DynamicAnalysisResult",
        "DynamicWorkflowSpec",
        "edge_transition_anomalies",
        "node_role_evolution",
        "node_roles",
        "run_dynamic_analysis",
        "track_communities",
        "window_anomaly_scores",
    ),
    "exceptions": (
        "NotBuiltError",
        "Ts2NetError",
        "ValidationError",
    ),
    "factory": (
        "build_graph_from_config",
        "create_graph_builder",
    ),
    "graphs": (
        "adaptive_recurrence_network",
        "correlation_matrix",
        "correlation_network",
        "cross_recurrence_network",
        "edge_birth_death",
        "edge_persistence",
        "entropy_max_symbolize",
        "event_sequence_network",
        "event_sync_network",
        "graph_churn",
        "multiplex_graph",
        "multiplex_visibility_graph",
        "MultiplexGraph",
        "partial_correlation_matrix",
        "partial_correlation_network",
        "recurrence_matrix",
        "recurrence_quantification",
        "rolling_correlation_matrix",
        "rolling_correlation_network",
        "RollingGraphSequence",
        "sax_symbolize",
        "sax_transition_network",
        "similarity_matrix",
        "similarity_network",
    ),
    "io_adapters": (
        "from_pandas",
        "from_polars",
    ),
    "io_polars": ("load_series_from_parquet_polars",),
    "multiscale": (
        "coarse_grain",
        "MultiscaleGraphs",
    ),
    "protocols": ("NetworkBuilder",),
    "reports": (
        "build_decision_package",
        "build_dynamic_change_report",
        "build_graph_report",
        "DecisionPackage",
        "DynamicChangeReport",
        "EdgeExplanation",
        "explain_edge_from_graph",
        "explain_edges_from_causal",
        "GraphReport",
        "NodeRoleSummary",
        "Provenance",
    ),
    "scale": (
        "AppendResult",
        "approximate_knn_network",
        "approximate_knn_panel",
        "build_windows_streaming",
        "edges_to_csr",
        "estimate_window_job_memory_mb",
        "get_performance_contract",
        "has_pynndescent",
        "IncrementalHVG",
        "iter_arrow_value_chunks",
        "iter_parquet_value_chunks",
        "iter_series_chunks",
        "iter_windows",
        "list_performance_contracts",
        "PerformanceContract",
        "should_use_approximate",
        "stream_chunk_stats",
        "to_sparse_csr",
    ),
    "sindy": (
        "fit_sindy",
        "sindy_coupling_network",
        "sindy_jacobian_network",
        "SINDyResult",
        "SINDySpec",
    ),
    "sklearn": (
        "compare_feature_sets",
        "features_to_dataframe",
        "NetworkFeatureExtractor",
        "NetworkFeatureSelector",
        "RollingNetworkFeatureExtractor",
        "statistical_baseline_features",
    ),
    "state": (
        "reconstruct",
        "StateSpace",
    ),
    "viz": (
        "plot_degree_ccdf",
        "plot_degree_profile",
        "plot_hvg_small",
        "plot_method_comparison",
        "plot_recurrence_matrix",
        "plot_series_with_events",
        "plot_window_feature_map",
    ),
}

_HOME = {name: module for module, names in _EXPORTS.items() for name in names}
_SUBMODULES = frozenset(module.name for module in _iter_modules(__path__))
_NEEDS = {"load_series_from_parquet_polars": "polars", "from_polars": "polars"}

__all__ = sorted(
    ["ccm", "ccm_test"]
    + [name for name in _HOME if name not in _NEEDS or _find_spec(_NEEDS[name])]
)


def __getattr__(name: str):
    if name in _HOME:
        value = getattr(_import_module(f".{_HOME[name]}", __name__), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        return _import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
