# Migration Guide

How to upgrade ts2net installations across minor and major releases.

## Upgrading to v1.0 (from v0.9.x)

v1.0 **freezes** the builder and workflow APIs. Most v0.9 code runs unchanged.

### What stays the same

```python
from ts2net import HVG, graph_summary

builder = HVG()
builder.build(x)
G = builder.as_networkx()
print(graph_summary(G))
```

Causal and dynamic workflows:

```python
from ts2net.causal import run_causal_analysis, CausalWorkflowSpec
from ts2net.dynamic import run_dynamic_analysis, DynamicWorkflowSpec

causal = run_causal_analysis(X, spec=CausalWorkflowSpec(max_lag=3))
print(causal.summary())

dynamic = run_dynamic_analysis(x, spec=DynamicWorkflowSpec(method="hvg", window=50))
print(dynamic.summary())
```

### New in v1.0 (recommended)

Replace ad-hoc `print(graph_summary(...))` with structured reports:

```python
from ts2net.reports import build_graph_report, build_decision_package

report = build_graph_report(G, method="hvg", parameters={"weighted": False})
print(report.summary())

package = build_decision_package(x, method="hvg", window=50)
print(package.to_markdown())
```

### Backend selection

Graph builders accept `backend="auto"|"rust"|"numba"|"python"`. Set `TS2NET_BACKEND`
or pass explicitly. If Rust is unavailable, `auto` falls back with a warning.

### Optional extras

Install feature groups explicitly:

```bash
pip install 'ts2net[pipeline]'   # YAML CLI
```

### Results that change in v0.10

Recompute anything stored from these. The [changelog](https://github.com/kylejones200/ts2net/blob/main/CHANGELOG.md) says why.

| Used | What to do |
| --- | --- |
| `TransitionNetwork` with ordinal patterns | Recompute, or pass `memory=order` for the old nodes |
| `ts2net.bsts` variances and residual networks | Recompute |
| SAX symbols or networks | Recompute, every symbol was the same |
| `similarity_network` on 500 series or more | Recompute, links were missing |
| `tsdist_dtw` or `dtw_distance` | Recompute, now equal to `ts_dist(X, "dtw")` |
| `tsdist_es`, `tssim_event_sync`, `tsdist_vr`, soft-DTW | Recompute |
| Motif counts | Recompute, keys are now independent of node order |
| HVG or NVG on repeated or decimal values | Recompute |
| `run_dynamic_analysis`, `RollingGraphSequence` | Recompute. Edges were missing by default, and break and anomaly thresholds are now calibrated |
| `false_nearest_neighbors`, `cao_e1_e2` | Recompute, both depended on units |
| `cross_recurrence_network` with a target density | Recompute, 5% gave 95% |
| Moran's I z-scores, `min_clearance` on NVG, `compare_network_features` | Recompute |
| Communities of networks built from distances | Recompute, distances were read as tie strengths |
| Cross-validated scikit-learn pipelines with builder options | Refit, the options were dropped |
| `as_networkx()` on a graph built with `output="stats"` | Build with `output="edges"`, it now raises where it gave an empty graph |
| `iAAFT`, `motif_zscores`, `link_significance_from_D` | `iaaft`, `motif_zscore`, `corr_sig` with `fdr_bh` |

### Breaking changes (v0.9 → v1.0)

Visibility graphs of series with repeated or exactly collinear values change,
because earlier versions kept edges the definition excludes. Recompute stored
features and refit models trained on them if the data is quantized. Continuous
data is unaffected. `temporal_asymmetry_index` now measures irreversibility and
is no longer zero.

`RecurrenceNetwork(m=..., tau=...)` now embeds the series. It ignored both
before, so code that passes them gets a different network with
`(m - 1) * tau` fewer nodes. Drop `m` to keep the old one. Pipelines with
`m: 3`, such as `configs/morocco_zones.yaml`, are affected.

PyTorch, CuPy, Dask, Ray and PySINDy are no longer used, and what needed them is
gone.

| Removed | Instead |
| --- | --- |
| `NeuralNetworkInference`, `temporal_cnn_embeddings` | Nothing. The first never learned from the data and the second never trained |
| `to_pyg_data`, `to_dgl_graph` | `edges` of any builder, see `docs/comparisons.md` |
| `ts_dist(device="gpu")` | `ts_dist(n_jobs=-1)` |
| `executor="dask"` or `"ray"`, `ts2net.distributed` | `n_jobs=-1`, or `ts_dist_part()` run on several machines |
| `SINDySpec(backend=..., optimizer=...)` | Drop them, there is one implementation |
| `SINDyResult.model`, `.backend_used` | `predict()`, `jacobian()` and `simulate()` on the result |

`ts2net.causal` was rewritten because most of it gave wrong answers. Discard
earlier results.

| Removed or changed | Instead |
| --- | --- |
| `run_causal_analysis` default `method="granger"`, pairwise | `method="pcmci"`, given all other series, corrected for the number of links |
| `lag_search`, `te_lags`, `bins`, `bootstrap_ci`, `te_threshold`, `granger_method` | Drop them. The lag comes with every link |
| `granger_causality(method="nonlinear")` | `transfer_entropy_test` |
| `partial_granger_causality` | `granger_causality(x, y, controls=[...])` |
| `conditional_transfer_entropy`, `te_permutation_test` | `transfer_entropy` and `transfer_entropy_test`, both with `controls=[...]` |
| `te_bootstrap_ci` | Nothing. Its intervals did not contain the estimate |
| `search_granger_lag`, `search_te_lag`, `time_lagged_causality_network` | `best_lag` in the result of either test, or `pcmci` |
| `granger_causality_network`, `transfer_entropy_network`, `conditional_te_network` | `run_causal_analysis` |
| `pc_timeseries_network`, `fci_timeseries_network`, `lagged_panel_matrix` | `pcmci` |
| `causal_strength` | Nothing. It multiplied numbers that are not probabilities |

No other changes to core builders are planned. Experimental modules (pipeline YAML, SINDy, causal analysis)
may rename parameters; check CHANGELOG before upgrading minors.

## Upgrading from v0.8.x or earlier

1. **DTW / Rust extension** — Rebuild: `maturin develop --manifest-path ts2net_rs/Cargo.toml`
2. **Causal API** — Use `run_causal_analysis()` for a panel
3. **Graph modules** — High-level functions live in `ts2net.graphs`; core builders remain in `ts2net.api`
4. **Dynamic analytics** — Use `ts2net.dynamic.run_dynamic_analysis()` instead of rolling windows alone

## Deprecations

Symbols in `ts2net.api_tiers.DEPRECATED` emit warnings. None are scheduled for removal
before v2.0 as of v1.0.0-rc.

## Getting help

- [ROADMAP.md](https://github.com/kylejones200/ts2net/blob/main/ROADMAP.md) — product direction
- [API stability](https://ts2net.readthedocs.io/en/latest/API_STABILITY.html) — tier definitions
- [Changelog](https://ts2net.readthedocs.io/en/latest/changelog.html) — per-version notes
