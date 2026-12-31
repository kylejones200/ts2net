# Choose Your Method

Quick guide for picking a ts2net workflow. Start with the question, not the algorithm.

## Decision tree

```
Multivariate panel?
├─ Yes → Need causal drivers?
│        ├─ Yes → run_causal_analysis() (PCMCI, or transfer entropy for nonlinear links)
│        └─ No  → correlation_network() or similarity_network()
└─ No  → Need how structure changes over time?
         ├─ Yes → run_dynamic_analysis() + build_decision_package()
         └─ No  → Single snapshot graph:
                  ├─ Local shape / peaks → HVG or NVG
                  ├─ Recurrence / cycles → RecurrenceNetwork
                  └─ Symbolic dynamics   → TransitionNetwork
```

## Method cheat sheet

| Goal | Method | Entry point |
| ---- | ------ | ----------- |
| Explain peaks & visibility | HVG, NVG | `HVG().build(x)` |
| Recurrence / periodicity | Recurrence network | `RecurrenceNetwork()` |
| Symbolic dynamics | Transition / SAX | `TransitionNetwork()`, `sax_transition_network()` |
| Pairwise coupling | Correlation | `correlation_network(X)` |
| Analog finding | Similarity (DTW) | `similarity_network(X, method="dtw")` |
| Lagged drivers | PCMCI, Granger, transfer entropy | `run_causal_analysis(X)` |
| Regime / drift | Rolling graphs | `run_dynamic_analysis(x)` |
| Governing equations | SINDy | `fit_sindy(X, t)` |
| Written summary | Reports | `build_graph_report(G)`, `build_decision_package(x)` |

## Backend selection

| Situation | Backend |
| --------- | ------- |
| Default | `backend="auto"` (Rust → Numba → Python) |
| No Rust build | `pip install` then `maturin develop` or accept Python fallback |
| Large panel distances | `ts_dist(..., n_jobs=-1)`, or `ts_dist_part()` on several machines |

## Outputs

| Need | Use |
| ---- | --- |
| NetworkX graph | `builder.as_networkx()` |
| Sparse edges | `Graph` object / CSR helpers |
| ML features | `NetworkFeatureExtractor` |
| Human report | `build_graph_report()` |
| Decision evidence | `build_decision_package()` |

## Domain recipes

See the [examples gallery](https://github.com/kylejones200/ts2net/blob/main/examples/GALLERY.md) for copy-paste industrial, energy, finance, observability, and healthcare workflows.

## Stability

Stable APIs for v1.0 are listed in [API stability](API_STABILITY.md). Fitted
equations and convergent cross mapping are on the equations page of this site.
