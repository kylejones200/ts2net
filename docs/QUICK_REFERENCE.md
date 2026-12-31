# ts2net Quick Reference

## Installation

```bash
pip install ts2net                         # Core builders + sklearn
pip install ts2net[pipeline]             # CLI + Parquet pipeline
pip install ts2net[speed]                  # Numba, for installs without the Rust core
pip install ts2net[bsts]                   # BSTS decomposition
pip install ts2net[all]                     # All optional features
```

## Basic Usage

```python
from ts2net import HVG, NVG, RecurrenceNetwork, TransitionNetwork
import numpy as np

x = np.random.randn(1000)

# Build graph
hvg = HVG()
hvg.build(x)

# Access results
hvg.n_nodes              # Number of nodes
hvg.n_edges              # Number of edges
hvg.edges                # List of (i, j) tuples
hvg.degree_sequence()    # NumPy array of degrees
hvg.adjacency_matrix()   # Sparse or dense adjacency matrix
hvg.as_networkx()        # NetworkX graph (optional)
```

## Graph Builders

### HVG (Horizontal Visibility Graph)
```python
hvg = HVG(weighted=False, output="edges")
hvg.build(x)
```

### NVG (Natural Visibility Graph)
```python
nvg = NVG(weighted=False, limit=5000, output="degrees")
nvg.build(x)
```

### Recurrence Network
```python
rn = RecurrenceNetwork(m=3, tau=1, rule='knn', k=5)
rn.build(x)
```

### Transition Network
```python
tn = TransitionNetwork(symbolizer='ordinal', order=3)
tn.build(x)
```

## Output Modes

| Mode | Memory | Speed | Use Case |
|------|--------|-------|----------|
| `"edges"` | High | Medium | Small-medium series, need full graph |
| `"degrees"` | Low | Fast | Large series, only need degree stats |
| `"stats"` | Lowest | Fastest | Very large series, summary only |

## Scale Guidelines

| Series Length | Recommended Settings |
|--------------|---------------------|
| n < 10k | `output="edges"`, all methods |
| 10k < n < 100k | `output="degrees"`, NVG needs `limit=2000-5000` |
| n > 100k | `output="degrees"` or `"stats"`, NVG requires `limit` |

## Multivariate

```python
from ts2net.multivariate import ts_dist, net_knn

X = np.random.randn(30, 1000)  # 30 series, 1000 points
D = ts_dist(X, method='correlation', n_jobs=-1)
G, A = net_knn(D, k=5)
```

## Visualization

```python
from ts2net.viz import (
    plot_series_with_events,
    plot_degree_profile,
    plot_degree_ccdf,
    plot_method_comparison,
    plot_window_feature_map,
)
```

## Unified Graph API

```python
from ts2net.viz import (
    build_recurrence_graph,
    build_ordinal_partition_graph,
    build_visibility_graph,
    optimal_lag,
    optimal_dim,
)
```

## Performance Tips

1. **Nothing extra to install**: the compiled core ships in the wheel
2. **Use appropriate output mode**: `"degrees"` for large series
3. **Set limits for NVG**: Always use `limit` parameter
4. **Use kNN for recurrence**: `rule='knn'` instead of exact all-pairs
5. **Parallel distance computation**: `n_jobs=-1` for multivariate

## sklearn Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from ts2net.sklearn import NetworkFeatureExtractor

pipe = Pipeline([
    ("net", NetworkFeatureExtractor(method="hvg", output="stats")),
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000)),
])
pipe.fit(X_panel, labels)  # X_panel shape: (n_series, n_timesteps)
```

## Dynamic Analytics (0.8)

```python
from ts2net.dynamic import run_dynamic_analysis, DynamicWorkflowSpec

result = run_dynamic_analysis(
    x,
    DynamicWorkflowSpec(method="hvg", window=48, step=12, regime_metric="avg_degree"),
)
print(result.summary())
print(result.anomalous_windows(threshold=2.0))
```

## Scale and Streaming (0.6)

```python
from ts2net.scale import iter_windows, build_windows_streaming, get_performance_contract
from ts2net import build_windows

print(get_performance_contract("hvg").summary())

# Iterator — no (n_windows, window) matrix allocated
for i, start, stats in build_windows_streaming(x, window=48, step=24, method="hvg"):
    ...

# Parallel window stats
stats = build_windows(x, window=48, step=24, method="hvg", n_jobs=-1, streaming=True)
```

## ML Integration (0.7)

```python
from ts2net.sklearn import (
    NetworkFeatureExtractor,
    RollingNetworkFeatureExtractor,
    NetworkFeatureSelector,
    compare_feature_sets,
    statistical_baseline_features,
    features_to_dataframe,
)

# Rolling window features (mean/std of graph stats per window)
roll = RollingNetworkFeatureExtractor(
    method="hvg", window=50, step=25, aggregates=("mean", "std")
)
X_roll = roll.fit_transform(X_panel)

# Feature selection inside a pipeline
sel = NetworkFeatureSelector(k=5, feature_names=list(roll.get_feature_names_out()))

# Benchmark network features vs statistical baseline
stat_X, _ = statistical_baseline_features(X_panel)
net_X = NetworkFeatureExtractor(method="hvg", output="stats").fit_transform(X_panel)
compare_feature_sets(X_panel, labels, {"network": net_X, "statistical": stat_X})
```

`pip install ts2net[tsfresh]` adds the tsfresh baseline.

## Common Patterns

```python
# Compare methods
from ts2net import build_network
for method in ['hvg', 'nvg', 'recurrence', 'transition']:
    g = build_network(x, method)
    print(f"{method}: {g.n_edges} edges")

# Windowed analysis
from ts2net import build_windows
stats = build_windows(x, window=100, step=50, method="hvg")
stats["avg_degree"]      # one value per window

# BSTS decomposition
from ts2net.bsts import features, BSTSSpec
spec = BSTSSpec(level=True, seasonal_periods=[24, 168])
result = features(x, methods=['hvg'], bsts=spec)
```




