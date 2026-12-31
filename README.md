# ts2net

[![PyPI version](https://badge.fury.io/py/ts2net.svg)](https://badge.fury.io/py/ts2net)
[![Documentation Status](https://readthedocs.org/projects/ts2net/badge/?version=latest)](https://ts2net.readthedocs.io/en/latest/?badge=latest)
[![Tests](https://github.com/kylejones200/ts2net/workflows/Tests/badge.svg)](https://github.com/kylejones200/ts2net/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Turn a time series into a network, and find out whether the network says anything.

ts2net builds visibility graphs, recurrence networks and transition networks, with
the heavy work in Rust. It is made for measured data, which is rounded, repeated,
unevenly sampled and has gaps.

- **Rounded data is handled exactly.** Repeated values and points on a line block the
  view, as the published definitions say. `[0.2, 0.3, 0.4]` and `[2, 3, 4]` give the
  same graph.
- **A baseline that knows about repeats.** The textbook mean degree of 4 holds for
  values that never repeat. `hvg_expected_edges(x)` gives the exact expectation for
  yours.
- **Tests with measured error rates.** `visibility_test` asks whether a graph shows
  more than autocorrelation would. How often it raises a false alarm is
  [measured and published](https://github.com/kylejones200/ts2net/blob/main/docs/methods/inference.rst).
- **Plain answers about when not to use it.** On engine, bearing and energy data,
  simple statistics did as well as graph features or better overall. The comparisons are in
  the repository.

```python
import pandas as pd
from ts2net import HVG
from ts2net.stats import hvg_expected_edges, visibility_test

URL = "https://raw.githubusercontent.com/kylejones200/datasets/main/power/ercot-load/ercot_load_data.csv"
load = pd.read_csv(URL)["values"].to_numpy()

2 * HVG().build(load).n_edges / len(load)     # 3.77 links per reading
2 * hvg_expected_edges(load) / len(load)      # 3.98 for the same values shuffled
visibility_test(load).to_pandas()             # against linear noise of the same spectrum
```

[![Mean degree of ERCOT load recorded ever more coarsely](https://raw.githubusercontent.com/kylejones200/ts2net/main/examples/images/energy_rounding.png)](https://github.com/kylejones200/ts2net/blob/main/docs/energy.rst)

The same load, recorded more coarsely, loses links without any change in the grid.
[Energy data, worked through](https://github.com/kylejones200/ts2net/blob/main/docs/energy.rst) takes ERCOT and EIA series from first
graph to tested claim. More examples are in the [gallery](https://github.com/kylejones200/ts2net/blob/main/examples/GALLERY.md).

> There is also an R package named ts2net, by Leonardo N. Ferreira. It came first and
> covers the same families of network. This one is a separate Python and Rust
> project. Its multivariate module follows that work, cited below.

### Other packages

| Look at | When you want |
| --- | --- |
| [ts2net for R](https://github.com/lnferreira/ts2net) | the same families of network, in R |
| [ts2vg](https://github.com/CarlosBergillos/ts2vg) | visibility graphs alone, in many weighted and directed variants |
| [pyunicorn](https://github.com/pik-copan/pyunicorn) | recurrence analysis and climate networks in depth |
| [tigramite](https://github.com/jakobrunge/tigramite) | causal discovery beyond linear lagged links |

## Install

### Basic Installation

Installs core network builders and sklearn integration:

```bash
# Using uv (recommended)
uv pip install ts2net

# Or using pip
pip install ts2net
```

### Optional Feature Tiers

```bash
# YAML pipeline CLI + Parquet I/O
uv pip install "ts2net[pipeline]"

# Structural decomposition (BSTS)
uv pip install "ts2net[bsts]"

# Numba fallback solvers
uv pip install "ts2net[speed]"

# All optional features
uv pip install "ts2net[all]"
```

| Extra | Includes | Use when |
|-------|----------|----------|
| *(core)* | numpy, scipy, networkx, sklearn, matplotlib | Building networks, sklearn features |
| `[pipeline]` | click, pyyaml, polars, pyarrow | `ts2net run`, Parquet ingestion |
| `[bsts]` | statsmodels | Structural decomposition |
| `[polars]` | polars, pyarrow | Polars-only ingestion (subset of pipeline) |
| `[speed]` | numba | Fallback solvers where the Rust core cannot be built |
| `[all]` | everything above + dtw, examples | Full development setup |

### Development Installation

For development, use uv:

```bash
# Clone the repository
git clone https://github.com/kylejones200/ts2net.git
cd ts2net

# Install with uv (creates virtual environment and installs dependencies)
uv sync --group dev

# Build Rust extension
uv run maturin develop --release
```

### Optional Dependencies

```bash
# Using uv
uv pip install "ts2net[pipeline]"   # CLI + Parquet pipeline
uv pip install "ts2net[bsts]"       # BSTS decomposition
uv pip install "ts2net[speed]"      # Numba fallback solvers
uv pip install "ts2net[dtw]"        # DTW distance (tslearn)
uv pip install "ts2net[examples]"   # Example dependencies
uv pip install "ts2net[all]"        # All optional features

# Or using pip
pip install "ts2net[pipeline]"
pip install "ts2net[bsts]"
pip install "ts2net[speed]"
```

### Verify Installation

```python
import ts2net
print(ts2net.__version__)

from ts2net import HVG
import numpy as np
x = np.random.randn(100)
hvg = HVG()
hvg.build(x)
print(f"Installation successful: {hvg.n_nodes} nodes, {hvg.n_edges} edges")
```

## Quick Start

```python
import numpy as np
from ts2net import HVG

x = np.random.randn(1000)

hvg = HVG()
hvg.build(x)

print(hvg.n_nodes, hvg.n_edges)
print(hvg.degree_sequence())
```

## Adjacency Matrix

```python
A = hvg.adjacency_matrix()
print(A.shape)  # (1000, 1000)
```

## NetworkX (Optional)

NetworkX is optional. Convert only if needed:

```python
G = hvg.as_networkx()
import networkx as nx
print(nx.average_clustering(G))
```

## Structural Decomposition

For series with seasons or trends, remove them first, then analyze what the model
could not predict:

```python
from ts2net.bsts import features, BSTSSpec

# Decompose and analyze residual in one pass
spec = BSTSSpec(
    level=True,
    trend=False,
    seasonal_periods=[24, 168]  # Daily and weekly for hourly data
)

result = features(x, methods=['hvg', 'transition'], bsts=spec)

# Access three feature blocks
raw_stats = result.raw_stats              # Basic series statistics
structural_stats = result.structural_stats # Component variances, seasonal strength
residual_network_stats = result.residual_network_stats  # Networks of the one-step errors
```

To see whether the model is adequate, look at
`structural_stats["innovation_lag1_autocorr"]`, which is near zero if it is. The mean
degree is a poor check. Leaving out a whole random walk moved it from 3.98 to 3.95.

Fitting takes about 10 seconds for 1,500 hourly samples with both cycles. For long
series set `BSTSSpec(fit_points=2000)`, which estimates on part and applies to all.

**Installation:** BSTS requires the `[bsts]` extra (statsmodels is not in the core install):

```bash
uv pip install "ts2net[bsts]"
# Or: pip install "ts2net[bsts]"
```

See `examples/bsts_features.py` for complete examples.

## Rolling Features

`window_features` turns one or more channels into a table of graph features, one
row per window. It reads NumPy arrays, pandas and polars frames, and Arrow
tables.

```python
import numpy as np
import pandas as pd
from ts2net import window_features

df = pd.DataFrame(np.random.randn(5000, 2), columns=["vibration", "pressure"])
f = window_features(df, window=256, step=64)
f["degree_entropy"]      # (n_windows, n_channels)
f.to_pandas()            # long form, with the sample range of each window
```

A window containing a missing sample is NaN, so row `i` always starts at sample
`i * step`. Ask for `features=["avg_path_length", ...]` when you need path
length. It is off by default because its cost is quadratic in the window.

## Large Series

For large series, use output modes to control memory usage:

```python
# Degrees only (most memory efficient)
hvg = HVG(output="degrees")
hvg.build(x)
degrees = hvg.degree_sequence()  # Fast, no edge storage

# Stats only (summary statistics without edges)
hvg = HVG(output="stats")
hvg.build(x)
stats = hvg.stats()  # n_nodes, n_edges, avg_degree, etc.

# Full edges (default, use for small-medium series)
hvg = HVG(output="edges")
hvg.build(x)
edges = hvg.edges  # Full edge list
```

### Scale Guidelines

| Series Length | Method | Recommended Settings | Memory Risk |
|--------------|--------|---------------------|-------------|
| n < 10k | All methods | `output="edges"` | Safe |
| 10k < n < 100k | HVG | `output="edges"` or `output="degrees"` | Safe with sparse |
| 10k < n < 100k | NVG | `limit=2000-5000`, `output="degrees"` | **Use horizon limit** |
| 10k < n < 100k | Recurrence | `rule='knn'`, `k=10-30` | **Avoid exact all-pairs** |
| n > 100k | HVG | `output="degrees"` or `output="stats"` | Safe |
| n > 100k | NVG | `limit=2000-5000`, `max_edges=1e6`, `output="degrees"` | **Required limits** |
| n > 100k | Recurrence | `rule='knn'`, `k=10-30`, `output="degrees"` | **kNN only** |

**Critical Warnings:**
- **Dense adjacency matrices are disabled by default** for n > 50k (prevents 63GB+ memory blowup)
- **NVG without `limit` can create millions of edges** for smooth series
- **Recurrence exact all-pairs is O(n²) memory** - use kNN for large n
- **NetworkX conversion refused** for n > 200k (use `force=True` to override)

**Memory Estimates:**
- Dense adjacency: ~8 * n² bytes (e.g., 90k nodes = 63 GB)
- Sparse adjacency: ~16 * m bytes where m = edges (e.g., 100k edges = 1.6 MB)
- Edge list: ~16 * m bytes (similar to sparse)
- Degrees only: ~8 * n bytes (e.g., 90k nodes = 720 KB)

## Methods

### Visibility Graphs

**HVG** - Horizontal Visibility Graph
```python
from ts2net import HVG

hvg = HVG(weighted=False, limit=None)
hvg.build(x)
```

**NVG** - Natural Visibility Graph
```python
from ts2net import NVG

# For large series, use horizon limit and bounded work
nvg = NVG(weighted=False, limit=5000, max_edges=1_000_000, output="degrees")
nvg.build(x)

# Uneven sampling, with numbers or dates
timestamps = np.sort(np.random.rand(len(x)))
NVG().build(x, t=timestamps)

# Or with memory limit
nvg = NVG(limit=2000, max_memory_mb=100)  # Caps at ~100MB
nvg.build(x)
```

### Recurrence Networks

Phase space recurrence:

```python
from ts2net import RecurrenceNetwork

rn = RecurrenceNetwork(m=3, tau=1, rule='knn', k=5)
rn.build(x)
```

Parameters:
- `m`: embedding dimension (None = auto via FNN)
- `tau`: time delay
- `rule`: 'knn', 'epsilon', 'radius'
- `k`: neighbors for k-NN
- `epsilon`: threshold for epsilon-recurrence

### Transition Networks

Symbolic dynamics:

```python
from ts2net import TransitionNetwork

tn = TransitionNetwork(symbolizer='ordinal', order=3)
tn.build(x)
```

Symbolizers:
- `'ordinal'`: ordinal patterns
- `'equal_width'`: equal-width bins
- `'equal_freq'`: equal-frequency bins (quantiles)

With ordinal patterns each node is one pattern of `order` samples, so `order=3` has at
most 6 nodes. `tn.states` names them, and edge weights count the steps between them.

## Compare Methods

```python
from ts2net import build_network

x = np.random.randn(1000)

for method in ['hvg', 'nvg', 'recurrence', 'transition']:
    if method == 'recurrence':
        g = build_network(x, method, m=3, rule='knn', k=5)
    elif method == 'transition':
        g = build_network(x, method, symbolizer='ordinal', order=3)
    else:
        g = build_network(x, method)
    
    print(f"{method}: {g.n_edges} edges")
```

Output:
```
hvg: 1979 edges
nvg: 2931 edges
recurrence: 3159 edges
transition: 18 edges
```

## Significance

Ask whether a graph statistic says more than autocorrelation and the values alone would:

```python
from ts2net.stats import coupling_test, hvg_expected_edges, visibility_test

test = visibility_test(x)          # against a linear process with x's spectrum and values
print(test.to_pandas())            # observed, null mean, p-value, adjusted p-value

y = np.random.randn(len(x))
coupling_test(x, y).p_value        # against time-shifted copies
2 * hvg_expected_edges(x) / len(x) # mean HVG degree of x in random order, ties included
```

Measured error rates, and a comparison with simple statistics on engine and
bearing data that the graph features do not win, are in
[docs/methods/inference.rst](https://github.com/kylejones200/ts2net/blob/main/docs/methods/inference.rst).

## Multivariate

Multiple time series → network where nodes = time series:

```python
from ts2net.multivariate import ts_dist, net_knn

X = np.random.randn(30, 1000)  # 30 series, 1000 points each

D = ts_dist(X, method='dtw', n_jobs=-1)
G, A = net_knn(D, k=5)          # a NetworkX graph and its matrix

print(G.number_of_nodes(), G.number_of_edges())
```

Distance methods: `'correlation'`, `'dtw'`, `'nmi'`, `'voi'`, `'es'`, `'vr'`

Network builders: `net_knn`, `net_enn`, `net_weighted`

## Performance

Visibility graphs, windows and neighbour searches run in the bundled Rust core,
in parallel where it pays. Nothing extra to install. Median times on two cores:

| | 10,000 points | 100,000 points | 1,000,000 points |
| --- | ---: | ---: | ---: |
| HVG, noise | 0.2 ms | 2.6 ms | 35 ms |
| NVG, noise, no limit | 1.1 ms | 10 ms | 137 ms |
| NVG, random walk, no limit | 3.4 ms | 51 ms | 842 ms |

Method and comparison with earlier versions are in [BENCHMARKS.md](https://github.com/kylejones200/ts2net/blob/main/BENCHMARKS.md).

## API

All methods follow the same pattern:

```python
builder = HVG()          # or NVG, RecurrenceNetwork, TransitionNetwork
builder.build(x)

# Access results
builder.n_nodes
builder.n_edges
builder.edges                # list of tuples
builder.degree_sequence()    # numpy array
builder.adjacency_matrix()   # numpy array
builder.as_networkx()        # optional conversion
```

## Troubleshooting

### Common Issues

**Memory errors with large time series:**
- Use `output="degrees"` or `output="stats"` instead of `output="edges"`
- For NVG, always set `limit` parameter (e.g., `limit=5000`)
- For recurrence networks, use `rule='knn'` with small `k` (10-30) instead of exact all-pairs

**Slow performance:**
- Check the Rust core is in use: `ts2net.core.backend.rust_available()`
- Use `output="degrees"` if you don't need full edge lists
- For multivariate, use `n_jobs=-1` for parallel distance computation

**Import errors:**
- Ensure you're using Python 3.12+
- If Rust extension fails to build, install Rust: `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`
- For development, run `maturin develop --release` after installing Rust

**NetworkX conversion refused:**
- For very large graphs (n > 200k), NetworkX conversion is disabled by default
- Use `force=True` to override: `hvg.as_networkx(force=True)`
- Consider using `output="degrees"` or `output="stats"` instead

### Getting Help

- [Full Documentation](https://ts2net.readthedocs.io) — usage, methods, tests and API
- [Open an Issue](https://github.com/kylejones200/ts2net/issues)
- [Examples](https://github.com/kylejones200/ts2net/tree/main/examples)

## Citation

Multivariate methods based on:

Ferreira, L.N. (2024). From time series to networks in R with the ts2net package. *Applied Network Science*, 9(1), 32. https://doi.org/10.1007/s41109-024-00642-2

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](https://github.com/kylejones200/ts2net/blob/main/CONTRIBUTING.md) for guidelines.

## Case Study

Try the Spain smart meter case study in Binder (no dataset download required):

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/kylejones200/ts2net/main?filepath=examples%2Fspain_meter_case_study.ipynb)

## License

MIT

