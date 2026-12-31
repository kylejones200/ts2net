# Comparison Guide

How ts2net relates to common tools — and when to combine them.

## ts2net vs feature libraries

| Tool | What it does | ts2net overlap |
| ---- | ------------ | -------------- |
| **tsfresh** | Massive automatic feature table | `compare_feature_sets()`, statistical baselines in sklearn module |
| **catch22** | 22 canonical time-series features | Use as baseline; graphs when shape/topology matters |
| **sktime** | Forecasting & classification pipelines | Export graph features into sktime-compatible arrays |
| **matrix profile** | Motif/discord discovery | `similarity_network(..., method="matrix_profile")` |

**Try the simple statistics first.** On turbofan engines, bearings and 3,822 energy
series they did as well as graph features or better. See
[Inference on visibility graphs](methods/inference.rst) and
[Energy data, worked through](energy.rst). Graph features matched them where order
changes and values do not, as when noise turns to chaos.

## ts2net vs NetworkX

| | NetworkX | ts2net |
| - | -------- | ------ |
| Role | General graph library | Time series → graph *construction* |
| Input | Graph | Raw series |
| Use together | Yes | `builder.as_networkx()` then NetworkX algorithms |

ts2net builds the graph; NetworkX analyzes it.

## ts2net vs PyTorch Geometric / DGL

| | PyG / DGL | ts2net |
| - | --------- | ------ |
| Role | Graph neural networks | Graph construction + classical features |

ts2net has no neural network code and does not depend on PyTorch. Every builder
gives an edge array that these libraries take directly.

```python
import numpy as np
from ts2net import HVG

edges = np.asarray(HVG().build(x).edges)
edge_index = np.concatenate([edges, edges[:, ::-1]]).T   # both directions
```

## ts2net vs PySINDy

| | PySINDy | ts2net |
| - | ------- | ------ |
| Role | Discover ODEs from data | Graph + network views of dynamics |
| SINDy | Many libraries and optimizers | `fit_sindy()`, polynomial terms and STLSQ in Rust; `sindy_coupling_network()` |

`fit_sindy()` agreed with PySINDy 2.1 to 1e-10 on the Lorenz, Lotka-Volterra and
van der Pol systems, evenly and unevenly sampled.

Use SINDy for equations; use graph methods for topology, causality, and reporting.

## ts2net vs causal discovery libraries

| | tigramite, causal-learn | ts2net |
| - | - | - |
| Lagged links | Many tests, contemporaneous links, hidden causes | `pcmci()`, linear, lagged links only |
| Independent samples | Many algorithms | `pc_algorithm()`, `fci_algorithm()` |

`pcmci()` gives the same p-values as tigramite 6.0. Use `run_causal_analysis()` for a
network with a plain-language report, and those libraries for anything beyond it.

## Adoption path

1. [Quick start script](https://github.com/kylejones200/ts2net/blob/main/examples/quick_start.py) — a first graph
2. [Choose your method](method_chooser.md) — pick a method from the question
3. [Domain recipes](https://github.com/kylejones200/ts2net/tree/main/examples/recipes) — industrial, energy, finance, observability, healthcare
4. `build_decision_package()` — a written summary of the graph claim
