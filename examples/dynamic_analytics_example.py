"""
Dynamic network analytics example (horizon 0.8).

Demonstrates regime detection, anomaly scoring, edge persistence,
community tracking, and the full run_dynamic_analysis workflow.

Run:
    python examples/dynamic_analytics_example.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ts2net.dynamic import DynamicWorkflowSpec, run_dynamic_analysis


def main():
    rng = np.random.default_rng(7)
    # Noise that turns into a random walk. Visibility ignores scale, so
    # the change it can see is in structure and not in level or variance.
    x = rng.standard_normal(1200)
    x[600:] = np.cumsum(x[600:])

    print("=" * 60)
    print("Dynamic network analysis")
    print("=" * 60)

    spec = DynamicWorkflowSpec(
        method="hvg",
        window=50,
        step=25,
        regime_metric="std_degree",
        regime_method="cusum",
    )
    result = run_dynamic_analysis(x, spec)

    print(result.summary())

    print()
    print("Anomalous windows:", result.anomalous_windows().tolist())

    pers = sorted(result.persistence.items(), key=lambda kv: -kv[1])[:5]
    if pers:
        print()
        print("Most persistent edges:")
        for (u, v), score in pers:
            print(f"  ({u}, {v}): {score:.2f}")


if __name__ == "__main__":
    main()
