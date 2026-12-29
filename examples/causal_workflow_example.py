"""
Directed links in a panel of series.

Run with

    python examples/causal_workflow_example.py
"""

from __future__ import annotations

import numpy as np

from ts2net.causal import run_causal_analysis


def main() -> None:
    rng = np.random.default_rng(42)
    n = 500
    noise = rng.standard_normal((3, n))
    # C drives A after one sample and B after two. A and B are not linked.
    c = noise[2]
    a = np.r_[0, 0.8 * c[:-1]] + 0.5 * noise[0]
    b = np.r_[0, 0, 0.8 * c[:-2]] + 0.5 * noise[1]
    names = ["sensor_A", "sensor_B", "sensor_C"]

    print("Given all other series")
    print(run_causal_analysis([a, b, c], series_names=names).summary())

    print("Two at a time, where the shared driver shows up as a link A -> B")
    pairwise = run_causal_analysis(
        [a, b, c], method="granger", adjust_confounders=False, series_names=names
    )
    print(pairwise.summary())

    print("A squared link, which linear methods barely see")
    squared = np.r_[0, 0.7 * c[:-1] ** 2] + noise[0]
    for method in ("pcmci", "transfer_entropy"):
        found = run_causal_analysis(
            [c, squared], method=method, max_lag=2, series_names=["C", "squared"]
        )
        print(found.summary())


if __name__ == "__main__":
    main()
