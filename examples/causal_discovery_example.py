"""
Causal structure from independent samples, and from time series.

Run with

    python examples/causal_discovery_example.py
"""

from __future__ import annotations

import numpy as np

from ts2net.causal import fci_algorithm, pc_algorithm, pcmci


def main() -> None:
    rng = np.random.default_rng(42)
    n = 2000

    print("PC, where X and Y both cause Z")
    x, y = rng.standard_normal((2, n))
    z = x + y + rng.standard_normal(n)
    names = ["X", "Y", "Z"]
    found = pc_algorithm(np.column_stack([x, y, z]), 0.01, names)
    for u, v in found.directed_edges():
        print(f"  {names[u]} --> {names[v]}")

    print("FCI, where a hidden variable drives B and C")
    hidden = rng.standard_normal(n)
    a, d = rng.standard_normal((2, n))
    b = a + hidden + 0.5 * rng.standard_normal(n)
    c = d + hidden + 0.5 * rng.standard_normal(n)
    names = ["A", "B", "C", "D"]
    for line in fci_algorithm(np.column_stack([a, b, c, d]), 0.01, names).describe():
        print(f"  {line}")

    print("PCMCI, a chain of autocorrelated series")
    s = rng.standard_normal((3, n))
    for t in range(1, n):
        s[:, t] += 0.7 * s[:, t - 1]
        s[1, t] += 0.4 * s[0, t - 1]
        s[2, t] += 0.4 * s[1, t - 1]
    for i, j, lag in pcmci(s, max_lag=2, alpha=0.01).links():
        print(f"  series {i} --> series {j} after {lag}")


if __name__ == "__main__":
    main()
