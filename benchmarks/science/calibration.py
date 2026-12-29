#!/usr/bin/env python3
"""How often do the tests reject when nothing is there, and when something is?

Size is the rejection rate on processes that satisfy the null, and should be at
most 0.05. Power is the rate on processes that do not. Every process has known
structure, so there is no judgement in the labels.

    python benchmarks/science/calibration.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import ts2net  # noqa: F401  (loads the compiled extension)
from ts2net.stats import coupling_test, visibility_test

OUT = Path(__file__).parent / "results"
FEATURES = ("degree_entropy", "irreversibility", "avg_clustering")
ALPHA = 0.05


def ar(rng, n, *phi):
    noise = rng.standard_normal(n + 300)
    x = np.zeros(n + 300)
    for i in range(len(phi), n + 300):
        x[i] = sum(p * x[i - 1 - k] for k, p in enumerate(phi)) + noise[i]
    return x[300:]


def logistic(rng, n):
    x = np.empty(n)
    x[0] = rng.uniform(0.1, 0.9)
    for i in range(n - 1):
        x[i + 1] = 4 * x[i] * (1 - x[i])
    return x


def henon(rng, n):
    x = np.zeros(n + 100)
    x[:2] = rng.uniform(-0.1, 0.1, 2)
    for i in range(1, n + 99):
        x[i + 1] = 1 - 1.4 * x[i] ** 2 + 0.3 * x[i - 1]
    return x[100:]


def garch(rng, n):
    x, var = np.zeros(n + 300), 1.0
    for i in range(1, n + 300):
        var = 0.05 + 0.25 * x[i - 1] ** 2 + 0.7 * var
        x[i] = np.sqrt(var) * rng.standard_normal()
    return x[300:]


def shot(rng, n):
    """Sudden rises, slow decay."""
    kicks = rng.exponential(1, n + 300) * (rng.random(n + 300) < 0.1)
    x = np.zeros(n + 300)
    for i in range(1, n + 300):
        x[i] = 0.9 * x[i - 1] + kicks[i]
    return x[300:]


NULL = {
    "independent Gaussian": lambda r, n: r.standard_normal(n),
    "independent integers 0-3": lambda r, n: r.integers(0, 4, n).astype(float),
    "AR(1) 0.8": lambda r, n: ar(r, n, 0.8),
    "AR(1) 0.8, exponentiated": lambda r, n: np.exp(ar(r, n, 0.8)),
    "AR(1) 0.8, rounded": lambda r, n: np.round(ar(r, n, 0.8)),
    "AR(1) 0.8, floored at zero": lambda r, n: np.maximum(ar(r, n, 0.8), 0),
    "AR(2) oscillation": lambda r, n: ar(r, n, 1.6, -0.8),
    "AR(2) oscillation, rounded": lambda r, n: np.round(ar(r, n, 1.6, -0.8)),
    "AR(1) 0.95, rounded": lambda r, n: np.round(ar(r, n, 0.95)),
    "AR(1) 0.95, rounded to even": lambda r, n: 2 * np.round(ar(r, n, 0.95) / 2),
}
ALTERNATIVE = {
    "logistic map": logistic,
    "Henon map": henon,
    "GARCH(1,1)": garch,
    "shot noise": shot,
    "shot noise, 0.5 resolution": lambda r, n: np.round(2 * shot(r, n)) / 2,
}


def visibility(trials: int) -> list[dict]:
    rows = []
    for truth, processes in (("linear", NULL), ("nonlinear", ALTERNATIVE)):
        for name, draw in processes.items():
            for n in (256, 1024):
                rng = np.random.default_rng(20261228)
                hits, joint = np.zeros(len(FEATURES)), 0
                for t in range(trials):
                    x = draw(rng, n)
                    out = visibility_test(x, features=FEATURES, n_surrogates=99, seed=t)
                    hits += out.p_value <= ALPHA
                    joint += (out.p_adjusted <= ALPHA).any()
                row = {"truth": truth, "process": name, "n": n, "trials": trials}
                row |= dict(zip(FEATURES, (hits / trials).round(3), strict=True))
                row["any_adjusted"] = joint / trials
                rows.append(row)
                print(*row.values(), flush=True)
    return rows


def coupling(trials: int) -> list[dict]:
    rows = []
    options = {"joint_recurrence": {"dimension": 2, "delay": 1, "theiler": 5}}
    for strength in (0.0, 0.2, 0.4, 0.7):
        for rounded in (False, True):
            rng = np.random.default_rng(20261229)
            hits = dict.fromkeys(
                ("mutual_information", "edge_overlap", "joint_recurrence"), 0
            )
            for t in range(trials):
                shared, a, b = (ar(rng, 400, 0.7) for _ in range(3))
                own = np.sqrt(1 - strength)
                x = np.sqrt(strength) * shared + own * a
                y = np.sqrt(strength) * shared + own * b
                if rounded:
                    x, y = np.round(x), np.round(y)
                for measure in hits:
                    out = coupling_test(
                        x,
                        y,
                        measure=measure,
                        n_surrogates=39,
                        seed=t,
                        **options.get(measure, {}),
                    )
                    hits[measure] += out.p_value <= ALPHA
            row = {"correlation": strength, "rounded": rounded, "trials": trials}
            row |= {k: v / trials for k, v in hits.items()}
            rows.append(row)
            print(*row.values(), flush=True)
    return rows


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--coupling-trials", type=int, default=300)
    args = parser.parse_args()
    write("visibility_test_rates.csv", visibility(args.trials))
    write("coupling_test_rates.csv", coupling(args.coupling_trials))
