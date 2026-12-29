#!/usr/bin/env python3
"""How often do the causal methods report links that are not there?

``pairs`` tests one direction of one pair. ``panels`` runs the whole workflow on
random linear systems whose links are known.

    python benchmarks/science/causal_calibration.py pairs panels
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from calibration import ar
from joblib import Parallel, delayed

from ts2net import ccm_test
from ts2net.causal import (
    granger_causality,
    run_causal_analysis,
    transfer_entropy_test,
)

OUT = Path(__file__).parent / "results"
ALPHA = 0.05


def write(name: str, rows: list[dict]) -> None:
    with open(OUT / name, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# --- pairs ------------------------------------------------------------------


def unrelated(*phi):
    return lambda r, n: (ar(r, n, *phi), ar(r, n, *phi))


def reverse(r, n):
    """y drives x and not the other way round."""
    y = ar(r, n, 0.8)
    return np.r_[0, 0.9 * y[:-1]] + 0.5 * r.standard_normal(n), y


def linear(r, n):
    x, e = ar(r, n, 0.5), r.standard_normal(n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + 0.2 * x[t - 1] + e[t]
    return x, y


def squared(r, n):
    x = r.standard_normal(n)
    return x, np.r_[0, 0.7 * x[:-1] ** 2] + r.standard_normal(n)


def logistic_maps(beta_xy, beta_yx):
    """Coupled maps of Sugihara et al. (2012), with a little noise on top."""

    def draw(r, n):
        x, y = np.empty(n + 100), np.empty(n + 100)
        x[0], y[0] = r.uniform(0.2, 0.6, 2)
        for t in range(n + 99):
            x[t + 1] = x[t] * (3.8 - 3.8 * x[t] - beta_yx * y[t])
            y[t + 1] = y[t] * (3.5 - 3.5 * y[t] - beta_xy * x[t])
        return x[100:], y[100:]

    return draw


PAIRS = {
    "none": {
        "unrelated AR(1) 0.5": unrelated(0.5),
        "unrelated AR(1) 0.9": unrelated(0.9),
        "unrelated AR(1) 0.9, rounded": lambda r, n: tuple(
            np.round(v) for v in unrelated(0.9)(r, n)
        ),
        "unrelated AR(2) oscillations": unrelated(1.6, -0.8),
        "AR(1), only the reverse link": reverse,
        "logistic maps, no coupling": logistic_maps(0, 0),
    },
    "present": {
        "linear link": linear,
        "squared link": squared,
        "logistic maps, x drives y": logistic_maps(0.1, 0),
    },
}


def pair_tests(draw, n, seed):
    x, y = draw(np.random.default_rng(seed), n)
    lags = range(1, 4)
    te = transfer_entropy_test(x, y, lags, n_permutations=39, seed=seed)
    out = [
        granger_causality(x, y, max_lag=3)["p_value"],
        te["p_value"],
    ]
    if seed < 100:  # slow
        found = ccm_test(x, y, n_surrogates=39, dimension=2, delay=1, seed=seed)
        out.append(found.forward_p)
    else:
        out.append(np.nan)
    return np.where(np.isnan(out), np.nan, np.array(out) <= ALPHA)


def pairs(trials: int = 300, n: int = 400) -> None:
    rows = []
    for link, processes in PAIRS.items():
        for name, draw in processes.items():
            hits = Parallel(n_jobs=-1)(
                delayed(pair_tests)(draw, n, s) for s in range(trials)
            )
            rates = np.nanmean(np.array(hits, dtype=float), axis=0).round(3)
            row = {"link": link, "process": name, "n": n, "trials": trials}
            row |= dict(zip(("granger", "transfer_entropy", "ccm"), rates, strict=True))
            rows.append(row)
            print(*row.values(), flush=True)
    write("causal_pairs.csv", rows)


# --- panels -----------------------------------------------------------------


def system(rng, n, n_series, own, density):
    """Stationary linear system with links of strength 0.3 at lag 1 or 2."""
    while True:
        lag = np.zeros((2, n_series, n_series))
        np.fill_diagonal(lag[0], own)
        links = {}
        for i, j in np.argwhere(rng.random((n_series, n_series)) < density):
            if i != j:
                links[int(i), int(j)] = at = int(rng.integers(1, 3))
                lag[at - 1, j, i] = rng.choice([-0.3, 0.3])
        shift = np.eye(n_series, 2 * n_series)
        if abs(np.linalg.eigvals(np.vstack([np.hstack(lag), shift]))).max() < 0.97:
            break
    x = np.zeros((n + 200, n_series))
    noise = rng.standard_normal(x.shape)
    for t in range(2, n + 200):
        x[t] = lag[0] @ x[t - 1] + lag[1] @ x[t - 2] + noise[t]
    return x[200:].T, links


def panel_trial(method, n, n_series, own, density, seed):
    x, links = system(np.random.default_rng(seed), n, n_series, own, density)
    out = run_causal_analysis(x, method=method, max_lag=3)
    found = {(e.source, e.target): e.best_lag for e in out.significant_edges()}
    absent = [
        e.p_value <= ALPHA for e in out.edges if (e.source, e.target) not in links
    ]
    right = found.keys() & links.keys()
    return (
        np.mean(absent),
        len(found.keys() - links.keys()) / max(len(found), 1),
        len(right) / len(links) if links else np.nan,
        np.mean([found[k] == links[k] for k in right]) if right else np.nan,
    )


def panels() -> None:
    rows = []
    for n_series, n, trials in ((5, 300, 300), (15, 1000, 60)):
        for own in (0.6, 0.9, 0.95):
            for linked in (False, True):
                density = linked * 1.0 / n_series
                for method in ("pcmci", "granger"):
                    out = Parallel(n_jobs=-1)(
                        delayed(panel_trial)(method, n, n_series, own, density, s)
                        for s in range(trials)
                    )
                    table = np.array(out, dtype=float)
                    row = {
                        "method": method,
                        "series": n_series,
                        "n": n,
                        "autocorrelation": own,
                        "links": "some" if linked else "none",
                        "trials": trials,
                        "error_rate_per_test": table[:, 0].mean().round(3),
                        "false_share_of_reported": table[:, 1].mean().round(3),
                    }
                    for name, k in (("found", 2), ("right_lag", 3)):
                        row[name] = np.nanmean(table[:, k]).round(3) if linked else ""
                    rows.append(row)
                    print(*row.values(), flush=True)
    write("causal_panels.csv", rows)


if __name__ == "__main__":
    for part in sys.argv[1:] or ["pairs", "panels"]:
        {"pairs": pairs, "panels": panels}[part]()
