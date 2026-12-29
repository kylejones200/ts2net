#!/usr/bin/env python3
"""Do visibility-graph features find anything simple statistics miss?

Three comparisons, each with plain baselines on the same windows and splits:

``synthetic``  changes of known kind, one feature at a time
``bearings``   CWRU vibration, 48 kHz drive-end recordings
``engines``    NASA C-MAPSS FD001 run-to-failure simulations

The two data sets are not included. Point CWRU_DIR at the ``Data`` folder of
https://github.com/srigas/CWRU_Bearing_NumPy and CMAPSS_DIR at the folder
holding ``train_FD001.txt``.

    python benchmarks/science/evidence.py synthetic bearings engines
"""

from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

import numpy as np
from calibration import ar, logistic
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import ts2net  # noqa: F401  (loads the compiled extension)
from ts2net.api_windows import window_features

OUT = Path(__file__).parent / "results"
SEED = 20261228
AMPLITUDE = ("std", "peak")
SHAPE = ("skewness", "kurtosis", "crest")
ORDER = ("lag1", "lag2", "permutation_entropy", "asymmetry")


def graph(windows: np.ndarray, method: str) -> tuple[np.ndarray, list[str]]:
    n = windows.shape[1]
    out = window_features(windows.ravel(), window=n, step=n, method=method)
    return out.values[:, 0, :], [f"{method}_{name}" for name in out.features]


def permutation_entropy(w: np.ndarray, order: int = 4) -> np.ndarray:
    """Bandt and Pompe (2002), normalised; equal values rank by position."""
    views = np.lib.stride_tricks.sliding_window_view(w, order, axis=1)
    ranks = np.argsort(views, axis=2, kind="stable")
    codes = ranks @ (order ** np.arange(order))
    out = np.empty(len(w))
    for i, row in enumerate(codes):
        p = np.unique(row, return_counts=True)[1] / len(row)
        out[i] = -(p * np.log(p)).sum() / math.log(math.factorial(order))
    return out


def baseline(w: np.ndarray) -> tuple[np.ndarray, list[str]]:
    c = w - w.mean(axis=1, keepdims=True)
    std = np.maximum(c.std(axis=1), 1e-12)
    d = np.diff(w, axis=1)
    peak = np.abs(c).max(axis=1)
    columns = {
        "std": std,
        "peak": peak,
        "skewness": np.nan_to_num(skew(w, axis=1)),
        "kurtosis": np.nan_to_num(kurtosis(w, axis=1)),
        "crest": peak / std,
        "lag1": (c[:, 1:] * c[:, :-1]).mean(axis=1) / std**2,
        "lag2": (c[:, 2:] * c[:, :-2]).mean(axis=1) / std**2,
        "permutation_entropy": permutation_entropy(w),
        "asymmetry": (d**3).mean(axis=1)
        / np.maximum((d**2).mean(axis=1), 1e-24) ** 1.5,
    }
    return np.column_stack(list(columns.values())), list(columns)


def families(windows: np.ndarray) -> dict[str, np.ndarray]:
    base, names = baseline(windows)
    hvg, nvg = graph(windows, "hvg")[0], graph(windows, "nvg")[0]

    def pick(*wanted):
        return base[:, [names.index(name) for name in wanted]]

    return {
        "amplitude": pick(*AMPLITUDE),
        "shape": pick(*SHAPE),
        "order": pick(*ORDER),
        "all_simple": base,
        "hvg": hvg,
        "nvg": nvg,
        "simple_and_graph": np.hstack([base, hvg, nvg]),
    }


def models():
    yield (
        "logistic",
        lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    )
    yield (
        "forest",
        lambda: RandomForestClassifier(300, min_samples_leaf=3, random_state=SEED),
    )


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --- synthetic --------------------------------------------------------------


def synthetic() -> None:
    n, count = 512, 400
    rng = np.random.default_rng(SEED)

    def stack(draw):
        return np.array([draw() for _ in range(count)])

    def shot():
        kicks = rng.exponential(1, n + 300) * (rng.random(n + 300) < 0.1)
        x = np.zeros(n + 300)
        for i in range(1, n + 300):
            x[i] = 0.9 * x[i - 1] + kicks[i]
        return x[300:]

    changes = {
        "10% more variance": (
            lambda: ar(rng, n, 0.6),
            lambda: 1.1**0.5 * ar(rng, n, 0.6),
        ),
        "heavier tails, same order": (
            lambda: ar(rng, n, 0.6),
            lambda: np.sinh(0.5 * ar(rng, n, 0.6)),
        ),
        "AR(1) 0.6 to 0.7": (lambda: ar(rng, n, 0.6), lambda: ar(rng, n, 0.7)),
        "noise to chaos, same values": (
            lambda: rng.permutation(logistic(rng, n)),
            lambda: logistic(rng, n),
        ),
        "time reversed": (shot, lambda: shot()[::-1]),
        "10% of samples are spikes": (
            lambda: ar(rng, n, 0.6),
            lambda: ar(rng, n, 0.6) + rng.choice([-3, 3], n) * (rng.random(n) < 0.1),
        ),
    }
    rows = []
    for name, (before, after) in changes.items():
        windows = np.vstack([stack(before), stack(after)])
        label = np.repeat([0, 1], count)
        base, base_names = baseline(windows)
        hvg, hvg_names = graph(windows, "hvg")
        nvg, nvg_names = graph(windows, "nvg")
        scores = {}
        for column, feature in zip(
            np.hstack([base, hvg, nvg]).T,
            base_names + hvg_names + nvg_names,
            strict=True,
        ):
            auc = roc_auc_score(label, column)
            scores[feature] = max(auc, 1 - auc)
        for feature, auc in scores.items():
            rows.append({"change": name, "feature": feature, "auc": round(auc, 3)})
        for kind, names in (
            ("simple", base_names),
            ("hvg", hvg_names),
            ("nvg", nvg_names),
        ):
            best = max(names, key=scores.get)
            print(f"{name:30s} {kind:7s} {best:26s} {scores[best]:.3f}", flush=True)
    write("synthetic_changes.csv", rows)


# --- bearings ---------------------------------------------------------------

LOADS = (1730, 1750, 1772, 1797)
SIZES = (7, 14, 21)
FAULTS = {"inner": "IR_{}", "ball": "B_{}", "outer": "OR@6_{}"}


def bearing_windows(name: str, load: int, size: int = 2048, count: int = 100):
    folder = Path(os.environ["CWRU_DIR"]) / f"{load} RPM"
    x = np.load(folder / f"{load}_{name}.npz")["DE"].ravel()
    start = np.linspace(0, len(x) - size, count).astype(int)
    return np.array([x[s : s + size] for s in start])


def bearings() -> None:
    windows, kind, load, size = [], [], [], []
    for rpm in LOADS:
        items = [("normal", 0, "Normal")]
        items += [
            (fault, s, f"{pattern.format(s)}_DE48")
            for fault, pattern in FAULTS.items()
            for s in SIZES
        ]
        for fault, s, name in items:
            w = bearing_windows(name, rpm)
            windows.append(w)
            kind += [fault] * len(w)
            load += [rpm] * len(w)
            size += [s] * len(w)
    windows = np.vstack(windows)
    kind, load, size = np.array(kind), np.array(load), np.array(size)
    rng = np.random.default_rng(SEED)
    gain = np.exp(rng.normal(0, 1, len(windows)))[:, None]
    rows = []
    for scaling, w in (("as recorded", windows), ("unknown gain", windows * gain)):
        for family, table in families(w).items():
            for model, make in models():
                # Is it damaged? Test on a load not trained on.
                score = np.empty(len(w))
                for rpm in LOADS:
                    test = load == rpm
                    fit = make().fit(table[~test], kind[~test] != "normal")
                    score[test] = fit.predict_proba(table[test])[:, 1]
                detect = np.mean(
                    [
                        roc_auc_score(kind[load == r] != "normal", score[load == r])
                        for r in LOADS
                    ]
                )
                # Which part is damaged? Every fault size is a different
                # bearing, so test on bearings not trained on.
                accuracy = []
                faulty = kind != "normal"
                for s in SIZES:
                    train, test = faulty & (size != s), faulty & (size == s)
                    guess = make().fit(table[train], kind[train]).predict(table[test])
                    accuracy.append(balanced_accuracy_score(kind[test], guess))
                row = {
                    "scaling": scaling,
                    "features": family,
                    "model": model,
                    "damage_auc_new_load": round(detect, 3),
                    "fault_part_accuracy_new_bearing": round(np.mean(accuracy), 3),
                }
                row |= {
                    f"held_out_{s}_mil": round(a, 3)
                    for s, a in zip(SIZES, accuracy, strict=True)
                }
                rows.append(row)
                print(*row.values(), flush=True)
    write("bearings.csv", rows)


# --- engines ----------------------------------------------------------------

BANDS = ((0, 25), (25, 50), (50, 75), (75, 100), (100, 125))


def engines() -> None:
    raw = np.loadtxt(Path(os.environ["CMAPSS_DIR"]) / "train_FD001.txt")
    unit, sensors = raw[:, 0].astype(int), raw[:, 5:26]
    sensors = sensors[:, [len(np.unique(c)) > 2 for c in sensors.T]]
    length, step = 30, 5
    rows, life, group = {}, [], []
    clock = np.arange(length) - (length - 1) / 2
    for u in np.unique(unit):
        x = sensors[unit == u]
        ends = np.arange(len(x), length - 1, -step)
        life += list(len(x) - ends)
        group += [u] * len(ends)
        w = np.array([x[e - length : e] for e in ends])  # window, time, sensor
        parts = {
            "level": w.mean(axis=1),
            "trend_and_spread": np.hstack(
                [np.einsum("t,wts->ws", clock, w) / (clock @ clock), w.std(axis=1)]
            ),
        }
        flat = w.transpose(0, 2, 1).reshape(-1, length)
        for method in ("hvg", "nvg"):
            parts[method] = graph(flat, method)[0].reshape(len(ends), -1)
        for name, value in parts.items():
            rows.setdefault(name, []).append(value)
    parts = {name: np.vstack(value) for name, value in rows.items()}
    parts["graph"] = np.hstack([parts["hvg"], parts["nvg"]])
    parts["simple"] = np.hstack([parts["level"], parts["trend_and_spread"]])
    parts["simple_and_graph"] = np.hstack([parts["simple"], parts["graph"]])
    life, group = np.array(life), np.array(group)
    healthy = life >= 125
    print(f"{len(life)} windows, {group.max()} engines, {healthy.sum()} healthy")

    rng = np.random.default_rng(SEED)
    out, scores = [], {}
    for model, make in models():
        for name, table in parts.items():
            score = np.empty(len(life))
            for train, test in GroupKFold(10).split(table, groups=group):
                fit = make().fit(table[train], life[train] < 75)
                score[test] = fit.predict_proba(table[test])[:, 1]
            scores[model, name] = score
            row = {"model": model, "features": name}
            for low, high in BANDS:
                keep = healthy | ((life >= low) & (life < high))
                row[f"auc_{low}_{high}_cycles_left"] = round(
                    roc_auc_score(~healthy[keep], score[keep]), 3
                )
            out.append(row)
            print(*row.values(), flush=True)
    write("engines.csv", out)

    # Whole engines are resampled, since windows of one engine are not separate
    # evidence.
    members = [np.flatnonzero(group == u) for u in np.unique(group)]
    gains = []
    for model, _ in models():
        for low, high in BANDS:
            keep = healthy | ((life >= low) & (life < high))
            draws = []
            for _ in range(1000):
                chosen = rng.integers(0, len(members), len(members))
                rows_ = np.concatenate([members[c] for c in chosen])
                rows_ = rows_[keep[rows_]]
                a, b = (
                    roc_auc_score(~healthy[rows_], scores[model, name][rows_])
                    for name in ("simple", "simple_and_graph")
                )
                draws.append(b - a)
            low_ci, high_ci = np.quantile(draws, [0.025, 0.975])
            row = {
                "model": model,
                "cycles_left": f"{low}-{high}",
                "auc_gain_from_graph": round(float(np.mean(draws)), 4),
                "ci_low": round(float(low_ci), 4),
                "ci_high": round(float(high_ci), 4),
            }
            gains.append(row)
            print(*row.values(), flush=True)
    write("engines_gain.csv", gains)


if __name__ == "__main__":
    for part in sys.argv[1:] or ["synthetic", "bearings", "engines"]:
        {"synthetic": synthetic, "bearings": bearings, "engines": engines}[part]()
