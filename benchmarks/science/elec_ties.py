#!/usr/bin/env python3
"""Is a mean HVG degree below 4 in the EIA data due to repeats, or to order?

``hvg_expected_edges`` gives the mean degree a series would have if its own
values came in random order, repeats included. The gap from 4 then splits into
a part owed to length, a part owed to repeats and a part owed to order.

    ELEC_DATA_PATH=ELEC.parquet python benchmarks/science/elec_ties.py
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ts2net.core.visibility.edges import visibility_edges
from ts2net.stats import hvg_expected_edges

MIN_POINTS = 50  # as in experiments/elec-full-dataset


def number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def main() -> None:
    rows = []
    source = pq.ParquetFile(os.environ["ELEC_DATA_PATH"])
    for batch in source.iter_batches(batch_size=20_000):
        for text in batch.column(0).to_pylist():
            data = json.loads(text).get("data", [])
            x = np.array([number(pair[1]) for pair in data])
            x = x[~np.isnan(x)]
            if len(x) < MIN_POINTS or x.std() == 0:
                continue
            n = len(x)
            counts = np.unique(x, return_counts=True)[1]
            rows.append(
                (
                    n,
                    1 - len(counts) / n,
                    counts.max() / n,
                    4 - 4 * np.sum(1 / np.arange(1, n + 1)) / n,
                    2 * hvg_expected_edges(x) / n,
                    2 * len(visibility_edges(x, "hvg")[0]) / n,
                )
            )
    n, repeated, modal, distinct, shuffled, observed = np.array(rows).T
    groups = {
        "all": np.ones(len(n), bool),
        "no repeats": repeated == 0,
        "up to 10% repeats": (repeated > 0) & (repeated <= 0.1),
        "10-50% repeats": (repeated > 0.1) & (repeated <= 0.5),
        "over 50% repeats": repeated > 0.5,
    }
    out = Path(__file__).parent / "results" / "elec_ties.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "group",
                "series",
                "observed",
                "expected_if_shuffled",
                "expected_if_distinct",
                "lost_to_length",
                "lost_to_repeats",
                "lost_to_order",
            ]
        )
        for name, keep in groups.items():
            a, b, c = (v[keep].mean() for v in (observed, shuffled, distinct))
            row = [name, int(keep.sum())]
            row += [round(float(v), 3) for v in (a, b, c, 4 - c, c - b, b - a)]
            writer.writerow(row)
            print(*row)


if __name__ == "__main__":
    main()
