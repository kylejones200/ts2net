#!/usr/bin/env python3
"""Do energy series hold structure that a linear process does not explain?

Each monthly series is reduced to its log deviations from trend and season. They
are tested against a Gaussian process of the same spectrum, mapped onto the same
values, by three visibility-graph features and by one plain statistic, the skew
of month-to-month steps, which is positive when rises are sharper than falls. As
a control, one surrogate of every series goes through the same test. It should be
rejected 5% of the time. The same is then done for single plants fuel by fuel.

The data are not included. ELEC_DATA_PATH is the EIA bulk file ELEC as parquet
and WELLS_PATH is nd_well_sample.parquet of
https://github.com/kylejones200/datasets.

    ELEC_DATA_PATH=... WELLS_PATH=... python benchmarks/science/energy.py
"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from joblib import Parallel, delayed

from ts2net.stats import visibility_test
from ts2net.stats.visibility_inference import _latent_gaussian

OUT = Path(__file__).parent / "results"
FAMILIES = {
    "ELEC.PRICE": "Retail price",
    "ELEC.SALES": "Retail sales",
    "ELEC.COST": "Fuel cost to generators",
    "ELEC.GEN": "Generation, state and region",
    "ELEC.PLANT.GEN": "Generation, single plants",
    "ELEC.STOCKS": "Fuel stocks",
}
FEATURES = ("irreversibility", "degree_entropy", "avg_clustering")
MIN_MONTHS = 180
SAMPLE = 1500  # per family
DRAWS = 199
FUELS = {
    "WAT": "Hydro",
    "WND": "Wind",
    "NG": "Natural gas",
    "DFO": "Distillate oil",
    "LFG": "Landfill gas",
    "NUC": "Nuclear",
}
FUEL_SAMPLE = 300


def cycle(values: np.ndarray, month: np.ndarray) -> np.ndarray:
    """
    Log values without trend and season.

    The trend is a centred average over a year. A filter that looks both ways
    alike leaves a reversible series reversible, which differencing would not.
    """
    weights = np.r_[0.5, np.ones(11), 0.5] / 12
    logs = np.log(values)
    left = logs[6:-6] - np.convolve(logs, weights, "valid")
    month = month[6:-6]
    means = np.array([left[month == m].mean() for m in range(1, 13)])
    return left - means[month - 1]


def asymmetry(x: np.ndarray) -> np.ndarray:
    """Skew of the steps, zero for a reversible series, positive for sharp rises."""
    d = np.diff(x, axis=-1)
    return (d**3).mean(-1) / (d**2).mean(-1) ** 1.5


def linear_surrogates(x: np.ndarray, count: int, seed: int) -> np.ndarray:
    """The null of ``visibility_test``, as series."""
    rng = np.random.default_rng(seed)
    size = np.abs(np.fft.rfft(_latent_gaussian(x, seed)))
    turn = np.exp(2j * np.pi * rng.random((count, len(size))))
    turn[:, 0] = 1
    if len(x) % 2 == 0:
        turn[:, -1] = np.sign(turn[:, -1].real)
    drawn = np.fft.irfft(size * turn, len(x))
    return np.sort(x)[np.argsort(np.argsort(drawn, axis=1), axis=1)]


def p_values(x: np.ndarray, seed: int) -> list[float]:
    test = visibility_test(x, features=FEATURES, n_surrogates=DRAWS, seed=seed)
    null, seen = asymmetry(linear_surrogates(x, DRAWS, seed)), asymmetry(x)
    tail = 1 + min((null >= seen).sum(), (null <= seen).sum())
    return [*test.p_value, min(1.0, 2 * tail / (DRAWS + 1))]


def examine(name: str, x: np.ndarray, seed: int) -> dict:
    twin = linear_surrogates(x, 1, 10**6 + seed)[0]
    names = [*FEATURES, "asymmetry"]
    row = {"series": name, "n": len(x), "asymmetry_value": float(asymmetry(x))}
    row |= dict(zip(names, p_values(x, seed), strict=True))
    row |= {
        f"control_{k}": p for k, p in zip(names, p_values(twin, seed + 1), strict=True)
    }
    return row


def electricity() -> dict[str, list[tuple[str, np.ndarray]]]:
    found = defaultdict(list)
    for batch in pq.ParquetFile(os.environ["ELEC_DATA_PATH"]).iter_batches(20_000):
        for text in batch.column(0).to_pylist():
            head = text[:80]
            family = next(
                (f for f in FAMILIES if head.startswith(f'{{"series_id":"{f}.')), None
            )
            if family is None or '.M"' not in head:
                continue
            record = json.loads(text)
            when, values = zip(*record["data"][::-1], strict=True)
            try:
                x = np.array(values, dtype=float)
            except (TypeError, ValueError):
                continue
            month = np.array([int(w[4:]) for w in when])
            whole = (np.diff([int(w[:4]) * 12 + int(w[4:]) for w in when]) == 1).all()
            # Repeats beyond a few mean an estimate carried forward.
            if len(x) < MIN_MONTHS or not whole or not (x > 0).all():
                continue
            if len(np.unique(x)) < 0.5 * len(x):
                continue
            found[family].append((record["series_id"], cycle(x, month)))
    return {FAMILIES[f]: found[f] for f in FAMILIES}


def wells() -> list[tuple[str, np.ndarray]]:
    """Oil per producing day, over the longest run without a shut-in month."""
    table = pd.read_parquet(os.environ["WELLS_PATH"])
    found = []
    for well, rows in table.groupby("API_WELLNO"):
        rows = rows.sort_values("ReportDate").drop_duplicates("ReportDate")
        rows = rows[(rows.Oil > 0) & (rows.Days > 0)]
        date = pd.DatetimeIndex(rows.ReportDate)
        index = np.asarray(date.year * 12 + date.month)
        runs = np.split(np.arange(len(rows)), np.flatnonzero(np.diff(index) != 1) + 1)
        run = max(runs, key=len)
        if len(run) >= 72:
            rate = (rows.Oil / rows.Days).to_numpy()[run]
            found.append((str(well), cycle(rate, np.asarray(date.month)[run])))
    return found


def by_fuel(plants: list[tuple[str, np.ndarray]]) -> dict:
    """Plant totals for one fuel, leaving out the split by prime mover."""
    found = {label: [] for label in FUELS.values()}
    for name, x in plants:
        _, fuel, mover = name.split(".")[3].split("-")
        if mover == "ALL" and fuel in FUELS:
            found[FUELS[fuel]].append((name, x))
    return found


def summarise(label: str, series: list, most: int) -> tuple[dict, pd.DataFrame]:
    if len(series) > most:
        rng = np.random.default_rng(0)
        pick = np.sort(rng.choice(len(series), most, replace=False))
        series = [series[i] for i in pick]
    rows = Parallel(n_jobs=-1)(
        delayed(examine)(name, x, i) for i, (name, x) in enumerate(series)
    )
    table = pd.DataFrame(rows).assign(group=label)
    row = {
        "group": label,
        "series": len(table),
        "median_months": int(table.n.median()),
    }
    for k in (*FEATURES, "asymmetry"):
        row[k] = round((table[k] <= 0.05).mean(), 3)
        row[f"control_{k}"] = round((table[f"control_{k}"] <= 0.05).mean(), 3)
    graph, plain = table.irreversibility <= 0.05, table.asymmetry <= 0.05
    row["sharp_rises"] = round((plain & (table.asymmetry_value > 0)).mean(), 3)
    row["sharp_falls"] = round((plain & (table.asymmetry_value < 0)).mean(), 3)
    row["only_graph"] = round((graph & ~plain).mean(), 3)
    row["only_asymmetry"] = round((plain & ~graph).mean(), 3)
    return row, table


def main() -> None:
    groups = electricity()
    fuels = by_fuel(groups["Generation, single plants"])
    groups["Oil rate, single wells"] = wells()
    details = []
    for file, sets, most in (
        ("energy.csv", groups, SAMPLE),
        ("energy_fuels.csv", fuels, FUEL_SAMPLE),
    ):
        rows = []
        for label, series in sets.items():
            row, table = summarise(label, series, most)
            rows.append(row)
            details.append(table.assign(file=file))
            print(*row.values(), flush=True)
        with open(OUT / file, "w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if "ENERGY_DETAIL" in os.environ:
        pd.concat(details).to_parquet(os.environ["ENERGY_DETAIL"])


if __name__ == "__main__":
    main()
