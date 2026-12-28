#!/usr/bin/env python3
"""Time the visibility builders and rolling windows through the public API.

Runs unchanged on older versions of ts2net, so two checkouts can be compared:

    python benchmarks/bench_visibility.py --out new.csv
    (cd ../ts2net-old && python .../bench_visibility.py --out old.csv)
    python benchmarks/bench_visibility.py --compare old.csv new.csv

Each case builds the graph and reads its edges as arrays. Times are the median
of the repeats, after one untimed call that pays for imports and compilation.
ts2vg is timed alongside when it is installed.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
import warnings
from collections.abc import Callable, Iterator

import numpy as np

import ts2net


def series(kind: str, n: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    if kind == "noise":
        return rng.standard_normal(n)
    if kind == "walk":
        return rng.standard_normal(n).cumsum()
    if kind == "trend":
        return 0.05 * np.arange(n) + rng.standard_normal(n)
    if kind == "quantized":
        return np.round(np.sin(np.arange(n) / 50) * 8 + rng.standard_normal(n))
    raise ValueError(kind)


KINDS = ("noise", "walk", "trend", "quantized")


def cases(max_nvg: int, max_n: int) -> Iterator[tuple[str, str, int, Callable]]:
    for kind in KINDS:
        for n in (1_000, 10_000, 100_000, 1_000_000):
            if n > max_n:
                continue
            x = series(kind, n)
            yield "HVG", kind, n, lambda x=x: ts2net.HVG().build(x).edges_coo()
            if n <= max_nvg:
                yield (
                    "NVG",
                    kind,
                    n,
                    lambda x=x: ts2net.NVG(limit=len(x)).build(x).edges_coo(),
                )
    x = series("quantized", 100_000)
    for method in ("hvg", "nvg"):
        yield (
            f"windows {method} 256/16",
            "quantized",
            len(x),
            lambda m=method: ts2net.build_windows(x, 256, 16, method=m),
        )
    if hasattr(ts2net, "window_features"):
        yield (
            "window_features hvg 256/16",
            "quantized",
            len(x),
            lambda: ts2net.window_features(x, 256, 16),
        )
        every = ("degree_entropy", "avg_clustering", "avg_path_length")
        yield (
            "window_features +path 256/16",
            "quantized",
            len(x),
            lambda: ts2net.window_features(x, 256, 16, features=every),
        )
    try:
        import ts2vg
    except ImportError:
        return
    for kind in KINDS:
        for n in (10_000, 100_000):
            if n > max_n:
                continue
            x = series(kind, n)
            yield "ts2vg HVG", kind, n, lambda x=x: ts2vg.HorizontalVG().build(x).edges
            if n <= max_nvg:
                yield "ts2vg NVG", kind, n, lambda x=x: ts2vg.NaturalVG().build(x).edges


def run(repeats: int, max_nvg: int, max_n: int) -> list[dict]:
    rows = []
    for name, kind, n, call in cases(max_nvg, max_n):
        call()
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            call()
            times.append(1e3 * (time.perf_counter() - start))
        ms = statistics.median(times)
        print(f"{name:<30} {kind:<10} {n:>9,} {ms:>11.2f} ms", flush=True)
        rows.append({"case": name, "kind": kind, "n": n, "ms": ms})
    return rows


def compare(old: str, new: str) -> None:
    def load(path: str) -> dict:
        with open(path, newline="") as f:
            rows = csv.DictReader(f)
            return {(r["case"], r["kind"], int(r["n"])): float(r["ms"]) for r in rows}

    before, after = load(old), load(new)
    print("| Case | Series | n | Before (ms) | After (ms) | Ratio |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for key, ms in after.items():
        if key in before:
            name, kind, n = key
            ratio = before[key] / ms
            was = f"{before[key]:,.1f}"
            print(f"| {name} | {kind} | {n:,} | {was} | {ms:,.2f} | {ratio:,.0f}x |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-nvg", type=int, default=1_000_000)
    parser.add_argument("--max-n", type=int, default=1_000_000)
    parser.add_argument("--out", help="write the timings to this CSV file")
    parser.add_argument("--compare", nargs=2, metavar=("OLD", "NEW"))
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    warnings.simplefilter("ignore")
    rows = run(args.repeats, args.max_nvg, args.max_n)
    if args.out:
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["case", "kind", "n", "ms"])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
