"""Check that an installed ts2net works. Run it outside the repository."""

from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path

import numpy as np

import ts2net
from ts2net.datasets import load_ucr
from ts2net.stats import visibility_test


def main() -> None:
    home = Path(ts2net.__file__).resolve()
    if "site-packages" not in home.parts:
        sys.exit(f"tested the wrong copy of ts2net, {home}")
    installed = importlib.metadata.version("ts2net")
    if ts2net.__version__ != installed:
        sys.exit(f"__version__ is {ts2net.__version__}, metadata says {installed}")
    if sys.argv[1:] not in ([], [""]) and installed != sys.argv[1].removeprefix("v"):
        sys.exit(f"installed {installed}, expected {sys.argv[1]}")

    import ts2net_rs  # noqa: F401  (the compiled extension)

    hvg = ts2net.HVG()
    hvg.build(np.array([1.0, 1.0, 2.0]))
    if [tuple(map(int, e)) for e in hvg.edges] != [(0, 1), (1, 2)]:
        sys.exit(f"wrong visibility graph, {hvg.edges}")
    visibility_test(np.random.default_rng(0).random(200), n_surrogates=19)
    _, _, meta = load_ucr("GunPoint", return_metadata=True)
    if meta["source"] != "bundled":
        sys.exit(f"bundled data missing, loaded from {meta['source']}")
    print(f"ts2net {installed} works from {home.parent}")


if __name__ == "__main__":
    main()
