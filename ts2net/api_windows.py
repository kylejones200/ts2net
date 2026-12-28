"""
Windowed graphs API for meter data and large time series.

Provides high-level API for building graph statistics per window,
storing only time series of stats (not full graphs).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ._validation import as_channels
from .core.backend import resolve_compute_backend, rust_available
from .core.visibility.edges import horizon
from .exceptions import ValidationError
from .factory import aggregate_stats
from .multivariate.windows import ts_to_windows
from .scale.streaming import (
    _make_window_config,
    _stats_for_window,
    iter_windows,
)

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa

#: Features computed unless ``features`` says otherwise. ``avg_path_length`` is
#: left out because it costs O(window²) per window and the rest do not.
DEFAULT_WINDOW_FEATURES = (
    "n_edges",
    "avg_degree",
    "std_degree",
    "min_degree",
    "max_degree",
    "density",
    "degree_entropy",
    "irreversibility",
    "avg_clustering",
)
WINDOW_FEATURES = (*DEFAULT_WINDOW_FEATURES, "avg_path_length")


@dataclass(frozen=True, eq=False)
class WindowFeatures:
    """
    Visibility-graph features of a sliding window, one row per window.

    Attributes
    ----------
    start, stop : array (n_windows,)
        Sample range of each window, ``x[start:stop]``.
    values : array (n_windows, n_channels, n_features)
        NaN throughout for a window that contains a missing sample.
    channels, features : tuple of str
        Labels of the last two axes.
    """

    start: NDArray[np.int64]
    stop: NDArray[np.int64]
    values: NDArray[np.float64]
    channels: tuple[str, ...]
    features: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.start)

    def __getitem__(self, feature: str) -> NDArray[np.float64]:
        """One feature, shaped ``(n_windows,)`` or ``(n_windows, n_channels)``."""
        if feature not in self.features:
            raise KeyError(f"{feature!r} not in {self.features}")
        column = self.values[:, :, self.features.index(feature)]
        return column[:, 0] if len(self.channels) == 1 else column

    def columns(self) -> dict[str, np.ndarray]:
        """Long-form columns, one row per window and channel."""
        n_windows, n_channels, _ = self.values.shape
        out: dict[str, np.ndarray] = {
            "start": np.repeat(self.start, n_channels),
            "stop": np.repeat(self.stop, n_channels),
            "channel": np.tile(np.asarray(self.channels, dtype=object), n_windows),
        }
        for k, name in enumerate(self.features):
            out[name] = self.values[:, :, k].ravel()
        return out

    def to_pandas(self) -> pd.DataFrame:
        """Long-form pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame(self.columns())

    def to_arrow(self) -> pa.Table:
        """Long-form Arrow table; ``polars.from_arrow`` takes it without a copy."""
        import pyarrow as pa

        return pa.table(self.columns())


def window_features(
    x: Any,
    window: int = 256,
    step: int = 16,
    *,
    method: str = "hvg",
    limit: int | None = None,
    features: Sequence[str] | None = None,
) -> WindowFeatures:
    """
    Visibility-graph features over a sliding window, for one or more channels.

    Windows are processed in parallel outside the GIL. Set the
    ``RAYON_NUM_THREADS`` environment variable to bound the threads.

    Parameters
    ----------
    x : array, Series, DataFrame or Arrow array or table
        ``(n_samples,)`` or ``(n_samples, n_channels)``. Missing values stay in
        place: a window containing one comes back as NaN, so window ``i`` always
        starts at sample ``i * step``.
    window : int, default 256
        Samples per window.
    step : int, default 16
        Samples between window starts.
    method : {"hvg", "nvg"}, default "hvg"
        Horizontal or natural visibility.
    limit : int, optional
        Longest span of an edge, in samples.
    features : sequence of str, optional
        Names from ``WINDOW_FEATURES``. Defaults to all but
        ``avg_path_length``, the only one with a cost quadratic in ``window``.

    Returns
    -------
    WindowFeatures

    Notes
    -----
    ``degree_entropy`` is in nats. ``avg_clustering`` counts nodes of degree
    below two as zero, as NetworkX does.

    ``irreversibility`` is the Jensen-Shannon divergence between the in-degree
    and out-degree distributions with edges pointing forward in time, from 0
    for a window that cannot be told from its own reverse to ln 2. It is the
    bounded form of the measure of Lacasa et al. (2012),
    https://doi.org/10.1140/epjb/e2012-20809-8. Short windows score above 0 by
    chance, so read it against a baseline from the same window size. It is not
    the ``irreversibility_score`` of directed builders, which measures how
    lopsided individual nodes are and is not small for reversible series.

    Examples
    --------
    >>> import numpy as np
    >>> from ts2net import window_features
    >>> f = window_features(np.random.randn(10_000), window=256, step=64)
    >>> f["degree_entropy"].shape
    (153,)
    """
    names = tuple(DEFAULT_WINDOW_FEATURES if features is None else features)
    unknown = [name for name in names if name not in WINDOW_FEATURES]
    if unknown or not names:
        raise ValueError(
            f"unknown features {unknown}; choose from {list(WINDOW_FEATURES)}"
        )
    if not rust_available():
        raise ImportError("window_features requires the compiled ts2net_rs extension")
    import ts2net_rs

    data, channels = as_channels(x)
    tables = []
    for c in range(data.shape[1]):
        table, order = ts2net_rs.window_features(
            data[:, c],
            window,
            step,
            method.lower(),
            horizon(limit),
            "avg_path_length" in names,
        )
        tables.append(table[:, [order.index(name) for name in names]])
    if not tables:
        raise ValueError("x has no channels")
    values = np.stack(tables, axis=1)
    start = np.arange(len(values), dtype=np.int64) * step
    return WindowFeatures(start, start + window, values, channels, names)


def _rust_window_stats(
    x: NDArray[np.float64],
    window: int,
    step: int,
    method: str,
    config: Any,
) -> dict[str, np.ndarray] | None:
    """All windows in one Rust call, or None when the builders must do it."""
    if (
        method not in ("hvg", "nvg")
        or config.output != "stats"
        or config.weighted
        or getattr(config, "directed", False)
        or resolve_compute_backend(config.backend) != "rust"
        or window < 2
    ):
        return None
    for cap in ("max_edges", "max_edges_per_node", "max_memory_mb"):
        if getattr(config, cap, None) is not None:
            return None
    data = np.asarray(x, dtype=np.float64)
    # The builders drop missing samples and close the gap. Leave that to them.
    if data.ndim != 1 or not 0 < step or len(data) < window:
        return None
    if not np.isfinite(data).all():
        return None
    wanted = ("n_edges", "avg_degree", "std_degree")
    found = window_features(
        data, window, step, method=method, limit=config.limit, features=wanted
    )
    return {
        "n_nodes": np.full(len(found), window, dtype=np.int64),
        "n_edges": found["n_edges"].astype(np.int64),
        "avg_degree": found["avg_degree"],
        "std_degree": found["std_degree"],
    }


def _empty_stats() -> dict[str, float]:
    return {
        "n_nodes": 0,
        "n_edges": 0,
        "avg_degree": float("nan"),
        "std_degree": float("nan"),
    }


def _compute_window_stats(
    window_data: NDArray[np.float64],
    method: str,
    config: object,
    aggregate: str | None,
) -> dict[str, float] | float:
    try:
        stats = _stats_for_window(window_data, method, config)
        if aggregate:
            return aggregate_stats(stats, aggregate)
        return stats
    except ValidationError:
        # Nothing usable left in this window once missing samples are dropped.
        # Anything else is a bad request or a bug, and should be heard.
        if aggregate:
            return float("nan")
        return _empty_stats()


def build_windows(
    x: NDArray[np.float64],
    window: int,
    step: int = 1,
    method: str = "hvg",
    output: str = "stats",
    aggregate: str | None = None,
    n_jobs: int = 1,
    executor: str | None = None,
    streaming: bool = False,
    **method_kwargs,
) -> dict[str, np.ndarray] | np.ndarray:
    """
    Build graph statistics per window (memory efficient for large series).

    Parameters
    ----------
    x : array (n_points,)
        Input time series
    window : int
        Window width (number of time points per window)
    step : int, default 1
        Step size between consecutive windows
    method : str, default "hvg"
        Network method: 'hvg', 'nvg', 'recurrence', 'transition'
    output : str, default "stats"
        Output mode: 'stats' (recommended), 'degrees', or 'edges'
    aggregate : str, optional
        Aggregation function for stats: 'mean', 'std', 'min', 'max'
    n_jobs : int, default 1
        Parallel workers for independent windows. Use -1 for all CPUs.
    executor : str, optional
        Distributed backend ``dask`` or ``ray`` for embarrassingly parallel windows.
    streaming : bool, default False
        If True, avoid materializing the full ``(n_windows, window)`` matrix.
    **method_kwargs
        Additional parameters for the network builder

    Returns
    -------
    dict[str, np.ndarray] or np.ndarray
        Per-window stats arrays, or a single array when ``aggregate`` is set.
    """
    method_key = method.lower()
    config = _make_window_config(method_key, window, output, method_kwargs)

    if executor in ("dask", "ray"):
        from .scale.distributed import build_windows_distributed

        return build_windows_distributed(
            x,
            window,
            step,
            method_key,
            executor=executor,  # type: ignore[arg-type]
            n_workers=method_kwargs.pop("n_workers", None),
            **method_kwargs,
        )

    if aggregate is None:
        batch = _rust_window_stats(x, window, step, method_key, config)
        if batch is not None:
            return batch

    if streaming:
        window_iter = (
            (i, w) for i, _, w in iter_windows(x, window, step)
        )
    else:
        windows = ts_to_windows(x, width=window, by=step)
        window_iter = ((i, windows[i]) for i in range(windows.shape[0]))

    window_list = list(window_iter)
    n_windows = len(window_list)

    if n_jobs != 1 and n_windows > 1:
        from joblib import Parallel, delayed

        computed = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_compute_window_stats)(w, method_key, config, aggregate)
            for _, w in window_list
        )
    else:
        computed = [
            _compute_window_stats(w, method_key, config, aggregate)
            for _, w in window_list
        ]

    if aggregate:
        out = np.zeros(n_windows, dtype=np.float64)
        for i, val in enumerate(computed):
            out[i] = float(val)  # type: ignore[arg-type]
        return out

    result = {
        "n_nodes": np.zeros(n_windows, dtype=np.int64),
        "n_edges": np.zeros(n_windows, dtype=np.int64),
        "avg_degree": np.zeros(n_windows, dtype=np.float64),
        "std_degree": np.zeros(n_windows, dtype=np.float64),
    }
    for i, stats in enumerate(computed):
        s = stats  # type: ignore[assignment]
        result["n_nodes"][i] = int(s["n_nodes"])
        result["n_edges"][i] = int(s["n_edges"])
        result["avg_degree"][i] = float(s["avg_degree"])
        result["std_degree"][i] = float(s.get("std_degree", 0.0))
    return result
