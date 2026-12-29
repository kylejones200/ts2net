"""
Rolling window network features for sklearn pipelines.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted

from ts2net.api_windows import WINDOW_FEATURES, build_windows, window_features

from .feature_extractor import BuilderOptions

_AGG_FUNCS = ("mean", "std", "min", "max")
_BASE_STATS = ("n_nodes", "n_edges", "avg_degree", "std_degree")


class RollingNetworkFeatureExtractor(TransformerMixin, BuilderOptions):
    """
    Extract network features from rolling windows, aggregated per series.

    Each input row is one time series. Windows are built along the series,
    graph statistics are computed per window, then aggregated (mean, std, etc.)
    into a fixed-length feature vector suitable for sklearn.

    Parameters
    ----------
    method : str, default "hvg"
        Network method: ``hvg``, ``nvg``, ``recurrence``, ``transition``.
    window : int, default 64
        Window width in time points.
    step : int, default 32
        Step between consecutive windows.
    aggregates : list of str, default ("mean", "std")
        Aggregations applied to each window-level statistic.
    features : list of str, optional
        Window stats to include. Defaults to ``n_nodes``, ``n_edges``,
        ``avg_degree`` and ``std_degree``, available for every method. For
        ``hvg`` and ``nvg`` any of ``ts2net.api_windows.WINDOW_FEATURES`` may
        be asked for as well, such as ``degree_entropy`` or ``avg_clustering``.
    prefix : str, optional
        Feature name prefix.
    **builder_kwargs
        Extra arguments for the network builder.

    Examples
    --------
    >>> import numpy as np
    >>> from ts2net.sklearn import RollingNetworkFeatureExtractor
    >>> X = np.random.randn(20, 300)
    >>> ext = RollingNetworkFeatureExtractor(window=50, step=25)
    >>> ext.fit(X).transform(X).shape[0] == 20
    True
    """

    def __init__(
        self,
        method: str = "hvg",
        window: int = 64,
        step: int = 32,
        aggregates: Sequence[str] = ("mean", "std"),
        features: Sequence[str] | None = None,
        prefix: str | None = None,
        **builder_kwargs: Any,
    ) -> None:
        self.method = method
        self.window = window
        self.step = step
        self.aggregates = aggregates
        self.features = features
        self.prefix = prefix
        self.builder_kwargs = builder_kwargs

    def fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[Any] | None = None,
    ) -> RollingNetworkFeatureExtractor:
        X = self._validate_X(X)
        for agg in self.aggregates:
            if agg not in _AGG_FUNCS:
                raise ValueError(f"aggregate must be one of {_AGG_FUNCS}, got {agg!r}")

        probe = self._series_features(X[0])
        self.feature_names_ = list(probe.keys())
        self.n_features_in_ = X.shape[1]
        self.n_features_out_ = len(self.feature_names_)
        return self

    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        check_is_fitted(self, "feature_names_")
        X = self._validate_X(X)
        return np.vstack([self._series_to_vector(x) for x in X])

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        check_is_fitted(self, "feature_names_")
        return np.asarray(self.feature_names_, dtype=object)

    def _validate_X(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        try:
            X = check_array(
                X, dtype="numeric", ensure_2d=True, ensure_all_finite=False
            )
        except TypeError:
            X = check_array(
                X, dtype="numeric", ensure_2d=True, force_all_finite=False
            )
        if X.shape[1] < self.window:
            raise ValueError(
                f"Series length {X.shape[1]} must be >= window={self.window}"
            )
        return X

    def _stat_names(self) -> list[str]:
        if self.features is not None:
            return list(self.features)
        return list(_BASE_STATS)

    def _series_features(self, x: NDArray[np.float64]) -> dict[str, float]:
        x = np.asarray(x, dtype=np.float64)
        x = x[np.isfinite(x)]
        stat_names = self._stat_names()
        window_stats = self._window_stats(x, stat_names)
        prefix = self.prefix or f"{self.method}_roll_"
        out: dict[str, float] = {}

        for stat in stat_names:
            arr = np.asarray(window_stats[stat], dtype=np.float64)
            for agg in self.aggregates:
                if agg == "mean":
                    val = float(np.mean(arr))
                elif agg == "std":
                    val = float(np.std(arr)) if len(arr) > 1 else 0.0
                elif agg == "min":
                    val = float(np.min(arr))
                else:
                    val = float(np.max(arr))
                out[f"{prefix}{stat}_{agg}"] = val
        return out

    def _window_stats(
        self, x: NDArray[np.float64], names: Sequence[str]
    ) -> dict[str, NDArray[Any]]:
        if set(names) <= set(_BASE_STATS):
            return build_windows(
                x,
                window=self.window,
                step=self.step,
                method=self.method,
                output="stats",
                **self.builder_kwargs,
            )

        graph_names = [name for name in names if name != "n_nodes"]
        unknown = sorted(set(graph_names) - set(WINDOW_FEATURES))
        if unknown:
            raise ValueError(
                f"unknown features {unknown}; choose from "
                f"{['n_nodes', *WINDOW_FEATURES]}"
            )
        unsupported = sorted(set(self.builder_kwargs) - {"limit"})
        if self.method not in ("hvg", "nvg") or unsupported:
            raise ValueError(
                f"features beyond {list(_BASE_STATS)} are available for unweighted "
                f"'hvg' and 'nvg' only, got method={self.method!r} "
                f"with {unsupported or 'no extra options'}"
            )
        options = dict(self.builder_kwargs)
        if self.method == "nvg":
            # The horizon build_windows gives an NVG when none is asked for.
            options.setdefault("limit", min(100, self.window))
        found = window_features(
            x,
            self.window,
            self.step,
            method=self.method,
            features=graph_names,
            **options,
        )
        stats = {name: found[name] for name in graph_names}
        stats["n_nodes"] = np.full(len(found), self.window)
        return stats

    def _series_to_vector(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        feats = self._series_features(x)
        return np.array(
            [feats[name] for name in self.feature_names_], dtype=np.float64
        )
