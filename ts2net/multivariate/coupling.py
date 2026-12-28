"""
Networks that compare series sample by sample.

Three constructions, each answering a different question about series recorded
on one clock:

- :func:`multichannel_visibility`: do the channels have the same local shape at
  the same time? (Lacasa, Nicosia & Latora 2015)
- :func:`joint_recurrence`: do the systems revisit earlier states at the same
  time? (Romano et al. 2004)
- :func:`cross_visibility`: does one series obstruct the view along the other,
  and is that symmetric? (Mehraban et al. 2013)

None of them tests significance. Compare against surrogates
(:mod:`ts2net.stats.null_models`) before reading a value as coupling.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, triu
from scipy.spatial.distance import pdist, squareform

from .._validation import as_channels
from ..core.graph import ArrayGraph
from ..core.visibility.edges import horizon, visibility_edges
from ..core.visibility.nvg import resolve_horizon
from ..state import embed

#: Largest number of states :func:`joint_recurrence` accepts. It measures every
#: pair, at eight bytes each: 1.6 GB per channel at this size.
MAX_STATES = 20_000


def _finite_channels(x: Any, minimum: int) -> tuple[NDArray, tuple[str, ...]]:
    data, names = as_channels(x)
    if data.shape[1] < minimum:
        raise ValueError(f"need at least {minimum} channels, got {data.shape[1]}")
    if len(data) < 2:
        raise ValueError(f"need at least 2 samples, got {len(data)}")
    if not np.isfinite(data).all():
        raise ValueError(
            "x must be finite; the channels share a clock, so missing samples "
            "have to be filled or dropped across all of them first"
        )
    return data, names


@dataclass(frozen=True, eq=False)
class MultichannelVisibility:
    """One visibility graph per channel, over a shared set of time points."""

    channels: tuple[str, ...]
    layers: tuple[ArrayGraph, ...] = field(repr=False)
    n_nodes: int

    def __getitem__(self, channel: str) -> ArrayGraph:
        return self.layers[self.channels.index(channel)]

    def _codes(self) -> list[NDArray[np.int64]]:
        """Each layer's edges as sorted integers, comparable across layers."""
        out = []
        for layer in self.layers:
            rows, cols, _ = layer.edges_coo()
            out.append(rows * self.n_nodes + cols)
        return out

    def average_edge_overlap(self) -> float:
        """
        Mean fraction of layers in which an edge appears, over all edges that
        appear anywhere.

        Runs from ``1 / n_channels``, no edge shared, to 1, all layers equal.
        Neighbouring samples always see each other, so the ``n - 1`` edges
        between them are in every layer and keep the value well above the floor
        even for unrelated channels.
        """
        codes = self._codes()
        distinct = len(np.unique(np.concatenate(codes)))
        return sum(map(len, codes)) / (len(codes) * distinct)

    def pairwise_edge_overlap(self) -> NDArray[np.float64]:
        """Shared edges over total distinct edges, for every pair of layers."""
        codes = self._codes()
        out = np.eye(len(codes))
        for a in range(len(codes)):
            for b in range(a + 1, len(codes)):
                shared = len(np.intersect1d(codes[a], codes[b], assume_unique=True))
                union = len(codes[a]) + len(codes[b]) - shared
                out[a, b] = out[b, a] = shared / union
        return out

    def interlayer_mutual_information(self) -> NDArray[np.float64]:
        """
        Mutual information, in nats, between the degrees a time point has in
        each pair of layers. The diagonal is each layer's degree entropy.

        This is the plug-in estimate, which is biased upward on short series:
        unrelated channels score above zero.
        """
        degrees = [layer.degree_sequence() for layer in self.layers]
        out = np.empty((len(degrees), len(degrees)))
        for a, da in enumerate(degrees):
            for b, db in enumerate(degrees[: a + 1]):
                joint = np.zeros((da.max() + 1, db.max() + 1))
                np.add.at(joint, (da, db), 1.0 / self.n_nodes)
                independent = np.outer(joint.sum(axis=1), joint.sum(axis=0))
                seen = joint > 0
                out[a, b] = out[b, a] = np.sum(
                    joint[seen] * np.log(joint[seen] / independent[seen])
                )
        return out

    def to_multiplex(self):
        """As a :class:`ts2net.graphs.MultiplexGraph` of NetworkX layers."""
        from ..graphs.multiplex import multiplex_graph

        named = zip(self.channels, self.layers, strict=True)
        return multiplex_graph({name: g.as_networkx() for name, g in named})


def multichannel_visibility(
    x: Any, *, method: str = "hvg", limit: int | None = None
) -> MultichannelVisibility:
    """
    Multiplex visibility graph of a multivariate series, one layer per channel.

    Visibility ignores scale and offset, so channels in different units need no
    normalization.

    Parameters
    ----------
    x : array, DataFrame or Arrow table (n_samples, n_channels)
        Channels sampled at the same times, without missing values.
    method : {"hvg", "nvg"}, default "hvg"
        Visibility graph for every layer. The published measures use HVG.
    limit : int, optional
        Longest span of an edge, in samples.

    References
    ----------
    Lacasa, L., Nicosia, V., & Latora, V. (2015). Network structure of
    multivariate time series. *Scientific Reports*, 5, 15508.
    https://doi.org/10.1038/srep15508

    Examples
    --------
    >>> import numpy as np
    >>> from ts2net.multivariate import multichannel_visibility
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal(500)
    >>> pair = np.column_stack([x, x + 0.1 * rng.standard_normal(500)])
    >>> bool(multichannel_visibility(pair).average_edge_overlap() > 0.8)
    True
    """
    if method not in ("hvg", "nvg"):
        raise ValueError(f"method must be 'hvg' or 'nvg', got {method!r}")
    data, names = _finite_channels(x, minimum=2)
    if method == "nvg":
        limit = resolve_horizon(limit, len(data))
    layers = tuple(
        ArrayGraph(visibility_edges(column, method, limit=limit)[0], len(data))
        for column in data.T
    )
    return MultichannelVisibility(names, layers, len(data))


@dataclass(frozen=True, eq=False)
class JointRecurrence:
    """States that recur in every channel at once."""

    graph: ArrayGraph = field(repr=False)
    """Node ``t`` is the state that begins at sample ``t`` in each channel."""

    thresholds: NDArray[np.float64]
    """Distance below which each channel counted as recurring."""

    channel_rates: NDArray[np.float64]
    """Recurrence rate each channel reached. Above the target when distances
    tie at the threshold, as they do for quantized data."""

    joint_rate: float
    """Fraction of pairs that recur in every channel."""

    @property
    def lift(self) -> float:
        """Joint rate over the rate independent channels would give.

        Near 1 for unrelated channels. Autocorrelation alone can raise it, so
        set ``theiler`` and compare with surrogates.
        """
        expected = float(np.prod(self.channel_rates))
        return self.joint_rate / expected if expected > 0 else float("nan")


def _per_channel(value: int | Sequence[int], count: int, name: str) -> list[int]:
    values = [value] * count if isinstance(value, (int, np.integer)) else list(value)
    if len(values) != count:
        raise ValueError(f"{name} needs one value per channel ({count}), got {value}")
    return values


def joint_recurrence(
    x: Any,
    *,
    dimension: int | Sequence[int],
    delay: int | Sequence[int],
    recurrence_rate: float = 0.05,
    metric: str = "chebyshev",
    theiler: int = 0,
) -> JointRecurrence:
    """
    Joint recurrence network of two or more channels, each in its own state
    space.

    Every channel is embedded with its own dimension and delay, thresholded at
    the distance that gives it the requested recurrence rate, and the
    recurrences common to all channels are kept.

    Parameters
    ----------
    x : array, DataFrame or Arrow table (n_samples, n_channels)
        Channels sampled at the same times, without missing values.
    dimension, delay : int or sequence of int
        Embedding of each channel; :func:`ts2net.reconstruct` measures both.
    recurrence_rate : float, default 0.05
        Fraction of eligible pairs that recur within each channel.
    metric : {"chebyshev", "euclidean", "manhattan"}, default "chebyshev"
        Distance between states.
    theiler : int, default 0
        Ignore pairs at most this many samples apart, which are close only
        because little time has passed.

    References
    ----------
    Romano, M. C., Thiel, M., Kurths, J., & von Bloh, W. (2004). Multivariate
    recurrence plots. *Physics Letters A*, 330(3-4), 214-223.
    https://doi.org/10.1016/j.physleta.2004.07.066
    """
    metrics = {
        "chebyshev": "chebyshev",
        "euclidean": "euclidean",
        "manhattan": "cityblock",
    }
    if metric not in metrics:
        raise ValueError(f"metric must be one of {sorted(metrics)}, got {metric!r}")
    if not 0.0 < recurrence_rate < 1.0:
        raise ValueError(f"recurrence_rate must lie in (0, 1), got {recurrence_rate}")
    if theiler < 0:
        raise ValueError(f"theiler must be at least 0, got {theiler}")
    data, _ = _finite_channels(x, minimum=2)
    count = data.shape[1]
    dimensions = _per_channel(dimension, count, "dimension")
    delays = _per_channel(delay, count, "delay")
    spaces = [
        embed(column, m, tau)
        for column, m, tau in zip(data.T, dimensions, delays, strict=True)
    ]
    n = min(map(len, spaces))
    if n > MAX_STATES:
        raise ValueError(
            f"{n} states would need every pairwise distance in memory; "
            f"downsample or window the series to at most {MAX_STATES}"
        )
    if n <= theiler + 1:
        raise ValueError(f"theiler={theiler} excludes every pair of {n} states")

    # Condensed form throughout: one entry per pair i < j, row by row.
    lags = np.concatenate([np.arange(1, n - i) for i in range(n)])
    eligible = lags > theiler
    n_pairs = int(eligible.sum())
    rank = max(1, round(recurrence_rate * n_pairs)) - 1

    joint = eligible.copy()
    thresholds, rates = np.empty(count), np.empty(count)
    for c, points in enumerate(spaces):
        distance = pdist(points[:n], metrics[metric])
        thresholds[c] = np.partition(distance[eligible], rank)[rank]
        recurs = distance <= thresholds[c]
        rates[c] = np.count_nonzero(recurs & eligible) / n_pairs
        joint &= recurs

    pairs = triu(csr_matrix(squareform(joint)), k=1).tocoo()
    edges = np.column_stack([pairs.row, pairs.col]).astype(np.int64)
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    return JointRecurrence(
        ArrayGraph(edges, n), thresholds, rates, len(edges) / n_pairs
    )


def cross_visibility(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    limit: int | None = None,
    normalize: bool = True,
) -> ArrayGraph:
    """
    Cross-visibility graph of ``x`` seen through ``y``.

    Nodes are the samples of ``x``. Samples ``i < j`` are connected when ``y``,
    shifted to begin at ``x[i]``, stays on one side of the straight line from
    ``x[i]`` to ``x[j]`` throughout. When the two move together ``y`` obstructs
    ``x`` much as ``x`` obstructs itself.

    ``cross_visibility(x, y)`` and ``cross_visibility(y, x)`` are different
    graphs. The method reads their difference as the direction of coupling.

    Parameters
    ----------
    x, y : array (n,)
        Series sampled at the same times, without missing values.
    limit : int, optional
        Longest span of an edge, in samples. Time is O(n · limit).
    normalize : bool, default True
        Standardize both series, as the method requires for stationary data.
        Pass False when they already share a scale.

    References
    ----------
    Mehraban, S., Shirazi, A. H., Zamani, M., & Jafari, G. R. (2013). Coupling
    between time series: a network view. *EPL*, 103(5), 50011.
    https://doi.org/10.1209/0295-5075/103/50011
    """
    import ts2net_rs

    pair = []
    for name, series in (("x", x), ("y", y)):
        values = np.asarray(series, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {values.shape}")
        if normalize:
            spread = values.std()
            if not spread > 0:
                raise ValueError(f"{name} is constant or not finite; cannot normalize")
            values = (values - values.mean()) / spread
        pair.append(values)
    edges = ts2net_rs.cross_visibility_edges(pair[0], pair[1], horizon(limit))
    return ArrayGraph(edges, len(pair[0]))
