"""Lagged causal links between many series, by the PCMCI method."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from ._panel import adjust_p_values, as_panel
from .ci_tests import partial_correlation

Link = tuple[int, int]


@dataclass
class PCMCIResult:
    """
    Outcome of :func:`pcmci`.

    Attributes
    ----------
    p_value, p_adjusted, partial_correlation : array (n_series, n_series, max_lag)
        Entry ``[i, j, l - 1]`` is the link from series ``i`` at ``t - l`` to
        series ``j`` at ``t``. ``p_adjusted`` accounts for all links between
        different series. Links of a series with its own past are left as they are.
    parents : list
        For each series, the ``(series, lag)`` pairs used as conditions.
    """

    p_value: NDArray[np.float64]
    p_adjusted: NDArray[np.float64]
    partial_correlation: NDArray[np.float64]
    parents: list[list[Link]]
    series_names: list[str]
    alpha: float

    def links(self) -> list[tuple[int, int, int]]:
        """Significant links between different series as ``(cause, effect, lag)``."""
        return [
            (int(i), int(j), int(lag) + 1)
            for i, j, lag in np.argwhere(self.p_adjusted <= self.alpha)
            if i != j
        ]

    def to_networkx(self) -> nx.DiGraph:
        """One edge per cause and effect, with ``lags`` and the strongest ``lag``."""
        graph = nx.DiGraph()
        graph.add_nodes_from(
            (i, {"name": name}) for i, name in enumerate(self.series_names)
        )
        for i, j, lag in self.links():
            if graph.has_edge(i, j):
                graph[i][j]["lags"].append(lag)
            else:
                graph.add_edge(i, j, lags=[lag])
        for i, j, data in graph.edges(data=True):
            r = self.partial_correlation[i, j]
            data["lag"] = max(data["lags"], key=lambda v: abs(r[v - 1]))
            data["partial_correlation"] = float(r[data["lag"] - 1])
        return graph


def pcmci(
    series: Any,
    max_lag: int = 3,
    alpha: float = 0.05,
    *,
    parent_alpha: float = 0.2,
    correction: str | None = "fdr_bh",
    series_names: Sequence[str] | None = None,
) -> PCMCIResult:
    """
    Which series drives which, and at what lag (Runge et al. 2019).

    A first pass finds likely parents of every series. The second tests each
    link given the parents of both its ends, which keeps false links rare even
    when the series are strongly autocorrelated.

    Parameters
    ----------
    series : array (n_series, n_points) or list of arrays
        Stationary series on a common clock.
    max_lag : int, default 3
    alpha : float, default 0.05
        Level for the reported links.
    parent_alpha : float, default 0.2
        Level of the first pass. Generous on purpose, since a missed parent does
        more harm than a spare one.
    correction : {"fdr_bh", "holm", None}
        Adjustment for the number of links tested.
    series_names : list of str, optional

    Notes
    -----
    Uses partial correlation, so it sees linear dependence only. It assumes that
    every common cause is among the series and that effects take at least one
    sample. Coupling faster than the sampling interval is not reported and can
    produce lagged links that are not there.

    References
    ----------
    Runge, J., et al. (2019). *Science Advances*, 5(11), eaau4996.
    https://doi.org/10.1126/sciadv.aau4996
    """
    panel, names = as_panel(series, series_names)
    n_series, n_points = panel.shape
    if max_lag < 1:
        raise ValueError("max_lag must be at least 1")
    n = n_points - 2 * max_lag
    if n < 20 + n_series * max_lag:
        raise ValueError(
            f"{n_points} samples are too few for {n_series} series at lag {max_lag}"
        )

    def column(link: Link) -> NDArray[np.float64]:
        row, lag = link
        return panel[row, 2 * max_lag - lag : n_points - lag]

    def test(x: Link, y: Link, cond: Sequence[Link]) -> tuple[float, float]:
        given = np.column_stack([column(c) for c in cond]) if cond else None
        return partial_correlation(column(x), column(y), given)

    parents: list[list[Link]] = []
    for j in range(n_series):
        weakest = {
            (i, lag): np.inf for i in range(n_series) for lag in range(1, max_lag + 1)
        }
        order = list(weakest)
        size, dropped = 0, order
        while order:
            if size > len(order) - 1:
                if not dropped:
                    break
                # The last sweep changed the conditions, so look once more.
                size = len(order) - 1
            dropped = []
            for link in order:
                # Condition on the strongest others found so far.
                cond = [other for other in order if other != link][:size]
                r, p = test(link, (j, 0), cond)
                weakest[link] = min(weakest[link], abs(r))
                if p > parent_alpha:
                    dropped.append(link)
            order = sorted(
                (link for link in order if link not in dropped),
                key=lambda link: -weakest[link],
            )
            size += 1
        parents.append(order)

    shape = (n_series, n_series, max_lag)
    r_values, p_values = np.zeros(shape), np.ones(shape)
    for i, j, k in np.ndindex(shape):
        lag = k + 1
        cond = [link for link in parents[j] if link != (i, lag)]
        cond += [
            (s, behind + lag)
            for s, behind in parents[i]
            if (s, behind + lag) not in cond
        ]
        r_values[i, j, k], p_values[i, j, k] = test((i, lag), (j, 0), cond)

    between = ~np.eye(n_series, dtype=bool)
    adjusted = p_values.copy()
    adjusted[between] = adjust_p_values(p_values[between].ravel(), correction).reshape(
        -1, max_lag
    )
    return PCMCIResult(p_values, adjusted, r_values, parents, names, alpha)
