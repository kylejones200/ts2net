"""Causal analysis of a panel of series, with a report."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import networkx as nx
import numpy as np

from ._panel import adjust_p_values, as_panel, ordered_pairs
from .granger import granger_causality
from .metrics import causal_network_metrics
from .pcmci import pcmci
from .summary import CausalAnalysisResult, CausalEdgeResult
from .transfer_entropy import transfer_entropy_test


@dataclass
class CausalWorkflowSpec:
    """
    Settings of :func:`run_causal_analysis`.

    Attributes
    ----------
    method : {"pcmci", "granger", "transfer_entropy"}
        ``"pcmci"`` and ``"granger"`` see linear dependence. PCMCI keeps its
        error rate with strong autocorrelation and many series, where Granger
        tests reject too often, and finds the lag more reliably.
        ``"transfer_entropy"`` sees nonlinear dependence, but only pair by pair.
    max_lag : int
        Largest lag, in samples.
    alpha : float
        Level for reporting a link, after ``correction``.
    correction : {"fdr_bh", "holm", None}
        Adjustment for the number of links tested.
    adjust_confounders : bool, optional
        Whether a link must hold given the past of all other series. By default
        it must, except for transfer entropy, which cannot do it.
    n_permutations : int, optional
        For transfer entropy. By default enough that a single link can pass
        ``correction``, and at least 199.
    n_jobs : int
        Threads. -1 uses every core.
    series_names : list of str, optional
    seed : int
        For transfer entropy.
    """

    method: Literal["pcmci", "granger", "transfer_entropy"] = "pcmci"
    max_lag: int = 5
    alpha: float = 0.05
    correction: str | None = "fdr_bh"
    adjust_confounders: bool | None = None
    n_permutations: int | None = None
    n_jobs: int = 1
    series_names: Sequence[str] | None = None
    seed: int = 0


def run_causal_analysis(
    X: Any, spec: CausalWorkflowSpec | None = None, **settings: Any
) -> CausalAnalysisResult:
    """
    Test every ordered pair of series and report the links that hold.

    Parameters
    ----------
    X : array (n_series, n_points) or list of arrays
        Stationary series on a common clock. Difference or detrend first if
        they wander.
    spec : CausalWorkflowSpec, optional
    **settings
        Fields of :class:`CausalWorkflowSpec`, which take precedence over
        ``spec``.

    Returns
    -------
    CausalAnalysisResult

    Notes
    -----
    A link means that the past of one series improves the prediction of another
    given what else was included. It is causal only if every common cause is in
    the panel. ``weight`` is that improvement in bits per sample for every
    method, on the assumption of Gaussian data for the two linear ones.

    Examples
    --------
    >>> import numpy as np
    >>> from ts2net.causal import run_causal_analysis
    >>> rng = np.random.default_rng(0)
    >>> a = rng.standard_normal(500)
    >>> b = np.r_[0, 0.6 * a[:-1]] + rng.standard_normal(500)
    >>> found = run_causal_analysis([a, b], series_names=["a", "b"])
    >>> [(e.source_name, e.target_name, e.best_lag) for e in found.significant_edges()]
    [('a', 'b', 1)]
    """
    spec = replace(spec or CausalWorkflowSpec(), **settings)
    panel, names = as_panel(X, spec.series_names)
    n_series = len(panel)
    adjust = spec.adjust_confounders
    if adjust is None:
        adjust = spec.method != "transfer_entropy" and n_series > 2

    if spec.method == "granger":

        def test(i: int, j: int) -> tuple[float, float, int]:
            rest = [panel[k] for k in range(n_series) if k not in (i, j)]
            out = granger_causality(
                panel[i], panel[j], spec.max_lag, controls=rest if adjust else ()
            )
            return out["p_value"], out["bits"], int(out["best_lag"])

    elif spec.method == "transfer_entropy":
        if adjust:
            raise ValueError(
                "transfer entropy cannot adjust for the rest of a panel. Use "
                "method='pcmci', or transfer_entropy_test with one or two controls"
            )
        n_tests = n_series * (n_series - 1) if spec.correction else 1
        draws = spec.n_permutations or max(199, int(np.ceil(2 * n_tests / spec.alpha)))

        def test(i: int, j: int) -> tuple[float, float, int]:
            out = transfer_entropy_test(
                panel[i],
                panel[j],
                range(1, spec.max_lag + 1),
                n_permutations=draws,
                seed=spec.seed,
            )
            return out["p_value"], out["te"], int(out["best_lag"])

    elif spec.method == "pcmci":
        if not adjust and n_series > 2:
            raise ValueError("method='pcmci' always adjusts for the other series")
        found = pcmci(panel, spec.max_lag, spec.alpha, correction=None)

        def test(i: int, j: int) -> tuple[float, float, int]:
            # Bonferroni over the lags of this pair.
            lag = int(np.argmin(found.p_value[i, j]))
            p = min(1.0, float(found.p_value[i, j, lag]) * spec.max_lag)
            r2 = min(float(found.partial_correlation[i, j, lag]) ** 2, 1 - 1e-15)
            return p, float(-0.5 * np.log2(1 - r2)), lag + 1

    else:
        raise ValueError(
            "method must be 'granger', 'pcmci' or 'transfer_entropy', "
            f"got {spec.method!r}"
        )

    results = ordered_pairs(n_series, test, spec.n_jobs)
    adjusted = adjust_p_values(
        np.array([p for p, _, _ in results.values()]), spec.correction
    )
    graph = nx.DiGraph()
    graph.add_nodes_from((i, {"name": name}) for i, name in enumerate(names))
    matrix = np.ones((n_series, n_series))
    edges = []
    for ((i, j), (p, bits, lag)), q in zip(results.items(), adjusted, strict=True):
        matrix[i, j] = q
        real = bool(q <= spec.alpha)
        edges.append(
            CausalEdgeResult(
                source=i,
                target=j,
                source_name=names[i],
                target_name=names[j],
                weight=bits,
                p_value=p,
                p_adjusted=float(q),
                best_lag=lag,
                significant=real,
                adjusted=bool(adjust),
            )
        )
        if real:
            graph.add_edge(i, j, weight=bits, p_value=p, p_adjusted=float(q), lag=lag)

    metrics: dict[str, object] = dict(causal_network_metrics(graph))
    return CausalAnalysisResult(
        graph=graph,
        edges=edges,
        matrix=matrix,
        metrics=metrics,
        method=spec.method,
        alpha=spec.alpha,
        correction=spec.correction,
        adjusted=bool(adjust),
        series_names=names,
    )
