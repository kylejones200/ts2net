"""
Human-readable causal analysis summaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from numpy.typing import NDArray


@dataclass
class CausalEdgeResult:
    """
    One tested link.

    ``weight`` is in bits per sample. ``p_adjusted`` accounts for the number of
    links tested and decides ``significant``. ``adjusted`` says whether the other
    series were held fixed.
    """

    source: int
    target: int
    source_name: str
    target_name: str
    weight: float
    p_value: float | None = None
    best_lag: int | None = None
    significant: bool = True
    adjusted: bool = False
    p_adjusted: float | None = None


@dataclass
class CausalAnalysisResult:
    """
    Outcome of :func:`run_causal_analysis`.

    ``graph`` holds the significant links, ``edges`` every link tested, and
    ``matrix[i, j]`` the adjusted p-value of the link from ``i`` to ``j``.
    """

    graph: nx.DiGraph
    edges: list[CausalEdgeResult]
    matrix: NDArray[np.float64]
    metrics: dict[str, object]
    method: str
    alpha: float = 0.05
    correction: str | None = None
    adjusted: bool = False
    series_names: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Plain-text causal report."""
        return format_causal_report(self)

    def to_markdown(self) -> str:
        """Markdown causal report."""
        return format_causal_report(self, markdown=True)

    def significant_edges(self) -> list[CausalEdgeResult]:
        """Edges passing the significance threshold."""
        return [e for e in self.edges if e.significant]


def format_causal_report(
    result: CausalAnalysisResult,
    markdown: bool = False,
) -> str:
    """
    Generate a causal explanation report.

    Parameters
    ----------
    result : CausalAnalysisResult
        Output from ``run_causal_analysis``.
    markdown : bool, default False
        Use markdown headings when True.

    Returns
    -------
    str
        Formatted report text.
    """
    lines: list[str] = []
    h = "## " if markdown else ""
    bullet = "- "

    lines.append(f"{h}Directed dependence ({result.method})")
    lines.append(
        f"Nodes: {result.metrics.get('n_nodes', result.graph.number_of_nodes())}, "
        f"edges: {len(result.significant_edges())} significant "
        f"(alpha={result.alpha}, correction={result.correction})"
    )
    lines.append(
        "Each link holds given the past of all other series."
        if result.adjusted
        else "Series were compared two at a time, so a shared driver can appear "
        "as a link."
        if result.graph.number_of_nodes() > 2
        else "A driver outside these two series can appear as a link."
    )
    lines.append("")

    raw_emitters = result.metrics.get("top_emitters")
    raw_receivers = result.metrics.get("top_receivers")
    emitters: list[int] = (
        [int(i) for i in raw_emitters] if isinstance(raw_emitters, list) else []
    )
    receivers: list[int] = (
        [int(i) for i in raw_receivers] if isinstance(raw_receivers, list) else []
    )
    if emitters or receivers:
        lines.append(f"{h}Network roles")
        if emitters:
            names = [_node_name(result, i) for i in emitters]
            lines.append(f"{bullet}Strongest sources: {', '.join(names)}")
        if receivers:
            names = [_node_name(result, i) for i in receivers]
            lines.append(f"{bullet}Strongest targets: {', '.join(names)}")
        lines.append("")

    sig = result.significant_edges()
    if sig:
        lines.append(f"{h}Significant links")
        for edge in sorted(
            sig, key=lambda e: e.p_value if e.p_value is not None else 0.0
        ):
            lag_txt = f", lag={edge.best_lag}" if edge.best_lag is not None else ""
            p = edge.p_value if edge.p_adjusted is None else edge.p_adjusted
            p_txt = "" if p is None else ", p<0.0001" if p < 1e-4 else f", p={p:.4f}"
            lines.append(
                f"{bullet}{edge.source_name} → {edge.target_name}: "
                f"{edge.weight:.3f} bits{p_txt}{lag_txt}"
            )
    else:
        lines.append("No significant links.")

    lines.append("")
    return "\n".join(lines)


def _node_name(result: CausalAnalysisResult, idx: int) -> str:
    if result.series_names and idx < len(result.series_names):
        return result.series_names[idx]
    data = result.graph.nodes.get(idx, {})
    return str(data.get("name", f"Series_{idx}"))
