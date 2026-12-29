"""The FCI algorithm, for independent samples when common causes may be hidden."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import networkx as nx

from .pc import Independence, SepSets, _check, _learn_skeleton, _tester, _unshielded

TAIL = "tail"
ARROW = "arrow"
CIRCLE = "circle"

_LEFT = {TAIL: "-", ARROW: "<", CIRCLE: "o"}
_RIGHT = {TAIL: "-", ARROW: ">", CIRCLE: "o"}


@dataclass
class FCIResult:
    """
    Outcome of :func:`fci_algorithm`.

    Attributes
    ----------
    pag : networkx.DiGraph
        One edge per link, in arbitrary direction. Its attributes ``mark_u`` and
        ``mark_v`` are the marks at its first and second node.

        An ``"arrow"`` at a node says the node is not a cause of the other, a
        ``"tail"`` that it is, a ``"circle"`` that the data do not tell. Arrows
        at both ends mean a hidden common cause. ``edge_label`` draws the marks,
        such as ``"o->"``.
    skeleton : networkx.Graph
    separating_sets : dict
    """

    pag: nx.DiGraph
    skeleton: nx.Graph
    separating_sets: SepSets
    variable_names: list[str]
    alpha: float
    n_obs: int

    def mark(self, u: int, v: int) -> str:
        """The mark at ``v`` on the link between ``u`` and ``v``."""
        if self.pag.has_edge(u, v):
            return self.pag[u][v]["mark_v"]
        return self.pag[v][u]["mark_u"]

    def describe(self) -> list[str]:
        """The links as text, such as ``"a o-> b"``."""
        names = self.variable_names
        return [
            f"{names[u]} {label} {names[v]}"
            for u, v, label in self.pag.edges(data="edge_label")
        ]


class _Marks:
    """``at[u, v]`` is the mark at ``v`` on the link between ``u`` and ``v``."""

    def __init__(self, graph: nx.Graph, separators: SepSets) -> None:
        self.graph = graph
        self.separators = separators
        self.at = {end: CIRCLE for u, v in graph.edges for end in ((u, v), (v, u))}
        for a, b, c in _unshielded(graph):
            if b not in separators.get(frozenset((a, c)), frozenset()):
                self.at[a, b] = self.at[c, b] = ARROW

    def into(self, u: int, v: int) -> bool:
        return self.at.get((u, v)) == ARROW

    def causes(self, u: int, v: int) -> bool:
        return self.at.get((u, v)) == ARROW and self.at[v, u] == TAIL

    def could_cause(self, u: int, v: int) -> bool:
        return (
            self.graph.has_edge(u, v)
            and self.at[u, v] != TAIL
            and self.at[v, u] != ARROW
        )

    def possible_d_sep(self, x: int) -> set[int]:
        """Nodes reached from ``x`` through colliders or triangles only."""
        found: set[int] = set()
        seen = {(x, n) for n in self.graph[x]}
        queue = deque(seen)
        while queue:
            a, b = queue.popleft()
            found.add(b)
            for c in self.graph[b]:
                if c in (a, x) or (b, c) in seen:
                    continue
                collider = self.into(a, b) and self.into(c, b)
                if collider or self.graph.has_edge(a, c):
                    seen.add((b, c))
                    queue.append((b, c))
        return found - {x}

    def _uncovered_paths(self, a: int, c: int) -> Iterator[list[int]]:
        """Paths ``a ... c`` that could run from cause to effect, unshielded."""
        stack = [[a, n] for n in sorted(self.graph[a]) if self.could_cause(a, n)]
        while stack:
            path = stack.pop()
            if path[-1] == c:
                yield path
                continue
            for n in sorted(self.graph[path[-1]]):
                if (
                    n not in path
                    and self.could_cause(path[-1], n)
                    and not self.graph.has_edge(path[-2], n)
                ):
                    stack.append([*path, n])

    def _discriminated(self, b: int, c: int) -> tuple[int, int] | None:
        """
        ``(d, a)`` if a discriminating path ``d ... a, b, c`` for ``b`` exists.

        Every node between ``d`` and ``b`` is a collider on the path and a cause
        of ``c``, and ``d`` is not linked to ``c``.
        """
        starts = [
            a for a in self.graph[b] if a != c and self.into(b, a) and self.causes(a, c)
        ]
        for first in sorted(starts):
            queue = deque([(first, frozenset((b, c, first)))])
            while queue:
                node, used = queue.popleft()
                for d in sorted(self.graph[node]):
                    if d in used or not self.into(d, node):
                        continue
                    if not self.graph.has_edge(d, c):
                        return d, first
                    if self.causes(d, c) and self.into(node, d):
                        queue.append((d, used | {d}))
        return None

    def _set(self, u: int, v: int, mark: str) -> bool:
        """Replace a circle. Marks already made stay."""
        if self.at[u, v] != CIRCLE:
            return False
        self.at[u, v] = mark
        return True

    def propagate(self) -> None:
        """Rules R1 to R4 and R8 to R10 of Zhang (2008), until nothing changes."""
        changed = True
        while changed:
            changed = False
            for b, c in sorted(self.at):
                near_c = self.graph[c]
                if self.at[c, b] == CIRCLE and any(
                    a != c and self.into(a, b) and a not in near_c
                    for a in self.graph[b]
                ):  # R1
                    changed |= self._set(c, b, TAIL)
                    changed |= self._set(b, c, ARROW)
                if self.at[b, c] == CIRCLE:
                    if any(
                        (self.causes(b, a) and self.into(a, c))
                        or (self.into(b, a) and self.causes(a, c))
                        for a in set(self.graph[b]) & set(near_c)
                    ):  # R2
                        changed |= self._set(b, c, ARROW)
                    elif any(
                        self.into(a, c)
                        and self.into(d, c)
                        and self.at[a, b] == CIRCLE
                        and self.at[d, b] == CIRCLE
                        and not self.graph.has_edge(a, d)
                        for a, d in combinations(
                            sorted(set(self.graph[b]) & set(near_c)), 2
                        )
                    ):  # R3
                        changed |= self._set(b, c, ARROW)
                if self.at[c, b] == CIRCLE:
                    found = self._discriminated(b, c)
                    if found is not None:  # R4
                        d, a = found
                        if b in self.separators.get(frozenset((d, c)), frozenset()):
                            changed |= self._set(c, b, TAIL)
                            changed |= self._set(b, c, ARROW)
                        else:
                            changed |= self._set(c, b, ARROW)
                            changed |= self._set(b, c, ARROW)
            if not changed:
                changed = self._tails()

    def _tails(self) -> bool:
        changed = False
        for a, c in sorted(self.at):
            if not (self.into(a, c) and self.at[c, a] == CIRCLE):
                continue
            if any(
                self.at[b, a] == TAIL and self.at[a, b] != TAIL and self.causes(b, c)
                for b in set(self.graph[a]) & set(self.graph[c])
            ):  # R8
                changed |= self._set(c, a, TAIL)
                continue
            if any(
                len(path) > 3 and not self.graph.has_edge(path[1], c)
                for path in self._uncovered_paths(a, c)
            ):  # R9
                changed |= self._set(c, a, TAIL)
                continue
            parents = [b for b in sorted(self.graph[c]) if self.causes(b, c)]
            if len(parents) < 2:
                continue
            first = {
                b: {path[1] for path in self._uncovered_paths(a, b)} for b in parents
            }
            if any(
                m != w and not self.graph.has_edge(m, w)
                for b, d in combinations(parents, 2)
                for m in first[b]
                for w in first[d]
            ):  # R10
                changed |= self._set(c, a, TAIL)
        return changed


def _fci(
    n_vars: int, independent: Independence, largest: int
) -> tuple[nx.Graph, SepSets, _Marks]:
    graph, separators = _learn_skeleton(n_vars, independent, largest)
    # With hidden causes, two variables may be separated only by some that are
    # not next to either.
    marks = _Marks(graph, separators)
    reach = {v: marks.possible_d_sep(v) for v in graph}
    for x, y in sorted(graph.edges):
        tried = set()
        for side in (reach[x] - {y}, reach[y] - {x}):
            for size in range(1, min(len(side), largest) + 1):
                for cond in combinations(sorted(side), size):
                    if cond in tried or not graph.has_edge(x, y):
                        continue
                    tried.add(cond)
                    if independent(x, y, cond):
                        graph.remove_edge(x, y)
                        separators[frozenset((x, y))] = frozenset(cond)
    marks = _Marks(graph, separators)
    marks.propagate()
    return graph, separators, marks


def fci_algorithm(
    data: Any,
    alpha: float = 0.05,
    variable_names: Sequence[str] | None = None,
    max_conditioning_set: int | None = None,
) -> FCIResult:
    """
    Causal structure when common causes may be hidden (Spirtes et al. 2000).

    Parameters
    ----------
    data : array (n_samples, n_variables)
        Independent rows, not a time series.
    alpha : float, default 0.05
        Level of each independence test.
    variable_names : list of str, optional
    max_conditioning_set : int, optional
        Largest number of variables to condition on. No limit by default, which
        is slow beyond about ten densely linked variables.

    Notes
    -----
    Makes the assumptions of :func:`pc_algorithm` except that common causes may
    be missing. Samples must not have been selected by a variable that others
    influence. Rules for that case (R5 to R7) are left out.

    References
    ----------
    Spirtes, P., Glymour, C., & Scheines, R. (2000). *Causation, Prediction, and
    Search* (2nd ed.). MIT Press.

    Zhang, J. (2008). *Artificial Intelligence*, 172, 1873-1896.
    https://doi.org/10.1016/j.artint.2008.08.001
    """
    data, names = _check(data, variable_names)
    n_vars = data.shape[1]
    largest = n_vars - 2 if max_conditioning_set is None else max_conditioning_set
    skeleton, separators, marks = _fci(n_vars, _tester(data, alpha), largest)
    pag = nx.DiGraph()
    pag.add_nodes_from((i, {"name": name}) for i, name in enumerate(names))
    nx.set_node_attributes(skeleton, dict(enumerate(names)), "name")
    for u, v in sorted(skeleton.edges):
        at_u, at_v = marks.at[v, u], marks.at[u, v]
        label = f"{_LEFT[at_u]}-{_RIGHT[at_v]}"
        pag.add_edge(u, v, mark_u=at_u, mark_v=at_v, edge_label=label)
    return FCIResult(pag, skeleton, separators, names, alpha, len(data))
