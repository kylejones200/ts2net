"""PC and FCI against exact answers, PCMCI and the panel workflow on known systems."""

from __future__ import annotations

from collections import Counter
from itertools import chain, combinations, product

import networkx as nx
import numpy as np
import pytest

from ts2net.causal import (
    causal_network_metrics,
    fci_algorithm,
    partial_correlation_ci_test,
    pc_algorithm,
    pcmci,
    run_causal_analysis,
)
from ts2net.causal._panel import adjust_p_values
from ts2net.causal.fci import ARROW, CIRCLE, TAIL, _fci
from ts2net.causal.pc import _learn_skeleton, _orient


def random_dag(rng, n, density):
    order = rng.permutation(n).tolist()
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(
        (order[i], order[j])
        for i, j in combinations(range(n), 2)
        if rng.random() < density
    )
    return graph


def oracle(graph, observed):
    """Perfect independence test for the observed variables of a known graph."""

    def independent(x, y, cond):
        given = {observed[c] for c in cond}
        return nx.is_d_separator(graph, {observed[x]}, {observed[y]}, given)

    return independent


def colliders(graph):
    return {
        (*sorted((a, c)), b)
        for b in graph
        for a, c in combinations(graph.predecessors(b), 2)
        if not (graph.has_edge(a, c) or graph.has_edge(c, a))
    }


def equivalence_class(graph):
    """Directions shared by all graphs with the same independences, by listing them."""
    edges, wanted = list(graph.edges), colliders(graph)
    seen, members = Counter(), 0
    for flips in product((False, True), repeat=len(edges)):
        other = nx.DiGraph()
        other.add_nodes_from(graph)
        other.add_edges_from(
            e[::-1] if flip else e for e, flip in zip(edges, flips, strict=True)
        )
        if nx.is_directed_acyclic_graph(other) and colliders(other) == wanted:
            members += 1
            seen.update(list(other.edges))
    return {e for e, k in seen.items() if k == members}


class TestPC:
    @pytest.mark.parametrize("seed", range(60))
    def test_exact_with_perfect_tests(self, seed):
        rng = np.random.default_rng(seed)
        graph = random_dag(rng, int(rng.integers(3, 7)), rng.uniform(0.2, 0.6))
        n = len(graph)
        links, separators = _learn_skeleton(n, oracle(graph, range(n)), n - 2)
        found = _orient(links, separators)
        directed = {
            (u, v) for u, v, k in found.edges(data="edge_type") if k == "directed"
        }
        assert {frozenset(e) for e in links.edges} == {
            frozenset(e) for e in graph.edges
        }
        assert directed == equivalence_class(graph)

    def test_chain_has_no_shortcut(self):
        rng = np.random.default_rng(0)
        shortcut = 0
        for _ in range(100):
            a = rng.standard_normal(500)
            b = 0.8 * a + rng.standard_normal(500)
            c = 0.8 * b + rng.standard_normal(500)
            found = pc_algorithm(np.column_stack([a, b, c]), alpha=0.01)
            assert found.skeleton.has_edge(0, 1)
            assert found.skeleton.has_edge(1, 2)
            shortcut += found.skeleton.has_edge(0, 2)
            assert not found.directed_edges() or shortcut
        assert shortcut <= 5

    def test_does_not_depend_on_the_order_of_variables(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((300, 6)) @ (
            np.eye(6) + np.triu(np.ones((6, 6)), 1) / 3
        )
        order = rng.permutation(6)
        base, moved = pc_algorithm(x), pc_algorithm(x[:, order])
        assert {frozenset(e) for e in base.skeleton.edges} == {
            frozenset(order[list(e)].tolist()) for e in moved.skeleton.edges
        }

    @pytest.mark.parametrize(
        "data",
        [np.ones(20), np.ones((20, 1)), np.ones((5, 3)), np.full((20, 2), np.nan)],
    )
    def test_rejects(self, data):
        with pytest.raises(ValueError):
            pc_algorithm(data)


class TestFCI:
    @pytest.mark.parametrize("seed", range(60))
    def test_every_mark_is_true_with_perfect_tests(self, seed):
        rng = np.random.default_rng(1000 + seed)
        n = int(rng.integers(5, 9))
        graph = random_dag(rng, n, rng.uniform(0.25, 0.6))
        hidden = set(rng.permutation(n)[: rng.integers(1, 3)].tolist())
        seen = [v for v in range(n) if v not in hidden]
        test = oracle(graph, seen)
        links, _, marks = _fci(len(seen), test, len(seen) - 2)
        for x, y in combinations(range(len(seen)), 2):
            rest = [z for z in range(len(seen)) if z not in (x, y)]
            sets = chain.from_iterable(
                combinations(rest, k) for k in range(len(rest) + 1)
            )
            assert links.has_edge(x, y) != any(test(x, y, s) for s in sets)
        for (u, v), mark in marks.at.items():
            causes = seen[v] in nx.ancestors(graph, seen[u])
            assert not (mark == ARROW and causes)
            assert not (mark == TAIL and not causes)

    def test_finds_a_hidden_common_cause(self):
        # a -> b <- hidden -> c <- d
        rng = np.random.default_rng(2)
        a, hidden, d = rng.standard_normal((3, 3000))
        b = a + hidden + 0.5 * rng.standard_normal(3000)
        c = d + hidden + 0.5 * rng.standard_normal(3000)
        found = fci_algorithm(np.column_stack([a, b, c, d]), 0.001, list("abcd"))
        assert found.describe() == ["a o-> b", "b <-> c", "c <-o d"]
        assert found.mark(1, 0) == CIRCLE
        assert found.mark(0, 1) == found.mark(2, 1) == ARROW


class TestPartialCorrelation:
    def test_p_values_are_uniform_under_independence(self):
        rng = np.random.default_rng(3)
        p = []
        for _ in range(2000):
            z = rng.standard_normal((15, 2))
            x = z @ [1, 1] + rng.standard_normal(15)
            y = z @ [1, -1] + rng.standard_normal(15)
            data = np.column_stack([x, y, z])
            p.append(partial_correlation_ci_test(data, 0, 1, (2, 3))[1])
        counts = np.histogram(p, bins=10, range=(0, 1))[0]
        assert ((counts - 200) ** 2 / 200).sum() < 27.9  # chi-square, p = 0.001

    def test_nothing_left_to_correlate(self):
        x = np.random.default_rng(4).standard_normal(50)
        data = np.column_stack([x, 2 * x, x, np.ones(50)])
        assert partial_correlation_ci_test(data, 0, 1, (2,)) == (True, 1.0, 0.0)
        assert partial_correlation_ci_test(data, 0, 3) == (True, 1.0, 0.0)
        assert partial_correlation_ci_test(data, 0, 1)[1] < 1e-100


def chain_of_three(rng, n):
    s = rng.standard_normal((3, n))
    for t in range(2, n):
        s[:, t] += 0.8 * s[:, t - 1]
        s[1, t] += 0.4 * s[0, t - 1]
        s[2, t] += 0.4 * s[1, t - 2]
    return s


class TestPCMCI:
    def test_finds_links_and_lags(self):
        found = pcmci(
            chain_of_three(np.random.default_rng(5), 1000),
            alpha=0.01,
            series_names="abc",
        )
        assert found.links() == [(0, 1, 1), (1, 2, 2)]
        graph = found.to_networkx()
        assert graph[1][2]["lag"] == 2
        assert graph.nodes[2]["name"] == "c"

    def test_does_not_depend_on_the_order_of_series(self):
        x = chain_of_three(np.random.default_rng(6), 400)
        order = [2, 0, 1]
        a, b = pcmci(x).p_value, pcmci(x[order]).p_value
        np.testing.assert_allclose(b, a[np.ix_(order, order)], rtol=1e-6)

    def test_error_rate_with_strong_autocorrelation(self):
        rng = np.random.default_rng(7)
        between = ~np.eye(4, dtype=bool)
        hits = []
        for _ in range(100):
            x = rng.standard_normal((4, 500))
            for t in range(1, 500):
                x[:, t] += 0.95 * x[:, t - 1]
            hits.append((pcmci(x, max_lag=2).p_value[between] <= 0.05).mean())
        assert 0.03 < np.mean(hits) < 0.07

    def test_matches_tigramite(self):
        pytest.importorskip("tigramite")
        from tigramite import data_processing
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI

        x = chain_of_three(np.random.default_rng(8), 300)
        ours = pcmci(x, max_lag=3)
        theirs = PCMCI(
            data_processing.DataFrame(x.T), ParCorr(), verbosity=0
        ).run_pcmci(tau_min=1, tau_max=3, pc_alpha=0.2)
        np.testing.assert_allclose(
            ours.p_value, theirs["p_matrix"][..., 1:], atol=1e-10
        )


class TestAdjustment:
    def test_known_values(self):
        p = [0.01, 0.04, 0.03, 0.5]
        np.testing.assert_allclose(adjust_p_values(p, "holm"), [0.04, 0.09, 0.09, 0.5])
        np.testing.assert_allclose(
            adjust_p_values(p, "fdr_bh"), [0.04, 0.16 / 3, 0.16 / 3, 0.5]
        )
        np.testing.assert_allclose(adjust_p_values(p, None), p)
        with pytest.raises(ValueError, match="correction"):
            adjust_p_values(p, "none")


class TestWorkflow:
    def shared_driver(self, seed, n=600):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(n)
        a = np.r_[0, z[:-1]] + 0.3 * rng.standard_normal(n)
        b = np.r_[0, 0, z[:-2]] + 0.3 * rng.standard_normal(n)
        return [a, b, z]

    @pytest.mark.parametrize("method", ["pcmci", "granger"])
    def test_a_shared_driver_is_not_a_link(self, method):
        false = 0
        for seed in range(30):
            out = run_causal_analysis(self.shared_driver(seed), method=method)
            links = {(e.source, e.target): e.best_lag for e in out.significant_edges()}
            assert links[2, 0] == 1
            assert links[2, 1] == 2
            false += (0, 1) in links
        assert false <= 6

    def test_pairwise_analysis_says_so(self):
        out = run_causal_analysis(
            self.shared_driver(0), method="granger", adjust_confounders=False
        )
        assert out.graph.has_edge(0, 1)
        assert "two at a time" in out.summary()

    def test_independent_series_give_few_links(self):
        rng = np.random.default_rng(9)
        some = sum(
            bool(run_causal_analysis(rng.standard_normal((6, 300))).significant_edges())
            for _ in range(60)
        )
        assert some <= 9

    def test_transfer_entropy_sees_what_linear_methods_miss(self):
        rng = np.random.default_rng(10)
        x = rng.standard_normal(500)
        y = np.r_[0, 0.7 * x[:-1] ** 2] + rng.standard_normal(500)
        linear = run_causal_analysis([x, y], max_lag=2).edges
        assert max(e.weight for e in linear) < 0.05
        found = run_causal_analysis(
            [x, y], method="transfer_entropy", max_lag=2, n_jobs=2
        ).significant_edges()
        assert [(e.source, e.target, e.best_lag) for e in found] == [(0, 1, 1)]
        assert found[0].weight > 0.2

    def test_the_result_is_consistent(self):
        out = run_causal_analysis(self.shared_driver(1), series_names=list("abz"))
        assert len(out.edges) == 6
        for e in out.edges:
            assert out.matrix[e.source, e.target] == e.p_adjusted >= e.p_value
            assert out.graph.has_edge(e.source, e.target) == e.significant
        assert "z → a" in out.summary()
        assert out.to_markdown().startswith("## ")

    def test_metrics_count_path_length_in_links(self):
        graph = nx.DiGraph()
        graph.add_weighted_edges_from([(0, 1, 5.0), (1, 0, 5.0)])
        assert causal_network_metrics(graph)["avg_path_length"] == 1.0

    @pytest.mark.parametrize(
        "series,settings,error",
        [
            ([np.ones(100)], {}, ValueError),
            ([np.ones(100), np.ones(99)], {}, ValueError),
            ([np.ones(100), np.full(100, np.nan)], {}, ValueError),
            (np.random.default_rng(0).random((2, 100)), {"method": "x"}, ValueError),
            (np.random.default_rng(0).random((2, 100)), {"lag_search": 1}, TypeError),
            (
                np.random.default_rng(0).random((3, 100)),
                {"method": "transfer_entropy", "adjust_confounders": True},
                ValueError,
            ),
        ],
    )
    def test_rejects(self, series, settings, error):
        with pytest.raises(error):
            run_causal_analysis(series, **settings)
