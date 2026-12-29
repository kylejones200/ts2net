"""Transition network implementation for time series analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union, Tuple

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix


def ordinal_patterns(x: np.ndarray, order: int, delay: int = 1) -> np.ndarray:
    """The ordinal pattern starting at each sample, as an integer label."""
    return label_patterns(x, order, delay)[0]


def label_patterns(
    x: np.ndarray, order: int, delay: int = 1
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """
    Ordinal pattern labels, and the pattern that each label stands for.

    A pattern is the order of ``x[i], x[i + delay], ...`` over ``order``
    samples, equal values keeping their order in time. Labels number the
    patterns as they first appear.
    """
    states = len(x) - (order - 1) * delay
    if states < 1:
        return np.empty(0, dtype=np.int64), []
    windows = x[np.arange(states)[:, None] + np.arange(order) * delay]
    ranked = np.argsort(windows, axis=1, kind="stable")
    labels: dict[tuple[int, ...], int] = {}
    found = np.array(
        [labels.setdefault(tuple(row), len(labels)) for row in ranked.tolist()],
        dtype=np.int64,
    )
    return found, list(labels)


def count_transitions(
    symbols: np.ndarray, memory: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    States of ``memory`` symbols in a row, and the steps between them.

    Returns
    -------
    states : array (n_states, memory)
        Symbols of each state, in order of first appearance.
    edges : array (n_edges, 2)
        Distinct steps as pairs of row numbers of ``states``.
    counts : array (n_edges,)
        How often each step occurs.
    """
    symbols = np.asarray(symbols, dtype=np.int64)
    if len(symbols) < memory:
        none = np.empty(0, dtype=np.int64)
        return none.reshape(0, memory), none.reshape(0, 2), none
    blocks = np.lib.stride_tricks.sliding_window_view(symbols, memory)
    states, first, path = np.unique(
        blocks, axis=0, return_index=True, return_inverse=True
    )
    by_time = np.argsort(first)
    place = np.empty(len(states), dtype=np.int64)
    place[by_time] = np.arange(len(states))
    path = place[path.reshape(-1)]
    steps, counts = np.unique(path[:-1] * len(states) + path[1:], return_counts=True)
    edges = np.column_stack(np.divmod(steps, len(states)))
    return states[by_time], edges, counts


@dataclass
class TransitionNetwork:
    """A class representing a transition network.
    
    This class provides methods to create and analyze transition networks from time series data.
    
    For ordinal partition networks, set partition_mode=True and symbolizer="ordinal" to enable
    entropy rate computation and pattern motif counting.

    A node is ``memory`` symbols in a row. By default that is one ordinal pattern
    of ``order`` samples, or ``order`` bins in a row for the binned symbolizers.
    """
    
    n_bins: int = 10
    order: int = 1
    # Parameter aliases for backward compatibility
    symbolizer: str = None  # symbolization method
    bins: int = None  # alias for n_bins
    delay: int = None  # time delay
    tie_rule: str = "stable"  # how to handle ties
    partition_mode: bool = False  # Enable partition-based analysis (entropy, motifs)
    memory: int = None  # symbols per node, 1 for ordinal and order for bins if None
    
    def __post_init__(self):
        """Validate parameters after initialization."""
        # Handle parameter aliases
        if self.bins is not None:
            self.n_bins = self.bins
        if self.symbolizer is None:
            self.symbolizer = "equal_width"  # default symbolizer
            
        if self.n_bins < 2:
            raise ValueError("Number of bins must be at least 2")
        if self.order < 1:
            raise ValueError("Order must be at least 1")
        if self.delay is not None and self.delay < 1:
            raise ValueError("Delay must be at least 1")
        if self.memory is not None and self.memory < 1:
            raise ValueError("Memory must be at least 1")
        if self.tie_rule != "stable":
            raise ValueError(f"tie_rule must be 'stable', got {self.tie_rule!r}")
    
    def _digitize(self, X: np.ndarray) -> np.ndarray:
        """Convert time series to symbolic representation.
        
        Args:
            X: Input time series data
            
        Returns:
            np.ndarray: Digitized time series
        """
        # Handle 1D input
        if X.ndim == 1:
            X = X.flatten()
            
        if self.symbolizer == "ordinal":
            # Use ordinal pattern encoding
            return self._ordinal_patterns(X)
        if self.symbolizer == "equal_width":
            edges = np.linspace(X.min(), X.max(), self.n_bins + 1)[1:-1]
        elif self.symbolizer == "equal_freq":
            edges = np.quantile(X, np.linspace(0, 1, self.n_bins + 1)[1:-1])
        else:
            raise ValueError(
                f"Unknown symbolizer: {self.symbolizer}. "
                "Use 'ordinal', 'equal_width' or 'equal_freq'"
            )
        return np.digitize(X, bins=edges)
    
    def _ordinal_patterns(self, X: np.ndarray) -> np.ndarray:
        """Convert time series to ordinal patterns.
        
        Args:
            X: Input time series data (1D)
            
        Returns:
            np.ndarray: Ordinal pattern indices
        """
        return ordinal_patterns(X, self.order, 1 if self.delay is None else self.delay)
    
    def fit(self, X: np.ndarray) -> 'TransitionNetwork':
        """Fit the transition network to the data.
        
        Args:
            X: Input time series data
            
        Returns:
            self: Returns the instance itself
        """
        self.X_ = X
        self._G = None  # Cache for graph
        self._pattern_distribution = None  # Cache for pattern distribution
        return self
    
    def count(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """States, steps and step counts, see :func:`count_transitions`."""
        memory = self.memory
        if memory is None:
            memory = 1 if self.symbolizer == "ordinal" else self.order
        return count_transitions(self._digitize(self.X_), memory)

    def transform(self) -> nx.DiGraph:
        """Transform the time series into a transition network.
        
        Returns:
            nx.DiGraph: The resulting transition network as a directed NetworkX graph
        """
        if not hasattr(self, 'X_'):
            raise ValueError("Please fit the model first using .fit()")
            
        states, edges, counts = self.count()
        names = [tuple(row) for row in states.tolist()]
        G = nx.DiGraph()
        G.add_nodes_from(names)
        for (i, j), weight in zip(edges.tolist(), counts.tolist(), strict=True):
            G.add_edge(names[i], names[j], weight=weight)

        self._G = G  # Cache graph for partition mode methods
        return G
    
    def fit_transform(self, X: np.ndarray) -> Tuple[nx.DiGraph, np.ndarray]:
        """Fit the model and transform the input data.
        
        Args:
            X: Input time series data
            
        Returns:
            Tuple[nx.DiGraph, scipy.sparse.csr_matrix]: The resulting transition network 
                and sparse adjacency matrix (never dense)
        """
        from scipy import sparse as sp
        G = self.fit(X).transform()
        self._G = G  # Cache graph for partition mode methods
        # Return sparse matrix, never dense
        A = nx.adjacency_matrix(G)
        # Convert to CSR if not already
        if not isinstance(A, sp.csr_matrix):
            A = A.tocsr()
        return G, A
    
    def entropy_rate(self) -> float:
        """Compute entropy rate of the transition network.
        
        The entropy rate measures the complexity of pattern transitions.
        Higher values indicate more complex/random patterns.
        
        Returns:
            float: Entropy rate in bits
        """
        if not hasattr(self, '_G') or self._G is None:
            raise ValueError("Must call fit_transform() or transform() first")
        
        if not self.partition_mode or self.symbolizer != "ordinal":
            raise ValueError(
                "entropy_rate() requires partition_mode=True and symbolizer='ordinal'"
            )
        
        # Compute transition probabilities
        total_out_weight = {}
        for node in self._G.nodes():
            total_out_weight[node] = sum(
                data.get('weight', 1) for _, _, data in self._G.out_edges(node, data=True)
            )
        
        # Compute entropy rate: H = -sum(p_i * sum(p_ij * log2(p_ij)))
        entropy = 0.0
        for node in self._G.nodes():
            out_weight = total_out_weight.get(node, 0)
            if out_weight == 0:
                continue
            
            # Stationary probability of being at this node (proportional to in-degree weight)
            in_weight = sum(
                data.get('weight', 1) for _, _, data in self._G.in_edges(node, data=True)
            )
            total_weight = sum(
                data.get('weight', 1) for _, _, data in self._G.edges(data=True)
            )
            if total_weight == 0:
                continue
            
            pi = in_weight / total_weight if total_weight > 0 else 0
            
            # Conditional entropy from this node
            node_entropy = 0.0
            for _, target, data in self._G.out_edges(node, data=True):
                weight = data.get('weight', 1)
                p_ij = weight / out_weight if out_weight > 0 else 0
                if p_ij > 0:
                    node_entropy -= p_ij * np.log2(p_ij)
            
            entropy += pi * node_entropy
        
        return float(entropy)
    
    def pattern_distribution(self) -> dict:
        """Get frequency distribution of ordinal patterns.
        
        Returns:
            dict: Dictionary mapping pattern indices to frequencies
        """
        if not hasattr(self, 'X_'):
            raise ValueError("Must call fit() first")
        
        if not self.partition_mode or self.symbolizer != "ordinal":
            raise ValueError(
                "pattern_distribution() requires partition_mode=True and symbolizer='ordinal'"
            )
        
        if self._pattern_distribution is None:
            # Get ordinal patterns
            patterns = self._ordinal_patterns(self.X_)
            
            # Count frequencies
            unique, counts = np.unique(patterns, return_counts=True)
            total = len(patterns)
            self._pattern_distribution = {
                int(idx): float(count / total) for idx, count in zip(unique, counts)
            }
        
        return self._pattern_distribution.copy()
    
    def pattern_motifs(self, motif_type: str = '3node') -> dict:
        """Count motifs in the ordinal partition network.
        
        Args:
            motif_type: Type of motifs to count ('3node' or '4node')
            
        Returns:
            dict: Dictionary of motif counts
        """
        if not hasattr(self, '_G') or self._G is None:
            raise ValueError("Must call fit_transform() or transform() first")
        
        if not self.partition_mode or self.symbolizer != "ordinal":
            raise ValueError(
                "pattern_motifs() requires partition_mode=True and symbolizer='ordinal'"
            )
        
        # Import motif counting functions
        from ts2net.networks.motifs import directed_3node_motifs, undirected_4node_motifs
        
        if motif_type == '3node':
            # For directed graphs, use directed 3-node motifs
            return directed_3node_motifs(self._G)
        elif motif_type == '4node':
            # Convert to undirected for 4-node motifs
            G_und = self._G.to_undirected()
            return undirected_4node_motifs(G_und)
        else:
            raise ValueError(f"motif_type must be '3node' or '4node', got {motif_type}")
    
    def stats(self) -> dict:
        """Get summary statistics including partition mode metrics.
        
        Returns:
            dict: Dictionary of statistics including entropy_rate, pattern_distribution,
                  and motif_counts if partition_mode is enabled
        """
        if not hasattr(self, '_G') or self._G is None:
            raise ValueError("Must call fit_transform() or transform() first")
        
        stats = {
            'n_nodes': self._G.number_of_nodes(),
            'n_edges': self._G.number_of_edges(),
            'density': nx.density(self._G),
        }
        
        # Add partition mode statistics
        if self.partition_mode and self.symbolizer == "ordinal":
            try:
                stats['entropy_rate'] = self.entropy_rate()
                stats['pattern_distribution'] = self.pattern_distribution()
                
                # Add motif counts
                try:
                    stats['motif_counts_3node'] = self.pattern_motifs('3node')
                except Exception:
                    stats['motif_counts_3node'] = {}
                
                try:
                    stats['motif_counts_4node'] = self.pattern_motifs('4node')
                except Exception:
                    stats['motif_counts_4node'] = {}
            except Exception as e:
                # If partition mode metrics fail, still return basic stats
                stats['partition_mode_error'] = str(e)
        
        return stats
