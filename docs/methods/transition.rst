Transition networks
===================

**Primary references:** Small (2013); Bandt and Pompe (2002) for ordinal
patterns.

A transition network turns the series into symbols, then records how often one
symbol is followed by another. Nodes are states. Edges are observed steps.
Edge weights are counts.

Symbolizers
-----------

``symbolizer="ordinal"`` replaces each window of ``order`` samples by the rank
pattern of those samples. With ``order=3`` the patterns are the six orderings
of three distinct ranks. ``(0, 1, 2)`` is a rise. Ties follow ``tie_rule``.

``symbolizer="equal_width"`` and ``"equal_freq"`` bin the values into ``bins``
states. Equal frequency uses quantiles.

``memory`` above 1 makes each node a tuple of successive patterns.

API
---

.. code-block:: python

   from ts2net import TransitionNetwork

   tn = TransitionNetwork(symbolizer="ordinal", order=3).build(x)
   print(tn.states)
   print(tn.n_nodes, tn.n_edges)
   graph = tn.as_networkx()
   print(sorted(graph.nodes)[:3])

``states`` names the nodes in node order. ``as_networkx()`` uses those names.
``adjacency_matrix()`` is indexed in the same order.

Assumptions
-----------

- Ordinal networks see order. An increasing transform of the series leaves the
  patterns unchanged, unless ties appear.
- Binned networks see amplitude. Scaling the series can change the bins.
- A short series may miss some states. The node count is the number of states
  that occurred, at most ``order!`` for ordinal patterns.

In 0.10 the ordinal builder was corrected so that nodes are patterns. Earlier
versions used ``order`` twice and produced far more nodes. Pass
``memory=order`` only when you need that older node set. Results from 0.9 and
earlier should be recomputed.
