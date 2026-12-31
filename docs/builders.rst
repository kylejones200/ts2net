Building networks
=================

Four builders turn one series into one graph. They share ``build(x)``, the
output modes, and the result methods. They do not share a definition of a node
or an edge.

Shared results
--------------

After ``build(x)`` every builder exposes:

=======================  =====================================================
Name                     Meaning
=======================  =====================================================
``n_nodes``              Number of nodes
``n_edges``              Number of edges
``edges``                Edge list, or ``None`` when ``output`` is not ``"edges"``
``degree_sequence()``    Degree of each node
``adjacency_matrix()``   Sparse CSR by default, or dense
``stats()``              Summary dictionary
``as_networkx()``        NetworkX graph
=======================  =====================================================

``output="edges"`` keeps the edge list. ``output="degrees"`` keeps only the
degree sequence. ``output="stats"`` keeps summary statistics. Use the smaller
modes on long series. ``as_networkx()`` and ``edges`` need ``output="edges"``.

Horizontal visibility
---------------------

Two samples ``i < j`` are linked when every sample between them is strictly
below both:

.. math::

   x_k < \min(x_i, x_j) \qquad \text{for all } i < k < j

The graph depends on the order of the values. An increasing transform leaves it
unchanged. Repeated values block the view.

.. code-block:: python

   from ts2net import HVG

   hvg = HVG(weighted=False, limit=None, directed=False)
   hvg.build(x)
   print(hvg.n_nodes, hvg.n_edges)
   print(hvg.stats())

``limit`` caps the time gap of an edge. ``directed=True`` points every edge
forward in time, which is what the irreversibility measures use.
``weighted=True`` stores ``abs(x[i] - x[j])``. Other weight modes are
``"time_gap"``, ``"slope"`` and ``"min_clearance"``.

On a long series without repeats the mean degree sits near 4. Repeats pull it
down. Compare with :func:`ts2net.stats.hvg_expected_edges`, not with 4 alone.
See :doc:`methods/visibility` and :doc:`testing`.

Natural visibility
------------------

Two samples are linked when the straight line between their tops stays above
every sample between them. Spacing matters. Pass the recorded times when the
readings are not evenly spaced.

.. code-block:: python

   from ts2net import NVG

   nvg = NVG(limit=500, max_edges=1_000_000)
   nvg.build(x)

``NVG().build(x, t=times)`` accepts increasing numbers or dates. Missing
readings leave a gap when times are given. Without ``limit``, a smooth series
can create a very large number of edges. Set ``limit``, and on long series set
``max_edges`` or ``max_memory_mb`` as well. Decimal readings that lie on a line,
such as 0.2, 0.3 and 0.4, block the view the same way 2, 3 and 4 do.

Recurrence networks
-------------------

Each node is a point in reconstructed phase space. Two nodes are linked when
they are close.

.. code-block:: python

   from ts2net import RecurrenceNetwork

   rn = RecurrenceNetwork(m=3, tau=1, rule="knn", k=5)
   rn.build(x)
   print(rn.n_nodes, rn.n_edges)

``m`` is the embedding dimension and ``tau`` the delay. ``m=None`` leaves the
series unembedded, which is the default. ``rule="knn"`` keeps ``k`` neighbours.
``rule="epsilon"`` or ``"radius"`` uses the distance ``epsilon``. For long
series use k-NN. Exact all-pairs work is quadratic.

``m > 1`` gives ``n - (m - 1) * tau`` nodes. Node ``i`` is the state that
begins at sample ``i``. See :doc:`methods/recurrence`.

Transition networks
-------------------

The series is turned into symbols. Each node is a state, and each edge is a
step from one state to the next. Edge weights are transition counts.

.. code-block:: python

   from ts2net import TransitionNetwork

   tn = TransitionNetwork(symbolizer="ordinal", order=3).build(x)
   print(tn.states)
   G = tn.as_networkx()
   print(G.number_of_nodes(), G.number_of_edges())

``symbolizer="ordinal"`` uses rank patterns. With ``order=3`` there are at most
six nodes, and ``(0, 1, 2)`` is a rise. ``"equal_width"`` and ``"equal_freq"``
bin the values; ``bins`` sets how many. ``memory`` above 1 makes a node a tuple
of patterns.

``as_networkx()`` uses the symbolic states as node names. See
:doc:`methods/transition`.

Compare methods on one series
-----------------------------

.. code-block:: python

   from ts2net import build_network

   for method in ["hvg", "nvg", "recurrence", "transition"]:
       kwargs = {}
       if method == "nvg":
           kwargs = {"limit": 500}
       elif method == "recurrence":
           kwargs = {"m": 3, "rule": "knn", "k": 5}
       elif method == "transition":
           kwargs = {"symbolizer": "ordinal", "order": 3}
       g = build_network(x, method, **kwargs)
       print(method, g.n_nodes, g.n_edges)
