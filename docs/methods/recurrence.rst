Recurrence networks and RQA
===========================

**Primary reference:** Marwan et al. (2007) *Phys. Rep.* **438**, 237–379.

A recurrence network treats each reconstructed state as a node. Two nodes are
linked when the distance between them is small. Recurrence quantification
analysis (RQA) summarises the same recurrence matrix with rates such as RR,
DET and LAM.

Build a network
---------------

.. code-block:: python

   from ts2net import RecurrenceNetwork

   rn = RecurrenceNetwork(m=3, tau=1, rule="knn", k=5)
   rn.build(x)
   print(rn.n_nodes, rn.n_edges)

``m`` is the embedding dimension and ``tau`` the delay. The default ``m=None``
leaves the series as a one-dimensional sequence of values. With ``m > 1`` the
network has ``n - (m - 1) * tau`` nodes, and node ``i`` is the state that
starts at sample ``i``.

``rule="knn"`` links each node to ``k`` neighbours. ``rule="epsilon"`` links
pairs closer than ``epsilon``. ``metric`` defaults to Euclidean distance.

For a long series, use k-NN. Exact all-pairs distances need memory quadratic
in the number of nodes.

RQA
---

.. code-block:: python

   from ts2net.graphs import recurrence_quantification

   rqa = recurrence_quantification(x, m=3, tau=1)
   print(rqa["rqa"])

``recurrence_quantification`` builds the recurrence network and returns the
RQA metrics. ``recurrence_matrix`` returns the matrix itself, which
``plot_recurrence_matrix`` can draw.

Assumptions
-----------

- Embedding dimension and delay change the topology. Choose them from the
  series, not from a smoke-test default, when the claim depends on the
  embedding.
- A larger ``epsilon`` gives a denser graph.
- Periodic signals give high determinism DET.

In 0.10, ``RecurrenceNetwork(m=..., tau=...)`` began to embed the series. It
ignored both parameters before. Recompute stored networks that passed ``m``
or ``tau``.

API
---

- :class:`ts2net.api.RecurrenceNetwork`
- :func:`ts2net.graphs.recurrence.recurrence_quantification`
- :func:`ts2net.graphs.recurrence.recurrence_matrix`
- :func:`ts2net.stats.threshold_sensitivity.threshold_sensitivity_sweep`
