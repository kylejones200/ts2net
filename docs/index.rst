ts2net documentation
=====================

Turn a time series into a network, then ask whether that network says anything
the values and their autocorrelation do not already say.

ts2net builds horizontal and natural visibility graphs, recurrence networks and
transition networks. The heavy work runs in a bundled Rust core. It is written
for measured data: rounded readings, repeated values, uneven sampling and gaps.

.. image:: ../examples/images/energy_sight_lines.png
   :alt: Six hours of ERCOT load drawn as bars, with horizontal and natural sight lines
   :align: center

Each bar is a reading. A visibility edge joins two readings when nothing
between them blocks the line of sight. :doc:`energy` works this through on
ERCOT and EIA series.

Start here
----------

1. :doc:`usage` — install, build a graph, and read the result
2. :doc:`method_chooser` — pick a method from the question you have
3. :doc:`builders` — HVG, NVG, recurrence and transition networks in full
4. :doc:`testing` — exact HVG expectation and surrogate tests
5. :doc:`energy` — ERCOT and EIA series, from first graph to tested claim

.. code-block:: python

   import numpy as np
   from ts2net import HVG, graph_summary

   rng = np.random.default_rng(0)
   x = np.sin(np.linspace(0, 12 * np.pi, 800)) + 0.15 * rng.normal(size=800)

   hvg = HVG()
   hvg.build(x)

   print(f"Nodes: {hvg.n_nodes}, Edges: {hvg.n_edges}")
   G = hvg.as_networkx()
   print(graph_summary(G))

What the package covers
-----------------------

- **Visibility graphs.** Horizontal visibility depends on order. Natural
  visibility also uses the recorded times when you pass them.
- **Recurrence and symbolic networks.** Embedded recurrence, RQA, ordinal
  patterns and binned transitions.
- **Windows and panels.** Rolling graph features, multivariate distance
  networks, and causal workflows for several series at once.
- **Tests with measured error rates.** ``visibility_test`` compares a graph
  with linear noise of the same spectrum. The false-alarm rates are published
  in :doc:`methods/inference`.
- **Plots in matplotlib.** Degree profiles, CCDF curves, method comparison and
  window feature maps.
- **Equations and coupling.** Sparse polynomial dynamics from ``fit_sindy``,
  and convergent cross mapping when a pair of series may share a state.

Contents:

.. toctree::
   :maxdepth: 2
   :caption: Guide

   usage
   builders
   windows
   testing
   multivariate
   learning
   visualization
   scale
   workflows
   equations
   energy
   examples

.. toctree::
   :maxdepth: 2
   :caption: Choose and compare

   method_chooser
   comparisons
   QUICK_REFERENCE
   adoption
   API_STABILITY
   migration
   changelog

.. toctree::
   :maxdepth: 1
   :caption: Methods

   methods/visibility
   methods/recurrence
   methods/transition
   methods/inference
   methods/causal_discovery
   methods/validation
   references

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api
