Usage Guide
===========

Install, build one graph, and read the numbers that come back. Later pages take
each method, the tests, and the larger workflows in turn.

Install
-------

Python 3.12 or newer. The wheel already contains the compiled core.

.. code-block:: bash

   pip install ts2net

Optional extras:

.. code-block:: bash

   pip install "ts2net[pipeline]"   # CLI and Parquet
   pip install "ts2net[bsts]"       # structural decomposition
   pip install "ts2net[speed]"      # Numba fallback
   pip install "ts2net[dtw]"        # DTW distances
   pip install "ts2net[all]"

Check the install:

.. code-block:: python

   import ts2net
   print(ts2net.__version__)

   from ts2net import HVG
   import numpy as np

   probe = np.random.default_rng(0).normal(size=100)
   built = HVG().build(probe)
   print(built.n_nodes, built.n_edges)

Quick start
-----------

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

Every builder follows the same pattern: construct it, call ``build(x)``, then
read ``n_nodes``, ``n_edges``, ``edges``, ``degree_sequence()``,
``adjacency_matrix()`` or ``stats()``. ``as_networkx()`` converts when you want
NetworkX algorithms. Conversion is refused above 200,000 nodes unless you pass
``force=True``.

The four builders
-----------------

.. code-block:: python

   from ts2net import HVG, NVG, RecurrenceNetwork, TransitionNetwork

   HVG().build(x)
   NVG(limit=500).build(x)
   RecurrenceNetwork(m=3, tau=1, rule="knn", k=5).build(x)
   tn = TransitionNetwork(symbolizer="ordinal", order=3).build(x)
   print(tn.states)

``build_network(x, method)`` is the same work with a string name:
``"hvg"``, ``"nvg"``, ``"recurrence"`` or ``"transition"``.

What to read next
-----------------

- :doc:`builders` for the definition, parameters and output of each method
- :doc:`method_chooser` if you are still choosing
- :doc:`testing` before you interpret a degree or a clustering coefficient
- :doc:`windows` for long series
- :doc:`scale` before you run a series of 10,000 points or more
- :doc:`equations` if the series is a trajectory of a dynamical system
- :doc:`energy` for a full reading of public load and generation data

CLI
---

The command line tools need the pipeline extra.

.. code-block:: bash

   pip install "ts2net[pipeline]"
   ts2net to-parquet --name my_graph --output out_dir edges.csv
   ts2net from-parquet --graphml out.graphml out_dir/graph_meta.json
   ts2net spatial-weights radius coords.txt --radius 1.0 --output weights.txt
   ts2net spatial-weights knn coords.txt --k 5 --output weights_knn.txt
