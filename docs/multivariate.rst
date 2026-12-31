Several series at once
======================

A panel can become a graph in two different ways. One graph has a node for each
series. Another keeps time as the node and links channels that see each other.

Distance networks
-----------------

Rows of ``X`` are series. ``ts_dist`` builds a distance matrix. ``net_knn``
keeps each series linked to its nearest neighbours.

.. code-block:: python

   from ts2net.multivariate import ts_dist, net_knn

   X = panel
   D = ts_dist(X, method="correlation", n_jobs=-1)
   G, A = net_knn(D, k=2)
   print(G.number_of_nodes(), G.number_of_edges())

Distance methods include ``"correlation"``, ``"ccf"``, ``"dtw"``, ``"nmi"``,
``"voi"``, ``"es"``, ``"mic"`` and ``"vr"``. DTW needs
``pip install "ts2net[dtw]"``. ``n_jobs=-1`` uses every core.

``correlation_network`` and ``similarity_network`` in ``ts2net.graphs`` are the
same idea with a named entry point. ``partial_correlation_network`` holds the
other series fixed.

Visibility across channels
--------------------------

``multichannel_visibility`` builds one visibility graph per channel.
``cross_visibility`` links samples of two series that see each other.

Causal links
------------

``run_causal_analysis(panel)`` tests lagged links among several series. Read
:doc:`methods/causal_discovery` before you treat a link as a cause. The default
method is PCMCI, with a correction for the number of links.

.. code-block:: python

   from ts2net.causal import run_causal_analysis

   found = run_causal_analysis(panel, max_lag=3)
   print(found.summary())
