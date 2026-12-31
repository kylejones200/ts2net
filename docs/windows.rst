Windows and rolling features
============================

A long series is easier to read as a sequence of graphs, one per window.
``window_features`` returns a table. ``build_windows`` returns arrays of summary
statistics.

Window features
---------------

.. code-block:: python

   from ts2net import window_features

   features = window_features(x, window=64, step=32)
   print(features["avg_degree"])
   print(features.to_pandas().head())

The default features are ``n_edges``, ``avg_degree``, ``std_degree``,
``min_degree``, ``max_degree``, ``density``, ``degree_entropy``,
``irreversibility`` and ``avg_clustering``. Ask for ``avg_path_length`` only
when you need it; its cost is quadratic in the window.

``window_features`` accepts a NumPy array, a pandas or polars frame, or an
Arrow table. ``method`` is ``"hvg"`` or ``"nvg"``. A window that contains a
missing sample is NaN, so row ``i`` still starts at sample ``i * step``.
``features.start`` and ``features.stop`` give the sample range of each row.

Build windows
-------------

.. code-block:: python

   from ts2net import build_windows

   stats = build_windows(x, window=64, step=32, method="hvg")
   print(stats["avg_degree"])

``build_windows`` accepts ``"hvg"``, ``"nvg"``, ``"recurrence"`` or
``"transition"``. ``n_jobs=-1`` uses every core. ``streaming=True`` avoids
building the full window matrix.

Streaming
---------

.. code-block:: python

   from ts2net.scale import build_windows_streaming, get_performance_contract

   print(get_performance_contract("hvg").summary())
   for i, start, row in build_windows_streaming(x, window=64, step=32, method="hvg"):
       pass

:doc:`scale` has the memory rules for long series.
