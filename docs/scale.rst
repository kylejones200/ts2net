Long series
===========

The compiled core builds visibility graphs of a million points. Memory still
depends on what you ask to keep.

Output modes
------------

================  ============================================================
Mode              Keep
================  ============================================================
``"edges"``       The full edge list. Use this when you need the graph itself.
``"degrees"``     The degree sequence only.
``"stats"``       Summary statistics only.
================  ============================================================

.. code-block:: python

   from ts2net import HVG, NVG, RecurrenceNetwork

   HVG(output="degrees").build(x)
   NVG(limit=500, output="degrees").build(x)
   RecurrenceNetwork(rule="knn", k=10, output="degrees").build(x)

Rules of thumb
--------------

.. list-table::
   :header-rows: 1

   * - Length
     - Method
     - Settings
   * - ``n < 10_000``
     - any
     - ``output="edges"`` is fine
   * - ``10_000`` to ``100_000``
     - HVG
     - edges or degrees
   * - ``10_000`` to ``100_000``
     - NVG
     - ``limit=2000`` to ``5000``
   * - ``10_000`` to ``100_000``
     - recurrence
     - ``rule="knn"``, ``k=10`` to ``30``
   * - ``n > 100_000``
     - HVG
     - degrees or stats
   * - ``n > 100_000``
     - NVG
     - ``limit`` and ``max_edges``
   * - ``n > 100_000``
     - recurrence
     - k-NN only

Dense adjacency is refused above 50,000 nodes. Sparse adjacency is the default.
NetworkX conversion is refused above 200,000 nodes unless ``force=True``.

What usually exhausts memory
----------------------------

- A dense adjacency matrix, about ``8 n²`` bytes
- NVG without ``limit`` on a smooth series
- Recurrence with exact all-pairs distances
- ``as_networkx()`` on a very large graph

``output="degrees"`` stores about ``8 n`` bytes. An edge list stores about
``16 m`` bytes for ``m`` edges.

Check the backend
-----------------

.. code-block:: python

   from ts2net.core.backend import rust_available
   print(rust_available())

The wheel ships the Rust core. If it cannot load, visibility graphs fall back
to the Python or Numba path and take longer.

Windows on long series
----------------------

``window_features`` and ``build_windows(..., streaming=True)`` keep one window
at a time. See :doc:`windows`.
