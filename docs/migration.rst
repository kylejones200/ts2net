Migration
=========

0.10.1 keeps the 0.10 builder results. Two public behaviours changed:

- ``TransitionNetwork.as_networkx()`` now uses the symbolic states as nodes
  and keeps transition counts as edge weights.
- Plotly views were removed. Plot with the matplotlib functions in
  ``ts2net.viz``. See :doc:`visualization`.

The notes below are the project migration guide.

.. include:: ../MIGRATION.md
   :parser: myst_parser.sphinx_
