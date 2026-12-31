Workflows
=========

These helpers sit above the builders. They return a result object with a
``summary()`` or a report you can print.

Dynamic analysis
----------------

``run_dynamic_analysis`` builds a graph on each window, tracks a chosen
statistic, and flags windows that depart from the rest.

.. code-block:: python

   from ts2net.dynamic import run_dynamic_analysis, DynamicWorkflowSpec

   dynamic = run_dynamic_analysis(
       x,
       DynamicWorkflowSpec(method="hvg", window=48, step=12, regime_metric="avg_degree"),
   )
   print(dynamic.summary())

Causal analysis
---------------

``run_causal_analysis`` is for a panel. Read :doc:`methods/causal_discovery`
before you interpret a link.

.. code-block:: python

   from ts2net.causal import run_causal_analysis, CausalWorkflowSpec

   causal = run_causal_analysis(panel, CausalWorkflowSpec(max_lag=3))
   print(causal.summary())

Reports
-------

.. code-block:: python

   from ts2net import HVG
   from ts2net.reports import build_graph_report, build_decision_package

   graph = HVG().build(x).as_networkx()
   print(build_graph_report(graph, method="hvg").summary())
   print(build_decision_package(x, method="hvg", window=50).to_markdown())

Structural decomposition
------------------------

``ts2net.bsts`` needs ``pip install "ts2net[bsts]"``. Fit a structural model,
then build networks of the residual.

.. code-block:: python

   from ts2net.bsts import features, BSTSSpec

   spec = BSTSSpec(level=True, trend=False, seasonal_periods=[24])
   decomposed = features(x, methods=["hvg"], bsts=spec)
   print(decomposed.structural_stats["innovation_lag1_autocorr"])
   print(decomposed.residual_network_stats)

``innovation_lag1_autocorr`` is the check that the model left little serial
correlation. Fitting a long hourly series is faster with
``BSTSSpec(fit_points=2000)``. Equations fitted to a trajectory are on
:doc:`equations`.
