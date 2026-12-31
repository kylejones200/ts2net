Testing a graph claim
=====================

A graph of any series can be described at length. The description is useful
when it says more than the values, their repeats, and their autocorrelation
already say.

Exact HVG baseline
------------------

``hvg_expected_edges(x)`` is the number of horizontal-visibility edges averaged
over every ordering of the values in ``x``. Repeats are included. Mean degree
is ``2 * edges / n``.

.. code-block:: python

   from ts2net import HVG
   from ts2net.stats import hvg_expected_edges

   observed = 2 * HVG().build(x).n_edges / len(x)
   baseline = 2 * hvg_expected_edges(x) / len(x)
   print(observed, baseline)

The textbook value 4 is the mean degree of a long series with no repeated
values. A meter that repeats readings has a lower baseline. Compare series
recorded at the same resolution. :doc:`energy` shows this on ERCOT load.

Visibility test
---------------

``visibility_test(x)`` compares graph features with linear copies of ``x``.
Those copies keep the spectrum and the values of the series. A small p-value
means the graph shows more than that linear null. It does not name the cause.

.. code-block:: python

   from ts2net.stats import visibility_test

   result = visibility_test(x, n_surrogates=99, seed=0)
   print(result.to_pandas())

Default features are ``degree_entropy``, ``irreversibility`` and
``avg_clustering``. Remove trend and season first when those are the claim you
already know is true. ``null="independent"`` shuffles the values instead.

Coupling test
-------------

``coupling_test(x, y)`` asks whether two series are linked more strongly than
time-shifted copies of the same pair.

.. code-block:: python

   from ts2net.stats import coupling_test

   print(coupling_test(x, y, n_surrogates=99, seed=0).p_value)

Read the measured error rates
-----------------------------

The visibility and coupling tests have published false-alarm rates on rounded
and unrounded series. Graph features did not beat simple statistics on the
engine, bearing and energy comparisons in :doc:`methods/inference`. Start with
those pages before you treat a graph feature as a finding.

For several series and lagged links, use :doc:`methods/causal_discovery`.
