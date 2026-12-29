Energy data, worked through
===========================

Four steps on public energy data, from drawing a graph to deciding whether it
says anything. Every figure comes from
`examples/energy_gallery.py <https://github.com/kylejones200/ts2net/blob/main/examples/energy_gallery.py>`_.

.. code-block:: bash

   python examples/energy_gallery.py

What gets linked
----------------

Each reading is a node. Under horizontal visibility two readings are linked when
everything between them is lower than both. Under natural visibility they are
linked when a straight line joins their tops without touching anything between.

.. image:: ../examples/images/energy_sight_lines.png
   :alt: Six hours of ERCOT load drawn as bars, with horizontal and natural sight lines

.. code-block:: python

   import pandas as pd
   from ts2net import HVG, NVG

   BASE = "https://raw.githubusercontent.com/kylejones200/datasets/main/power"
   load = pd.read_csv(f"{BASE}/ercot-load/ercot_load_data.csv", parse_dates=["date"])

   HVG().build(load["values"])
   NVG(limit=len(load)).build(load["values"], t=load["date"])

Pass ``t`` when readings are not evenly spaced. These arrive every 15 minutes give
or take a few seconds, with one missed. Using the recorded times adds 41
natural links to 23,318 and removes 5. Horizontal visibility ignores spacing.

What the meter does to the graph
--------------------------------

The mean degree of a horizontal visibility graph is often read against 4, the value
for a long random series without repeats. Meters repeat values. Recording the same
load to the nearest 10 MW in place of 0.1 MW takes its mean degree from 3.77 to
2.19, with no change in the load.

.. image:: ../examples/images/energy_rounding.png
   :alt: Mean degree of ERCOT load falls as it is recorded more coarsely

``hvg_expected_edges`` gives the exact mean for the same values in random order,
repeats included. The gap between the two lines is what the order of the readings
contributes. The gap also depends on resolution, so compare series recorded alike.

.. code-block:: python

   from ts2net.stats import hvg_expected_edges

   2 * hvg_expected_edges(load["values"]) / len(load)

Testing a claim
---------------

A linear process already gives a graph with structure. ``visibility_test`` compares a
series with linear copies of it, which have the same autocorrelation and the same
values. Remove trend and season first, or the test will find those.

National monthly generation by fuel, trend and season removed

.. image:: ../examples/images/energy_fuels.png
   :alt: Observed irreversibility of six fuels lies within the range of linear copies

.. code-block:: python

   from ts2net.stats import visibility_test

   visibility_test(x, features=["irreversibility"], n_surrogates=999).p_value

No fuel departs from its linear copies. A graph of any of them could be described at
length, and the description would hold as well for linear noise.

Single plants
-------------

``benchmarks/science/energy.py`` repeats the test on the output of 1,052
plant and fuel pairs. Beside it runs one plain statistic, the skew of the monthly
steps. Skew is zero for a reversible
series and positive when output rises faster than it falls.

.. image:: ../examples/images/energy_study.png
   :alt: Share of plants flagged by each test, by fuel, with intervals and controls

Bars are 95% intervals. Open circles show one linear copy of each plant through the
same test, which should be flagged 5% of the time.

- Plants are not linear. Skew flags 21% to 47% of them, against 3% to 6% of copies.
- Skew finds more than the graph for every fuel but nuclear. At hydro plants it
  flags 35% and the graph 14%, and four in five of those it flags rise faster than
  they fall.
- At nuclear plants the graph flags 12 of 33 and skew 7. The two differ on 11
  plants, 8 to 3, which chance could give (p = 0.23). Nuclear was singled out after
  seeing the results. Treat it as a lead and not as a finding.

For monthly energy data, start with skew. It is cheaper, finds more and gives a
direction. The same comparison for prices, sales, fuel costs, stocks and wells is in
:doc:`methods/inference`.
