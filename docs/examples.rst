Examples
========

The repository examples are scripts and notebooks. The figures on this site
come from those scripts. :doc:`energy` is the worked energy study;
:doc:`visualization` describes the plotting functions.

.. image:: ../examples/images/ordinal_partition.png
   :alt: An ordinal partition network drawn from a short series
   :align: center

.. image:: ../examples/images/recurrence_epsilon_sweep.png
   :alt: Recurrence networks of one series at several distance thresholds
   :align: center

Notebooks
---------

- `quick_start.ipynb <https://github.com/kylejones200/ts2net/blob/main/examples/quick_start.ipynb>`_
- `unified_graphs_example.ipynb <https://github.com/kylejones200/ts2net/blob/main/examples/unified_graphs_example.ipynb>`_
- `spain_meter_case_study.ipynb <https://github.com/kylejones200/ts2net/blob/main/examples/spain_meter_case_study.ipynb>`_
- the curated index in `GALLERY.md <https://github.com/kylejones200/ts2net/blob/main/examples/GALLERY.md>`_

Domain recipes
--------------

Each recipe runs in under a minute on synthetic data.

.. code-block:: bash

   uv run python examples/recipes/industrial_sensors.py

.. list-table::
   :header-rows: 1

   * - Recipe
     - Domain
   * - `industrial_sensors.py <https://github.com/kylejones200/ts2net/blob/main/examples/recipes/industrial_sensors.py>`_
     - Drift, causal driver, failure precursor
   * - `energy_production.py <https://github.com/kylejones200/ts2net/blob/main/examples/recipes/energy_production.py>`_
     - Well analogs, abnormal decline
   * - `finance_regime.py <https://github.com/kylejones200/ts2net/blob/main/examples/recipes/finance_regime.py>`_
     - Regime change, rolling correlation
   * - `observability_services.py <https://github.com/kylejones200/ts2net/blob/main/examples/recipes/observability_services.py>`_
     - Service dependency, incident precursors
   * - `healthcare_trajectory.py <https://github.com/kylejones200/ts2net/blob/main/examples/recipes/healthcare_trajectory.py>`_
     - Patient trajectory risk shift

Scripts
-------

.. code-block:: bash

   python examples/quick_start.py
   python examples/viz_gallery.py
   python examples/energy_gallery.py
   python examples/sindy_example.py

``quick_start.py`` builds the four graph families on synthetic data.
``viz_gallery.py`` writes the plotting figures. ``energy_gallery.py`` writes
the energy figures used in :doc:`energy`. ``sindy_example.py`` recovers a
linear system; see :doc:`equations`.

The FRED example needs the examples extra:

.. code-block:: bash

   pip install "ts2net[examples]"
   python examples/example_fred_data.py

It fetches GDP, unemployment and CPI, builds visibility graphs, and draws a
proximity network of sliding windows. Generated files go to
``examples/images/``.

The Numba benchmark compares the fallback path with the compiled core:

.. code-block:: bash

   pip install "ts2net[speed]"
   python examples/benchmark_numba.py

A fuller list is in
`examples/README.md <https://github.com/kylejones200/ts2net/blob/main/examples/README.md>`_.
