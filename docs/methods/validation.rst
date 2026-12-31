Research validation (Horizon 9)
=================================

ts2net ships literature fixtures, bundled UCR datasets, and reproducibility
manifests. The loaders live in :mod:`ts2net.datasets`.

Datasets
--------

.. code-block:: python

   from ts2net.datasets import list_datasets, load_dataset

   print(list_datasets())
   causal = load_dataset("synthetic_causal", n=200)
   print(causal["X"].shape, causal["metadata"]["task"])

``list_datasets()`` currently returns ``synthetic_causal``,
``synthetic_classification``, ``fred_macro_panel``, ``spain_meters_summary``,
``synthetic_regime`` and ``synthetic_anomaly``. Each ``load_dataset`` call
returns a dict with ``X``, ``y`` and ``metadata``.

UCR archives are separate:

- :func:`ts2net.datasets.list_ucr_datasets`
- :func:`ts2net.datasets.load_ucr`
- :func:`ts2net.datasets.run_ucr_benchmark`
- recorded baselines in ``ts2net/datasets/data/ucr_baselines.json``

Fixtures
--------

Run all checks::

    python benchmarks/run_validation.py
    TS2NET_CI_SMOKE=1 python benchmarks/run_validation.py

Outputs
-------

- ``benchmarks/results/validation_manifest.json``
- ``benchmarks/results/ucr_benchmark.json``
