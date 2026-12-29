# Examples Gallery

Copy-paste entry points. Each example is runnable from the repo root with `uv run python …`.

## Energy

Real data, four figures and what each one does and does not show. The guide is
[docs/energy.rst](../docs/energy.rst).

| | |
| --- | --- |
| ![Sight lines](images/energy_sight_lines.png) | ![Rounding](images/energy_rounding.png) |
| Six hours of ERCOT load | Coarser meters lower the degree |
| ![Fuels](images/energy_fuels.png) | ![Plants](images/energy_study.png) |
| U.S. generation against linear copies | 1,052 plants, graph against skew |

`python examples/energy_gallery.py` draws all four.

## Core (15 minutes)

| Example | What you learn |
| ------- | -------------- |
| [quick_start.py](quick_start.py) | HVG/NVG in a few lines |
| [unified_graphs_example.py](unified_graphs_example.py) | All major graph families |
| [viz_gallery.py](viz_gallery.py) | Plotting helpers |

## Workflows

| Example | What you learn |
| ------- | -------------- |
| [causal_workflow_example.py](causal_workflow_example.py) | `run_causal_analysis()` |
| [dynamic_analytics_example.py](dynamic_analytics_example.py) | Rolling graphs & regimes |
| [ml_integration_example.py](ml_integration_example.py) | scikit-learn |

## Reports & decisions (v1.0)

| Example | What you learn |
| ------- | -------------- |
| [recipes/industrial_sensors.py](recipes/industrial_sensors.py) | Causal + decision package |
| [recipes/industrial_sensors.ipynb](recipes/industrial_sensors.ipynb) | Notebook version |
| [recipes/energy_production.py](recipes/energy_production.py) | Similarity analogs |
| [recipes/energy_production.ipynb](recipes/energy_production.ipynb) | Notebook version |
| [recipes/finance_regime.py](recipes/finance_regime.py) | Regime detection |
| [recipes/finance_regime.ipynb](recipes/finance_regime.ipynb) | Notebook version |
| [recipes/observability_services.py](recipes/observability_services.py) | Incident precursors |
| [recipes/observability_services.ipynb](recipes/observability_services.ipynb) | Notebook version |
| [recipes/healthcare_trajectory.py](recipes/healthcare_trajectory.py) | Trajectory shifts |
| [recipes/healthcare_trajectory.ipynb](recipes/healthcare_trajectory.ipynb) | Notebook version |
| [recipes/energy_spain_real.py](recipes/energy_spain_real.py) | Spain meters + UCR power demand |
| [recipes/finance_fred_real.py](recipes/finance_fred_real.py) | Bundled macro panel (FRED-style) |
| [decision_package_walkthrough.py](decision_package_walkthrough.py) | Full DecisionPackage demo |

## Validation & benchmarks

| Example | What you learn |
| ------- | -------------- |
| [validation_example.py](validation_example.py) | Literature checks |
| [../benchmarks/when_graphs_win.py](../benchmarks/when_graphs_win.py) | When graphs beat tables |
| [../benchmarks/run_ucr_benchmark.py](../benchmarks/run_ucr_benchmark.py) | Full UCR harness |

## Notebooks

| Notebook | Domain |
| -------- | ------ |
| [spain_meter_case_study.ipynb](spain_meter_case_study.ipynb) | Energy / smart meters |
| [../binder/notebooks/spain_meter.ipynb](../binder/notebooks/spain_meter.ipynb) | Binder-ready version |

## Docs

- [Method chooser](../docs/method_chooser.md)
- [Comparison guide](../docs/comparisons.md)
- [API stability](../docs/API_STABILITY.md)
