# Large-Scale Benchmark Results

This document summarizes large-scale experiments demonstrating ts2net's capability to handle real-world time series datasets at scale.

## Overview

These experiments validate ts2net's performance and memory efficiency on datasets ranging from single large time series (88k+ points) to multi-series analysis (350k series, 53M data points).

Key Achievements:
- Zero Out-of-Memory failures across all experiments
- Predictable linear scaling with series length
- Memory footprint reduced by 1,260x vs. dense matrix approaches
- Validated theoretical properties (HVG degree ≈ 4.0) at unprecedented scale

> **Morocco and Spain need a rerun. ELEC has had one.** The HVG solver kept
> edges that repeated values should block, which pushed the mean degree of
> quantized data toward 4 whatever its structure. Treat the HVG columns for
> Morocco and Spain as unreliable, along with Morocco's recurrence columns,
> which were computed without the embedding they name. Transition columns
> in both come from a network that chained three patterns into each node, with
> edges counted twice. The NVG columns are sound apart from decimal rounding,
> because these scripts called a kernel that was already strict.
>
> To rerun, set `MOROCCO_DATA_PATH` or `SPAIN_DATA_PATH` and run the
> `analyze_*.py` script in the experiment folder.

## Effect of the Tie Correction on Real Data

Mean degree under the earlier and corrected builders, same data.

| Data | HVG before | HVG after | NVG before | NVG after |
| --- | ---: | ---: | ---: | ---: |
| EIA electricity, 350,053 monthly series | 3.680 | 3.374 | n/a | 7.530 |
| North Dakota wells, monthly oil, 500 wells | 3.567 | 3.470 | 11.029 | 10.182 |
| North Dakota wells, days on production, 500 wells | 3.163 | 2.973 | 20.778 | 3.795 |
| ERCOT demand-side load, 15-minute, 1,727 points | 3.860 | 3.767 | 27.109 | 27.004 |
| Morocco daily load, 619 points, no repeated values | 3.990 | 3.990 | 8.262 | 8.262 |

The last four come from
[kylejones200/datasets](https://github.com/kylejones200/datasets). NVG was not
run through the earlier builder for the EIA file.

## Do Graph Features Beat Simple Statistics?

Not on the failure data tried so far. On C-MAPSS turbofan engines, sensor means,
slopes and standard deviations separate windows 50 to 75 cycles before failure
from healthy ones with AUC 0.990, graph features alone reach 0.639, and adding
them does not help. On CWRU bearings NVG features detect damage under unknown
sensor gain, and so do two autocorrelations and permutation entropy. On 3,822
energy series the skew of monthly steps finds nonlinearity in about two to six times
as many as graph irreversibility. Tables,
error rates of the significance tests and limits are in
`docs/methods/inference.rst`, scripts in `benchmarks/science`.

## Visibility Solver Timings

Building the graph and reading its edges as arrays, median of repeated runs on
two cores, before and after the move to the Rust core.

| Case | Series | n | Before (ms) | After (ms) | Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| HVG | noise | 10,000 | 21.9 | 0.22 | 100x |
| NVG | noise | 10,000 | 735.3 | 1.12 | 657x |
| HVG | noise | 100,000 | 548.7 | 2.60 | 211x |
| HVG | walk | 10,000 | 22.8 | 0.24 | 95x |
| NVG | walk | 10,000 | 3,916.9 | 3.44 | 1,139x |
| HVG | walk | 100,000 | 591.2 | 2.67 | 221x |
| HVG | trend | 10,000 | 23.0 | 0.23 | 100x |
| NVG | trend | 10,000 | 767.2 | 1.64 | 468x |
| HVG | trend | 100,000 | 264.0 | 2.40 | 110x |
| HVG | quantized | 10,000 | 25.9 | 0.20 | 129x |
| NVG | quantized | 10,000 | 1,377.1 | 1.84 | 748x |
| HVG | quantized | 100,000 | 268.9 | 2.19 | 123x |
| windows hvg 256/16 | quantized | 100,000 | 221.5 | 23.56 | 9x |
| windows nvg 256/16 | quantized | 100,000 | 389.8 | 107.89 | 4x |

NVG here has no horizon limit. The previous version was not run above 10,000
points for NVG because of its cost, up to 3.9 s at 10,000. The current one
takes 137 ms for a million points of noise, 842 ms for a random walk and 786 ms
for a noisy trend. Reproduce with `benchmarks/bench_visibility.py`.

## Experiments

### 1. Morocco Smart Meter Full Resolution
Location: `experiments/morocco-full-resolution/`

Dataset:
- 88,890 hourly readings per zone (10+ years)
- 9 geographic zones analyzed
- Full temporal resolution (no downsampling)

Results:
- Runtime: 2.5 minutes total
- Memory: <50 MB peak
- HVG average degree: 3.999 (validates theoretical 4.0)
- All methods successful: HVG, NVG, Transition Networks, Recurrence Networks

Key Finding: HVG degree theory holds perfectly even at 88k-point scale, validating the algorithm's correctness.

Files:
- `README.md` - Complete experiment documentation
- `morocco_full_resolution.csv` - Per-zone network metrics
- `morocco_full_resolution.png` - Multi-panel visualization
- `analyze_morocco_full.py` - Reproducible analysis script

---

### 2. Spain Smart Meter Multi-Series
Location: `experiments/spain-multi-meter/`

Dataset:
- 633M rows in source dataset
- 50 meters analyzed (top meters by reading count)
- 2.3M hourly readings total
- Temporal resolution: Resampled from 30-min to 1-hour

Results:
- Runtime: 42 seconds for 50 meters
- Processing rate: ~1.2 meters/second
- HVG degree: 3.99 consistently across all meters
- NVG variability: 4.95 to 22.17 (reveals consumption pattern diversity)

Key Finding: Wide NVG degree variability (4.95-22.17) reveals meter heterogeneity, enabling consumption pattern classification.

Files:
- `README.md` - Complete experiment documentation
- `spain_meter_network_results.csv` - Per-meter metrics (50 rows × 12 columns)
- `spain_meter_network_analysis.png` - Multi-panel visualization
- `analyze_spain.py` - Reproducible analysis script

---

### 3. ELEC Full Dataset (Extreme Scale)
Location: `experiments/elec-full-dataset/`

Dataset:
- EIA electricity bulk file downloaded 2026-12-28, 785,852 series
- 350,053 series analysed, 53.4 million data points
- Series length: 50 to 310 months (median 103)

Results:
- Runtime: 16 minutes on two cores, no failures
- Mean HVG degree 3.374. Of the shortfall from 4, 0.185 comes from short series,
  0.224 from repeated values and 0.216 from order (`benchmarks/science/elec_ties.py`)
- Mean NVG degree 7.530

See `experiments/elec-full-dataset/README.md`.

---

## Performance Summary

| Experiment | Series Count | Total Points | Runtime | Peak Memory | Rate |
|------------|--------------|--------------|---------|-------------|------|
| Morocco | 9 zones | 800k | 2.5 min | <50 MB | - |
| Spain | 50 meters | 2.3M | 42 sec | <100 MB | 1.2 series/sec |
| ELEC | 350,053 | 53.4M | 16 min | not measured | 373 series/sec |

### Method Performance

| Method | Single Series (88k) | Multi-Series Rate | Notes |
|--------|---------------------|-------------------|-------|
| HVG | ~1 second | Very fast | O(n) algorithm, validated theory |
| NVG | ~5 seconds | Fast | Requires `limit` parameter for large n |
| Transition | <1 second | Very fast | Symbolic dynamics |
| Recurrence | ~30 sec (resampled) | Too slow | Excluded from multi-series at scale |

---

## Memory Efficiency

### Before Optimization
- Dense adjacency matrices: 63 GB required for 88,890 nodes (float64)
- OOM failures: Common for n > 10,000 points
- Limited scale: Multi-series analysis restricted to <50 series

### After Optimization
- Sparse edge lists: <50 MB for 88k points
- Degree-only computation: Even more memory-efficient
- Zero OOM failures: All experiments completed successfully

Improvement: 1,260x memory reduction (63 GB → 50 MB)

### Memory Estimates

| Approach | Memory (88k nodes) | Notes |
|----------|-------------------|-------|
| Dense adjacency | ~63 GB | 8 bytes × n² |
| Sparse adjacency | ~1.6 MB | 16 bytes × m (100k edges) |
| Edge list | ~1.6 MB | 16 bytes × m |
| Degrees only | ~720 KB | 8 bytes × n |

---

## Validation Results

### HVG Theoretical Property Validation

The mean degree of an HVG approaches 4 for long random series without repeated
values. The solver gives 3.999 for 88,000 Gaussian samples.

That check alone cannot validate a solver, because the earlier one passed it
while mishandling ties. The test suite compares every backend with the published
inequality on tied series, and the solvers matched `ts2vg` on 96 further graphs.

### Linear Scaling Validation

HVG edge count scales linearly with series length: `edges ≈ 2n`

Observed across all experiments:
- Perfect linear relationship in edge vs. length plots
- Confirms O(n) algorithm complexity
- No quadratic blowup even at 88k+ points

---

## Technical Documentation

For detailed explanations of the optimizations and algorithms:

- Memory Efficiency: `docs/benchmarks/memory-efficient-analysis.md`
- Rust Acceleration: `docs/benchmarks/rust-degree-computation.md`
- Horizon-Limited NVG: `docs/benchmarks/horizon-limited-nvg.md`

---

## Reproducibility

All experiments include:
- Complete Python scripts with configuration
- Expected runtimes and outputs documented
- CSV results files with all metrics
- Visualization PNG files
- Detailed README in each experiment folder

### Running Experiments

```bash
# Morocco full resolution
cd experiments/morocco-full-resolution
python analyze_morocco_full.py

# Spain multi-meter
cd experiments/spain-multi-meter
python analyze_spain.py

# ELEC full dataset (requires large CSV input)
cd experiments/elec-full-dataset
python analyze_elec_full.py
```

Note: Some experiments require access to specific datasets. See each experiment's README for data source information.

---

## Impact

These benchmarks demonstrate that ts2net can handle:
1. Real-world smart meter data at full temporal resolution
2. Large-scale comparative studies (thousands of series)
3. Production deployments with predictable memory usage
4. Research-scale analyses (hundreds of thousands of series)

Before: Limited to <10k points, frequent OOM failures, unpredictable performance

After: Scales to 88k+ points, zero failures, predictable linear scaling


---

Last updated December 2026  
Location: `experiments/` directory and `docs/benchmarks/`

