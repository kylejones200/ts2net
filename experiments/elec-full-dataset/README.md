# ELEC full dataset

Visibility and transition networks for every usable monthly series in the EIA
electricity bulk file.

| | |
| --- | --- |
| Source | [EIA Open Data bulk download](https://www.eia.gov/opendata/bulkfiles.php), `ELEC.zip`, downloaded 2026-12-28 |
| Lines in file | 809,159, of which 785,852 are series |
| Series analysed | 350,053 |
| Skipped | fewer than 50 values, constant, or a category line |
| Data points | 53,379,671 |
| Failures | 0 |

This replaces a run of 283,690 series from an earlier download. EIA revises and
extends the file, so counts will differ again on a later one.

## Results

| Metric | Mean | Std | Min | 25% | Median | 75% | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| n_points | 152.5 | 87.4 | 50.0 | 84.0 | 103.0 | 234.0 | 310.0 |
| hvg_edges | 260.6 | 163.3 | 49.0 | 135.0 | 188.0 | 377.0 | 615.0 |
| hvg_avg_degree | 3.374 | 0.537 | 1.960 | 3.217 | 3.587 | 3.747 | 3.969 |
| nvg_edges | 604.1 | 456.9 | 49.0 | 273.0 | 420.0 | 878.0 | 8,030.0 |
| nvg_avg_degree | 7.530 | 2.381 | 1.960 | 6.016 | 7.128 | 8.524 | 55.629 |
| tn_nodes | 5.9 | 0.6 | 1.0 | 6.0 | 6.0 | 6.0 | 6.0 |
| tn_edges | 16.1 | 3.2 | 1.0 | 16.0 | 18.0 | 18.0 | 18.0 |

A transition network here has at most 6 nodes and 18 edges, one node for each order
that three values can take. `tn_avg_degree` in the per-series file counts edges in both
directions.

## Effect of the tie correction

The HVG solver used to keep edges that a repeated value should block. Running
both solvers on this file separates that from EIA's revisions.

| | Earlier solver | Corrected solver |
| --- | ---: | ---: |
| Mean HVG degree | 3.680 | 3.374 |
| Mean HVG maximum degree | 23.5 | 10.2 |
| Median HVG degree, series of 200 months or more | 3.863 | 3.747 |
| Mean NVG degree | 7.532 | 7.530 |

The HVG changed in 58.6% of series and never gained an edge. The order of the
series by mean degree changed too, with a rank correlation of 0.45 between the
two solvers, so a ranking or a model built on the earlier HVG features should be
rebuilt. This script always used the strict NVG kernel. Later handling of decimal
rounding (`docs/methods/visibility.rst`) removed false links from 4.4% of series, one
link in 4,600 overall, and added none.

The earlier write-up read a mean HVG degree near 4 as confirming the theory. The
value 4 applies to series without ties. Much of this data is rounded or
repeated, and it falls below 4 as it should.

## Files

- `analyze_elec_full.py` runs the analysis
- `elec_full_network_results.parquet` holds one row per series
- `elec_full_summary_stats.csv` holds the summary
- `elec_full_network_analysis.png` holds the figure

![ELEC analysis](elec_full_network_analysis.png)

## Reproduce

The script reads a Parquet file whose first column holds one line of `ELEC.txt`
per row. `scripts/fetch.py eia-elec-bulk` in
[kylejones200/datasets](https://github.com/kylejones200/datasets) downloads the
source.

```python
import pyarrow as pa
import pyarrow.parquet as pq

lines = open("ELEC.txt", encoding="utf-8").read().splitlines()
pq.write_table(pa.table({"json": lines}), "ELEC.parquet")
```

```bash
ELEC_DATA_PATH=ELEC.parquet python analyze_elec_full.py
```

The run took 16 minutes on two cores, most of it parsing and transition networks.
