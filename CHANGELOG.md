# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- A full Read the Docs manual: usage, builders, windows, tests, panels, machine
  learning, plotting, long series, workflows, equations, migration and the
  changelog, with figures from the energy and plotting galleries.

## [0.10.1] - 2026-12-31

### Fixed
- **`TransitionNetwork.as_networkx()` no longer mixes two node sets.** Edges
  used symbolic labels while the converter also added integer nodes
  `0 .. n-1`, so the graph contained isolated extras. Nodes are now the
  symbolic states, and edge weights keep the transition counts.

### Removed
- **Plotly views.** Interactive network plots used Plotly. Plotting now uses
  the matplotlib functions already in `ts2net.viz`. The `[viz]` extra is gone.

## [0.10.0] - 2026-12-29

The first release on PyPI that can be imported. It also changes results for
data with repeated values. Read "Fixed (these change results)" before comparing
with earlier numbers.

### Fixed (packaging)
- **`pip install ts2net` now installs `ts2net`.** Every file published from
  0.7.0 to 0.9.0 held only the compiled extension, so `import ts2net` raised
  `ModuleNotFoundError`. Each wheel, and a build from the source archive, is
  now installed into an empty environment and run before anything is published.

### Removed (dependencies)
- **PyTorch, CuPy, Dask, Ray, PySINDy and DGL**, with the extras `cnn`, `gpu`,
  `ml`, `pyg`, `dgl`, `distributed` and `sindy`. See `MIGRATION.md` for what to
  use instead.
  - `NeuralNetworkInference` cut the gradient before its simulation, so the
    data never influenced the network it returned.
  - `temporal_cnn_embeddings` returned the output of an untrained network.
  - The PyG and DGL exporters, GPU correlation, the Dask and Ray executors and
    `ts2net.distributed` are gone.

### Fixed (causal analysis, discard earlier results)
`ts2net.causal` was checked against systems with known answers and rewritten.
See `docs/methods/causal_discovery.rst` for measured error rates and
`MIGRATION.md` for what replaces what.
- **PC never removed an indirect link.** It stopped before testing larger
  conditioning sets, and two of its orientation rules were wrong. It now returns
  the exact equivalence class on every random graph tried with perfect tests.
- **FCI marked colliders as definite causes** and used rules that are not part of
  the algorithm. Its marks are now all true on random graphs with hidden causes.
- **PC and FCI on time series depended on the order in which series were
  listed**, and dropped true links. Replaced by **`pcmci()`**, which matches
  tigramite.
- **Transfer entropy with `method="knn"` was always zero.** It now uses the
  estimator of Frenzel and Pompe and matches the exact value for Gaussian data.
- Granger tests reported the smallest p-value over all lags, and so did the lag
  search. With 10 lags, 14% of unrelated pairs passed at 5%. Transfer entropy
  with a lag search passed 30%.
- Confounder-adjusted transfer entropy tested the unadjusted value, so a shared
  driver always showed up as a link.
- `run_causal_analysis` reported about four links among six unrelated series. It
  now holds the other series fixed and corrects for the number of links.
- The dataset `synthetic_causal` coupled both series equally. The first now
  drives the second.
- Decision packages named the first link listed as the strongest and advised
  relaxing alpha when nothing was found.

### Fixed (these change results)
- **`TransitionNetwork` built the wrong ordinal network.** It used `order` twice,
  for the pattern and again for how many patterns make a node, so order 3 gave up to
  54 nodes for 6 patterns. Nodes are now patterns, as documented and as in Small
  (2013). Edges carry transition counts, `states` names the nodes, and
  `adjacency_matrix()` no longer raises. `memory=order` restores the old nodes. The
  entropy rate of noise at order 3 now comes out at the exact 1.5 bits.
- **BSTS variances were wrong.** They were squared on the way out, so a level
  variance of 0.25 was reported as 0.06, and `error_variance` was always 1.
  `trend=True` was ignored, as were all seasonal periods but the first, and
  `robust=True` did nothing. All periods are now fitted together, `robust=True`
  raises, and `fit_points` keeps long series affordable. `features()` builds its
  networks on one-step-ahead errors, which are white under the right model where the
  smoothed residual is not, and raises where it used to return an error string.
- **SAX put every value in one bin**, since its breakpoints were NaN.
- **`similarity_network` lost links from 500 series up.** A link was kept only if the
  series listed first had chosen the other. `rule="epsilon"` always raised.
- **DTW had two definitions.** `ts_dist` took the root of summed squares and
  `tsdist_dtw`, `dtw_distance` and the Python fallback summed absolute differences.
  All now do the former, and every backend honours the band.
- **Weighted networks dropped links of distance zero**, so identical series were not
  linked. Mutual directed k-NN squared its weights. `net_kout` could link a series
  to itself.
- **Event measures.** `tsdist_es` used the median of the first series as the
  threshold for both and depended on their order. `tssim_event_sync` gave 0.5 for a
  train against itself and now gives 1. The default peak threshold was 0.5 whatever
  the units and is now half a standard deviation above the mean.
- **Soft-DTW** was clipped at zero, so different series could be at distance 0. It is
  now the divergence of Blondel et al. (2021), with no optional dependency.
- **Van Rossum distance** used a kernel that acts before the spike, and the version
  for spike times raised on NumPy 2.4.
- **Motifs.** Triad codes depended on node order. Squares were counted as "other",
  and a triangle with a loose node as a star. Diamonds now have their own entry.
  `motif_summary` counted wedges inside triangles as open triples.
- `permutation_entropy` with a delay used every `delay`-th sample instead of
  embedding.
- `joint_recurrence_network(directed=True)` dropped half of the links.
- `cross_visibility_graph` measured `limit` and time weights from the start of each
  series and not along the joined record.
- `network_comparison_metrics` always gave a density similarity of 1.
- `net_knn_approx` and `net_enn_approx` raised for their default metric.
- **`fit_sindy` returned all zeros for uneven sampling and for Unix
  timestamps**, without a warning. Any increasing times now work. The last
  samples of an evenly spaced record were also differentiated from the wrong
  neighbours. Fits agree with PySINDy to 1e-10 on three known systems.
- **Rolling graphs had no edges.** `RollingGraphSequence.from_series` and
  `run_dynamic_analysis` built statistics only by default, so churn, persistence,
  communities and node roles described empty graphs. Nodes also changed name from
  window to window. They now keep the index of their sample, or their state.
- **Regime and anomaly thresholds ignored how much was searched.** In noise a break
  was reported in 48% (`zscore`) and 69% (`cusum`) of series of 60 windows, and
  anomalous windows in all of them. The defaults now aim at 5%. `cusum` allows for
  autocorrelation and finds several breaks. `regime_threshold` defaults to `None`.
- **Community stability compared community numbers**, which mean nothing across
  windows, and was 0 for identical groupings. It is now the Jaccard index of node
  pairs. A graph whose nodes all have equal degree no longer consists of hubs.
- **`false_nearest_neighbors` and `cao_e1_e2` depended on the units of the series.**
  Both now give the same answer at any scale and follow Kennel et al. (1992) and
  Cao (1997). The Henon map needs 2 dimensions and Lorenz 3. `reconstruct()` also
  flags autocorrelated noise that passes the neighbour test as stochastic.
- **`corr_sig`, `ccf_sig`, `fisher_z_ci` and `partial_corr_sig` could not run.** They
  now do, and allow for autocorrelation and for the number of lags searched.
  Unrelated AR(1) series with coefficient 0.9 pass at 5% to 7%, against 54% if the
  samples are taken as independent.
- **`cross_recurrence_network` linked 95% of pairs when asked for 5%.**
- **`correlation_network` and `partial_correlation_network`** raised for
  `rule="epsilon"`. Weights are absolute correlations for every rule.
- **Community detection read distances as tie strengths**, for networks built from
  distances, so the farthest series were grouped first.
- **Moran's I had no valid z-score.** It divided by a fixed 0.1. It now uses the
  exact variance for normal data.
- **`min_clearance` on natural visibility graphs** measured from a level line and was
  often negative. It is now the gap under the line of sight.
- `compare_network_features` compared raw features, so the largest one decided and
  all series looked alike. Features are standardized first.
- `rqa_full` and `rqa_measures` leave the line of identity out.
- Density of transition networks counted loops and could reach 2. Triangle counts
  used only edges that pointed forward.
- CCM counted surrogates without a value in favour of significance.
- **`load_series_from_parquet_polars`** returned times and values of different length
  when a reading was not finite, lost the whole bucket around it, took an unknown
  `agg` for the mean and failed for text times or bounds with a time zone.
  `from_polars` named groups `"('a',)"`.
- Plots. The degree distribution lost its largest degree, the window feature map
  truncated integers and could not take a list of rows, undirected ordinal graphs
  lost counts, and `theiler_window` was ignored for nearest neighbours.
- **HVG was wrong whenever values repeat.** An intermediate sample equal to the
  lower end did not block, against the documented rule and Luque et al. (2009).
  `HVG().build([1, 1, 2])` returned the edge `(0, 2)`. The numba and Rust
  solvers shared the error. Continuous data is unaffected. Quantized sensors,
  meters and counts are not, and their mean degree was inflated toward 4. At
  0.1 resolution a gamma load of 88,000 points went from 4.00 to 3.64.
- **NVG gave two different graphs for the same series.** `NVG().build` let
  collinear samples see past each other while `build_windows` and the Rust
  degree path did not. All paths now follow Lacasa et al. (2008), in which a
  sample on the line of sight blocks. `HVG`, `NVG`, the plots, the statistics
  and the windows take their edges from one function,
  `core.visibility.edges.visibility_edges`. Checked against the definition on
  tied series and against `ts2vg`.
- **NVG was wrong for decimal data.** `[0.2, 0.3, 0.4]` and `[2, 3, 4]` gave
  different graphs, because 0.1 has no exact binary form and points on a line
  missed it by rounding. Of 300 random walks at one decimal, 279 had a wrong edge,
  about 1.4% of edges in all. Slopes are now compared within their rounding error,
  in the Rust and numba solvers, windows and cross-visibility. All 900 walks tried
  at one to three decimals match exact arithmetic. In the EIA file 4.4% of 350,053
  series lose links, and none gains one. NVG takes up to a third longer.
- **`temporal_asymmetry_index` was always zero.** It subtracted a score from
  the same score on the reversed series, and that score does not change under
  reversal. It is now the Jensen-Shannon divergence between the in-degree and
  out-degree distributions, a bounded form of the measure of Lacasa et al.
  (2012). `forward_backward_ratio` is always 1 for the same reason and is kept
  only for compatibility.

- **`RecurrenceNetwork` ignored `m`, `tau` and `metric`.** It accepted them and
  built the 1-D Euclidean network regardless. The series is now embedded, so a
  network with `m > 1` has `n - (m - 1) * tau` nodes and node `i` is the state
  that begins at sample `i`. It agrees with `reconstruct().recurrence()`. Calls
  without `m` give the same network as before, up to which of several equally
  distant neighbours k-NN keeps.
- **Recurrence windows ignored `rule`.** `build_windows(method="recurrence",
  rule="epsilon")` ran k-NN. `MultiscaleGraphs` and the plotly views did the
  same. All three also named an embedding of 3 that was never applied. The
  default is now no embedding, which is what they did.
- **`adaptive_recurrence_network` chose its threshold from the raw series.** It
  now measures the embedded states in the requested metric, so the target
  density is met.
- **`coupling_strength(method="cross_visibility")` did not measure coupling.**
  It reported how the end of one series meets the start of the next. It now
  uses the published cross-visibility graph and rises from about 0.3 for
  unrelated series to 1 for identical ones.
- `epsilon_recurrence_optimized` dropped coincident points for non-Euclidean
  metrics, and `knn_recurrence_optimized` could join a repeated point to
  itself. Unweighted adjacency entries are now 1, not 2 for mutual neighbours.

- **`TransitionNetwork` returned zero for every degree** when `output` was
  `"degrees"` or `"stats"`, and ignored `delay`. `symbolizer="equal_freq"` ran
  equal-width bins and now uses quantiles. `"kmeans"` did the same and is now
  rejected.

### Fixed
- **Scikit-learn's `clone`, cross-validation and grid search dropped builder options**
  of `NetworkFeatureExtractor` and `RollingNetworkFeatureExtractor`, and ran with the
  defaults.
- **A graph built with `output="stats"` or `"degrees"` converted to an empty graph.**
  `as_networkx()`, `adjacency_matrix()` and `edges_coo()` now raise.
- `run_dynamic_analysis` ignored misspelled options and unknown metrics.
- Unknown metrics in the Rust extension were taken for Euclidean and now raise.
- Leiden communities and `ts2net.networks.core.net_enn_approx` raised every time.
- **P-values in `ts2net.stats.null_models` are ranks.** They came from a normal
  approximation, which could report values far smaller than the number of
  surrogates supports. A metric that is constant over the surrogates no longer
  gets a huge z-score. Phase surrogates of data with repeated values now warn,
  because linear noise rounded to integers was rejected every time.
- Rust phase surrogates of odd length kept the original phase of the highest
  frequency. Seeded output changes for odd lengths.
- Two literature fixtures cited the wrong paper.
- `create_graph_builder("transition", ...)` always raised `TypeError`.
- `n_edges` was 0 for every builder with `output="degrees"`.
- `rule="radius"` was documented and always raised. It means `"epsilon"`.
- `RecurrenceNetwork(target_density=...)` in `ts2net.core` raised `TypeError`.
- `build_windows` turned every error into NaN and dropped misspelled options.
  Bad options now raise, and only a window with no usable samples is NaN.
- The experiment scripts put a developer checkout ahead of the installed
  package, so rerunning them could test old code. They take their data path
  from `ELEC_DATA_PATH`, `SPAIN_DATA_PATH` and `MOROCCO_DATA_PATH`, write
  beside themselves, run on current pandas and matplotlib, and stop on a
  failure instead of recording zeros. The ELEC figure drew random numbers in its
  sample panel and now draws real series. ELEC is rerun on a December 2026 download.
- **Repeated points no longer kill the interpreter.** The `kiddo` k-d tree
  panicked when more than 32 points shared a coordinate and the extension was
  built with `panic = "abort"`, so
  `build_windows(x, 256, method="recurrence")` on a quantized signal ended the
  process. The tree is replaced by one that splits by rank, and panics now
  unwind into Python exceptions. Column-major arrays passed to `cdist_dtw`,
  reversed views passed to `event_sync` and NaN passed to `iaaft` aborted too.
- `ts2net_rs.knn` padded its answer with node 0 when `k` was not below the
  number of points. It now raises `ValueError`.
- `false_nearest_neighbors` and `cao_e1_e2` reject non-finite series.
- `load_series_from_parquet_polars` works with polars 2, which removed `by`.
- `RollingNetworkFeatureExtractor` dropped feature names it did not know
  without saying so. It now raises `ValueError`.

### Added
- CI builds the documentation with warnings as errors and runs every example. A test
  runs the Python blocks of the README and the guides.
- **`NVG().build(x, t=times)`** for uneven sampling, with numbers or dates.
- **`docs/energy.rst`** and `examples/energy_gallery.py`, a worked guide on ERCOT and
  EIA data. `benchmarks/science/energy.py` tests 3,822 energy series against linear
  noise. The skew of monthly steps finds more than the graph features do.
- `SINDyResult.predict()`, `jacobian()` and `simulate()` work on every fit.
  `sindy_jacobian_network` used to fail with the Rust backend.
- **`ts2net.window_features()`** computes nine graph features per window, ten
  with path length, for one or many channels in a single parallel Rust call.
  It takes NumPy, pandas, polars and Arrow input. A window with a missing
  sample is NaN, so rows keep their place in time.
- **`ts2net.multivariate.multichannel_visibility()`**, a visibility layer per
  channel with average edge overlap and interlayer mutual information (Lacasa,
  Nicosia and Latora 2015).
- **`ts2net.multivariate.joint_recurrence()`** for any number of channels, each
  with its own embedding, thresholded at a target recurrence rate.
- **`ts2net.multivariate.cross_visibility()`**, the published cross-visibility
  graph (Mehraban et al. 2013). The older `cross_visibility_graph()` places one
  series after the other and looks across the seam, which does not measure
  coupling. It keeps its behaviour and now says so.
- **`ts2net.stats.visibility_test()`** tests graph features against a linear null
  that respects rounding and skew, with adjustment for several features.
- **`ts2net.stats.coupling_test()`** tests alignment of two series against time
  shifts.
- **`ts2net.stats.hvg_expected_edges()`**, the exact expectation for randomly
  ordered values with repeats, and `degree_exponent()`.
- `benchmarks/science` measures the size and power of those tests and compares
  graph features with simple statistics on engine and bearing data. The graph
  features do not win. See `docs/methods/inference.rst`.
- `benchmarks/bench_visibility.py` times two checkouts against each other.

### Removed
- `iAAFT`, `motif_zscores` and `link_significance_from_D` of `ts2net.stats`, which were
  second or meaningless versions of `iaaft`, `motif_zscore` and `corr_sig`.
- The `spain_hvg_mean_degree` validation fixture. It checked a stored output of
  the old solver against a range that output had suggested.

### Changed
- **`import ts2net` takes about half a second**, down from 2.5. Names load when
  first used.
- Causal analysis moved from the stable to the experimental tier. Granger tests no
  longer need statsmodels.
- `ts_dist(method="dtw")` rejects options it does not know.
- Recurrence networks come from one Rust kernel for all three metrics.
- **`HVG` and `NVG` use the Rust core.** They previously ran numba and passed
  every edge through NetworkX. HVG is about 100 to 200 times faster at 100,000
  points and NVG 500 to 1,300 times faster at 10,000. See `BENCHMARKS.md`.
- NVG searches from the higher end of each edge and skips blocks that cannot be
  visible. Expected cost is O(n log n) on irregular series.
- `IncrementalHVG.append` is O(1) amortized. It rescanned the whole series.
- Long-running Rust functions release the GIL.

### Added
- **`ts2net.reconstruct()`** -- the reconstructed state space as a first-class
  object, owning the delay-embedding convention that was previously written out
  in five places. Chooses the delay (mutual information first minimum, or
  autocorrelation first zero) and the dimension (false nearest neighbours,
  corroborated by Cao E1/E2) by named rules, and reports when it could not:
  white noise returns *no finite embedding dimension found* rather than a
  fallback presented as a result. Lorenz reconstructs in 3 dimensions at delay
  16, a sine in 2.
- **`ts2net.ccm()` and `ts2net.ccm_test()`** -- convergent cross mapping with
  surrogate-backed significance. Reports five claims separately (correlated,
  predictive, convergent, asymmetric, significant) because CCM is evidence for
  only some of them, and marks significance as untested rather than false when
  no null was run. A Theiler window defaulting to the embedding delay
  suppresses the autocorrelation trap. Validated on the coupled logistic system
  of Sugihara et al. (2012): forward skill 0.981 against backward 0.590 where
  the Pearson correlation is 0.147.
- **Delay selection** (`ts2net_rs.select_delay`, `mutual_information_curve`,
  `autocorrelation_curve`). The two rules disagree by an order of magnitude on
  a chaotic attractor, so the rule used is carried in the result.
- **`ts2net_rs.knn`/`radius` now support up to 16 dimensions**, raised from 6,
  which was below what the package's own embedding routines produce and below
  what cross mapping needs.

### Fixed
- **`recurrence_quantification` ignored `m` and `tau`.** They reached the
  builder and the epsilon search but not the matrix the RQA was measured on, so
  asking for an 8-dimensional embedding returned RQA bit-identical to
  1-dimensional, with no warning. `recurrence_matrix` now takes optional `m`
  and `tau`; omitting them is bit-identical to the previous behaviour, and the
  embedded path agrees exactly with `StateSpace.recurrence`. **This changes
  results for any caller that passed `m` or `tau`.**

### Fixed
- **The NumPy fallbacks for `false_nearest_neighbors` and `cao_e1_e2` now
  work.** Both took neighbour indices computed on the m-dimensional embedding,
  which has `n-(m-1)*tau` rows, and used them to index the (m+1)-dimensional
  embedding, which has `tau` fewer, so both always failed -- with `IndexError`
  or a broadcast `ValueError` depending on the data. `false_nearest_neighbors`
  had a second defect: `np.linalg.norm` without `axis=` returned a scalar where
  the criterion needs one ratio per point, collapsing the result to 0.0 or 1.0
  for the whole series. Both now embed at the common length `n - m*tau` as the
  Rust path does. FNN is bit-identical to Rust across three signals and three
  parameter settings; Cao agrees to 3.5e-11 (summation order). Reachable only
  when the compiled extension is absent, so no default behaviour changes.

### Added
- **Audit: state-space reconstruction** (`docs/audits/state_space_reconstruction_audit.md`,
  `tests/test_state_space_reconstruction.py`). Characterization and design only;
  no production change. The five delay-embedding implementations all share one
  convention and agree. The Rust FNN and Cao paths are validated against systems
  with known embedding dimension (sine unfolds at 2, Lorenz at 3, white noise
  never; Cao E2 ~1.14 for noise vs ~0.04 for Lorenz). Two defects captured, not
  fixed: the NumPy fallbacks for `false_nearest_neighbors` and `cao_e1_e2` both
  index the (m+1)-dimensional embedding with neighbour indices from the
  m-dimensional one and always fail, and the FNN fallback additionally collapses
  a per-point criterion to a scalar. Neither is reachable while the extension is
  installed. Documents the absence of any delay (tau) selection, which blocks a
  no-argument `reconstruct()`, and the six-dimension ceiling on
  `ts2net_rs.knn`/`radius`.

### Added
- **Median-heuristic spectral bandwidth, opt-in.**
  `node_roles_spectral(..., gamma="median")` selects
  `roles.median_heuristic_gamma`, which sets `sigma**2` to the median squared
  distance between rows (Gretton et al., JMLR 2012). **The default is
  unchanged**: the measurements in `docs/audits/spectral_bandwidth_policy.md`
  show it is not better-conditioned (affinity spread 0.3028 vs 0.3181) nor more
  seed-stable (0.816 vs 0.824) than the fixed `DEFAULT_SPECTRAL_GAMMA`, and it
  degenerates on 5 of 20 corpus graphs where more than half of all node pairs
  coincide. Changing a default needs evidence the new behaviour is better, not
  just more sophisticated.

### Added
- **Explicit feature weighting.** `role_features_extended`, `node_roles_kmeans`
  and `node_roles_spectral` accept a `weights` mapping applied after
  standardization; the default is uniform. The pre-v2 schema's duplicated
  columns were exactly a weight vector -- duplicating a standardized column
  contributes `(dx)^2` twice to a squared distance, which equals a multiplier
  of `sqrt(2)` -- so `feature_schema.V1_EQUIVALENT_WEIGHTS` reproduces the old
  geometry from the new columns to 1.8e-15. It documents what the old schema
  did and is not a recommended setting.

### Changed
- **BREAKING: `role_features_extended` now returns nine columns, not twelve.**
  `ego_edges`, `ego_density` and `core_score` were exact aliases of
  `triangles`, `clustering` and `core_number`, so the matrix carried nine
  independent signals in twelve columns and silently weighted three of them
  double in every Euclidean distance. The columns are removed; the order of
  the survivors is unchanged and is declared by
  `ts2net.networks.feature_schema.ROLE_FEATURES_V2`. `wedges` is retained and
  documented as derived: it is `C(degree,2) - triangles` but quadratic in
  degree, so it spans a direction neither parent does. No replacement feature
  was invented to restore a width of twelve.

  This changes `node_roles_kmeans` and `node_roles_spectral` output; see
  `docs/audits/role_schema_v2_design.md` for the measured effect (median
  KMeans ARI 0.910, min 0.424 against the old schema). No legacy path is
  provided: the functions sit in no stability tier, the package is pre-1.0,
  the module was unimportable in every released version, and nothing is
  serialized. `ROLE_FEATURES_V1` remains in `feature_schema` as the documented
  record of what the old columns were.

  The private helpers `_ego_edges_per_node`, `_egonet_density`,
  `_core_number` and `_core_periphery_scores` are removed with their columns.
  `ts2net_rs.ego_edge_counts` and `ts2net_rs.core_numbers` remain part of the
  Rust graph API and are still tested against networkx.

### Changed
- **Spectral kernel bandwidth is now a named policy, not a function of matrix
  width.** `node_roles_spectral` derived `gamma = 1 / X.shape[1]`, which made
  the number of feature columns a hyperparameter of the clustering algorithm:
  adding or removing a column silently retuned the kernel. It now uses
  `ts2net.networks.roles.DEFAULT_SPECTRAL_GAMMA`, pinned to the historical
  `1/12`. **This change is a no-op on its own** -- the feature matrix has
  twelve columns, so the old rule already yielded `1/12` -- and exists so that
  the following schema change alters the feature geometry and nothing else.

### Added
- **`ts2net.networks.feature_schema`** -- an authoritative, inspectable
  definition of the role-feature columns. Column order previously existed only
  implicitly across two modules, so nothing could state what a given column
  meant. `ROLE_FEATURES_V1` records the shipped twelve columns with each one's
  mathematical definition, units and provenance; `ROLE_FEATURES_V2` proposes a
  nine-column non-redundant schema. **v2 is not produced by any public
  function yet and no default has changed.**
- **Schema/bandwidth design study** (`docs/audits/role_schema_v2_design.md`,
  reproduce with `scripts/experiment_role_schema.py`). A four-way factorial
  separates the feature-schema effect from the spectral kernel-bandwidth
  effect, which are currently confounded because `node_roles_spectral` sets
  `gamma = 1 / X.shape[1]`. Holding gamma fixed, de-duplication still changes
  6 of 11 well-posed graphs (median ARI 0.863); holding the schema fixed,
  1/12 -> 1/9 leaves 8 of 11 unchanged; the two interact, with per-graph
  differences up to 0.882, and the naive migration that changes both at once
  is the worst of the four cells. `gamma = 1 / X.shape[1]` is traced to
  scikit-learn's `rbf_kernel` default, present verbatim since the initial
  commit with no comment, test or reference; note `SpectralClustering`'s own
  gamma default is 1.0, materially different.

### Fixed
- **Role features are deterministic again; standardization happens exactly once.**
  `_role_features_basic` standardized its seven columns and
  `role_features_extended` standardized the concatenation again. Each pass
  divided by `std + 1e-12`. For a mathematically constant column the raw spread
  is floating-point residue near 1e-15: the first pass's epsilon dominated it,
  the second did not, and the residue was renormalized to unit variance. Since
  `eigenvector_centrality_numpy` starts ARPACK from a random vector, identical
  graphs produced feature matrices differing by up to 3.48. Standardization now
  has a single owner, `ts2net.networks._standardize.standardize`, and a
  numerically degenerate column standardizes to exactly `0.0` under a
  scale-aware criterion rather than being rescaled. Repeated-call spread on
  `cycle_20` and `complete_12` goes from 3.26/3.48 to exactly 0.0, and 20/20
  corpus graphs are now reproducible. Node distances are unchanged on every
  graph where the old pipeline was deterministic, and cluster assignments are
  identical wherever nodes are structurally distinguishable.
  `ts2net.networks.communities.node_roles` gets the same degeneracy handling,
  since it shares the feature builder. **No feature column was removed, no
  ordering changed, no clustering default altered.**

### Added
- **Audit: `role_features_extended` feature matrix** (`docs/audits/role_features_audit.md`,
  reproduce with `scripts/audit_role_features.py`). Characterization only; no
  production behaviour changed. Findings: the twelve columns span at most nine
  independent directions, because `ego_edges` is exactly `tri`, `ego_density`
  is exactly `cc`, and `core_score` is `core` rescaled — which standardization
  erases. The aliasing acts as an undocumented weight of 2 on the triangle,
  clustering and coreness signals, shifting node distances 6–11% and changing
  cluster assignments (KMeans ARI as low as 0.424, spectral 0.118). Separately,
  standardization is applied twice, which rescales numerically constant columns
  to unit variance and makes the function non-deterministic on vertex-transitive
  graphs (spread up to 3.48 across identical calls).

### Fixed
- **`ts2net.api` return annotations now resolve.** The four `adjacency_matrix`
  methods were annotated `"Union[csr_matrix, coo_matrix, ...]"` with neither
  name imported, so `typing.get_type_hints()` raised `NameError` and no static
  checker could resolve them. `scipy.sparse` is already imported during
  `import ts2net`, so the import is free.

### Added
- **Lint-debt baseline (`make lint`, `make lint-debt`, `make lint-baseline-update`).**
  `ruff check .` reported 6261 inherited findings, so `make check` could not
  pass and a genuine regression could hide among them. The debt is now frozen
  in a committed `.lint-baseline.json` and enforced per file *and* per rule: a
  change may not add a finding, even to an already-failing file, and the global
  total may never rise. `make lint-debt` keeps the full outstanding total in
  view. Investigation found nothing incorrectly in scope -- no generated,
  vendored, untracked or build-artifact files -- so no paths were excluded.
  The first cleanup slice took `ts2net/api.py` from 182 findings to 56 and the
  committed baseline from 6261 to 6135.

### Fixed
- **`ts2net.networks.roles` works for the first time.** The module imported
  `ts2net.networks.utils`, which has never existed in any commit, so it raised
  on import and nothing in the package referenced it. The import was also
  unused (`SKMixin` is never referenced in the module) and is removed. It now
  imports, is exported from `ts2net.networks`, and its Rust fast path executes:
  `ego_edge_counts` and `core_numbers` are implemented in the Rust graph API on
  the shared adjacency builder, and `node_triangles` is served by the existing
  `triangles_per_node` rather than adding a second name for the same result.
  The fallback no longer catches bare `Exception`: only the extension being
  absent falls back to networkx, while a missing binding now raises.
- **`triangles_per_node` returns the conventional triangle count (BREAKING:
  numerical output changes).** It returned twice `networkx.triangles`: the edge
  sweep visits each triangle at a node once per incident edge, and a node lies
  on two edges of every triangle containing it. Results are now pinned to
  `networkx` on hand-computed and random graphs. No legacy variant is provided
  because the function had no caller anywhere in the repository -- it is
  defined in `ts2net.core.core_rust`, is not re-exported from `ts2net.core`,
  and no test, example or doc referenced it.
- **`iaaft` now implements IAAFT (BREAKING: numerical output changes).** The
  rank-matching step assigned the working series' *own* sorted values instead
  of the original's, so the surrogate carried the original's rank ordering but
  never restored its amplitude distribution -- the defining property of the
  iterative amplitude-adjusted Fourier transform. Both the Rust path and the
  NumPy fallback were affected and both are fixed. Surrogates are now exact
  permutations of the input whose power spectrum converges on the input's.
  Any p-value or null distribution computed with `method="iaaft"` changes.
  The docstring in `ts2net.stats.null_models` claiming IAAFT "preserves power
  spectrum and distribution" is now accurate; before, it was not.

### Added
- **`ts2net_rs.ego_edge_counts`** and **`ts2net_rs.core_numbers`** -- edges
  within each node's ego network, and k-core numbers. Both match `networkx`
  (`subgraph(neighbors).number_of_edges()` and `core_number`) and are built on
  the same `build_adj` as the other graph metrics.
- **Dependency-purity gate.** `ts2net_rs/tests/dependency_purity.rs` and a CI
  step assert that a `default-features = false` build of `ts2net_rs` contains
  no `pyo3` and no `numpy`. The Rust library being consumable without Python is
  now a checked contract rather than a property that happens to hold. CI also
  runs `cargo check` in both feature configurations and the Rust test suite,
  which it previously never did despite installing a Rust toolchain.
- **`iaaft_legacy`** (`ts2net.stats.iaaft_legacy`, `ts2net_rs.iaaft_legacy`) --
  the pre-fix algorithm, retained solely to reproduce previously published
  results. It is not IAAFT and should not be used for new work. Verified
  bit-identical to the pre-fix implementation.
- **Reports (`ts2net.reports`)**: `GraphReport`, `EdgeExplanation`, `NodeRoleSummary`, `DynamicChangeReport`, `DecisionPackage`, `build_graph_report()`, `build_decision_package()`.
- **Domain recipes**: `examples/recipes/` — industrial, energy, finance, observability, healthcare (synthetic + real-data variants).
- **Real-data recipes**: `energy_spain_real.py` (Spain meter panel + ItalyPowerDemand UCR), `finance_fred_real.py` (bundled FRED-style macro panel).
- **DecisionPackage walkthrough**: `examples/decision_package_walkthrough.py`.
- **Proof artifacts**: multi-dataset `benchmarks/when_graphs_win.py` narrative benchmark report.
- **Bundled datasets**: `fred_macro_panel` in `ts2net.datasets.registry`, `ts2net/datasets/data/fred_panel.csv`.
- **Adoption docs**: `docs/method_chooser.md`, `docs/comparisons.md`, `examples/GALLERY.md`, `docs/API_STABILITY.md`, `MIGRATION.md`, `docs/adoption.rst`.
- **API tiers**: `ts2net.api_tiers` stable/experimental/deprecated lists; `tests/test_api_tiers.py`.
- **Recipe notebooks**: `examples/recipes/*.ipynb` for all five domain workflows.

### Changed
- Roadmap refocused from method expansion to product proof (reports, recipes, adoption).
- v1.0 target: freeze core API; see migration guide.
- v0.3 typing CI extended to `causal/summary`, `dynamic/summary`, `datasets/ucr`.
- `when_graphs_win.py` now compares all bundled UCR datasets with rollup narrative.

## [0.9.0] - 2026-06-14

### Added
- **Core graph expansion (`ts2net.graphs`)**: correlation, similarity, recurrence RQA, SAX/entropy symbolization, event networks, multiplex visibility, adaptive/cross recurrence.
- **Causal workflow (`ts2net.causal`)**: `run_causal_analysis()` with lag search, permutation/bootstrap confidence, confounder adjustment, and plain-language reports.
- **Causal discovery**: PC and FCI algorithms with lag-expanded time-series adapters (`pc_timeseries_network`, `fci_timeseries_network`).
- **Directed visibility asymmetry**: irreversibility and temporal-asymmetry metrics from directed HVG.
- **ML integration (`ts2net.sklearn`, `ts2net.ml`)**: `NetworkFeatureExtractor`, rolling features, feature selection, baseline comparisons, PyG/DGL adapters.
- **Dynamic analytics (`ts2net.dynamic`)**: `run_dynamic_analysis()` with regime detection, anomaly scores, community tracking, and node role evolution.
- **Scale & performance (`ts2net.scale`)**: streaming window iterators, chunk/Parquet readers, `IncrementalHVG`, approximate kNN, performance contracts, sparse CSR helpers.
- **Install extras**: `[ml]`, `[pyg]`, `[dgl]`, `[tsfresh]`, `[pipeline]`, `[approx]`.
- Examples: causal workflow, ML integration, dynamic analytics, causal discovery, scale streaming; Binder notebook for Spain meter case study.
- CI benchmark smoke test (`TS2NET_CI_SMOKE=1`).

### Changed
- Consolidated `horizons.md` and `ROADMAP.md` into a single `ROADMAP.md`.
- `build_windows()` supports `n_jobs` and `streaming=True`.
- `similarity_network()` supports `approximate=True` with auto-threshold for large panels.
- Slimmed core dependencies; optional features moved to extras.

### Fixed
- `soft_dtw_distance` returns 0 for identical series and clamps negative numerical noise.
- Lazy YAML import in `PipelineConfig.from_yaml()` when `[pipeline]` extra is not installed.

## [0.8.0] - 2026-05-15

### Fixed
- `cdist_dtw`: `usize::MAX` integer overflow caused all off-diagonal distances to return
  `inf`. When `band=None`, `i + usize::MAX` wrapped to 0 in release mode, making the
  inner loop body unreachable. Fix: explicit `match band` sets `jmax = m` directly for
  the unbounded case, with no arithmetic on `usize::MAX`.
- `cdist_dtw`: keyword argument `band=2` caused a segfault on Python 3.14 under
  PyO3 0.19. Root cause: `Option<usize>` keyword extraction was broken in that version.

### Changed
- Upgraded PyO3 0.19 → 0.28 (adds Python 3.14 support, fixes keyword-arg segfault).
- Upgraded numpy crate 0.19 → 0.28. Migrated all array return paths to Bound API:
  `into_pyarray(py).unbind()`, `from_vec(py, v).unbind()`.
- Removed direct `ndarray` dependency from `ts2net_rs/Cargo.toml`; switched import to
  `use numpy::ndarray` so lib.rs always uses the same ndarray version as numpy,
  eliminating the 0.15/0.17 type-split that broke CI on Python 3.12/3.13.
- `cdist_dtw` `band` parameter type changed from `Option<usize>` to `Option<u64>` at
  the Python boundary for reliable FFI across all Python versions.

### Added
- Strengthened `test_dtw_distance`: now asserts off-diagonal values are finite and
  positive. Previous test only checked shape and symmetry, which passed even when all
  off-diagonal values were `inf`.

## [0.6.0] - 2024-12-20

### Added
- BSTS (Bayesian Structural Time Series) decomposition and residual topology analysis
  - `ts2net.bsts` module with `decompose()`, `features()`, and `BSTSSpec`
  - Structural decomposition (level, trend, seasonal components)
  - Residual network analysis (HVG, NVG, transition on residuals)
  - Windowed analysis support for long series
  - YAML pipeline integration for BSTS
- Comprehensive test suite for correctness and invariants
  - Hard correctness tests comparing fast vs naive O(n²) implementations
  - Property-based tests for pathological ties (repeated values)
  - Cross-platform determinism tests
  - End-to-end pipeline tests with known fixtures
  - Performance regression tests
  - Data hygiene tests
- PyPI publishing workflow improvements
  - Triggers on version tags in addition to GitHub releases
  - Setup documentation (`PYPI_SETUP.md`)

### Changed
- Explicit tie-breaking rules documented for HVG and NVG
- Improved test coverage and organization

### Fixed
- Fixed indentation error in recurrence.py
- Fixed NVG test unpacking (4-value return)
- Fixed pipeline determinism test (sort results for comparison)

## [0.5.0] - 2024-12-19

### Added
- Real-world example using FRED economic data (`examples/example_fred_data.py`)
  - Fetches GDP, Unemployment Rate, and CPI from FRED
  - Demonstrates proximity networks from sliding windows
  - Network visualizations with signalplot
- Pre-push git hook for automated testing before pushing to main
- Examples documentation page (`docs/examples.rst`)
- `examples/images/` directory for generated visualizations
- Pre-push testing setup documentation

### Changed
- Restricted Python version support to 3.12+ (removed 3.9-3.11)
- Updated CI workflows to test only Python 3.12 and 3.13
- Simplified test suite (removed parity tests, reduced unit test verbosity)
- Updated documentation to use new API (`build()` instead of `fit_transform()`)
- Updated ReadTheDocs configuration to use Python 3.12
- Improved network visualizations with better styling and statistics

### Fixed
- Fixed RecurrenceNetwork and TransitionNetwork parameter mapping in API wrapper
- Fixed floating-point precision issues in distance tests
- Fixed approximate k-NN tests to handle feature matrices correctly
- Fixed MIC tests to properly check for minepy availability
- Fixed z-score normalization test expectations

### Removed
- Parity testing framework (R dependency removed)
- Redundant test files (`tests_visibility.py`, `tests_recurrance.py`, etc.)
- Duplicate `wheels.yml` workflow (using trusted publishing instead)

## [0.4.0] - 2024-12-19

### Added
- Initial release with core functionality
- Time series to network conversion using various methods
- Visibility graph algorithms (HVG, NVG)
- Recurrence network support
- Transition networks
- Multivariate time series support
- Rust bindings for performance-critical operations
- CLI interface
- Comprehensive test suite

### Changed
- Project structure optimized for distribution
- Documentation setup with Sphinx

[Unreleased]: https://github.com/kylejones200/ts2net/compare/v0.10.1...HEAD
[0.10.1]: https://github.com/kylejones200/ts2net/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/kylejones200/ts2net/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/kylejones200/ts2net/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/kylejones200/ts2net/releases/tag/v0.8.0

