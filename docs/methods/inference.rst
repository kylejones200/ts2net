Inference on visibility graphs
==============================

A graph statistic means little until it is compared with what a dull series of
the same length and the same values would give. ``ts2net.stats`` has an exact
expectation and three tools built on surrogates.

What an HVG can see
-------------------

A horizontal visibility graph depends only on the order of the values. Any
increasing transform of the series leaves it unchanged. A change in amplitude or
in the shape of the distribution is therefore invisible to it, unless order
changes too. A natural visibility graph is unchanged by shifting and scaling
the series, so it does not see amplitude either. Track the standard deviation
beside any graph feature.

The mean HVG degree of a long aperiodic series without repeats is 4, for noise
and for chaos alike (Luque et al. 2009). It carries information only through
length, repeats and periodicity.

Exact expectation with repeated values
--------------------------------------

``hvg_expected_edges(x)`` is the number of edges averaged over every ordering of
the values of ``x``. For each distinct value :math:`v`, let :math:`G` be the
number of samples at or above it and :math:`G'` the number strictly above. Then

.. math::

   E[\text{edges}] = \sum_v \left( G - 1 - \frac{G'(G' - 1)}{G} \right)

which reduces to :math:`2n - 2H_n` when all values differ. A long fair coin
sequence has mean degree 2.5, not 4. The formula was derived for this package and is
tested against full enumeration of small samples.

Tests
-----

``visibility_test(x)`` compares features with a linear null, meaning a Gaussian
process with the spectrum of ``x`` mapped by rank onto the values of ``x``.
Rejection means that something beyond autocorrelation is present. It does not
say what. With ``null="independent"`` the values are shuffled instead.

Mapping by rank whitens a surrogate, badly so for rounded data. The spectrum is
adjusted until the mapped surrogates match the data, in the spirit of Schreiber
and Schmitz (1996) but at the level of the ensemble, so that each surrogate is
still a fresh draw.

``coupling_test(x, y)`` shifts one series in time. Each series keeps all of its
own structure and only the alignment is lost.

``degree_exponent(x)`` describes the tail of the HVG degree distribution, which
is ln(3/2) for independent values. Correlated noise and chaos were proposed to
fall on opposite sides (Lacasa and Toral 2010). Ravetti et al. (2014) found many
exceptions, so it is offered as a description and not as a classifier.

Rejection rates
---------------

At a nominal 5%, from 1,000 series each. The first block should be 5% or less
and the second as high as possible.

Linear processes

.. csv-table::
   :header: "Process", "Samples", "Degree entropy", "Irreversibility", "Clustering", "Any, adjusted"

   "independent Gaussian", "256", "0.038", "0.046", "0.033", "0.039"
   "independent Gaussian", "1024", "0.054", "0.060", "0.045", "0.057"
   "independent integers 0-3", "256", "0.031", "0.051", "0.037", "0.039"
   "independent integers 0-3", "1024", "0.035", "0.048", "0.037", "0.042"
   "AR(1) 0.8", "256", "0.037", "0.052", "0.028", "0.045"
   "AR(1) 0.8", "1024", "0.036", "0.054", "0.026", "0.053"
   "AR(1) 0.8, exponentiated", "256", "0.037", "0.052", "0.028", "0.045"
   "AR(1) 0.8, exponentiated", "1024", "0.036", "0.054", "0.026", "0.053"
   "AR(1) 0.8, rounded", "256", "0.018", "0.046", "0.036", "0.049"
   "AR(1) 0.8, rounded", "1024", "0.014", "0.058", "0.029", "0.046"
   "AR(1) 0.8, floored at zero", "256", "0.023", "0.052", "0.012", "0.031"
   "AR(1) 0.8, floored at zero", "1024", "0.029", "0.063", "0.025", "0.035"
   "AR(2) oscillation", "256", "0.075", "0.059", "0.036", "0.087"
   "AR(2) oscillation", "1024", "0.060", "0.042", "0.038", "0.065"
   "AR(2) oscillation, rounded", "256", "0.067", "0.051", "0.055", "0.084"
   "AR(2) oscillation, rounded", "1024", "0.052", "0.046", "0.052", "0.063"
   "AR(1) 0.95, rounded", "256", "0.109", "0.034", "0.066", "0.102"
   "AR(1) 0.95, rounded", "1024", "0.068", "0.053", "0.038", "0.060"
   "AR(1) 0.95, rounded to even", "256", "0.103", "0.022", "0.041", "0.058"
   "AR(1) 0.95, rounded to even", "1024", "0.038", "0.052", "0.019", "0.036"

Nonlinear or irreversible processes

.. csv-table::
   :header: "Process", "Samples", "Degree entropy", "Irreversibility", "Clustering", "Any, adjusted"

   "logistic map", "256", "0.749", "1.000", "1.000", "1.000"
   "logistic map", "1024", "1.000", "1.000", "1.000", "1.000"
   "Henon map", "256", "0.449", "1.000", "0.995", "1.000"
   "Henon map", "1024", "1.000", "1.000", "1.000", "1.000"
   "GARCH(1,1)", "256", "0.054", "0.053", "0.056", "0.081"
   "GARCH(1,1)", "1024", "0.094", "0.067", "0.076", "0.120"
   "shot noise", "256", "1.000", "1.000", "0.489", "1.000"
   "shot noise", "1024", "1.000", "1.000", "0.970", "1.000"
   "shot noise, 0.5 resolution", "256", "0.961", "1.000", "0.919", "1.000"
   "shot noise, 0.5 resolution", "1024", "1.000", "1.000", "1.000", "1.000"

Rates for degree entropy run above 5% on short oscillating or strongly
persistent series and approach it as the series lengthens. Irreversibility stays
near 5% throughout, so prefer it when the series is short.
GARCH noise, whose nonlinearity lies in its variance, is almost invisible to an
HVG.

``coupling_test`` on pairs of AR(1) series of 400 samples, 300 pairs each

.. csv-table::
   :header: "True correlation", "Rounded", "Mutual information", "Edge overlap", "Joint recurrence"

   "0.0", "no", "0.05", "0.05", "0.04"
   "0.0", "yes", "0.04", "0.04", "0.07"
   "0.2", "no", "0.32", "0.72", "0.13"
   "0.2", "yes", "0.25", "0.48", "0.17"
   "0.4", "no", "0.93", "1.00", "0.62"
   "0.4", "yes", "0.87", "0.98", "0.68"
   "0.7", "no", "1.00", "1.00", "1.00"
   "0.7", "yes", "1.00", "1.00", "1.00"

Limits
------

- Every null assumes a stationary series. A trend or a level shift will be
  reported as significant.
- A significant result is evidence against the null and not evidence for chaos.
- ``generate_surrogate(method="phase")`` does not repeat values. On rounded data
  it rejected linear noise every time for degree, entropy and clustering, and
  now warns.

Do graph features help on failure data?
---------------------------------------

On the two failure data sets tried here, no. ``benchmarks/science/evidence.py``
gives graph features and plain statistics the same windows, models and splits.

**Turbofan engines, C-MAPSS FD001** (Saxena et al. 2008). Windows of 30 cycles
from 100 engines, telling windows with at least 125 cycles left from later ones.
Ten-fold cross-validation keeps each engine on one side. Area under the ROC curve
for the random forest

.. csv-table::
   :header: "Features", "100 to 125 left", "75 to 100 left", "50 to 75 left", "25 to 50 left", "0 to 25 left"

   "Sensor means", "0.635", "0.760", "0.889", "0.965", "0.999"
   "Slopes and standard deviations", "0.670", "0.817", "0.974", "0.999", "1.000"
   "Both of the above", "0.693", "0.872", "0.990", "1.000", "1.000"
   "HVG features", "0.537", "0.562", "0.654", "0.746", "0.890"
   "NVG features", "0.481", "0.471", "0.486", "0.535", "0.587"
   "HVG and NVG", "0.518", "0.549", "0.639", "0.735", "0.874"
   "Everything", "0.675", "0.862", "0.987", "1.000", "1.000"

Adding graph features to the simple ones never raised the score for either
model, and lowered it by up to 0.05. The faults in this simulation appear first
as a drifting level, and these features ignore level by construction.

**Bearings, CWRU**, 48 kHz drive-end recordings, windows of 2,048 samples. Each
window is multiplied by a random gain, as if the sensors were uncalibrated.
Detection is tested on a motor load not trained on. Naming the damaged part is
tested on a fault size not trained on, which means different bearings, and
chance is 0.33. Random forest

.. csv-table::
   :header: "Features", "Damage, AUC", "Damaged part, balanced accuracy"

   "Standard deviation, peak", "0.850", "0.270"
   "Skewness, kurtosis, crest factor", "0.945", "0.211"
   "Autocorrelation, permutation entropy, asymmetry", "1.000", "0.287"
   "All simple", "1.000", "0.300"
   "HVG", "0.943", "0.240"
   "NVG", "1.000", "0.249"
   "Everything", "1.000", "0.289"

NVG features detect damage under unknown gain, and so do two autocorrelations
and permutation entropy. No feature set names the damaged part in a bearing it
has not seen. Smith and Randall (2015) describe the peculiarities of these
recordings. Detection here also separates one test campaign from another, so
read it as an upper bound.

**Known changes.** Best single feature of each family, area under the ROC curve,
512 samples per window

.. csv-table::
   :header: "Change", "Simple", "HVG", "NVG"

   "10% more variance", "0.77 (std)", "0.53", "0.53"
   "heavier tails, same order", "1.00 (std)", "0.53", "0.91"
   "AR(1) 0.6 to 0.7", "0.98 (lag1)", "0.77", "0.88"
   "noise to chaos, same values", "1.00 (permutation entropy)", "1.00", "1.00"
   "time reversed", "1.00 (asymmetry)", "0.55", "0.55"
   "10% of samples are spikes", "1.00 (std)", "0.97", "0.86"

The graph features win nowhere. They cannot tell a series from its reverse,
because ``irreversibility`` has the same value for both. They match the best simple statistic when noise
turns to chaos with the same values. Their case rests on that kind of change and on
interpretation, not on detection rates.

Is energy data more than linear noise?
--------------------------------------

Yes, and a plain statistic shows it better than a graph does.
``benchmarks/science/energy.py`` takes monthly EIA series and North Dakota wells,
removes trend and season, and tests each against linear copies of itself. Share of
series flagged at 5%, with one linear copy of each as the control

.. csv-table::
   :header: "Series", "Count", "Graph irreversibility", "Control", "Skew of steps", "Control", "Sharp rises", "Sharp falls"

   "Retail price", "247", "0.053", "0.065", "0.275", "0.036", "0.178", "0.097"
   "Retail sales", "243", "0.049", "0.021", "0.189", "0.016", "0.078", "0.111"
   "Fuel cost to generators", "122", "0.115", "0.016", "0.205", "0.057", "0.090", "0.115"
   "Generation, state and region", "1,500", "0.079", "0.045", "0.309", "0.055", "0.208", "0.101"
   "Generation, single plants", "1,500", "0.123", "0.047", "0.313", "0.052", "0.209", "0.104"
   "Fuel stocks", "27", "0.333", "0.074", "0.593", "0.074", "0.222", "0.370"
   "Oil rate, single wells", "183", "0.060", "0.055", "0.366", "0.082", "0.295", "0.071"

Skew flags about two to six times as many series as graph irreversibility. Degree
entropy and clustering flag at most 12% of any group. Series in a group share
regions, fuels and weather, so these shares describe the group and are not
independent trials. Results by fuel and figures are in :doc:`../energy`.

What lowers the mean degree in the EIA data
-------------------------------------------

Mean HVG degree over 350,053 monthly series is 3.374. The shortfall from 4 has
three parts of similar size

.. csv-table::
   :header: "Series", "Count", "Observed", "Lost to length", "Lost to repeats", "Lost to order"

   "all", "350,053", "3.374", "0.185", "0.224", "0.216"
   "no repeats", "93,744", "3.674", "0.212", "0.000", "0.113"
   "up to 10% repeats", "114,105", "3.680", "0.175", "0.004", "0.141"
   "10-50% repeats", "68,356", "3.395", "0.177", "0.123", "0.305"
   "over 50% repeats", "73,848", "2.501", "0.175", "0.943", "0.380"

Order is the only part that says anything about dynamics. Compare a mean degree
with ``2 * hvg_expected_edges(x) / len(x)`` and not with 4.

Reproduce
---------

.. code-block:: bash

   python benchmarks/science/calibration.py
   CWRU_DIR=... CMAPSS_DIR=... python benchmarks/science/evidence.py
   ELEC_DATA_PATH=... python benchmarks/science/elec_ties.py
   ELEC_DATA_PATH=... WELLS_PATH=... python benchmarks/science/energy.py

Results are stored in ``benchmarks/science/results``. The data sets are not
redistributed.

References
----------

- Lacasa, L., & Toral, R. (2010). *Phys. Rev. E* **82**, 036120. https://doi.org/10.1103/PhysRevE.82.036120
- Luque, B., et al. (2009). *Phys. Rev. E* **80**, 046103. https://doi.org/10.1103/PhysRevE.80.046103
- Phipson, B., & Smyth, G. K. (2010). *Stat. Appl. Genet. Mol. Biol.* **9**, 39. https://doi.org/10.2202/1544-6115.1585
- Ravetti, M. G., et al. (2014). *PLoS ONE* **9**, e108004. https://doi.org/10.1371/journal.pone.0108004
- Saxena, A., et al. (2008). *Proc. PHM 2008*. https://doi.org/10.1109/PHM.2008.4711414
- Schreiber, T., & Schmitz, A. (1996). *Phys. Rev. Lett.* **77**, 635. https://doi.org/10.1103/PhysRevLett.77.635
- Smith, W. A., & Randall, R. B. (2015). *Mech. Syst. Signal Process.* **64-65**, 100-131. https://doi.org/10.1016/j.ymssp.2015.04.021
- Theiler, J., et al. (1992). *Physica D* **58**, 77-94. https://doi.org/10.1016/0167-2789(92)90102-S
