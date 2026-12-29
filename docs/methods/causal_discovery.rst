Directed links and causal structure
===================================

``run_causal_analysis()`` tests every ordered pair in a panel of series and
reports the links that hold.

.. code-block:: python

   from ts2net.causal import run_causal_analysis

   found = run_causal_analysis(panel, max_lag=3, series_names=names)
   print(found.summary())

Every link is tested given the past of all other series and corrected for the
number of links. ``weight`` is the improvement in predicting the target, in bits
per sample.

A link is a causal claim only if every common cause is in the panel, the series
are stationary, and effects take at least one sample. None of the methods can
check that.

Choosing a method
-----------------

================================  ==================================================
Question                          Function
================================  ==================================================
Lagged links in a panel           ``pcmci()``, the default of the workflow
One pair, linear                  ``granger_causality()``, with ``controls`` if any
One pair, any kind of dependence  ``transfer_entropy_test()``
Weakly coupled deterministic      ``ts2net.ccm_test()``, with the caution below
systems
Independent samples               ``pc_algorithm()``
Independent samples, some common  ``fci_algorithm()``
causes not measured
================================  ==================================================

PC and FCI assume independent rows. Do not give them a time series.

How they were checked
---------------------

- **PC.** With perfect independence tests, the result equals the exact
  equivalence class, found by listing every graph, on 393 random graphs of three
  to six variables.
- **FCI.** With perfect tests on 356 random graphs with one to three hidden
  variables, every link and every arrow or tail was true. It settles the same
  marks as causal-learn on 275 of 280 further graphs. Nearly all differences come
  from the rules for selection bias, which are left out here.
- **PCMCI.** P-values agree with tigramite 6.0 to 1e-15 on 60 random systems.
- **Granger.** Equal to statsmodels at a fixed order. By default the order is
  chosen by BIC and the test is made once.
- **Transfer entropy.** Agrees with the exact value for Gaussian data. For a link
  worth 0.079 bits the mean estimate from 1,000 samples is 0.076, and for one
  worth 0.41 bits it is 0.37.

Error rates on panels
---------------------

Random linear systems with links of strength 0.3 at lag 1 or 2. The error rate
is the share of absent links with p at or below 0.05 before correction, and
should be 0.05. The false share is taken after correction, among the links
reported.

.. csv-table::
   :header: "Method", "Series", "Samples", "Autocorrelation", "True links", "Error rate", "False share", "True links found", "Lag right"

   "pcmci", "5", "300", "0.6", "none", "0.048", "0.043", "", ""
   "granger", "5", "300", "0.6", "none", "0.060", "0.077", "", ""
   "pcmci", "5", "300", "0.6", "some", "0.051", "0.037", "0.964", "0.995"
   "granger", "5", "300", "0.6", "some", "0.061", "0.057", "0.976", "0.854"
   "pcmci", "5", "300", "0.9", "none", "0.051", "0.037", "", ""
   "granger", "5", "300", "0.9", "none", "0.074", "0.113", "", ""
   "pcmci", "5", "300", "0.9", "some", "0.053", "0.037", "0.946", "0.988"
   "granger", "5", "300", "0.9", "some", "0.067", "0.062", "1.000", "0.806"
   "pcmci", "5", "300", "0.95", "none", "0.054", "0.033", "", ""
   "granger", "5", "300", "0.95", "none", "0.095", "0.160", "", ""
   "pcmci", "5", "300", "0.95", "some", "0.056", "0.037", "0.938", "0.980"
   "granger", "5", "300", "0.95", "some", "0.086", "0.105", "1.000", "0.813"
   "pcmci", "15", "1000", "0.6", "none", "0.046", "0.083", "", ""
   "granger", "15", "1000", "0.6", "none", "0.052", "0.033", "", ""
   "pcmci", "15", "1000", "0.6", "some", "0.045", "0.042", "1.000", "1.000"
   "granger", "15", "1000", "0.6", "some", "0.058", "0.098", "0.999", "0.820"
   "pcmci", "15", "1000", "0.9", "none", "0.046", "0.083", "", ""
   "granger", "15", "1000", "0.9", "none", "0.066", "0.050", "", ""
   "pcmci", "15", "1000", "0.9", "some", "0.053", "0.061", "1.000", "0.997"
   "granger", "15", "1000", "0.9", "some", "0.068", "0.127", "1.000", "0.820"
   "pcmci", "15", "1000", "0.95", "none", "0.047", "0.067", "", ""
   "granger", "15", "1000", "0.95", "none", "0.082", "0.233", "", ""
   "pcmci", "15", "1000", "0.95", "some", "0.053", "0.063", "1.000", "0.989"
   "granger", "15", "1000", "0.95", "some", "0.079", "0.174", "1.000", "0.837"

Granger tests reject too often when series are strongly autocorrelated. PCMCI
does not, and names the right lag more often.

Error rates on pairs
--------------------

Share of 300 pairs of 400 samples in which a link from x to y was reported at
5%, with lags 1 to 3 (100 pairs for CCM).

.. csv-table::
   :header: "Link from x to y", "Process", "Granger", "Transfer entropy", "CCM"

   "none", "unrelated AR(1) 0.5", "0.077", "0.040", "0.060"
   "none", "unrelated AR(1) 0.9", "0.093", "0.087", "0.030"
   "none", "unrelated AR(1) 0.9, rounded", "0.103", "0.097", "0.020"
   "none", "unrelated AR(2) oscillations", "0.067", "0.057", "0.050"
   "none", "AR(1), only the reverse link", "0.053", "0.030", "1.000"
   "none", "logistic maps, no coupling", "0.000", "0.007", "0.050"
   "present", "linear link", "0.997", "0.263", "0.090"
   "present", "squared link", "0.233", "1.000", "0.080"
   "present", "logistic maps, x drives y", "1.000", "1.000", "1.000"

Granger and transfer entropy tests reach about 0.10 for unrelated series with
autocorrelation 0.9 at this length. Halve ``alpha`` for such series, or use more
samples. Transfer entropy finds the squared link that Granger mostly misses, and
misses most of the weak linear links that Granger finds.

``ccm_test()`` reports a link from x to y in every pair in which only y drives x.
Its significance shows coupling and not direction, unless the system is weakly
coupled and nearly deterministic.

Limits
------

- ``pcmci()`` and ``granger_causality()`` see linear dependence only. A squared
  link shows up weakly or not at all.
- Coupling faster than the sampling interval is not reported and can produce
  lagged links that are not there.
- ``transfer_entropy_test()`` cannot condition on a whole panel. A shared driver
  will appear as a link unless it is passed in ``controls``, which works for one
  or two series.
- Trends and level shifts look like links. Difference or detrend first.

Reproduce
---------

.. code-block:: bash

   python benchmarks/science/causal_calibration.py

References
----------

- Barnett, L., Barrett, A. B., & Seth, A. K. (2009). *Phys. Rev. Lett.* **103**, 238701. https://doi.org/10.1103/PhysRevLett.103.238701
- Benjamini, Y., & Hochberg, Y. (1995). *J. R. Stat. Soc. B* **57**, 289-300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
- Colombo, D., & Maathuis, M. H. (2014). *JMLR* **15**, 3921-3962. https://arxiv.org/abs/1211.3295
- Frenzel, S., & Pompe, B. (2007). *Phys. Rev. Lett.* **99**, 204101. https://doi.org/10.1103/PhysRevLett.99.204101
- Granger, C. W. J. (1969). *Econometrica* **37**, 424-438. https://doi.org/10.2307/1912791
- Meek, C. (1995). *Proc. UAI*, 403-410. https://arxiv.org/abs/1302.4972
- Runge, J. (2018). *Proc. AISTATS*, PMLR **84**, 938-947. https://proceedings.mlr.press/v84/runge18a.html
- Runge, J., et al. (2019). *Sci. Adv.* **5**, eaau4996. https://doi.org/10.1126/sciadv.aau4996
- Schreiber, T. (2000). *Phys. Rev. Lett.* **85**, 461. https://doi.org/10.1103/PhysRevLett.85.461
- Zhang, J. (2008). *Artif. Intell.* **172**, 1873-1896. https://doi.org/10.1016/j.artint.2008.08.001
