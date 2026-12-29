Visibility graphs
=================

**Primary reference:** Lacasa et al. (2008) *Proc. Natl. Acad. Sci.* **105**, 4972–4975.

Horizontal (HVG) and natural (NVG) visibility graphs connect time samples when
no intermediate sample blocks line-of-sight visibility in the time-amplitude plane.

Assumptions
-----------

- Samples are ordered and equally spaced (or treated as such).
- Visibility is strict. A sample that reaches the line of sight blocks it, so
  repeated values block in an HVG and collinear ones in an NVG.
- Mean HVG degree ≈ 4 for i.i.d. random series without ties (literature fixture:
  ``hvg_mean_degree_gaussian``). Repeats lower it by an amount that
  :func:`ts2net.stats.hvg_expected_edges` gives exactly. See :doc:`inference`.
- Strictly monotone series form a consecutive chain (``hvg_monotone_edges``).

Directed irreversibility
------------------------

**Reference:** Lacasa et al. (2012) *Eur. Phys. J. B* **85**, 217.

``directed_visibility_analysis().temporal_asymmetry_index`` is the divergence
between the in-degree and out-degree distributions. It is 0 for a series that
cannot be told from its own reverse and at most ln 2. ``window_features()``
reports the same quantity per window as ``irreversibility``.

``visibility_irreversibility()`` returns the mean imbalance of single nodes,
which is well above 0 for reversible series too.

API
---

- :class:`ts2net.api.HVG`
- :class:`ts2net.api.NVG`
- :func:`ts2net.causal.visibility.visibility_irreversibility`
- :func:`ts2net.window_features`
- :func:`ts2net.multivariate.multichannel_visibility`
- :func:`ts2net.multivariate.cross_visibility`
