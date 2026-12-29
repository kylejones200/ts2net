Visibility graphs
=================

**Primary reference:** Lacasa et al. (2008) *Proc. Natl. Acad. Sci.* **105**, 4972–4975.

Horizontal (HVG) and natural (NVG) visibility graphs connect time samples when
no intermediate sample blocks line-of-sight visibility in the time-amplitude plane.

Assumptions
-----------

- Samples are ordered. An NVG takes them as equally spaced unless told otherwise.
  ``NVG().build(x, t=times)`` accepts increasing numbers or dates. An HVG depends on
  order alone.
- Visibility is strict. A sample that reaches the line of sight blocks it, so
  repeated values block in an HVG and collinear ones in an NVG.
- Mean HVG degree ≈ 4 for i.i.d. random series without ties (literature fixture:
  ``hvg_mean_degree_gaussian``). Repeats lower it by an amount that
  :func:`ts2net.stats.hvg_expected_edges` gives exactly. See :doc:`inference`.
- Strictly monotone series form a consecutive chain (``hvg_monotone_edges``).

Decimal data
------------

Binary floating point cannot hold 0.1 exactly, so readings that lie on a line in
decimal, such as 0.2, 0.3 and 0.4, can miss it by one part in 10\ :sup:`16`.
Taken literally that opens a line of sight. Each slope is therefore compared with a
bound on its own rounding error, and points that cannot be told from a line
block. ``[0.2, 0.3, 0.4]`` gives the same graph as ``[2, 3, 4]``.

Compared with exact rational arithmetic on 300 random walks each at one, two and
three decimals, 279, 88 and 10 graphs were wrong before this rule. None is now, and
the test suite repeats a smaller version of the check.
The cost is that a true gap smaller than rounding error counts as blocked.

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
