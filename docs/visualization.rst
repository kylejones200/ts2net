Plotting
========

Plots use matplotlib. Each function returns a figure and axes, so you can
change titles, colours and layout afterwards.

.. code-block:: python

   import matplotlib.pyplot as plt
   from ts2net import HVG
   from ts2net.viz import (
       plot_series_with_events,
       plot_degree_profile,
       plot_degree_ccdf,
       plot_hvg_small,
   )

   hvg = HVG().build(x)
   plot_series_with_events(x, title="series")
   plot_degree_profile(hvg.degree_sequence())
   plot_degree_ccdf(hvg.degree_sequence())
   plot_hvg_small(x[:40], HVG().build(x[:40]).edges)
   plt.close("all")

.. image:: ../examples/images/viz_figure1_series_with_events.png
   :alt: A series drawn with marked events and window boundaries
   :align: center

.. image:: ../examples/images/viz_figure2_degree_profile.png
   :alt: Horizontal visibility degree against time
   :align: center

.. image:: ../examples/images/viz_figure3_degree_ccdf.png
   :alt: Complementary CDF of the visibility degrees
   :align: center

.. image:: ../examples/images/visibility_comparison.png
   :alt: The same short series as a horizontal and a natural visibility graph
   :align: center

The gallery functions
---------------------

================================  ============================================
Function                          What it draws
================================  ============================================
``plot_series_with_events``       The series, with optional events and windows
``plot_degree_profile``           Degree against time
``plot_degree_ccdf``              Complementary CDF of the degrees
``plot_method_comparison``        Edge count, mean degree and density by method
``plot_window_feature_map``       Window statistics as a heatmap
``plot_hvg_small``                A short series with its visibility links
``plot_recurrence_matrix``        A recurrence matrix
================================  ============================================

``examples/viz_gallery.py`` draws the gallery figures.
``examples/energy_gallery.py`` draws the energy figures used in :doc:`energy`.

NetworkX can draw a small graph after ``as_networkx()``. Keep that for short
series. Degree profiles and window maps stay readable when the graph itself
does not.
