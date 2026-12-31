Machine learning
================

Graph features can sit beside ordinary series statistics in a scikit-learn
pipeline. Compare them with a simple baseline before you keep them.

One graph per series
--------------------

``NetworkFeatureExtractor`` builds one graph per row of a panel and returns a
feature matrix.

.. code-block:: python

   from sklearn.pipeline import Pipeline
   from sklearn.preprocessing import StandardScaler
   from sklearn.linear_model import LogisticRegression
   from ts2net.sklearn import NetworkFeatureExtractor

   X_panel = panel[:4]
   labels = np.array([0, 1, 0, 1])
   pipe = Pipeline([
       ("net", NetworkFeatureExtractor(method="hvg", output="stats")),
       ("scale", StandardScaler()),
       ("clf", LogisticRegression(max_iter=1000)),
   ])
   pipe.fit(X_panel, labels)
   print(pipe.predict(X_panel))

Rolling features
----------------

``RollingNetworkFeatureExtractor`` builds graphs on windows of each series and
aggregates the window statistics, by default with mean and standard deviation.

Baselines
---------

``statistical_baseline_features`` returns ordinary series statistics.
``compare_feature_sets`` scores named feature matrices on the same labels.
On the engine, bearing and energy studies in :doc:`methods/inference`, those
simple statistics did as well as graph features or better overall. Run that
comparison on your own labels.

.. code-block:: python

   from ts2net.sklearn import (
       NetworkFeatureExtractor,
       statistical_baseline_features,
       compare_feature_sets,
   )

   net_X = NetworkFeatureExtractor(method="hvg", output="stats").fit_transform(X_panel)
   stat_X, _ = statistical_baseline_features(X_panel)
   print(net_X.shape, stat_X.shape)

``NetworkFeatureSelector`` keeps the strongest columns inside a pipeline.
``pip install "ts2net[tsfresh]"`` adds the tsfresh extra when you want that
baseline as well.
