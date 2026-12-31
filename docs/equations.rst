Equations and coupling
======================

Some series are trajectories of a dynamical system. Two tools sit beside the
graph builders for that case. ``fit_sindy`` recovers sparse polynomial
equations. ``ccm_test`` asks whether one series can reconstruct another.

Sparse equations
----------------

``fit_sindy(X, t)`` takes states as columns of ``X``. ``t`` is the sample times
or a constant time step. Finite differences estimate the derivatives unless you
pass ``x_dot``. Terms smaller than ``threshold`` are dropped.

.. code-block:: python

   import numpy as np
   from ts2net.sindy import SINDySpec, fit_sindy, sindy_coupling_network

   t = np.linspace(0, 1, 100)
   X = np.column_stack([3.0 * np.exp(-2 * t), 0.5 * np.exp(t)])
   fitted = fit_sindy(
       X,
       t,
       feature_names=["x", "y"],
       spec=SINDySpec(polynomial_degree=1, threshold=0.1),
   )
   for line in fitted.equations():
       print(line)

   coupling = sindy_coupling_network(fitted, threshold=0.5, linear_only=True)
   print(coupling.number_of_edges())

A short record can leave several sets of terms fitting almost equally well.
Refit on parts of the record and keep the terms that stay. Noise is amplified
by differentiation; smooth first, or pass measured derivatives. On Lorenz,
Lotka-Volterra and van der Pol, ``fit_sindy`` agreed with PySINDy 2.1 to
1e-10. See :doc:`comparisons`.

``python examples/sindy_example.py`` runs the same linear system and draws the
coupling network of the fitted Jacobian.

Convergent cross mapping
------------------------

``ccm_test(cause, effect)`` compares cross-map skill with surrogates that keep
each series' spectrum. A small ``forward_p`` says the two series are coupled.
It does not name the cause. On noisy linear series in which only the second
drives the first, both directions come out significant. Use
:doc:`methods/causal_discovery` for those cases, and CCM when the system is
weakly coupled and nearly deterministic.

.. code-block:: python

   from ts2net import ccm_test
   from ts2net.datasets import load_dataset

   pair = load_dataset("synthetic_causal", n=400)["X"]
   verdict = ccm_test(pair[:, 0], pair[:, 1], n_surrogates=19, seed=0)
   print(verdict.forward_p, verdict.backward_p)
   print(verdict.claims())

``load_dataset("synthetic_causal")`` is a pair of logistic maps in which the
first drives the second. :doc:`methods/validation` lists the other bundled
sets.
