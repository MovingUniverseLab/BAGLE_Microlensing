==========================
Fitting with JAX Solvers
==========================

``bagle.model_fitter_jax`` fits BAGLE models with likelihoods written in
`JAX <https://jax.readthedocs.io>`_. The likelihood is compiled once and
is differentiable, so the same fit can be run with gradient-based samplers
(NUTS, HMC), sequential Monte Carlo, or nested samplers.

The solvers use the same data dictionary, parameter names and result
files as the MultiNest ``MicrolensSolver`` in :doc:`fitting`. Read that
page first. This page covers what changes for the JAX solvers.

.. contents:: On this page
   :local:
   :depth: 1


Quick start
-----------

A point-source point-lens (PSPL) fit to photometry and astrometry with
NumPyro's No-U-Turn sampler (NUTS)::

  from bagle import fake_data
  from bagle import model_jax
  from bagle import model_fitter_jax as mfj

  # Data dictionary (same format as for model_fitter.MicrolensSolver).
  data, p_in = fake_data.fake_data1()

  fitter = mfj.MicrolensSolverNumPyro(
      data, model_jax.PSPL_PhotAstrom_noPar_Param1,
      sampler='nuts', draws=1000, tune=500, chains=2,
      outputfiles_basename='fits/pspl_nuts_')

  # Priors: parameter name first, then the bounds (see "Priors" below).
  fitter.priors['mL'] = mfj.make_gen('mL', 5, 15)
  fitter.priors['t0'] = mfj.make_gen('t0', 56990, 57010)
  fitter.priors['beta'] = mfj.make_gen('beta', -0.6, -0.2)
  fitter.priors['muL_N'] = mfj.make_gen('muL_N', -8, -6)

  fitter.solve()

  # Results, exactly as for MultiNest.
  fitter.summarize_results()
  best = fitter.get_best_fit(def_best='maxl')
  fitter.plot_model_and_data(fitter.get_model(best))

Two things differ from the NumPy solver:

* Models come from ``bagle.model_jax`` (same class names as
  ``bagle.model``).
* Prior generators take the parameter name as their first argument:
  ``mfj.make_gen('tE', 5, 200)``, not ``make_gen(5, 200)``.

Any parameter without an explicit prior gets the default prior, as with
the NumPy solver.


Choosing a solver
-----------------

Every solver is a subclass of ``bagle.model_fitter_jax.MicrolensSolver``
and is selected with its class and (for most) a ``sampler`` string.

.. list-table::
   :header-rows: 1
   :widths: 24 18 30 8 20

   * - Class
     - ``sampler``
     - Method
     - logZ
     - Extra install
   * - ``MicrolensSolverJaxLike``
     - (none)
     - MultiNest nested sampling, JAX likelihood
     - yes
     - none
   * - ``MicrolensSolverNumPyro``
     - ``'nuts'``
     - NUTS (gradient MCMC)
     - no
     - none
   * -
     - ``'sa'``
     - Sample-adaptive MCMC (no gradients)
     - no
     - none
   * -
     - ``'smc_nuts'``
     - Tempered SMC with NUTS rejuvenation
     - yes
     - none
   * -
     - ``'replica_exchange'``
     - Parallel-tempering HMC (alias ``'parallel_tempering'``)
     - yes
     - none
   * -
     - ``'jaxns'``
     - jaxns nested sampling (``gradient_guided`` option)
     - yes
     - ``bagle[jaxns]``
   * - ``MicrolensSolverBlackJAX``
     - ``'nuts'``
     - Window-adapted NUTS
     - no
     - ``bagle[blackjax]``
   * -
     - ``'mclmc'``
     - Microcanonical Langevin Monte Carlo
     - no
     - ``bagle[blackjax]``
   * -
     - ``'smc'``
     - Adaptive tempered SMC
     - yes
     - ``bagle[blackjax]``
   * -
     - ``'ns'``
     - Nested slice sampling
     - yes
     - ``bagle[blackjax]``
   * - ``MicrolensSolverPyMC``
     - ``'nuts'``, ``'metropolis'``, ``'smc'``, ``'demetropolisz'``
     - PyMC samplers on the JAX likelihood (``'smc'`` returns logZ)
     - SMC only
     - none
   * - ``MicrolensSolverImportance``
     - ``'nautilus'``
     - Neural-network importance nested sampling
     - yes
     - ``bagle[nautilus]``
   * -
     - ``'pocomc'``
     - Preconditioned SMC with normalizing flows
     - yes
     - ``bagle[pocomc]``

"logZ" marks samplers that also estimate the Bayesian evidence, which is
needed to compare models.

Which one to use:

* **Default for a new event, or several modes:** a sampler that explores
  the whole prior and returns logZ. ``MicrolensSolverJaxLike`` (MultiNest,
  as before but faster), ``MicrolensSolverNumPyro(sampler='smc_nuts')`` or
  ``MicrolensSolverImportance(sampler='nautilus')``.
* **Refining one known mode:** NUTS (``MicrolensSolverNumPyro`` or
  ``MicrolensSolverBlackJAX``). It is efficient per likelihood call but
  starts from the prior and can get stuck between separated modes. Start
  from narrow priors around a mode found by a nested sampler.
* **No usable gradients:** ``MicrolensSolverNumPyro(sampler='sa')`` or
  ``MicrolensSolverPyMC(sampler='demetropolisz')``.

.. warning::

   For finite-source binary-lens (FSBL, BFSBL) fits where the source
   crosses a caustic, the likelihood gradient is less accurate at the
   crossing epochs (``docs/dev/finite_source_kernels.md``, Phase 3). Use a
   nested sampler or SMC for these fits. Use NUTS only from a known mode,
   and compare it with a nested-sampling result.

The main options of each solver are listed in its docstring
(``help(mfj.MicrolensSolverNumPyro)``). The common ones:

* ``draws``, ``tune``, ``chains``: MCMC draws per chain, warm-up steps,
  and number of chains (NUTS, SA, MCLMC, PyMC).
* ``n_live_points`` (NumPyro jaxns and SMC-NUTS), ``n_live`` (BlackJAX
  nested sampling, nautilus): live points or particles.
* ``random_seed`` (``pymc_random_seed`` for PyMC): reproducible runs.
* ``outputfiles_basename``: prefix of all result files.
* ``verbose``: progress output.


Priors
------

Priors live in ``fitter.priors``, one entry per fitted parameter, as for
the NumPy solver. Build them with the generators in
``bagle.model_fitter_jax`` (``make_gen``, ``make_norm_gen``,
``make_lognorm_gen``, ``make_truncnorm_gen``, ...). Each takes the
parameter name first::

  fitter.priors['tE'] = mfj.make_gen('tE', 5, 200)            # uniform
  fitter.priors['piE_E'] = mfj.make_norm_gen('piE_E', 0.0, 0.5)

SciPy distributions (the default, ``stats_pkg='scipy'``) work with every
solver: the NumPyro and BlackJAX solvers convert them automatically. You
can also pass ``stats_pkg='numpyro'`` to build NumPyro distributions
directly.


Results
-------

Every solver writes MultiNest-style result files with the
``outputfiles_basename`` prefix, for example ``<basename>.txt`` (the
samples) and ``<basename>.fits``. So the usual post-processing works the
same for all of them::

  tab = fitter.load_mnest_results()      # astropy Table of samples
  fitter.summarize_results()             # best fit, chi^2, logZ if any
  best = fitter.get_best_fit(def_best='maxl')
  fitter.plot_model_and_data(fitter.get_model(best))

``tab`` has one row per posterior sample (equal-weight for MCMC). For a
sampler without logZ, the evidence columns are not finite.

To plot a model against data without a fitter, use
:func:`bagle.plot_models.plot_model_and_data` (the fitter's figures) or
:func:`bagle.plot_models.make_event_summary`, which writes one HTML page
per event with the light curves of all filters, the astrometry, residuals,
chi^2 per data set and a parameter table::

  from bagle import plot_models
  plot_models.make_event_summary(fitter.get_model(best), data,
                                 'fits/pspl_summary.html')

See :doc:`plotting` for all the plotting options.


Supported models
----------------

Only model classes with a JAX likelihood can be fitted. They are listed in
``bagle.model_jax.JAX_LIKELIHOOD_CLASSES``, which covers point-source and
finite-source point, binary and triple lenses (PSPL, PSBL, PSTL, FSPL,
FSBL), binary sources (BSPL, BSBL, BFSPL, BFSBL), parallax, Keplerian
orbits, and the Gaussian-process photometry classes. Building a solver for
another class raises ``NotImplementedError``; use the MultiNest
``bagle.model_fitter.MicrolensSolver`` for it.

Data options that only the JAX solvers use:

* ``data['n_outline']`` and ``data['k_contour']`` for finite-source models
  (see "Finite-source models" in :doc:`fitting`).
* Gaia along-scan astrometry: ``scan_angle<n>`` (degrees) with no
  ``ypos<n>``. This works in both the NumPy and the JAX solvers.


Speed
-----

* **First call.** The likelihood is compiled the first time it is
  evaluated (a few seconds for PSPL, up to a minute for finite-source
  binary lenses). Later calls are fast. The compiled function is cached on
  the fitter, so set priors and data before calling ``solve()``.
* **Precision.** BAGLE switches JAX to 64-bit floats on import; do not
  turn this off.
* **Parallel chains.** NumPyro runs chains one after another by default
  (``chain_method='sequential'``). To run them in parallel on CPU cores,
  call ``numpyro.set_host_device_count(n)`` before JAX is imported and
  pass ``chain_method='parallel'``. BlackJAX maps chains over the
  available devices automatically.
* **GPU.** The same code runs on a GPU if a GPU build of JAX is
  installed.


Using the JAX likelihood directly
---------------------------------

The compiled log-likelihood can be used with any other sampler::

  lnL = fitter.evaluate_loglik_jax(params)     # one point (dict or vector)
  lnL = fitter.evaluate_loglik_jax(cube)       # batch, shape (n, n_dim)

  fn, _ = mfj.build_explicit_jax_loglik_fn(fitter)   # jitted f(vector)

``fn`` takes a vector in ``fitter.fitter_param_names`` order and can be
passed to ``jax.grad`` or ``jax.vmap``.
