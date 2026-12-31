=========
Changelog
=========

2.0.0 (2026-12-30)
==================

Scripts and fit results from BAGLE 1.x need changes; see :doc:`migration`.

Known limitations
-----------------

* The JAX likelihood of the limb-darkened FSBL models (``FSBL_Limb_*``,
  static and orbiting) can differ from ``get_photometry`` at isolated
  epochs: up to 2.4 mmag in test light curves with ``rho`` = 1.3, and
  changes in lnL of up to 0.02 with smaller sources. ``get_photometry`` is
  the accurate value there (it agrees with VBMicrolensing).
* The JAX likelihood of the FSBL models can be wrong at an epoch when the
  source lies exactly on the line through the two lenses (46 mmag in one
  test model). Moving the source by 1e-12 degrees in angle removes the
  error.

Late fixes
----------

* ``get_photometry``, ``get_astrometry`` and the other ordinary calls of the
  PSBL and BSBL models no longer lose images for wide binaries and small
  mass ratios. The old solver could drop real images, up to a magnification
  of zero (e.g. near the planet for ``s`` = 10, ``q`` = 1e-4). The new
  solver (``bagle.kernels.psbl``) always keeps 3 or 5 images, agrees with
  60-digit arithmetic to 1e-9, and is about 3 times faster. ``root_tol`` no longer
  affects the images from these calls.
* Binary-lens (PSBL, BSBL) root finding rescaled coordinates with values
  from the wrong epochs; each epoch now uses its own scale (``model.py``
  and ``model_jax.py``).
* Zoomed astrometry plots in ``model_fitter`` and ``model_fitter_jax``.
* ``multinest_utils.onedee_posterior`` works with current Matplotlib
  (``density`` replaces the removed ``normed``).

Plotting and documentation
--------------------------

* ``plot_models.plot_model_and_data(model, data)``: the fitter's
  model-and-data figures from a model and a data dictionary, no fitter
  needed.
* Event summary plots in ``plot_models`` with one consistent style:
  ``plot_event_photometry`` (all filters on one panel, aligned to a common
  baseline, data-span time range, residuals with chi^2/N),
  ``plot_event_astrometry_sky`` (points coloured by time, t0 marked;
  Gaia along-scan points at the measured along-scan position and the
  model's cross-scan position, with along-scan error bars only),
  ``plot_event_astrometry_time`` (proper motion removed, residuals; Gaia
  along-scan aware), ``plot_event_parameters`` (compact tables with units),
  and ``make_event_summary``, a single self-contained HTML page per event.
  The ``model_fitter`` plotters are unchanged.
* New documentation page :doc:`fitting_jax` on running the JAX solvers.
* New documentation page :doc:`plotting` on the model-and-data plots.
* ``plot_models.plot_event_astrometry_joint_sky`` and
  ``plot_event_astrometry_joint_time``: all astrometric data sets (e.g.
  Keck or HST with Gaia along-scan) on one figure, each shifted into the
  first data set's frame by ``xS0[ref] - xS0[filter]``. Added to
  ``make_event_summary`` when there are two or more astrometric sets.
* Event plots: each data set has its own marker symbol as well as its
  own colour (both by model filter), in the light curve and the joint
  astrometry figures.
* Fix: ``plot_event_parameters`` cut off the last rows of the global
  table when it was long (they were hidden under the per-filter table).
* Fix: the JAX fitter's ``calc_chi2`` (used by ``summarize_results``)
  raised ``NameError`` for any fit with astrometry since the Gaia port.

Package layout
--------------

The numerical code behind the model classes moved to the new sub-package
``bagle.kernels``. The top level now holds only user-facing modules. None of
the moved modules were in BAGLE 1.x, but scripts written for the development
branches need new import paths:

.. list-table::
   :header-rows: 1

   * - Old module
     - New module
   * - ``bagle.fspl_contour``
     - ``bagle.kernels.fspl`` (NumPy)
   * - ``bagle.fsbl_contour``
     - ``bagle.kernels.fsbl`` (NumPy); its point-source root solver is in
       ``bagle.kernels.psbl``
   * - ``bagle.fsbl_resolved``, ``bagle.jax_physics``
     - same name in ``bagle.kernels``
   * - ``bagle.jax.fspl``
     - ``bagle.kernels.fspl_jax``
   * - ``bagle.jax.fsbl``, ``bagle.jax.fsbl_contour``
     - ``bagle.kernels.fsbl_jax`` (merged)
   * - Other model kernels in ``bagle.jax`` (``bspl``, ``geometry``, ``gp``,
       ``orbits``, ...)
     - same name in ``bagle.kernels``

``bagle.jax`` keeps the samplers used by ``model_fitter_jax``. The unused
module ``bagle.jax.psbl_ast`` is removed.

Packaging
---------

* JAX, NumPyro, tinygp, PyMC, PyTensor and ArviZ moved from the required
  dependencies to a new ``jax`` extra (``pip install "bagle[jax]"``).
  ``bagle.model`` and ``bagle.model_fitter`` never needed them. Importing
  ``bagle.model_jax``, ``bagle.model_fitter_jax``, ``bagle.kernels.jax_physics``
  or ``bagle.jax`` without them now raises an ``ImportError`` that says
  what to install. The sampler extras (``jaxns``, ``nautilus``,
  ``pocomc``, ``blackjax``) now include ``jax``; new ``all`` extra.
* ``joblib`` is now a declared dependency; ``bagle.parallax`` has always
  imported it.

Parallax cache
--------------

* The on-disk parallax cache can be turned off: set
  ``bagle.use_parallax_cache = False`` after ``import bagle``, or set the
  environment variable ``BAGLE_PARALLAX_CACHE=0`` (needed for
  multiprocessing and MPI workers). The flag is read on every call and
  covers ``parallax_in_direction`` and ``get_horizons_mjd_range``. With
  the cache off, every ``get_horizons_mjd_range`` call queries Horizons.
* The cache directory is now created on the first cached call rather
  than at import, so with the cache off it is never created. The
  module-level ``parallax.cache_memory`` and ``parallax.cache_dir`` are
  gone; use ``parallax.get_cache_memory()`` (e.g. ``.clear()``).
  ``PARALLAX_CACHE_DIR`` is read at that first call.
* ``parallax_in_direction`` is now a plain function. ``.func`` still
  gives the uncached computation. Existing cache entries are not reused,
  so each parallax vector is computed once more.

Kepler solver for near-parabolic orbits
---------------------------------------

* Fix: ``orbits.Orbit.eccen_anomaly`` returned NaN at some epochs for
  e very close to 1 (seen in PopSyCLE ``refine_binary_events`` with
  e = 0.9999984), giving NaN lens and image positions. A Newton step near
  periapse overflowed and the loop exited silently. The refinement is
  now a bracketed Newton-Raphson with a bisection fallback, vectorised
  over epochs (also ~5x faster), and raises ``EccAnomalyError`` if it
  does not converge.
* Fix: the traced JAX solver (``bagle.kernels.orbits.eccen_anomaly``) gave an
  eccentric anomaly off by up to pi at some epochs for e >= 0.99, with
  wrong or NaN gradients. It now uses the same bracketed Newton (20 fixed
  iterations) and implicit-function derivatives,
  dE = (dM + sin E de) / (1 - e cos E), which are exact and ~2x cheaper
  to reverse-differentiate.

Gaia along-scan astrometry
--------------------------

* Gaia one-dimensional (along-scan) astrometry (Mace Huston): an
  astrometric data set with ``scan_angle<n>`` (degrees) and no
  ``ypos<n>`` is compared with the model rotated into the scan frame
  (``frame_convert.convert_astrometry_to_scan_frame``). Optional
  ``pmra_gaia`` / ``pmdec_gaia`` (value, uncertainty) set the source
  proper-motion priors. Scan-frame plots, and plot time ranges clipped to
  the observer's ephemeris coverage.
* Available in ``bagle.model`` / ``MicrolensSolver`` and in
  ``bagle.model_jax`` / ``bagle.model_fitter_jax``, including the traced
  JAX likelihoods (``jax_physics.astrometry_in_data_frame``; every
  ``jax_log_likely_astrometry`` takes ``scan_angle``).
* Observer ephemeris date ranges are looked up from JPL Horizons on first
  use and cached on disk; importing the fitters no longer queries Horizons.
* Fixes: ``calc_chi2_manual`` returned only with ``verbose=True``;
  ``get_residual`` raised ``NameError`` with astrometry; both now handle
  along-scan data.

FSBL contour accuracy at caustic crossings and with the lens inside the source
------------------------------------------------------------------------------

* The traced FSBL contour dropped the parabolic correction for every image
  with ``|J| < 1e-3`` (all highly magnified images), which cost up to a few
  percent at high magnification. Both the traced and the host integrators
  now taper it smoothly to zero at the critical curve (``J_P = 1e-6``).
* The limb is seeded before refinement with nodes graded toward each
  limb-caustic crossing (found on the caustic polyline) and with
  lens-centred nodes about the points where an image sits on a lens.
  Worst-case FSBL magnification errors on caustic tracks with the lens
  inside the source drop from 6-7% to ~2e-4; the traced contour costs
  about 35% more per epoch (288 limb samples instead of 192).

FSPL limb darkening: split radial quadrature
--------------------------------------------

* Limb-darkened FSPL and BFSPL (``model.py`` and ``model_jax``) integrate
  the closed-form elliptic parts of the nested disks densely and the
  smooth limb sums on 8 disks (``kernels.fspl.green_ld_images_amps``; the
  JAX kernel uses the same rule): 9 limb sums per epoch instead of 17,
  ~3.5x faster in JAX, magnification accurate to ~2e-7 for rho <= 0.1.
  ``ld_n_nodes`` now counts limb-sum disks per side of the kink (default
  4).

Removed legacy JAX FSBL kernels
-------------------------------

* Removed the unreleased JAX FSBL kernels in ``bagle.jax.fsbl``
  (``fsbl_magnification``, ``fsbl_magnification_from_u``,
  ``fsbl_magnification_adaptive``, ``magnification_one_static``,
  ``magnification_one_adaptive``, ``images_on_source_limb_static`` /
  ``_adaptive`` and their helpers) and ``bagle.jax.linear_sum_assignment``.
  All traced FSBL paths use ``bagle.kernels.fsbl_jax``.

FSBL likelihoods: hexadecapole tier plus top-K contour
------------------------------------------------------

* The traced FSBL / BFSBL likelihoods (``model_jax`` ``jax_log_likely_*``,
  ``bagle.kernels.fsbl_jax``, ``bfs``, ``bfsbl``, ``binary_kepler``,
  ``psbl_frames``) take a static ``k_contour``. Every epoch gets the
  hexadecapole approximation (``kernels.fsbl_jax.fsbl_hexadecapole``, 13
  point-source solves, with error estimates and image-count and
  caustic-distance guards); the ``k_contour`` epochs with the worst error
  estimates get the contour integral.
  ``k_contour=None`` keeps the contour at every epoch.
* **Fitter default.** ``build_explicit_jax_loglik_fn`` picks ``k_contour``
  per data set from the hexadecapole failures at the prior median and 8
  prior draws (``model_fitter_jax.estimate_k_contour``; values in
  ``fitter.k_contour_estimates``). Override with ``data['k_contour']``: an
  int, ``'full'`` (contour at every epoch, the previous behaviour) or
  ``'auto'``. After a fit, ``model_fitter_jax.k_contour_overflow`` reports
  hard epochs that did not fit in the tier. Binary-source models use the
  full contour unless an int is given.

Binary-lens roots: cancellation-free quintic (PSBL and FSBL)
-----------------------------------------------------------

* The binary-lens image solver now builds the quintic in the frame of
  Wang, Wang & Dong (2025, Eq. 6), which avoids catastrophic cancellation
  at small mass ratio, polishes roots on the polynomial, and classifies
  images by the Newton step onto the lens equation with root ranking
  (always 3 or 5 images). Shared by PSBL (``jax_physics.psbl_image_positions``),
  the traced FSBL kernel and the host FSBL integrator.
* **Bug fix.** PSBL point-source magnifications were wrong by up to 40-99%
  near planetary caustics for q <~ 1e-5; they now agree with
  VBMicrolensing to ~1e-6 for q down to 1e-9. FSBL light curves at
  q <~ 1e-3 no longer fail at 3-12% of epochs.
* Creation/annihilation chords of the FSBL contour integrals get the
  critical-point parabolic correction (Bozza 2010; Bozza et al. 2021).

FSBL resolved outputs (branch split)
------------------------------------

* ``FSBL.get_resolved_amplification`` and ``get_resolved_astrometry`` now
  return up to five images per epoch (``[N, 1, 5]`` and ``[N, 1, 5, 2]``)
  with the branch (parity) split, computed on the host
  (``bagle.kernels.fsbl_resolved``) for plotting; previously one combined image.
  New ``get_all_arrays_resolved``. ``get_resolved_astrometry_outline`` and
  ``get_resolved_shift_outline`` take ``ordered=True`` for one closed
  outline per image contour. Unresolved photometry and astrometry are
  unchanged.

FSPL kernel: limb integral with exact elliptic subtraction
----------------------------------------------------------

* New finite-source point-lens kernel in both ``bagle.model`` and
  ``bagle.model_jax`` (FSPL, FSPL_Limb, BFSPL and their traced likelihoods):
  a source-plane limb integral whose non-smooth part is removed in closed
  form with complete elliptic integrals, on ``n_outline`` fixed limb nodes.
  NumPy: ``kernels.fspl.green_limb_images_amps``; JAX:
  ``kernels.fspl_jax.fspl_images_amps``. Magnification is accurate to ~1e-9 and the
  centroid to ~1e-10 thetaE for rho <= 0.1 (was ~1e-4 and up to several
  thetaE), with exact autodiff gradients and no adaptive mesh.
* **Behavior change, resolved outputs.** Per-image FSPL and BFSPL values now
  use the branch split (light outside / inside the Einstein ring, both
  non-negative). While the lens is inside the source, ``get_resolved_*``
  values differ from earlier releases, which reported one value per image
  contour (``+-1 / rho**2`` from the branch values). Totals are unchanged
  apart from the accuracy gain.
* Removed the adaptive-mesh FSPL host paths ``get_all_arrays_amg``,
  ``get_all_arrays_amg_only`` and ``amg_numpy`` and the ``amg_*`` FSPL /
  BFSPL attributes; every epoch now uses the same kernel. The image-contour
  integrators in ``bagle.kernels.fspl`` remain as test references.
* Design, measurements and the implementation plan:
  ``docs/dev/finite_source_kernels.md``.

VBM time conversion (TDB MJD → UTC)
----------------------------------

* ``frame_convert.mjd_prime_to_vbm_time`` converts BAGLE TDB MJD to
  VBMicrolensing's UTC ``JD - 2450000`` clock and no longer applies a
  Keck light-travel correction. Parallax docs state that BAGLE times
  are TDB MJD.

Phot-only binary-source along-track (Option A)
----------------------------------------------

* Phot-only ``BSPL`` / ``BSBL`` / ``BFSPL`` ``get_u`` keeps the full
  static ``(sep, phi)`` offset: ``u_sec(t) = u_pri(t) + sep_vec`` with a
  shared primary epoch. Attribute ``u0_sec`` is the snapshot at
  ``t0_pri``; ``u0_amp_sec`` / ``get_t0_sec()`` remain derived
  closest-approach diagnostics only.

LinOrbs / AccOrbs lens placement
--------------------------------

* Binary-lens ``LinOrbs`` / ``AccOrbs`` ``get_resolved_lens_astrometry``
  now places the primary at ``xL0 + (sep/2)(sin α, cos α)``, matching the
  static and Keplerian classes (previously the opposite sign). Primary-
  input Param6 / Param7 conversions already assumed that side, so their
  input frames are honored after this fix.

BSPL Keplerian ``xS0`` at ``t0``
--------------------------------

* ``BSPL_PhotAstrom_EllOrbs`` / ``CircOrbs`` Param1–4 set
  ``xS0_com = xS0_pri - d_pri(t0)`` from ``oal2xy`` at the input ``t0``,
  so the primary track recovers the input ``xS0``. ``alpha`` /
  ``sep_t0`` are at ``t0``; ``sep = aleph + aleph_sec`` stays the
  relative semi-major axis.

Binary reference frames (PSBL / FSBL / BSBL / BFSBL)
----------------------------------------------------

Fit results for the classes below change: their constructors now honor the
input frame exactly and fill every frame consistently. See
:ref:`binary-reference-frames` and ``docs/dev/audits/binary_frames/``.

* **Suffix rule.** ``_com`` = source CoM to lens CoM, ``_p`` = primary
  source to primary lens, ``_mid`` = primary source to lens geometric
  midpoint. The suffix applies to ``t0_*``, ``u0_amp_*`` / ``beta_*`` and
  the source position; the input ``xS0`` is always the input source point
  at the input ``t0``.
* **Keplerian internal frame = CoM.** ``EllOrbs`` / ``CircOrbs`` PhotAstrom
  classes store the CoM pair in ``t0`` / ``u0_amp`` / ``u0`` / ``beta`` /
  ``xL0`` (and ``xS0`` at ``t0_com``). The midpoint pair (``t0_mid``,
  ``u0_amp_mid``, ``beta_mid``, ``xL0_mid``) and the primary pair
  (``t0_p``, ``u0_amp_p``, ``beta_p``, ``xS0_p``) are root-solved on first
  access and cached (:mod:`bagle.binary_frames`). PSBL Param2 / Param3
  (midpoint inputs) keep the midpoint pair. Static, linear and accelerated
  models are unchanged; their ``t0_mid`` etc. alias ``t0`` etc. Phot-only
  Keplerian models keep the midpoint frame.
* **BSBL / BFSBL Keplerian Param1 / 2 / 3 rewritten** on
  :func:`bagle.frame_convert.convert_u0_amp_t0_bsbl_orbit`. Param2 now takes
  CoM-CoM inputs. ``alphaL`` / ``alphaS`` and the new ``sepL_t0`` /
  ``sepS_t0`` are reported at ``t0`` instead of ``tp``; ``alphaS`` points
  from the primary to the secondary source.
* **BSBL / BFSBL static Param2:** ``xS0`` is the primary source at the
  input ``t0_p``; ``u0_amp`` keeps its sign; new CoM attributes.
* **Input renames** (``fitter_param_names`` change):

  * PSBL / FSBL Keplerian Param1, 4, 8: ``xS0_E/N`` → ``xS0_com_E/N``.
  * PSBL / FSBL Keplerian Param7: ``xS0_E/N`` → ``xS0_p_E/N``.
  * BSBL / BFSBL Keplerian Param1: ``beta`` → ``beta_com``,
    ``xS0_E/N`` → ``xS0_com_E/N``; Param2: ``xS0_E/N`` → ``xS0_com_E/N``;
    Param3: ``xS0_E/N`` → ``xS0_p_E/N``.
  * BSBL / BFSBL static Param2: ``xS0_E/N`` → ``xS0_p_E/N`` and a new input
    ``qS`` (source mass ratio ``mSs / mSp``) after ``alphaS``.

* **Attribute renames:** ``mass_sources``, ``mass_source_primary``,
  ``mass_source_secondary`` → ``mS``, ``mSp``, ``mSs`` plus ``qS``;
  ``t0_geo`` → ``t0_mid``. The ``frame_convert`` coords string
  ``'geom_mid'`` is unchanged.
* **Fitter:** priors for ``xS0_com_E/N``, ``xS0_p_E/N`` and ``qS``; the
  unused ``xS0_system_E/N`` priors are retired.
* **Docs:** :meth:`bagle.orbits.Orbit.oal2xy` and the JAX ``oal2xy``
  document the angle conventions.
* Removed the orphaned ``bagle/jax/bsbl.py``.
