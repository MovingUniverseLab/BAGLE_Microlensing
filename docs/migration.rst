.. _migration:

===============================
Migrating from BAGLE 1.x to 2.0
===============================

This page is for users moving scripts and fit results from the BAGLE
1.x (up to 1.0.5) to BAGLE 2.0. It covers
what changes in your scripts, how to relabel old results, and which old
fits must be redone. The full list of changes is in the :doc:`changelog`.

The changes are of three kinds:

* **Same inputs, different numbers.** Bug fixes in reference frames,
  ephemerides and binary geometry. Fits made on 1.x with the affected
  models must be redone.
* **Renamed or re-ordered inputs.** Your scripts need edits. Old fit
  results can usually be relabelled.
* **New features.** Nothing changes unless you use them.

Quick checklist
===============

1. Install the new dependencies (`Installation`_).
2. If any data set was observed from a spacecraft (Spitzer, Gaia, JWST,
   Roman, HST, ...), **redo those fits** (`Spacecraft ephemerides`_).
3. Replace ``xS0_E`` / ``xS0_N`` with the per-filter names ``xS0_E1``,
   ``xS0_N1``, ... in priors and results (`Per-filter source origin`_).
4. If you use a binary-lens or binary-source model, look up your class in
   `Which old fits to redo`_ and `Renamed inputs`_.
5. If you built models with positional arguments, switch to keyword
   arguments (`Re-ordered arguments`_).
6. Check custom priors on ``b_sff`` (`Fitter behaviour`_).

Installation
============

New required packages: ``astroquery>=0.4.7`` and ``joblib``. Python 3.11
or later is still required.

The JAX models and fitter need ``jax``, ``jaxlib``, ``numpyro``,
``tinygp``, ``pymc``, ``pytensor`` and ``arviz``. They are not installed by
default; use ``pip install "bagle[jax]"``. ``bagle.model`` and
``bagle.model_fitter`` do not need them. Extras for the JAX fitter's other
samplers: ``[jaxns]``, ``[nautilus]``, ``[pocomc]`` and ``[blackjax]``
(each also installs ``[jax]``), or ``[all]`` for everything. See
:doc:`installation`.

On first use, astropy downloads the DE440s planetary ephemeris (about
32 MB).

Parallax vectors and Horizons date ranges are cached on disk
(``PARALLAX_CACHE_DIR``). To turn the cache off, set
``bagle.use_parallax_cache = False`` after ``import bagle``, or set
``BAGLE_PARALLAX_CACHE=0`` in the environment. ``parallax.cache_memory``
was replaced by ``parallax.get_cache_memory()``.

Reference frames, ephemerides and times
=======================================

Times
-----

Unchanged: BAGLE times are TDB MJD, and ``parallax_in_direction`` returns
the observer's position relative to the Solar System barycenter in AU,
projected onto ICRS East/North. ("Helio" in BAGLE names means this
barycentric frame.) The documentation now says so explicitly.

``frame_convert.mjd_prime_to_vbm_time`` now converts TDB MJD to
VBMicrolensing's UTC ``JD - 2450000`` and no longer applies a Keck
light-travel correction. This only matters if you compare with
VBMicrolensing.

Planetary ephemeris
-------------------

BAGLE now uses JPL **DE440s** instead of DE430 (astropy's ``'jpl'``).
Earth's barycentric position differs by at most 117 km
(8e-7 AU) over 2010–2030, so ground-based parallax fits are not
affected in practice. DE440s covers 1849–2150.

Spacecraft ephemerides
----------------------

**Redo every fit that includes a spacecraft observer.** This applies to
any ``obsLocation`` that astropy does not know (Spitzer, Gaia, JWST,
Roman, HST, ...). These positions come from JPL Horizons, and on 1.x
they were wrong in two ways:

* **Wrong plane.** Horizons vectors were requested in the ecliptic plane
  but projected onto equatorial East/North axes, so every spacecraft
  parallax was rotated by the 23.4° obliquity. Toward the Galactic
  Center, a spacecraft whose true North parallax was about 0.1 AU was
  given about 0.5 AU.

* **Coarse interpolation.** The ephemeris step was the median spacing of
  the data, so sparse data gave month-long steps joined by straight lines
  (errors up to about 0.4 AU).

Now Horizons vectors are requested in the ICRF plane on a fixed 1-day grid
(``ephem_step``; the old ``min_ephem_step`` keyword was renamed) and
interpolated with a cubic Hermite spline using the Horizons velocities.
Times outside the Horizons coverage now raise ``ValueError`` instead of
being clamped silently. As a check, the Earth's geocenter fetched through
Horizons (``obsLocation='399'``) now matches ``obsLocation='earth'`` to
2e-13 AU.

Per-filter observers
--------------------

Each filter (data set) has its own observer, and therefore its own parallax
vector. See :doc:`multi_location`. ``data['obsLocation']`` may be:

* one string, used for every data set;
* a dict keyed by data-set name (a missing name means Earth);
* a list with one entry per filter, in the **unified filter order**
  described below. A list of the wrong length raises ``ValueError``.

``'Earth'`` and ``'EARTH'`` are accepted as ``'earth'``. If you passed a
list on 1.x, check its order.

Per-filter source origin
------------------------

On 1.x the source position ``xS0`` at ``t0`` was one East/North pair
shared by all data. Now each filter has its own origin, because different
astrometric catalogs do not share a sky zero point.

* ``model.xS0`` (and ``model.xL0``) are now arrays of shape
  ``(n_filters, 2)``, not ``(2,)``. Index them by filter:
  ``model.xS0[0]``. Passing one value to a constructor still works; it is
  used for every filter.
* In the fitter, ``xS0_E`` / ``xS0_N`` become ``xS0_E1``, ``xS0_N1``,
  ``xS0_E2``, ... (see `Per-filter parameter names`_).
  ``pi_ref_frame`` becomes ``pi_ref_frame1``, ``pi_ref_frame2``, ...
* With more than one astrometric data set, the fit now has one origin per
  set. To get the 1.x behaviour (one shared origin), tie them:
  ``fitter.tie_fit_param('xS0_E2', 'xS0_E1')`` and likewise for ``N``.

Binary-lens and binary-source frames
------------------------------------

The binary models were audited and their frames made consistent. The rules
are in :ref:`binary-reference-frames`. In short:

* **Suffix rule.** ``_com``: source center of mass to lens center of mass.
  ``_p``: primary source to primary lens. ``_mid``: primary source to the
  lens geometric midpoint. No suffix also means the geometric midpoint,
  except in Keplerian PhotAstrom models (next item). The suffix applies
  to ``t0``, ``u0_amp`` / ``beta`` and the source position. The input
  ``xS0`` is always the input source point at the input ``t0``. One
  exception to the naming: PSBL Param6 uses ``t0_prim`` /
  ``u0_amp_prim`` for the primary.
* **Keplerian models work in the center-of-mass frame.** For
  ``EllOrbs`` / ``CircOrbs`` PhotAstrom classes, ``model.t0``,
  ``model.u0_amp``, ``model.u0``, ``model.beta`` and ``model.xL0`` are now
  center-of-mass values; on 1.x they were midpoint values. The
  midpoint values are ``t0_mid``, ``u0_amp_mid``, ``beta_mid`` and
  ``xL0_mid``, and the primary values are ``t0_p``, ``u0_amp_p``,
  ``beta_p`` and ``xS0_p``. These are computed when first used. Photometry-only Keplerian
  models and PSBL Param2/Param3 keep the midpoint frame. Static, linear
  and accelerating models are unchanged, and their ``t0_mid`` etc. are the
  same as ``t0`` etc.
* **Orbit angles at ``t0``.** Keplerian classes (PSBL, FSBL, BSPL, BSBL)
  now evaluate the binary axis angle at ``t0``; on 1.x they used a
  snapshot at periastron ``tp``. A new ``sep_t0`` (``sepL_t0``,
  ``sepS_t0`` for BSBL) gives the projected separation at ``t0``.
* **Direction of ``alphaS``.** For BSBL and BFSBL Keplerian models,
  ``alphaS`` now points from the primary source to the secondary source.
  The lens angle (``alpha`` / ``phi``) still points from the secondary
  lens to the primary.
* **Source anchor.** Keplerian Param1, 4 and 8 documented ``xS0`` at
  ``t0_com`` but used it at the geometric ``t0``; the input is now honored
  at ``t0_com``. BSPL Keplerian Param1–4 now place the center of mass so
  the primary source passes through the input ``xS0`` at ``t0``.
* **Sign fixes.**

  * Static PSBL/FSBL Param4, 5, 6, 7 and 8, and LinOrbs/AccOrbs Param6,
    converted center-of-mass or primary inputs with the wrong sign for
    most trajectory directions.
  * LinOrbs/AccOrbs models (PSBL and BSBL) put the primary lens on the
    wrong side of ``xL0``; it is now at ``xL0 + (sep/2)(sin α, cos α)``,
    as in the static and Keplerian classes.

* **Photometry-only binary sources** (BSPL, BSBL, BFSPL). On 1.x the
  secondary always peaked at the primary's ``t0``, because the
  along-track part of ``(sep, phi)`` was dropped. Now
  ``u_sec(t) = u_pri(t) + sep_vec``. Results change whenever ``phi`` is
  not ±90°. The attribute ``u0_sec`` is now the secondary's position at
  the primary's ``t0``.

Geocentric-projected astrometry
-------------------------------

``frame_convert.convert_helio_geo_ast`` (used by ``get_geoproj_ast_params``)
had unit errors: converted proper motions were about 90× too large and
``xS0`` was off by about 1.6 arcsec. Fits were not affected, but any
geocentric-projected astrometric parameters reported on 1.x were
wrong. ``dparallax_dt_in_direction`` is now the exact barycentric
derivative (a change of about 10 m/s).

Parameterizations
=================

Per-filter parameter names
--------------------------

Fitter parameters that differ between data sets carry a filter number
starting at 1: ``b_sff1``, ``mag_src1``, ``xS0_E1``, ``xS0_N1``,
``gamma1``, ``pi_ref_frame1``, GP hyperparameters, and so on. The number is
the **unified filter index**: all ``phot_data`` names in order, then any
``ast_data`` names that are not already in that list.

For example, with ``phot_data=['OGLE', 'Keck']`` and
``ast_data=['Keck']``, the Keck astrometry uses ``xS0_E2`` / ``xS0_N2``.
The unused OGLE origin ``xS0_E1`` / ``xS0_N1`` is held at 0.
Print ``fitter.fitter_param_names`` to see the names for your data.

.. warning::

   A prior set under an unsuffixed name, for example
   ``fitter.priors['xS0_E'] = ...``, is **silently ignored** and the default
   prior is used. Use the suffixed name::

       # 1.x
       fitter.priors['xS0_E'] = model_fitter.make_gen(-1e-3, 1e-3)
       # 2.0
       fitter.priors['xS0_E1'] = model_fitter.make_gen(-1e-3, 1e-3)

The same applies to results: ``best['xS0_E']`` becomes ``best['xS0_E1']``.

**Custom model classes.** If you wrote your own Param class, declare
per-filter parameters with ``filt_param_names`` and a matching
``filt_param_usage`` list (``'phot'``, ``'astrom'`` or ``'both'``), and
list them in ``fitter_param_names``. ``phot_param_names`` is now derived
from these and is read-only; assigning it in a subclass raises
``TypeError`` when the class is defined. See :doc:`new_models`.

Renamed inputs
--------------

These constructor arguments and fitter parameters were renamed. Classes
named ``*Param1`` here include their ``_Par_`` / ``_noPar_`` (and GP)
variants. The FSBL classes in ``bagle.model_jax`` follow their PSBL
counterparts.

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Classes
     - 1.x
     - 2.0
   * - PSBL ``EllOrbs`` / ``CircOrbs`` Param1, 4, 8
     - ``xS0_E``, ``xS0_N``
     - ``xS0_com_E``, ``xS0_com_N``
   * - PSBL ``EllOrbs`` / ``CircOrbs`` Param1
     - ``beta``
     - ``beta_com``
   * - PSBL ``EllOrbs`` / ``CircOrbs`` Param7
     - ``xS0_E``, ``xS0_N``
     - ``xS0_p_E``, ``xS0_p_N``
   * - PSBL Param4, ``CircOrbs`` Param8
     - ``t0``, ``u0_amp`` (fitter names)
     - ``t0_com``, ``u0_amp_com``
   * - PSBL Param4
     - ``mag_src``
     - ``mag_base`` (baseline magnitude)
   * - PSBL Param6, ``LinOrbs`` / ``AccOrbs`` Param6
     - ``t0``, ``u0_amp``
     - ``t0_prim``, ``u0_amp_prim``
   * - BSBL ``EllOrbs`` / ``CircOrbs`` Param1
     - ``xS0_E``, ``xS0_N``, ``beta``
     - ``xS0_com_E``, ``xS0_com_N``, ``beta_com``
   * - BSBL ``EllOrbs`` / ``CircOrbs`` Param2
     - ``xS0_E``, ``xS0_N``
     - ``xS0_com_E``, ``xS0_com_N`` (inputs are now center of mass)
   * - BSBL ``EllOrbs`` Param3
     - ``xS0_E``, ``xS0_N``, ``mass_source_p``, ``mass_source_s``
     - ``xS0_p_E``, ``xS0_p_N``, ``mSp``, ``mSs``
   * - BSBL ``CircOrbs`` Param3
     - ``xS0_E``, ``xS0_N``, ``pS``, ``alephS``, ``aleph_secS``
     - ``xS0_p_E``, ``xS0_p_N``, ``aS``, ``mSp``, ``mSs``
   * - BSBL static Param2
     - ``xS0_E``, ``xS0_N``
     - ``xS0_p_E``, ``xS0_p_N``, plus new ``qS`` (``mSs / mSp``) after
       ``alphaS``
   * - BSBL ``PhotParam1`` (photometry only)
     - —
     - new ``q``
   * - BSPL ``EllOrbs`` Param4
     - ``mass_source_p``, ``mass_source_s``
     - ``mSp``, ``mSs``
   * - BSPL ``CircOrbs`` Param1
     - ``t0_com`` (fitter name)
     - ``t0``
   * - PSPL ``*_geoproj``
     - ``t0``, ``u0_amp``, ``tE``, ``piE_E``, ``piE_N`` (fitter names)
     - ``t0_geotr``, ``u0_amp_geotr``, ``tE_geotr``, ``piE_E_geotr``,
       ``piE_N_geotr``
   * - PSPL ``AstromParam4``
     - ``log10_thetaE`` (fitter name)
     - ``thetaE``
   * - PSPL ``AstromParam3``, ``AstromParam4`` (astrometry only)
     - —
     - new ``b_sff`` (see below)
   * - BFSPL ``PhotAstromParam1``
     - ``radiusS``
     - ``alpha``, ``radiusS_pri``, ``radiusS_sec``, ``sep``,
       ``mag_src_pri``, ``mag_src_sec``

Rows marked "fitter names" were cases where the constructor on 1.x
already used the new name and only the fitter's list was wrong.

Attributes renamed on binary-source models: ``mass_sources``,
``mass_source_primary`` and ``mass_source_secondary`` are now ``mS``,
``mSp`` and ``mSs``, with ``qS = mSs / mSp``. ``t0_geo`` is now
``t0_mid``.

**Astrometry-only PSPL Param3/Param4** now fit ``b_sff1``, the source flux
fraction that dilutes the centroid shift. On 1.x it was fixed at 1.
To reproduce 1.x, call ``fitter.fix_fit_param('b_sff1', 1.0)``.

**PSBL photometry-only Keplerian** (``PSBL_Phot_EllOrbs_Param1``,
``PSBL_Phot_CircOrbs_Param1`` and their variants) were re-parameterized.
They now take ``sep`` and ``phi`` (the binary axis angle at ``t0``, as in
``PSBL_PhotParam1``) and no longer take ``aleph``, ``aleph_sec`` or
``dmag_Lp_Ls``. The orbit now matches VBMicrolensing's
``BinaryLightCurveKepler``.

Re-ordered arguments
--------------------

Two constructors kept their argument names but changed their order.
Positional calls still run but silently assign the wrong values. Use
keyword arguments.

* ``PSPL_PhotAstromParam5`` (and variants): ``piE_E`` and ``piEN_piEE``
  swapped places. The order is now ``..., piS, piEN_piEE, piE_E, ...``.
* ``BSBL_PhotAstrom_LinOrbs_Param1`` (and variants): the source and lens
  ``delta_mu*_sec`` pairs swapped places. The order is now
  ``delta_muS_sec_E, delta_muS_sec_N, delta_muL_sec_E, delta_muL_sec_N``.

Mislabelled columns in old results
----------------------------------

On 1.x the fitter passed parameters to the model by position, in the
order of ``fitter_param_names``. Where that list did not match the
constructor, the columns of old result files hold different quantities
from what their labels say:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Classes
     - What the old columns really hold
   * - ``PSPL_PhotAstromParam5``
     - The column labelled ``piEN_piEE`` is ``piE_E``, and the column
       labelled ``piE_E`` is ``piEN_piEE``.
   * - ``PSPL_AstromParam4``
     - The column labelled ``log10_thetaE`` is ``thetaE`` (linear, mas).
   * - ``BSBL_PhotAstrom_LinOrbs_Param1``
     - The ``delta_muS_sec_*`` columns are ``delta_muL_sec_*`` and the
       other way round.
   * - PSBL Param4
     - The column labelled ``mag_base`` was used as ``mag_src``.
   * - PSBL Param4, ``AccOrbs`` Param6 and ``CircOrbs`` Param8; PSBL
       Keplerian Param1 (``beta``); BSPL ``CircOrbs`` Param1; PSPL
       ``*_geoproj``
     - Values are right; only the names were wrong. Rename as in
       `Renamed inputs`_.
   * - BSPL GP ``LinOrbs`` / ``AccOrbs`` Param1–3; BFSPL
       ``PhotAstromParam1``; PSBL photometry-only Keplerian
     - Columns were misaligned with the constructor. These fits were not
       valid: redo them.

Which old fits to redo
======================

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Your fit on 1.x
     - What to do
   * - Any data set with a spacecraft ``obsLocation``
     - Redo (`Spacecraft ephemerides`_).
   * - PSPL with ground-based data
     - Keep. Rename ``xS0_E`` / ``xS0_N`` to ``xS0_E1`` / ``xS0_N1``. Fix the
       labels for Param5 and AstromParam4 (`Mislabelled columns in old
       results`_).
   * - PSBL / FSBL static Param1–3
     - Keep, with the per-filter renames.
   * - PSBL / FSBL static Param4–8; ``LinOrbs`` / ``AccOrbs`` Param6
     - Redo (sign fixes in the frame conversions).
   * - PSBL / BSBL with a wide separation (``s`` of about 10 or more) or a
       small mass ratio (``q`` below about 1e-3)
     - Compare the old best fit's light curve in 2.0 with the 1.x one. Redo
       if they differ: the 1.x root finder could lose images.
   * - PSBL / BSBL ``LinOrbs`` / ``AccOrbs`` with astrometry
     - Redo (primary lens placement).
   * - Any ``EllOrbs`` / ``CircOrbs`` model (PSBL, FSBL, BSPL, BSBL)
     - Redo (center-of-mass frame, angles at ``t0``, source anchor).
   * - Photometry-only BSPL, BSBL, BFSPL
     - Redo if ``phi`` is not ±90°.
   * - FSPL / BFSPL, photometry only
     - Magnifications agree to within the old kernel's accuracy (about
       1e-4). Redo if your photometry is that precise, or if you use
       per-image (resolved) outputs (`Finite-source models`_).
   * - FSPL / BFSPL with astrometry
     - Redo. The old centroid could be off by up to several θE near the
       limb crossings.
   * - Classes listed as "not valid" above
     - Redo.

Old result files still load. When a chain with unsuffixed ``xS0_E`` /
``xS0_N`` is loaded, those columns are copied to ``xS0_E1`` ... ``xS0_EN``
with a warning. Loading raises ``ValueError`` if the chain's largest
photometric filter number does not equal the number of filters in
``data``.

Fitter behaviour
================

These calls work as before but may give different results.

* **Default priors.**

  * ``b_sff``: U(0, 1.5) → U(0, 1).
  * ``log10_thetaE``: truncated normal with mean 0.02 and σ 0.35
    (was −0.2 and 0.3), from Abrams et al. (2025).
  * ``muS_E`` / ``muS_N``: centered on the astrometric data set with the
    longest time span (was the first set).
  * Astrometry only: the ``t0`` prior spans the first astrometric data
    set.

* **``b_sff`` upper bound.** For a photometric data set that is paired
  with astrometry, ``solve()`` raises ``ValueError`` if the ``b_sff`` prior
  extends above 1. Lower a custom ``make_gen(0, 1.5)`` to 1.
* **``phot_data`` / ``ast_data`` are optional.** Unlabelled data sets pair
  by order. An astrometric name that is not in ``phot_data`` becomes its
  own astrometry-only filter, with its own ``b_sff`` and ``xS0`` (on
  1.x this raised ``ValueError``).
* **``get_model(params)``** accepts a dict, an astropy table row or a
  sequence, and matches entries by name. It no longer writes derived
  parameters back into its input.
* **Result files.** Each fit also writes ``<basename>.json`` and adds
  ``FIXED`` and ``FILTERS`` extensions to the FITS output.
* **``MicrolensSolverWeighted``** used filter 0's observer and ``b_sff``
  for every astrometric data set. It now uses the right filter.
* **Prior generators in** ``model_fitter_jax`` take the parameter name
  first: ``make_gen('tE', 5, 200)``. ``model_fitter.make_gen(5, 200)`` is
  unchanged.
* New: ``fitter.fix_fit_param(name, value)`` and
  ``fitter.tie_fit_param(name, target)``, called before ``solve()``.

Finite-source models
====================

* **New FSPL kernel** in ``bagle.model`` and ``bagle.model_jax`` (FSPL,
  FSPL_Limb, BFSPL). Magnification is now accurate to about 1e-9 and the
  centroid to about 1e-10 θE for ρ ≤ 0.1, on ``n_outline`` fixed limb nodes
  (default 50). Limb-darkened models take a per-filter ``gamma``.
* **Per-image (resolved) values changed.** ``get_resolved_amplification``
  and ``get_resolved_astrometry`` now split the light by image parity: the
  light outside and inside the Einstein ring, both non-negative. While the
  lens is inside the source, these values differ from 1.x by
  ±1/ρ². Totals are unchanged apart from the accuracy gain. See
  :doc:`resolved_layouts`.
* **Removed:** ``get_all_arrays_amg``, ``get_all_arrays_amg_only``,
  ``amg_numpy`` and the ``amg_*`` attributes.
* FSBL and BFSBL (finite source, binary lens) exist only in
  ``bagle.model_jax``.

New features
============

None of these change existing scripts.

* **JAX models and samplers.** ``bagle.model_jax`` has the same class names
  as ``bagle.model`` plus FSBL, BFSBL and other new classes.
  ``bagle.model_fitter_jax`` provides ``MicrolensSolver`` with the same
  interface, a MultiNest solver with a JAX likelihood, and NumPyro,
  BlackJAX, PyMC, nautilus and pocoMC samplers. See :doc:`fitting_jax`.
  ``bagle.model`` and ``bagle.model_fitter`` remain the reference
  implementation.
* **Triple lenses** (PSTL) and new PSPL, PSBL, BSPL and BFSPL
  parameterizations; 76 classes in all, none removed.
* **Gaia along-scan astrometry**: give ``scan_angle<n>`` (degrees) and no
  ``ypos<n>``. Optional ``pmra_gaia`` / ``pmdec_gaia`` set proper-motion
  priors.
* **Plotting**: ``plot_models.plot_model_and_data`` and the event summary
  plots. See :doc:`plotting`.
