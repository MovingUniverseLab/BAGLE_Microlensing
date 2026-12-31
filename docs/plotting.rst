=============================
Plotting Models and Data
=============================

``bagle.plot_models`` draws a BAGLE model over a data set. You only need
a model object and a data dictionary. No fitter is needed, so the same
calls work for a fit result, a simulation, or a model you set up by hand.

There are two sets of tools:

* **Event summary plots** (``plot_event_*`` and ``make_event_summary``).
  These give one light curve for all filters, the astrometry on the sky
  and against time (each data set alone, or all of them in one frame),
  residual panels, a parameter table with units, and a
  single HTML page per event. Use these to look at or share a result.
* **Fitter-style plots** (``plot_model_and_data``). These are the same
  figures that ``MicrolensSolver.plot_model_and_data`` makes, with the
  same file names. Use them when you want output that matches existing
  fit directories.

Both work with ``bagle.model`` and ``bagle.model_jax`` models, and with
two-dimensional (East, North) or Gaia along-scan astrometry.

.. contents:: On this page
   :local:
   :depth: 1


Quick start
-----------

After a fit (MultiNest or a JAX solver), build the best-fit model and
pass it with the fitter's data::

  from bagle import plot_models

  best = fitter.get_best_fit(def_best='maxl')
  mod = fitter.get_model(best)

  # One HTML page with all figures and tables.
  plot_models.make_event_summary(mod, fitter.data, 'fits/event_summary.html')

  # Or individual figures.
  fig = plot_models.plot_event_photometry(mod, fitter.data)
  fig.savefig('fits/event_phot.png')

Every function returns ``matplotlib`` figures. Only
``make_event_summary`` writes a file (its HTML page) by default;
``plot_model_and_data`` saves PNG files only if you pass
``outfile_root``.


Example: a Gaia-style event
---------------------------

The figures on this page come from the simulated event below. It is a
point-source point-lens event with parallax, seen by two observers:

* **Gaia** gives G-band photometry and one-dimensional along-scan
  astrometry at 70 transits, each at its own scan angle. There is no
  ``ypos1``.
* **OGLE** gives I-band photometry from the ground.

::

  import numpy as np
  from bagle import model, frame_convert, plot_models

  rng = np.random.default_rng(42)

  # The event: filter 0 is Gaia G (observed from Gaia), filter 1 is OGLE I.
  params = dict(mL=8.0, t0=57800.0, beta=-1.5, dL=2500.0, dL_dS=0.35,
                xS0_E=0.0, xS0_N=0.0, muL_E=-2.0, muL_N=-6.0,
                muS_E=-1.0, muS_N=-2.5, b_sff=[0.95, 0.75],
                mag_src=[17.6, 16.9], raL=268.5, decL=-29.5)
  obs = ['gaia', 'earth']
  mod = model.PSPL_PhotAstrom_Par_Param1(**params, obsLocation=obs)

  # Gaia: 70 transits with G photometry and along-scan astrometry.
  t_g = np.sort(rng.uniform(56870.0, 58880.0, 70))
  scan = rng.uniform(0.0, 360.0, t_g.size)            # degrees
  pos = mod.get_astrometry(t_g, 0)                     # arcsec, (N, 2)
  w, _z = frame_convert.convert_astrometry_to_scan_frame(
      pos[:, 0], pos[:, 1], scan)

  # OGLE: nightly I-band photometry around the peak.
  t_o = np.arange(57400.0, 58200.0, 2.0)

  data = {
      'target': 'Gaia-style demo',
      'phot_data': ['Gaia G', 'OGLE I'],
      'ast_data': ['Gaia G'],
      'raL': params['raL'], 'decL': params['decL'],
      't_phot1': t_g, 'mag_err1': np.full(t_g.size, 0.006),
      'mag1': mod.get_photometry(t_g, 0) + rng.normal(0, 0.006, t_g.size),
      't_phot2': t_o, 'mag_err2': np.full(t_o.size, 0.008),
      'mag2': mod.get_photometry(t_o, 1) + rng.normal(0, 0.008, t_o.size),
      't_ast1': t_g, 'xpos_err1': np.full(t_g.size, 2.5e-4),
      'xpos1': w + rng.normal(0, 2.5e-4, t_g.size),
      'scan_angle1': scan,                             # no ypos1
  }

  plot_models.make_event_summary(mod, data, 'gaia_demo.html',
                                 notes='Simulated Gaia-style event.')

``obsLocation='gaia'`` looks up Gaia's orbit in JPL Horizons the first
time it is used, so the first run needs a network connection. Later runs
use the disk cache.

The sections below show each figure on the page and the function that
makes it on its own.


Light curves
------------

::

  fig = plot_models.plot_event_photometry(mod, data)

.. figure:: images/plotting_photometry.png
   :width: 90%

   All filters on one panel. Each filter has its own colour and marker
   symbol, and its model is drawn in the same colour. The lower panel shows data minus
   model and χ²/N per filter. The grey band is ±1 median uncertainty.
   The dotted line marks t0.

**Baseline alignment.** Filters have different baseline magnitudes. To
put them on one panel, each filter is shifted by the difference between
its baseline and the first filter's baseline. The shift is shown in the
legend ("OGLE I (+0.96 mag)") and the y-axis says which baseline is used.
The baseline is ``mag_base`` for models that have it, otherwise
``mag_src + 2.5 log10(b_sff)``.

Only the baselines line up. The peaks can still differ, because the
filters have different blending. In this example OGLE I peaks lower
because its source flux fraction is 0.75, against 0.95 for Gaia G.

Options:

* ``phot_sets=[0, 2]`` draws only some data sets (0-based indices).
* ``align_baselines=False`` plots the magnitudes as observed.
* ``xlim=(57500, 58100)`` sets the time range. By default each model
  curve covers its own data span plus 8% on either side.
* ``input_model=`` adds a second model, drawn dashed, for example the
  input model of a simulation.
* ``title=`` sets the title (default: the model class name).


Astrometry on the sky
---------------------

::

  fig = plot_models.plot_event_astrometry_sky(mod, data, ast_idx=0)

.. figure:: images/plotting_astrometry_sky.png
   :width: 80%

   The lensed model track (solid) and the unlensed source (dashed), with
   t0 marked by a star. Points are coloured by observation time. East is
   to the left.

For two-dimensional data (``xpos<n>`` and ``ypos<n>``), points are drawn
at their measured positions with thin, translucent error bars in both
directions.

**Gaia along-scan data.** Data with ``scan_angle<n>`` and no ``ypos<n>``
measures only one coordinate per transit. To show it on the sky, each
point is drawn:

* at its **measured along-scan** position, and
* at the **model's cross-scan** position at the same epoch.

Its error bar runs ±1σ along that transit's scan direction only. The
along-scan direction at scan angle θ is (sin θ, cos θ) in (East, North),
the same convention as ``frame_convert.convert_astrometry_to_scan_frame``.
So a point's distance from the model track along its bar is the
along-scan residual. The cross-scan position carries no information,
which is why the legend says "data (cross-scan from model)".

Options: ``ast_idx`` (which astrometric data set), ``cmap`` (the colour
map for time), ``input_model``, ``title``, and ``filt_idx`` (see
`Matching data sets to model filters`_).


Astrometry against time
-----------------------

::

  fig = plot_models.plot_event_astrometry_time(mod, data, ast_idx=0)

.. figure:: images/plotting_astrometry_time.png
   :width: 80%

   Along-scan position minus the source's linear proper motion, with
   residuals and χ²/N below. For along-scan data the model is drawn as a
   short tick at each data epoch.

For two-dimensional data the figure has two columns, East and North,
each with a smooth model curve and its own residual panel.

For along-scan data the model cannot be drawn as one smooth curve. The
along-scan coordinate depends on the scan angle, which changes from one
transit to the next. So the model is evaluated at each data epoch, with
that epoch's scan angle, and drawn as a tick.

``remove_pm=True`` (the default) subtracts the source's linear proper
motion from both data and model, so parallax and the lensing shift are
visible. Use ``remove_pm=False`` to plot the positions as measured.


Several astrometric data sets (Keck or HST with Gaia)
-----------------------------------------------------

When an event has astrometry from more than one instrument, for example
Keck or HST images together with Gaia, two joint figures put all the
astrometric data sets on the same axes::

  fig = plot_models.plot_event_astrometry_joint_sky(mod, data)
  fig = plot_models.plot_event_astrometry_joint_time(mod, data)

Each instrument measures positions in its own reference frame. In BAGLE
this is the per-filter astrometric origin ``xS0[filt_idx]`` (see
:doc:`multi_location`), and it enters the model positions of that filter
additively. To plot the data sets together, each data set and its model
are shifted by

.. math::

   \Delta = x_{S0}[\mathrm{ref}] - x_{S0}[\mathrm{filter}]

into the frame of the **first** astrometric data set. The shift is shown
in the legend, in the same way as the magnitude shift of the light
curves. In the example below, the Keck origin is (+12, −4) mas from
Gaia's, so the Keck data are shifted by (−12, +4) mas.

.. figure:: images/plotting_joint_sky.png
   :width: 80%

   Gaia along-scan data (open circles) and Keck two-dimensional data
   (filled triangles) on the sky, both in the Gaia frame. Each data set
   has its own colour, symbol and model track. The dashed line is the
   unlensed source of the reference filter.

.. figure:: images/plotting_joint_time.png
   :width: 100%

   The same data against time, East and North, with the reference
   filter's linear proper motion removed. Residuals and χ²/N per data set
   are below.

How each kind of data is drawn:

* **Two-dimensional data** (Keck, HST): filled symbols at the measured
  positions, plus the shift, with East and North error bars.
* **Gaia along-scan data**: open symbols. They are placed at the measured
  along-scan position and the model's cross-scan position, as in the
  single-data-set sky plot. On the sky, the error bars run along the
  scan direction. Against time, they are that error projected on East
  (σ|sin θ|) and North (σ|cos θ|). The χ² uses only the along-scan
  residual.

Colours and marker symbols follow the model filter, so a data set looks
the same here as in the light curve. Filters 0, 1, 2, ... get circles,
squares, triangles, diamonds, ... In the example, Gaia G (filter 0) is a
blue circle, OGLE I (filter 1) an orange square and Keck Kp (filter 2) a
green triangle.

**What the shift does not remove.** The shift only corrects for the
different origins. The model tracks of two filters can still differ:

* Filters with different source flux fractions (``b_sff``) have
  different centroid shifts and different flux-weighted proper motions.
* Observers at different places (Gaia at L2, Keck on Earth) see slightly
  different parallax.
* A per-filter reference-frame parallax (``pi_ref_frame``) is not
  removed.

These differences are real model predictions, so each data set is
compared with its own model track. In the time figure above, the Keck
North curve departs from Gaia's after t0. This is because Keck's flux
fraction is 0.9, against 0.95 for Gaia G, and ``remove_pm`` subtracts the
Gaia filter's linear motion from both.

Options:

* ``ast_sets=[1, 0]`` chooses which data sets to draw, and the first one
  in the list sets the reference frame.
* ``align_frames=False`` plots each data set in its own frame.
* ``input_model``, ``title``, and ``remove_pm`` (time figure only) work
  as in the single-data-set figures.


Parameter table
---------------

::

  fig = plot_models.plot_event_parameters(mod, data)

.. figure:: images/plotting_parameters.png
   :width: 75%

   Global parameters (fitted parameters in white, derived quantities in
   grey) and a per-filter table with one column per filter. Each
   parameter appears once, with its unit.

The filter columns are named from ``data['phot_data']``. Without
``data``, they are named "filter 1", "filter 2", and so on.

The same rows are available as data, for your own tables::

  rows, filters = plot_models.event_parameter_rows(mod, data)
  for section, name, values, unit in rows:
      print(section, name, values, unit)

``section`` is ``'fitted'``, ``'per filter'`` or ``'derived'``.
``values`` is a list of formatted strings, with one entry per filter for
per-filter parameters.


One summary page per event
--------------------------

::

  figs = plot_models.make_event_summary(
      mod, data, 'fits/OB120169_summary.html',
      input_model=None, title=None, notes='NUTS, 2 chains x 1000 draws')

This writes one HTML file containing:

* a header with the target name (``data['target']``), the model class and
  your ``notes``;
* a fit-quality table with N, χ² and χ²/N per data set;
* the parameter tables;
* the light curve;
* with two or more astrometric data sets, the joint on-sky and
  against-time figures (``figs['astrometry_sky_joint']`` and
  ``figs['astrometry_time_joint']``);
* for each astrometric data set, its own on-sky and against-time
  figures.

Figures are embedded as PNG images, so the file stands alone. You can
email it, attach it to a ticket, or open it from a shared drive. The
function also returns the figures as a dictionary, for example
``figs['photometry']`` and ``figs['astrometry_sky_1']``, if you want to
save one separately.


Fitter-style figures
--------------------

``plot_model_and_data`` makes the same figures as
``MicrolensSolver.plot_model_and_data``, without a fitter::

  figs = plot_models.plot_model_and_data(mod, data,
                                         outfile_root='fits/sim_')

It returns a dictionary keyed by the fitter's figure names. For the
example above::

  ['astr_longtime_remove_pm1', 'astr_on_sky_1', 'astr_on_sky_unlensed1',
   'astr_remove_pm_1', 'astr_time_AL_1', 'astr_time_AL_remove_pm_1',
   'astr_time_AL_remove_pm_keep_par_1', 'parameters',
   'phot_and_residuals_1', 'phot_and_residuals_2']

With ``outfile_root``, each figure is also saved as
``<outfile_root><name><suffix>.png``, the same file names the fitter
uses. Other options are the same as the fitter method:

* ``zoomx``, ``zoomy``, ``zoomy_res``: per-data-set axis limits for an
  extra zoomed light curve.
* ``plot_parameters``: also make the parameter-listing figure.
* ``mnest_results`` together with ``fitter``: overplot ``N_traces``
  models drawn from the posterior samples.

The fitter's own ``plot_model_and_data`` method is unchanged.


Data dictionary keys used
-------------------------

All functions read the same data dictionary as the fitters (see
:doc:`fitting` and :doc:`multi_location`). Data sets are numbered from 1.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Used for
   * - ``t_phot<n>``, ``mag<n>``, ``mag_err<n>``
     - Photometric data set ``n``
   * - ``t_ast<n>``, ``xpos<n>``, ``xpos_err<n>``
     - Astrometric data set ``n`` (arcsec; East, or along-scan for Gaia)
   * - ``ypos<n>``, ``ypos_err<n>``
     - North position (two-dimensional astrometry only)
   * - ``scan_angle<n>``
     - Gaia scan angle (degrees). Leave out ``ypos<n>`` for along-scan
       data.
   * - ``phot_data``, ``ast_data``
     - Data-set names, used for labels and to match data sets to model
       filters (optional)
   * - ``target``
     - Title of the summary page (optional)


Matching data sets to model filters
-----------------------------------

The model has one set of per-filter parameters (``b_sff``, ``mag_src``,
``xS0_E``, ...) for each filter. The plots match data sets to filters in
the same way as the fitter:

* **Named data sets.** The filters are the ``phot_data`` names in order,
  followed by any ``ast_data`` names that have no photometry. An
  astrometric data set uses the filter with the same name. In the example,
  ``ast_data=['Gaia G']`` matches filter 0, ``'Gaia G'``.
* **Unnamed data sets.** Photometric and astrometric data set ``n`` both
  use filter ``n - 1``.

To override the match for one figure, pass ``filt_idx`` to the
astrometry plots, or ``ast_filt_index`` (a list) to
``plot_model_and_data``.


Notebooks
---------

The ``plot_event_*`` functions return open figures, which a notebook
shows like any other figure.

The fitter-style plotting functions draw into fixed pyplot figure
numbers. So ``plot_model_and_data`` closes each figure in pyplot as soon
as it is made, otherwise the next plot would draw over it.
``make_event_summary`` also closes its figures once they are on the page.
To show one of their returned figures in a notebook, put it on the last
line of a cell or call ``display``::

  figs = plot_models.make_event_summary(mod, data, 'summary.html')
  display(figs['photometry'])

``fig.savefig`` works on all returned figures as usual.
