"""
.. module:: model_fitter
    :platform: Unix, Mac, Windows
    :synopsis: Microlensing model fitter.

.. moduleauthor:: Jessica Lu <jlu.astro@berkeley.edu>
.. moduleauthor:: Michael Medford <MichaelMedford@berkeley.edu>
.. moduleauthor:: Casey Lam <casey_lam@berkeley.edu>
.. moduleauthor:: Edward Broadberry

Note: all times must be given in MJD.
"""

# JAX is an optional dependency (pip install "bagle[jax]"); say so
# clearly if it is missing.
from bagle._optional import require_packages
require_packages(('jax', 'jaxlib', 'pymc', 'pytensor', 'numpyro'),
                 'bagle.model_fitter_jax')

from pymultinest.solve import Solver
import os
import glob
import math
import inspect
import numpy as np
import pylab as plt
import scipy.stats
import pymultinest
import bagle.model_jax as mmodel 
import bagle.frame_convert as fconv
from astropy.table import Table
from astropy.table import Row
from astropy import units
from astropy.stats import sigma_clipped_stats
import json
from string import digits
import copy
import pickle
import pdb
from datetime import date
import yaml
from scipy.stats import norm
import matplotlib.patches as mpatches

import logging
import types
from matplotlib.ticker import MaxNLocator, NullLocator
from matplotlib.colors import LinearSegmentedColormap, colorConverter
from matplotlib.ticker import ScalarFormatter
from scipy import spatial
from scipy.ndimage import gaussian_filter as norm_kde
from scipy.stats import gaussian_kde
import warnings
from bagle.dynesty.utils import resample_equal, unitcheck
from bagle.dynesty.utils import quantile as _quantile
import re
from itertools import groupby
from bagle.parallax import get_horizons_mjd_range

from bagle.kernels import jax_physics
import jax
import jax.numpy as jnp

from matplotlib import logging
logging.getLogger('matplotlib.font_manager').disabled = True

try:
    str_type = types.StringTypes
    float_type = types.FloatType
    int_type = types.IntType
except:
    str_type = str
    float_type = float
    int_type = int

muS_scale_factor = 100.0

# Global variable to define all array-style parameters (i.e. multiple filters).
multi_filt_params = ['b_sff', 'mag_src', 'mag_base', 'add_err', 'mult_err',
                     'gamma', 'gamma_pri', 'gamma_sec', 'mag_src_pri', 'mag_src_sec', 'fratio_bin', 'dmag_Lp_Ls',
                     'dmag_Lp_Lt',
                     'xS0_E', 'xS0_N', 'xS0_com_E', 'xS0_com_N',
                     'xS0_p_E', 'xS0_p_N', 'pi_ref_frame',
                     'gp_log_sigma', 'gp_log_rho', 'gp_log_S0', 'gp_log_omega0', 'gp_rho',
                     'gp_log_omega0_S0', 'gp_log_omega04_S0', 'gp_log_omega0', 'gp_log_jit_sigma',
                     'add_err', 'mult_err']

# Observers whose ephemerides cover a finite date range (JPL Horizons).
_FINITE_EPHEM_OBSERVERS = ('Gaia', 'Roman', 'HST', 'JWST')

# Ephemeris date ranges (MJD, TDB), filled on first use so that importing
# this module needs no network. A pre-filled entry skips the query.
t_lim_obsLocation = {}


def _observer_mjd_range(observer):
    """
    Date range of an observer's ephemeris, looked up on first use.

    Parameters
    ----------
    observer : str
        One of ``_FINITE_EPHEM_OBSERVERS``.

    Returns
    -------
    min_mjd, max_mjd : float or None
        Covered range (MJD, TDB); ``(None, None)`` if Horizons cannot be
        reached. Failures are cached too, so an offline session warns once
        per observer instead of timing out on every plot.
    """
    if observer not in t_lim_obsLocation:
        try:
            t_lim_obsLocation[observer] = get_horizons_mjd_range(observer)
        except Exception as exc:
            warnings.warn(f'Could not retrieve {observer} ephemeris date '
                          f'range: {exc}', RuntimeWarning, stacklevel=2)
            t_lim_obsLocation[observer] = (None, None)

    return t_lim_obsLocation[observer]


def _observer_limited_plot_times(t_mod, baseline, obs_location, step=1):
    """Keep extended plot dates inside finite-coverage observer ephemerides."""
    start = t_mod.min() - baseline
    stop = t_mod.max() + baseline
    # Earth and other unlimited observers: no clipping, no query.
    obs_location = str(obs_location).casefold()
    range_key = next((observer for observer in _FINITE_EPHEM_OBSERVERS
                      if observer.casefold() == obs_location), None)
    if range_key is None:
        return np.arange(start, stop, step)

    # First use for this observer triggers the (cached) Horizons lookup.
    min_mjd, max_mjd = _observer_mjd_range(range_key)
    if min_mjd is None or max_mjd is None:
        return t_mod

    # The observer interpolation requests two days of Horizons support.
    start = max(start, min_mjd + 3)
    stop = min(stop, max_mjd - 3)
    return np.arange(start, stop, step)


# Fixed value written into a filter slot that is not fitted.
FIXED_VALUE = 0.0

# Floor for a non-finite JAX log-likelihood (G-06).
_LN_L_FLOOR = -1.0e300

# Minimum independent JAXNS live points in parameter-estimation mode.
_JAXNS_MIN_INDEPENDENT_LIVE = 5


def _floor_nonfinite_lnL(value):
    """Replace a non-finite host log-likelihood with ``_LN_L_FLOOR``.

    Parameters
    ----------
    value : float
        Scalar log-likelihood, possibly NaN or Inf.

    Returns
    -------
    lnL_safe : float
        ``value`` when finite, otherwise ``_LN_L_FLOOR``.
    """
    value = float(value)
    if np.isfinite(value):
        return value
    return _LN_L_FLOOR


# One warning per legacy column name in this process.
_LEGACY_COLUMN_WARNED = set()

# Sidecar layout written next to MultiNest results.
RESULTS_SCHEMA = 2


def _jax_param_index(names, base, filt_idx=None):
    """Return a scalar or one-based per-filter parameter index.

    Parameters
    ----------
    names : sequence of str
        Fitted parameter names.
    base : str
        Parameter name without a filter suffix.
    filt_idx : int or None
        0-based filter index. ``None`` selects the unsuffixed name.

    Returns
    -------
    index : int or None
        Position in ``names``, or ``None`` when the name was fixed
        and dropped from the fitted cube.
    """
    key = base if filt_idx is None else f'{base}{filt_idx + 1}'
    if key in names:
        return names.index(key)

    # An unsuffixed name is only a fallback for parameters that were
    # never expanded. A dropped fixed slot must stay None.
    if filt_idx is not None and base in names:
        return names.index(base)
    return None


def _class_vector_slots(names, base_names, filt_names, fixed, filt_idx,
                        tied=None):
    """Map one filter onto the class ``fitter_param_names`` order.

    Parameters
    ----------
    names : sequence of str
        Fitted cube names.
    base_names : sequence of str
        Unsuffixed class ``fitter_param_names``.
    filt_names : set of str
        Names that expand once per filter.
    fixed : dict
        Suffixed name -> fixed value for slots omitted from the cube.
    filt_idx : int
        0-based unified filter index.
    tied : dict or None
        Suffixed target -> suffixed source, from ``fitter.tied_params``.
        A tied slot reads the source cube entry, so the value and its
        gradient follow the parameter it is tied to.

    Returns
    -------
    slots : tuple
        Each entry is ``('i', index)`` for a fitted or tied value, or
        ``('v', float)`` for a fixed value. The tuple follows
        ``base_names``.

    Notes
    -----
    Shared event parameters are read once. Per-filter parameters use
    the 1-based suffix of ``filt_idx``. A suffix dropped by
    ``tie_fit_param`` reads the source column. Any other missing
    suffix uses the fixed value.
    """
    if tied is None:
        tied = {}
    slots = []
    for name in base_names:
        if name not in filt_names:
            slots.append(('i', names.index(name)))
            continue

        # 1-based suffix matches the expanded cube.
        key = f'{name}{int(filt_idx) + 1}'
        if key in names:
            slots.append(('i', names.index(key)))
        elif key in tied:
            source = tied[key]
            if source not in names:
                raise ValueError(
                    f'{key} is tied to {source}, which is not fitted.'
                )
            # Same cube column as the source. The gradient flows
            # through that parameter inside the traced function.
            slots.append(('i', names.index(source)))
        else:
            slots.append(('v', float(fixed.get(key, 0.0))))
    return tuple(slots)


def _assemble_class_vector(param_vec, slots):
    """Stack one filter's class-order parameter vector.

    Parameters
    ----------
    param_vec : array_like, shape (n_fit,)
        Fitted parameter cube.
    slots : tuple
        Output of :func:`_class_vector_slots`.

    Returns
    -------
    class_vec : jax.numpy.ndarray, shape (n_class,)
        Values in the unsuffixed class ``fitter_param_names`` order.
    """
    cols = []
    for kind, payload in slots:
        if kind == 'i':
            cols.append(param_vec[payload])
        else:
            cols.append(jnp.asarray(payload, dtype=jnp.float64))
    return jnp.stack(cols)


# FSBL contour-tier size estimate: prior draws besides the prior median,
# safety factor on the largest count of hard epochs, and a fixed pad.
_K_CONTOUR_DRAWS = 8
_K_CONTOUR_FACTOR = 1.5
_K_CONTOUR_PAD = 16


def count_hard_epochs(model, t, filt_idx):
    """
    Number of FSBL epochs the hexadecapole tier cannot handle.

    Evaluates :func:`bagle.kernels.fsbl_jax.fsbl_hexadecapole` in the
    model's contour frame and counts the epochs whose magnification or
    centroid error estimate exceeds the tier-1 tolerances. These epochs
    need the contour tier, so the count is the smallest ``k_contour`` that
    leaves no overflow.

    Parameters
    ----------
    model : bagle.model_jax.FSBL
        Host FSBL model (any class with ``_contour_frame``).
    t : numpy.ndarray, float, shape (N_times,)
        Times (MJD).
    filt_idx : int
        Filter index (observer and parallax).

    Returns
    -------
    n_hard : int
        Number of epochs that fail the tier-1 test.
    """
    from bagle.kernels.fsbl_jax import (
        TIER_TOL_CEN,
        TIER_TOL_MAG,
        fsbl_hexadecapole,
    )

    zeta_c, z1, z2, m1, m2, rho, _shift = model._contour_frame(t, filt_idx)

    # A static lens takes scalar positions (one caustic for all epochs).
    if np.ptp(z1) == 0 and np.ptp(z2) == 0:
        z1, z2 = complex(z1[0]), complex(z2[0])

    # Tier-1 error estimates and the epochs that fail them.
    _mag, _cen, err_mag, err_cen = fsbl_hexadecapole(
        jnp.asarray(zeta_c), rho, z1, z2, m1, m2)
    hard = ((np.asarray(err_mag) > TIER_TOL_MAG)
            | (np.asarray(err_cen) > TIER_TOL_CEN))

    return int(np.sum(hard))


def estimate_k_contour(fitter, t, filt_idx, n_draws=_K_CONTOUR_DRAWS, seed=0):
    """
    Estimate the FSBL contour-tier size ``k_contour`` for one data set.

    Counts the hard epochs (:func:`count_hard_epochs`) at the prior median
    and at ``n_draws`` seeded prior draws, and returns
    ``ceil(1.5 * max_count) + 16`` (``docs/dev/finite_source_kernels.md``,
    section 5.4).

    Parameters
    ----------
    fitter : MicrolensSolver
        Fitter with ``priors``, ``fitter_param_names`` and ``get_model``.
    t : numpy.ndarray, float, shape (N_times,)
        Times of this data set (MJD).
    filt_idx : int
        Filter index passed to the model (observer and parallax).
    n_draws : int, optional
        Random prior draws in addition to the prior median.
    seed : int, optional
        Seed for the prior draws, so the estimate is reproducible.

    Returns
    -------
    k_contour : int or None
        Contour-tier size, or ``None`` (contour at every epoch) when the
        estimate reaches ``N_times``, the model has no contour frame (for
        example binary sources), or no draw gave a valid model.

    Notes
    -----
    Set ``fitter.data['k_contour']`` to an int (or ``'full'``) to override
    this estimate. :func:`k_contour_overflow` checks a chosen ``k_contour``
    at other parameters, for example the best fit.
    """
    # Only single-source FSBL models expose the contour-integral frame.
    if not hasattr(fitter.model_class, '_contour_frame'):
        return None

    n_times = t.size
    names = fitter.fitter_param_names
    rng = np.random.default_rng(seed)

    # Unit cubes: the prior median first, then seeded prior draws.
    cubes = [np.full(len(names), 0.5)]
    cubes += [rng.uniform(size=len(names)) for _ in range(n_draws)]

    n_hard = []
    for cube in cubes:
        # Physical values from each prior, then the host model.
        physical = [fitter.priors[name].ppf(cube[i])
                    for i, name in enumerate(names)]
        try:
            model = fitter.get_model(physical)
            n_hard.append(count_hard_epochs(model, t, filt_idx))
        except Exception:
            # Some prior corners give no valid model; skip those draws.
            continue

    if not n_hard:
        return None

    # Safety margin over the hardest draw; a full-size tier is no tier.
    k_contour = int(math.ceil(_K_CONTOUR_FACTOR * max(n_hard))) + _K_CONTOUR_PAD
    if k_contour >= n_times:
        return None

    return k_contour


def k_contour_overflow(fitter, params):
    """
    Hard FSBL epochs beyond the contour tier, per data set, at ``params``.

    The traced likelihood cannot warn from inside a compiled function, so
    call this after a fit (for example at the best-fit or a few posterior
    samples). A positive count means the hexadecapole value was used at
    epochs that needed the contour; refit with a larger
    ``fitter.data['k_contour']``.

    Parameters
    ----------
    fitter : MicrolensSolver
        Fitter whose JAX likelihood has been built (it holds
        ``k_contour_estimates``).
    params : dict, astropy.table.Row or sequence
        Fitted parameter values, as accepted by ``fitter.get_model``.

    Returns
    -------
    overflow : dict
        Data-set key (``'phot1'``, ``'ast1'``, ...) to the number of hard
        epochs beyond that data set's ``k_contour``. Data sets that use the
        full contour (``k_contour`` None) are left out.
    """
    model = fitter.get_model(params)
    mapping = getattr(fitter, 'map_phot_idx_to_ast_idx', [])

    overflow = {}
    for key, k in getattr(fitter, 'k_contour_estimates', {}).items():
        if k is None:
            continue

        # Times and filter index of this data set.
        if key.startswith('phot'):
            idx = int(key[4:]) - 1
            t = np.asarray(fitter.data[f't_phot{idx + 1}'], dtype=np.float64)
            filt_idx = idx
        else:
            idx = int(key[3:]) - 1
            t = np.asarray(fitter.data[f't_ast{idx + 1}'], dtype=np.float64)
            filt_idx = mapping[idx] if idx < len(mapping) else idx

        n_hard = count_hard_epochs(model, t, filt_idx)
        overflow[key] = max(n_hard - k, 0)

    return overflow


def _resolve_k_contour(fitter, t, filt_idx):
    """
    FSBL contour-tier size for one data set: user override or estimate.

    Parameters
    ----------
    fitter : MicrolensSolver
        Fitter; ``fitter.data['k_contour']`` is the optional override.
    t : numpy.ndarray, float, shape (N_times,)
        Times of this data set (MJD).
    filt_idx : int
        Filter index passed to the model.

    Returns
    -------
    k_contour : int or None
        ``None`` integrates every epoch with the contour.

    Notes
    -----
    ``data['k_contour']`` may be an int (used for every data set),
    ``'full'`` (contour at every epoch) or ``'auto'``; a missing key means
    ``'auto'``, which calls :func:`estimate_k_contour`.
    """
    k_user = fitter.data.get('k_contour', 'auto')

    if k_user == 'full' or k_user is None:
        return None
    if k_user == 'auto':
        return estimate_k_contour(fitter, t, filt_idx)

    return int(k_user)


def build_explicit_jax_loglik_fn(fitter):
    """
    Build a JIT-compiled log-likelihood function directly from 
    model Param-mixin methods using JAX.

    Parameters
    ----------
    fitter : object
        The MicrolensSolver or similar fitter class, with attributes 
        such as model_class, fitter_param_names, n_phot_sets, data, etc.

    Returns
    -------
    log_likely_fn : callable or None
        A jitted callable accepting a parameter vector and returning the 
        total log-likelihood, or None if not supported.
    ctx : None
        Context object (currently None, possible extension point).

    Notes
    -----
    Raises ``NotImplementedError`` when the model class is not in
    :data:`bagle.model_jax.JAX_LIKELIHOOD_CLASSES`, when the fitted
    names include ``add_err`` / ``mult_err``, or when a required
    ``jax_log_likely_*`` method is missing. Uses caching to avoid
    redundant compilation.
    """
    from bagle import model_jax as _model_jax

    names = tuple(fitter.fitter_param_names)
    tied = dict(getattr(fitter, 'tied_params', {}) or {})
    # Do not use ``or`` on these: a NumPy array has no single truth value.
    obs_raw = getattr(fitter, 'obs_locations', None)
    phot_raw = getattr(fitter, 'has_phot', None)
    ast_raw = getattr(fitter, 'has_ast', None)
    obs_locations = tuple(obs_raw) if obs_raw is not None else ()
    has_phot = tuple(phot_raw) if phot_raw is not None else ()
    has_ast = tuple(ast_raw) if ast_raw is not None else ()
    n_phot = int(getattr(fitter, 'n_phot_sets', 0) or 0)
    n_ast = int(getattr(fitter, 'n_ast_sets', 0) or 0)

    # Recompile when the observer list, the fitted names, the ties,
    # or the time-array identity changes. The cache lives on this fitter.
    cache_key = (
        names,
        tuple(sorted((str(key), str(val)) for key, val in tied.items())),
        obs_locations,
        has_phot,
        has_ast,
        float(fitter.data['raL']) if 'raL' in fitter.data else None,
        float(fitter.data['decL']) if 'decL' in fitter.data else None,
        float(fitter.data['t0par']) if 't0par' in fitter.data else None,
        int(fitter.data['n_outline']) if 'n_outline' in fitter.data else 50,
        str(fitter.data.get('k_contour', 'auto')),
        tuple(id(fitter.data.get(f't_phot{i + 1}')) for i in range(n_phot)),
        tuple(id(fitter.data.get(f't_ast{i + 1}')) for i in range(n_ast)),
        tuple(id(fitter.data.get(f'scan_angle{i + 1}')) for i in range(n_ast)),
    )
    cached = getattr(fitter, '_explicit_jax_loglik_cache', None)
    cached_key = getattr(fitter, '_explicit_jax_loglik_cache_key', None)
    if cached is not None and cached_key == cache_key:
        return cached

    model_class = fitter.model_class
    class_name = model_class.__name__

    # Only verified concrete classes may use the traced JAX path.
    if class_name not in _model_jax.JAX_LIKELIHOOD_CLASSES:
        raise NotImplementedError(
            f"{class_name} has no JAX likelihood. "
            "Use MicrolensSolver (host likelihood) or add a JAX likelihood "
            "(see docs/dev/jax_swap_plan.md, Step 7)."
        )

    # Additive / multiplicative photometric error params are unsupported.
    bad_err = [n for n in names if 'add_err' in n or 'mult_err' in n]
    if bad_err:
        raise NotImplementedError(
            f"{class_name} JAX likelihood does not support fitted error "
            f"parameters {bad_err}. Fix those parameters or use "
            "MicrolensSolver (host likelihood)."
        )

    phot_method = getattr(model_class, 'jax_log_likely_photometry', None)
    ast_method = getattr(model_class, 'jax_log_likely_astrometry', None)
    need_phot = bool(
        getattr(model_class, 'photometryFlag', False)
        and fitter.n_phot_sets
    )
    need_ast = bool(
        getattr(model_class, 'astrometryFlag', False)
        and fitter.n_ast_sets
    )

    # Required methods must exist for the datasets on this fitter.
    if need_phot and phot_method is None:
        raise NotImplementedError(
            f"{class_name} is missing jax_log_likely_photometry."
        )
    if need_ast and ast_method is None:
        raise NotImplementedError(
            f"{class_name} is missing jax_log_likely_astrometry."
        )

    base_names = tuple(model_class.fitter_param_names)
    filt_names = set(getattr(model_class, 'filt_param_names', ()) or ())
    fixed = dict(getattr(fitter, 'fixed_dataset_params', {}) or {})
    # Shared names must still be in the fitted cube. Per-filter names
    # are filled later, including slots fixed at 0.
    try:
        for name in base_names:
            if name not in filt_names and name not in names:
                raise NotImplementedError(
                    f"{class_name} JAX likelihood needs shared parameter "
                    f"{name!r} in the fitted cube."
                )
    except TypeError as exc:
        raise NotImplementedError(
            f"{class_name} JAX likelihood cannot read fitter_param_names."
        ) from exc

    # Check if parallax info is needed and available
    use_parallax = bool(getattr(model_class, 'parallaxFlag', False))
    use_parallax &= 'raL' in fitter.data and 'decL' in fitter.data
    raL = float(fitter.data['raL']) if use_parallax else None
    decL = float(fitter.data['decL']) if use_parallax else None
    if use_parallax:
        assert raL is not None and decL is not None  # Safety check

    weights = getattr(fitter, 'weights', None)
    is_gp = 'GP' in model_class.__name__

    # Finite-source limb count for FSPL / BFSPL traced methods.
    n_out = int(fitter.data['n_outline']) if 'n_outline' in fitter.data else 50

    # If GP model, verify tinygp is importable
    if is_gp:
        try:
            import tinygp  # noqa: F401
        except ImportError:
            return None, None

    # FSBL / BFSBL methods take a static contour-tier size. The chosen
    # values are kept on the fitter for inspection.
    phot_takes_k = (phot_method is not None and 'k_contour'
                    in inspect.signature(phot_method).parameters)
    ast_takes_k = (ast_method is not None and 'k_contour'
                   in inspect.signature(ast_method).parameters)
    # Methods that accept Gaia along-scan (1-D) astrometry.
    ast_takes_scan = (ast_method is not None and 'scan_angle'
                      in inspect.signature(ast_method).parameters)
    fitter.k_contour_estimates = {}

    # --- Build photometry blocks for each filter ---
    phot_blocks = []
    for filt_idx in range(fitter.n_phot_sets if need_phot else 0):
        # Observation times (MJD)
        t = np.asarray(fitter.data[f't_phot{filt_idx + 1}'], dtype=np.float64)

        # This photometric series is a prefix of the unified list.
        obs_loc = 'earth'
        if filt_idx < len(obs_locations):
            obs_loc = obs_locations[filt_idx]

        # Precompute parallax vectors for this filter's observer.
        pvec = None
        if use_parallax:
            pvec = jax_physics.precompute_parallax_vectors(
                raL, decL, t, obs_location=obs_loc
            )

        # Index for "b_sff" parameter for this filter. None means fixed.
        idx_b = _jax_param_index(names, 'b_sff', filt_idx)

        # Determine which magnitude param is being used
        phot_names = tuple(getattr(model_class, 'phot_param_names', ()))
        if 'mag_src_pri' in phot_names:
            idx_mag = (
                _jax_param_index(names, 'mag_src_pri', filt_idx),
                _jax_param_index(names, 'mag_src_sec', filt_idx),
            )
        elif 'mag_base' in phot_names:
            idx_mag = _jax_param_index(names, 'mag_base', filt_idx)
        else:
            idx_mag = _jax_param_index(names, 'mag_src', filt_idx)

        # Class-order vector for this filter. A tied suffix reads
        # the source column; any other missing suffix is fixed.
        try:
            slots = _class_vector_slots(
                names, base_names, filt_names, fixed, filt_idx, tied
            )
        except ValueError:
            return None, None

        # Build GP parameter indices if using GP
        gp_indices = {}
        if is_gp:
            for key in ('gp_log_sigma', 'gp_log_rho', 'gp_rho',
                        'gp_log_S0', 'gp_log_omega04_S0', 'gp_log_omega0_S0',
                        'gp_log_omega0', 'gp_log_jit_sigma'):
                gp_idx = _jax_param_index(names, key, filt_idx)
                if gp_idx is None:
                    continue
                gp_indices[key] = gp_idx

        # Compute data weight for this filter (default 1.0)
        weight = 1.0
        if weights is not None and filt_idx < len(weights):
            weight = float(weights[filt_idx])

        # FSBL contour-tier size (static), for methods that take one.
        k_phot = None
        if phot_takes_k:
            k_phot = _resolve_k_contour(fitter, t, filt_idx)
            fitter.k_contour_estimates[f'phot{filt_idx + 1}'] = k_phot

        # Collect all relevant info for this photometric dataset/filter
        phot_blocks.append((
            t, np.asarray(fitter.data[f'mag{filt_idx + 1}']),
            np.asarray(fitter.data[f'mag_err{filt_idx + 1}']),
            pvec, idx_b, idx_mag, gp_indices, weight, slots, k_phot
        ))

    # --- Build astrometry blocks for each astrometric dataset ---
    ast_blocks = []
    mapping = getattr(fitter, 'map_phot_idx_to_ast_idx', [])
    for ast_idx in range(fitter.n_ast_sets if need_ast else 0):
        # Observation times (MJD)
        t = np.asarray(fitter.data[f't_ast{ast_idx + 1}'], dtype=np.float64)

        # Map this astrometric series onto its unified filter.
        phot_idx = (
            mapping[ast_idx] if ast_idx < len(mapping) else ast_idx
        )
        obs_loc = 'earth'
        if phot_idx < len(obs_locations):
            obs_loc = obs_locations[phot_idx]

        # Parallax table for this filter's observer, not a default Earth.
        pvec = None
        if use_parallax:
            pvec = jax_physics.precompute_parallax_vectors(
                raL, decL, t, obs_location=obs_loc
            )

        # b_sff is usage 'both', so it is fitted. Magnitudes may be fixed.
        idx_b = _jax_param_index(names, 'b_sff', phot_idx)
        idx_mag_src = None
        idx_dmag = None
        idx_dmag_lt = None
        phot_names = tuple(getattr(model_class, 'phot_param_names', ()))
        if 'mag_src' in phot_names:
            idx_mag_src = _jax_param_index(names, 'mag_src', phot_idx)
        elif 'mag_base' in phot_names:
            idx_mag_src = _jax_param_index(names, 'mag_base', phot_idx)
        if 'dmag_Lp_Ls' in phot_names:
            idx_dmag = _jax_param_index(names, 'dmag_Lp_Ls', phot_idx)
        if 'dmag_Lp_Lt' in phot_names:
            idx_dmag_lt = _jax_param_index(names, 'dmag_Lp_Lt', phot_idx)

        try:
            slots = _class_vector_slots(
                names, base_names, filt_names, fixed, phot_idx, tied
            )
        except ValueError:
            return None, None

        # Compute data weight for this astrometric dataset (default 1.0)
        weight_idx = fitter.n_phot_sets + ast_idx
        weight = 1.0
        if weights is not None and weight_idx < len(weights):
            weight = float(weights[weight_idx])

        # FSBL contour-tier size (static), for methods that take one.
        k_ast = None
        if ast_takes_k:
            k_ast = _resolve_k_contour(fitter, t, phot_idx)
            fitter.k_contour_estimates[f'ast{ast_idx + 1}'] = k_ast

        # Gaia along-scan data have no ypos / ypos_err and carry a scan
        # angle per epoch; the traced method then compares the model rotated
        # into the scan frame (jax_physics.astrometry_in_data_frame).
        y_raw = fitter.data.get(f'ypos{ast_idx + 1}')
        y_err_raw = fitter.data.get(f'ypos_err{ast_idx + 1}')
        scan_raw = fitter.data.get(f'scan_angle{ast_idx + 1}')
        y_ast = None if y_raw is None else np.asarray(y_raw)
        y_err_ast = None if y_err_raw is None else np.asarray(y_err_raw)
        scan_ast = None if scan_raw is None else np.asarray(scan_raw, dtype=float)
        if scan_ast is not None and not ast_takes_scan:
            raise NotImplementedError(
                f"{class_name}.jax_log_likely_astrometry does not take "
                "scan_angle; Gaia along-scan astrometry is not supported "
                "for this class in the JAX likelihood."
            )

        # Store everything needed for this astrometric dataset
        ast_blocks.append((
            t, np.asarray(fitter.data[f'xpos{ast_idx + 1}']), y_ast,
            np.asarray(fitter.data[f'xpos_err{ast_idx + 1}']), y_err_ast,
            pvec, idx_b, idx_mag_src, idx_dmag, idx_dmag_lt, weight, slots,
            k_ast, scan_ast
        ))

    def log_likely(param_vec):
        """
        Compute the (unnormalized) log-likelihood for a given parameter vector.

        Parameters
        ----------
        param_vec : array-like, shape (n_params,)
            Input model parameter vector.

        Returns
        -------
        lnL : float
            The total log-likelihood for the observations given param_vec.
        """
        param_vec = jnp.asarray(param_vec, dtype=jnp.float64)
        lnL = jnp.asarray(0.0, dtype=jnp.float64)

        # Each filter rebuilds the unsuffixed class vector so xS0 and
        # the other filt parameters match that observer.
        for (t, mag_obs, mag_err, pvec, idx_b, idx_mag, gp_indices,
             weight, slots, k_phot) in phot_blocks:
            assert phot_method is not None
            base_vec = _assemble_class_vector(param_vec, slots)
            b_sff = param_vec[idx_b] if idx_b is not None else 1.0

            # A missing magnitude index is a fixed slot (value 0).
            if isinstance(idx_mag, tuple):
                mag_param = tuple(
                    param_vec[idx] if idx is not None else 0.0
                    for idx in idx_mag
                )
            elif idx_mag is None:
                mag_param = 0.0
            else:
                mag_param = param_vec[idx_mag]

            # Collect GP params if present
            gp_params = (
                {key: param_vec[idx] for key, idx in gp_indices.items()}
                if gp_indices else None
            )

            # Optional kwargs accepted by some Param mixins (geoproj, etc.).
            phot_kwargs = dict(
                parallax_vectors=pvec, gp_params=gp_params,
                fixed_jitter='GPnoJitter' not in model_class.__name__,
            )
            phot_sig = inspect.signature(phot_method)
            if 'raL' in phot_sig.parameters and 'raL' in fitter.data:
                phot_kwargs['raL'] = fitter.data['raL']
            if 'decL' in phot_sig.parameters and 'decL' in fitter.data:
                phot_kwargs['decL'] = fitter.data['decL']
            if 't0par' in phot_sig.parameters and 't0par' in fitter.data:
                phot_kwargs['t0par'] = fitter.data['t0par']
            # FSPL / BFSPL take a static n_outline; FSBL default None = adaptive.
            if 'n_outline' in phot_sig.parameters:
                n_outline_default = phot_sig.parameters['n_outline'].default
                if n_outline_default is not None:
                    phot_kwargs['n_outline'] = n_out
            # FSBL: hexadecapole everywhere, contour for k_phot epochs.
            if k_phot is not None:
                phot_kwargs['k_contour'] = k_phot

            # Add weighted likelihood for this photometric dataset
            lnL += weight * phot_method(
                base_vec, t, mag_obs, mag_err, b_sff, mag_param, **phot_kwargs
            )

        # Compute sum of log-likelihood contributions from each astrometric dataset
        # Only forward mag_src / dmag to methods that accept them (PSBL/PSTL).
        ast_accepts_mag = False
        ast_accepts_dmag = False
        ast_accepts_dmag_lt = False
        if ast_method is not None:
            ast_sig = inspect.signature(ast_method)
            ast_accepts_mag = 'mag_src' in ast_sig.parameters
            ast_accepts_dmag = 'dmag_Lp_Ls' in ast_sig.parameters
            ast_accepts_dmag_lt = 'dmag_Lp_Lt' in ast_sig.parameters

        for (t, x_obs, y_obs, x_err, y_err, pvec, idx_b, idx_mag_src,
             idx_dmag, idx_dmag_lt, weight, slots, k_ast,
             scan_ast) in ast_blocks:
            assert ast_method is not None
            base_vec = _assemble_class_vector(param_vec, slots)
            b_sff = param_vec[idx_b] if idx_b is not None else 1.0
            # Optional luminous-lens / mag args for PSBL-style methods.
            kwargs = dict(b_sff=b_sff, parallax_vectors=pvec)
            # Geoproj astrometry converts t0 / piE with the same fixed data.
            if 'raL' in ast_sig.parameters and 'raL' in fitter.data:
                kwargs['raL'] = fitter.data['raL']
            if 'decL' in ast_sig.parameters and 'decL' in fitter.data:
                kwargs['decL'] = fitter.data['decL']
            if 't0par' in ast_sig.parameters and 't0par' in fitter.data:
                kwargs['t0par'] = fitter.data['t0par']
            # FSPL / BFSPL take a static n_outline; FSBL default None = adaptive.
            if 'n_outline' in ast_sig.parameters:
                n_outline_default = ast_sig.parameters['n_outline'].default
                if n_outline_default is not None:
                    kwargs['n_outline'] = n_out
            # FSBL: hexadecapole everywhere, contour for k_ast epochs.
            if k_ast is not None:
                kwargs['k_contour'] = k_ast
            # Gaia along-scan data: scan angle per epoch.
            if scan_ast is not None:
                kwargs['scan_angle'] = scan_ast
            if ast_accepts_mag:
                if idx_mag_src is None:
                    mag_value = jnp.asarray(0.0, dtype=jnp.float64)
                else:
                    mag_value = param_vec[idx_mag_src]
                # Convert mag_base → mag_src when needed.
                phot_names = tuple(
                    getattr(model_class, 'phot_param_names', ())
                )
                if 'mag_base' in phot_names:
                    mag_value = mag_value - 2.5 * jnp.log10(
                        jnp.maximum(b_sff, 1e-12)
                    )
                kwargs['mag_src'] = mag_value
            if ast_accepts_dmag and idx_dmag is not None:
                kwargs['dmag_Lp_Ls'] = param_vec[idx_dmag]
            if ast_accepts_dmag_lt and idx_dmag_lt is not None:
                kwargs['dmag_Lp_Lt'] = param_vec[idx_dmag_lt]
            lnL += weight * ast_method(
                base_vec, t, x_obs, y_obs, x_err, y_err, **kwargs
            )

        return lnL

    # Compile the likelihood using JAX JIT
    result = jax.jit(log_likely), None

    fitter._explicit_jax_loglik_cache = result
    fitter._explicit_jax_loglik_cache_key = cache_key

    return result


def _model_astrometry_in_data_frame(pos_model, y_obs, scan_angle):
    """
    Model astrometry in the frame of the astrometric data.

    Two-dimensional data (``y_obs`` given) are East / North offsets. Gaia
    one-dimensional data (no ``y_obs``) are along-scan positions, so the
    model is rotated into the scan frame first
    (:func:`bagle.frame_convert.convert_astrometry_to_scan_frame`).

    Parameters
    ----------
    pos_model : ndarray, shape (N, 2)
        Model East / North positions (arcsec).
    y_obs : ndarray or None
        Observed North positions; None for along-scan-only data.
    scan_angle : ndarray or None
        Gaia scan angle (degrees) per epoch, for along-scan data.

    Returns
    -------
    x_mod, y_mod : ndarray, shape (N,)
        Model positions to compare with ``x_obs`` and ``y_obs``.
    """
    # East / North data, or 1-D data without a scan angle.
    if y_obs is not None or scan_angle is None:
        return pos_model[:, 0], pos_model[:, 1]

    # Along-scan (w) and across-scan (z) model positions.
    return fconv.convert_astrometry_to_scan_frame(pos_model[:, 0],
                                                  pos_model[:, 1], scan_angle)


class MicrolensSolver(Solver):
    """
    A PyMultiNest solver to find the optimal parameters, given data and
    a microlensing model from model.py.
    DESPITE THE NAME YOU CAN ALSO USE IT TO FIT ANY WORKING MODELS IN MODEL.PY!

    Attributes
    ----------
    data : dictionary
        Observational data used to fit a microlensing model. What the data must
        contain depends on what type of microlensing model you are solving for.

        The data dictionary must always photometry information of at least one
        filter. This data must contain the times, magnitudes, and magnitude
        errors of the observations. The keys to these arrays are:

            * `t_phot1` (MJD)
            * `mag1` (magnitudes)
            * `mag_err1` (magnitudes)

        PSPL_Solver supports multiple photometric filters. For each
        additional filter, increments the extension of the above keys by one.
        For example, a second filter would be:

            * `t_phot2` (MJD)
            * `mag2` (magnitudes)
            * `mag_err2` (magnitudes)

        PSPL_Solver supports solving microlensing models that calculate with
        parallax. These models must be accompanied with data that contains the
        right ascenscion and declination of the target. These keys are:

            * `raL` (decimal degrees)
            * `decL` (decimal degrees)

        PSPL_Solver supports solving microlensing models that fit astrometry.
        These models must be accompanied with data that contains astrometric
        observations in the following keys:

            * `t_ast` (MJD)
            * `xpos` (arcsec along East-West increasing to the East)
            * `ypos` (arcsec along the North-South increasing to the North)
            * `xpos_err` (arcsec)
            * `ypos_err` (arcsec)

    model_class :
        PSPL_Solver must be provided with the microlensing model that you are
        trying to fit to your data. These models are written out in model.py,
        along with extensive documentation as to their content and
        construction in the file's docstring. The model can support either

        1.  PSPL, PSBL, PSTL, BSPL, BSBL, FSPL, FSBL, BFSPL, or BFSBL;
        2.  photometric data only, photometric and astrometric data, or
            astrometric data only;
        3.  parallax or no parallax; and
        4.  different parameterizations of the model.

        For example, a model with accepts both astrometric and photometric
        data, uses parallax, and uses a parameterization that includes the
        distance to the source and the lens is: `PSPL_PhotAstrom_Par_Param1`.

    custom_additional_param_names : list, optional 
        If provided, the fitter will override the default
        `additional_param_names` of the model_class. These are the parameters,
        besides those that are being fitted for, that are written out to disk
        for posterior plotting after the fit has completed. They must exist
        as a variable in the model object. To see the default
        additional_param_names run:
            `print(model_class.additional_param_names)`
    add_error_on_photometry : boolean, optional
        If set to True, the fitter will fit for an additive error to the
        photometric magnitudes in the fitting process. This error will have
        the name `add_errN`, with an `N` equal to the filter number.
    multiply_error_on_photometry : boolean, optional
        If set to True, the fitter will fit for a multiplicative error to the
        photometric magnitudes in the fitting process. This error will have
        the name `mult_errN`, with an `N` equal to the filter number.
    All other parameters :
            See pymultinest.run() for a description of all other parameters.

    Examples
    --------

    Assuming that a data dictionary has been instantiated with the above keys,
    and that a model has been loaded in from model.py, PSPL_Solver can be run
    with the following commands:
    .. code::

        fitter = PSPL_Solver(data,
                             PSPL_PhotAstrom_Par_Param1,
                             add_error_on_photometry=True,
                             custom_additional_param_names=['dS', 'tE'],
                             outputfiles_basename='./model_output/test_')
        fitter.solve()
    """

    default_priors = {
        'mL': ('make_gen', 0, 100),
        'mLp': ('make_gen', 0, 100),
        'mLs': ('make_gen', 0, 100),
        'mSp': ('make_gen', 0, 100),
        'mSs': ('make_gen', 0, 100),
        'mLt': ('make_gen', 0, 100),
        't0': ('make_t0_gen', None, None),
        't0_geotr': ('make_t0_gen', None, None),
        't0_prim': ('make_t0_gen', None, None),
        't0_p': ('make_t0_gen', None, None),
        'xS0_E': ('make_xS0_gen', None, None),
        'xS0_N': ('make_xS0_gen', None, None),
        'xS0_com_E': ('make_xS0_gen', None, None),
        'xS0_com_N': ('make_xS0_gen', None, None),
        'xS0_p_E': ('make_xS0_gen', None, None),
        'xS0_p_N': ('make_xS0_gen', None, None),
        'u0_amp': ('make_gen', -1, 1),
        'u0_amp_prim': ('make_gen', -1, 1),
        'beta': ('make_gen', -2, 2),
        'beta_com': ('make_gen', -2, 2),
        'beta_p': ('make_gen', -2, 2),
        'muL_E': ('make_gen', -20, 20),
        'muL_N': ('make_gen', -20, 20),
        'muS_E': ('make_muS_EN_gen', None, None),
        'muS_N': ('make_muS_EN_gen', None, None),
        'dL': ('make_gen', 1000, 8000),
        'dS': ('make_gen', 100, 10000),
        'dL_dS': ('make_gen', 0.01, 0.99),
        # Astrometry clips a negative lens flux, so b_sff stays at most 1.
        'b_sff': ('make_gen', 0.0, 1.0),
        'mag_src': ('make_mag_src_gen', None, None),
        'mag_src_pri': ('make_mag_src_gen', None, None),
        'mag_src_sec': ('make_mag_src_gen', None, None),
        'mag_base': ('make_mag_base_gen', None, None),
        'dmag_Lp_Ls': ('make_gen', -20, 20),
        'dmag_Lp_Lt': ('make_gen', -20, 20),
        'tE': ('make_gen', 1, 400),
        'log_tE': ('make_truncnorm_gen', -0.2, 0.3, -4, 4),
        'piE_E': ('make_gen', -1, 1),
        'piE_N': ('make_gen', -1, 1),
        'piEN_piEE' : ('make_gen', -10, 10),
        'thetaE': ('make_lognorm_gen', 0, 1),
        'log10_thetaE': ('make_truncnorm_gen', 0.02, 0.35, -4, 4), #Updated prior from PopSyCLE runs in Abrams+ 2025
        'log_piE': ('make_truncnorm_gen', -0.2, 0.3, -4, 4),
        'log10_piE': ('make_truncnorm_gen', -0.2, 0.3, -4, 4),
        'pi_ref_frame': ('make_norm_gen', 0.0, 1.0),
        'q': ('make_gen', 0.001, 1),
        'q_12': ('make_gen', 0.001, 1),
        'q_13': ('make_gen', 0.001, 1),
        'alpha': ('make_gen', 0, 360),
        'alpha12': ('make_gen', 0, 360),
        'alpha13': ('make_gen', 0, 360),
        'phi': ('make_gen', 0, 360),
        'phi_muRel': ('make_gen', 0, 360),
        'sep': ('make_gen', 1e-4, 2e-2),
        'sep12': ('make_gen', 1e-4, 2e-2),
        'sep13': ('make_gen', 1e-4, 2e-2),
        'piS': ('make_piS', None, None),
        'add_err': ('make_gen', 0, 0.3),
        'mult_err': ('make_gen', 1.0, 3.0),
        # Phot-only FSPL: Einstein radii. Phot+astrom (arcsec) uses a
        # tighter range in ``make_default_priors`` when ``paramAstromFlag``.
        'radiusS': ('make_gen', 1E-4, 1E-2),
        'radiusS_pri': ('make_gen', 1E-4, 1E-2),
        'radiusS_sec': ('make_gen', 1E-4, 1E-2),
        # Linear limb darkening (Gamma convention), one per filter.
        'gamma': ('make_gen', 0.0, 1.0),
        'gamma_pri': ('make_gen', 0.0, 1.0),
        'gamma_sec': ('make_gen', 0.0, 1.0),
        'fratio_bin': ('make_gen', 0, 1),
        # We really need to make some normal distributions. All these are junk right now.
        # TODO: I don't think the above comment is accurate any more
        'gp_log_rho': ('make_norm_gen', 0, 5),
        'gp_log_S0': ('make_norm_gen', 0, 5),
        'gp_log_sigma': ('make_norm_gen', 0, 5), 
        'gp_rho':('make_invgamma_gen', None, None),
        'gp_log_omega0_S0':('make_norm_gen', 0, 5), # FIX... get from data
        'gp_log_omega04_S0':('make_norm_gen', 0, 5), # FIX... get from data
        'gp_log_omega0':('make_norm_gen', 0, 5),
        'delta_muS_sec_E':('make_gen', -5, 5),
        'delta_muS_sec_N':('make_gen', -5, 5),
        'delta_muL_sec_E':('make_gen', -5, 5),
        'delta_muL_sec_N':('make_gen', -5, 5),
        #orbital motion new priors
        't0_com': ('make_t0_gen', None, None),
        'u0_amp_com': ('make_gen', -1, 1),
        'thetaE_amp': ('make_lognorm_gen', 0, 1),
        'qS': ('make_gen', 0, 10),
        'muS_system_E': ('make_gen', -10, 10),
        'muS_system_N': ('make_gen', -10, 10),
        'accS_E': ('make_gen', -10, 10),
        'accS_N': ('make_gen', -10, 10),
        'accL_E': ('make_gen', -10, 10),
        'accL_N': ('make_gen', -10, 10),
        'accSsec_E': ('make_gen', -10, 10),
        'accSsec_N': ('make_gen', -10, 10),
        'accLsec_E': ('make_gen', -10, 10),
        'accLsec_N': ('make_gen', -10, 10),
        'omega': ('make_gen', -180, 180),
        'big_omega': ('make_gen', -180, 180),
        'omega_pri': ('make_gen', -180, 180),
        'omega_sec': ('make_gen', -180, 180),
        'big_omega_sec': ('make_gen', -180, 180),
        'big_omega_ter': ('make_gen', -180, 180),
        'i':('make_gen', -90, 90),
        'i_12':('make_gen', -90, 90),
        'i_23':('make_gen', -90, 90),
        'e':('make_gen', 0, 0.9),
        'e_12':('make_gen', 0, 0.9),
        'e_23':('make_gen', 0, 0.9),
        'p': ('make_gen', 0, 10000),
        'tp': ('make_gen', 0, 10000),
        'tp_12': ('make_gen', 0, 10000),
        'tp_23': ('make_gen', 0, 10000),
        'aleph': ('make_gen', 1, 10),
        'aleph_sec':('make_gen', 1, 10),
        'alphaL': ('make_gen', 0, 360),
        'sepS': ('make_gen', 1e-4, 2e-2),
        'sepL': ('make_gen', 1e-4, 2e-2),
        'a': ('make_gen', 1e-4, 2e-2),
        'a_12': ('make_gen', 1e-4, 2e-2),
        'a_23': ('make_gen', 1e-4, 2e-2),
        'aL': ('make_gen', 1e-4, 2e-2),
        'alphaS': ('make_gen', 0, 360),
        'omegaL': ('make_gen', -180, 180),
        'big_omegaL': ('make_gen', -180, 180),
        'omegaL_pri': ('make_gen', -180, 180),
        'big_omegaL_sec': ('make_gen', -180, 180),
        'iL':('make_gen', -90, 90),
        'eL':('make_gen', 0, 0.9),
        'pL': ('make_gen', 0, 10000),
        'tpL': ('make_gen', 0, 10000),
        'alephL': ('make_gen', 1, 10),
        'aleph_secL':('make_gen', 1, 10),
        'omegaS': ('make_gen', -180, 180),
        'big_omegaS': ('make_gen', -180, 180),
        'omegaS_pri': ('make_gen', -180, 180),
        'big_omegaS_sec': ('make_gen', -180, 180),
        'iS':('make_gen', -90, 90),
        'eS':('make_gen', 0, 0.9),
        'pS': ('make_gen', 0, 10000),
        'tpS': ('make_gen', 0, 10000),
        'alephS': ('make_gen', 1, 10),
        'aleph_secS':('make_gen', 1, 10),
        'gp_log_omega0':('make_norm_gen', 0, 5),
        'gp_log_jit_sigma':('make_norm_gen', 0, 5)
    }

    # LogLikelihood writes the derived parameters into the MultiNest cube.
    # Solvers that skip this get them from add_derived_params on load.
    derived_in_cube = True

    def __init__(self, data, model_class,
                 custom_additional_param_names=None,
                 add_error_on_photometry=False,
                 multiply_error_on_photometry=False,
                 use_phot_optional_params=True,
                 use_ast_optional_params=True,
                 wrapped_params=None,
                 importance_nested_sampling=False,
                 multimodal=True, const_efficiency_mode=False,
                 n_live_points=300,
                 evidence_tolerance=0.5, sampling_efficiency=0.8,
                 n_iter_before_update=100, null_log_evidence=-1e90,
                 max_modes=100, mode_tolerance=-1e90, single_gp=False,
                 outputfiles_basename="chains/1-", seed=-1, verbose=False,
                 resume=False, context=0, write_output=True, log_zero=-1e100,
                 max_iter=0, init_MPI=False, dump_callback='default'):
        """
        Accepted optional inputs are the same as on pymultinest.run().

        Note that prior distributions are defined upon initiatlization and
        can be modified on the object before running solve().

        Parameters
        ----------

        use_phot_optional_params : bool, or list of bools, optional
        optional photometry parameters

        single_gp: bool, optional
        Set as true if there are multiple datasets but only a single set
        of gp parameters.

        seed : int, optional
            Passed to pymultinest.run. The default -1 seeds MultiNest
            from the clock. Tests pass a fixed integer.

        """
        # This Solver uses MultiNest and scipy for statistcal distributions.
        self.stats_pkg = 'scipy'

        # Set the data, model, and error modes
        self.data = data
        self.model_class = model_class
        self.add_error_on_photometry = add_error_on_photometry
        self.multiply_error_on_photometry = multiply_error_on_photometry
        self.use_phot_optional_params = use_phot_optional_params
        self.use_ast_optional_params = use_ast_optional_params

        # Check the data
        self.check_data()

        # list of all possible multi-filt, multi-phot, multi-ast parameters that anyone
        # could ever possibly use.
        self.multi_filt_params = multi_filt_params

        self.gp_params = ['gp_log_sigma', 'gp_log_rho', 'gp_log_S0', 'gp_log_omega0', 'gp_rho',
                          'gp_log_omega0_S0', 'gp_log_omega04_S0', 'gp_log_omega0', 'gp_log_jit_sigma']

        # Set up parameterization of the model
        self.remove_digits = str.maketrans('', '', digits)  # removes nums from strings
        self.custom_additional_param_names = custom_additional_param_names
        self.n_phot_sets = None
        self.n_ast_sets = None
        self.single_gp = single_gp
        self.fitter_param_names = None
        self.fixed_param_names = None
        self.additional_param_names = None
        self.all_param_names = None
        self.n_dims = None
        self.n_params = None
        self.n_clustering_params = None
        self.setup_params()

        # Set multinest stuff
        self.multimodal = multimodal
        self.wrapped_params = wrapped_params
        self.importance_nested_sampling = importance_nested_sampling
        self.const_efficiency_mode = const_efficiency_mode
        self.n_live_points = n_live_points
        self.evidence_tolerance = evidence_tolerance
        self.sampling_efficiency = sampling_efficiency
        self.n_iter_before_update = n_iter_before_update
        self.null_log_evidence = null_log_evidence
        self.max_modes = max_modes
        self.mode_tolerance = mode_tolerance
        self.outputfiles_basename = outputfiles_basename
        self.seed = seed
        self.verbose = verbose
        self.resume = resume
        self.context = context
        self.write_output = write_output
        self.log_zero = log_zero
        self.max_iter = max_iter
        self.init_MPI = init_MPI

        # Use "default" string to indicate default callback.
        # Otherwise, user specified and can be None for no dumping.
        # The latter is important for NERSC runs. 
        if dump_callback == 'default':
            self.dump_callback = self.callback_plotter
        else:
            self.dump_callback = dump_callback

        # Setup the default priors
        self.priors = None
#        self.priors = {}
        self.make_default_priors()

        # Stuff needed for using multinest posteriors as priors.
        self.post_param_cdf = None
        self.post_param_names = None
        self.post_param_bininds = None
        self.post_param_bins = None

        # Make the output directory if doesn't exist
        if os.path.dirname(outputfiles_basename) != '':
            os.makedirs(os.path.dirname(outputfiles_basename), exist_ok=True)

        return

    def to_param_dict(self, params):
        """Return the fitted parameters as a dict keyed by fitted name.

        Parameters
        ----------
        params : dict, astropy.table.Row, or sequence
            A mapping (or results-table row) keyed by fitted names, or
            values in ``self.fitter_param_names`` order (list, array, or
            the ctypes cube PyMultiNest passes). A sequence may be longer
            than the cube (derived parameters appended); the extra
            entries are ignored.

        Returns
        -------
        param_dict : dict
            Fitted name to value, in ``self.fitter_param_names`` order.

        Raises
        ------
        KeyError
            A mapping is missing a fitted parameter name.

        Notes
        -----
        Pass ``xS0_E`` and ``xS0_N`` as arrays with one entry per
        filter. Element ``k`` is suffix ``k + 1``. Suffixed names
        such as ``xS0_E1`` are accepted directly.
        """
        # Positional cube: the first n_dims entries, in fitter order.
        if not isinstance(params, (dict, Row)):
            return {name: params[i] for i, name in enumerate(self.fitter_param_names)}

        # A Row's ``in`` tests values, not column names, so use a dict.
        if isinstance(params, Row):
            params = dict(zip(params.colnames, params))

        param_dict = {}
        for name in self.fitter_param_names:
            # Suffixed (or shared) name present: use it directly.
            if name in params:
                param_dict[name] = params[name]
                continue

            # Otherwise fall back to the unsuffixed base, e.g. xS0_E3 -> xS0_E.
            base, filt_index = split_param_filter_index1(name)
            if filt_index is None or base not in params:
                raise KeyError(name)

            # A scalar is shared by every filter; a vector is one per filter.
            value = np.asarray(params[base], dtype=float).reshape(-1)
            param_dict[name] = float(value[0] if value.size == 1
                                     else value[filt_index - 1])

        return param_dict

    def to_param_vector(self, param_dict):
        """Return fitted values as a float vector in ``fitter_param_names`` order.

        Parameters
        ----------
        param_dict : dict
            Output of ``to_param_dict``.

        Returns
        -------
        vec : numpy.ndarray, shape (n_dims,)
            Fitted values as float64, the layout the JAX likelihood takes.
        """
        return np.array([param_dict[name] for name in self.fitter_param_names],
                        dtype=np.float64)

    def get_derived_param_values(self, model):
        """Return the derived (additional) parameters of a model.

        Parameters
        ----------
        model : object
            Model instance from ``get_model``.

        Returns
        -------
        values : list
            One value per name in ``self.additional_param_names``. A name
            with a filter suffix reads that filter's element of the model
            attribute.
        """
        values = []
        for name in self.additional_param_names:
            base, filt_index = split_param_filter_index1(name)
            value = getattr(model, base)
            values.append(value if filt_index is None else value[filt_index - 1])
        return values

    def add_derived_params(self, tab):
        """Fill the derived (additional) parameter columns of a results table.

        Parameters
        ----------
        tab : astropy.table.Table
            Results table with one column per name in
            ``self.fitter_param_names``.

        Returns
        -------
        tab : astropy.table.Table
            The same table, with one column per name in
            ``self.additional_param_names`` computed from the model built
            at each row. Rows whose model cannot be built get NaN.
        """
        derived = np.full((len(tab), len(self.additional_param_names)), np.nan)

        # One model per sample; values in additional_param_names order.
        for ii, row in enumerate(tab):
            try:
                derived[ii] = self.get_derived_param_values(self.get_model(row))
            except Exception:
                continue

        for jj, name in enumerate(self.additional_param_names):
            tab[name] = derived[:, jj]

        return tab

    def expand_fitter_names(self):
        """Expand contiguous filter-indexed runs, index-major.

        Uses ``self.model_class.fitter_param_names`` (unsuffixed class
        order), ``self.model_class.filt_param_names`` (names that take
        one value per filter), and ``self.n_filters`` (length of the
        unified filter list; zero yields only shared names).

        Returns
        -------
        expanded : list of str
            Shared names once, and each filter run as ``name1`` .. ``nameN``
            with the names of the run cycling inside a filter.
        """
        expanded = []

        # Split the class order into contiguous runs of shared or
        # filter-indexed names. Runs are never merged across a shared name.
        for is_filt, run in groupby(
                self.model_class.fitter_param_names,
                key=lambda n: n in self.model_class.filt_param_names):
            if is_filt:
                # Index-major: the whole run for filter 1, then filter 2, ...
                # e.g. [b_sff, mag_src] -> b_sff1, mag_src1, b_sff2, mag_src2.
                run = list(run)
                expanded += [f'{name}{k}' for k in range(1, self.n_filters + 1)
                             for name in run]
            else:
                # Shared names appear once, unsuffixed.
                expanded += run

        return expanded

    def fixed_slots(self):
        """Drop suffixed names the filter's data do not use.

        Starts from ``expand_fitter_names()`` and uses
        ``self.model_class.filt_param_usage`` together with
        ``self.has_phot`` and ``self.has_ast`` to decide which filter
        slots have no data behind them.

        Returns
        -------
        fit_names : list of str
            Names that remain in the cube. Suffixes are not renumbered.
        fixed : dict
            Suffixed name to the fixed value (0).
        """
        # Map each base name to the data type it needs ('phot', 'astrom', ...).
        usage = dict(zip(self.model_class.filt_param_names,
                         self.model_class.filt_param_usage))
        fit_names = []
        fixed = {}

        for name in self.expand_fitter_names():
            # Shared names and names without a usage tag are always fitted.
            base, filt_index = split_param_filter_index1(name)
            if filt_index is None or base not in usage:
                fit_names.append(name)
                continue

            # Suffixes are 1-based; has_phot / has_ast are 0-based.
            k = filt_index - 1
            use = usage[base]

            # Drop astrometric slots for filters without a track, and
            # photometric slots for filters without a light curve.
            drop = False
            if use == 'astrom' and not bool(self.has_ast[k]):
                drop = True
            elif use == 'phot' and not bool(self.has_phot[k]):
                drop = True

            # Dropped slots are held at FIXED_VALUE; the rest stay in the cube.
            if drop:
                fixed[name] = FIXED_VALUE
            else:
                fit_names.append(name)

        return fit_names, fixed

    def build_filt_index(self, phot_data, ast_data):
        """Join photometric and astrometric names into one filter list.

        Parameters
        ----------
        phot_data : sequence of str
            Names in ``t_phot`` order. May be empty.
        ast_data : sequence of str
            Names in ``t_ast`` order. May be empty.

        Returns
        -------
        None
            Sets ``self.filt_names`` (photometric names, then
            astrometry-only names), ``self.n_filters``, ``self.has_phot``
            and ``self.has_ast`` (bool arrays, shape (n_filters,)), and
            ``self.phot_series`` and ``self.ast_series`` (index into
            ``phot_data`` / ``ast_data`` for each filter, or None).

        Raises
        ------
        ValueError
            A name is repeated inside one list.
        """
        phot_data = list(phot_data)
        ast_data = list(ast_data)

        # A name may appear once per list (it can appear in both lists).
        if len(phot_data) != len(set(phot_data)):
            raise ValueError('phot_data has a repeated name')
        if len(ast_data) != len(set(ast_data)):
            raise ValueError('ast_data has a repeated name')

        # Unified order: all photometric names, then astrometry-only names.
        filt_names = list(phot_data)
        for name in ast_data:
            if name not in filt_names:
                filt_names.append(name)

        # Per-filter flags and back-pointers into the original lists.
        # Shapes: has_phot, has_ast, phot_series, ast_series: [n_filters]
        n_filters = len(filt_names)
        has_phot = np.zeros(n_filters, dtype=bool)
        has_ast = np.zeros(n_filters, dtype=bool)
        phot_series = [None] * n_filters
        ast_series = [None] * n_filters

        # Photometric data set i lives at unified slot k (t_phot{i+1}).
        for i, name in enumerate(phot_data):
            k = filt_names.index(name)
            has_phot[k] = True
            phot_series[k] = i

        # Astrometric data set j lives at unified slot k (t_ast{j+1}).
        for j, name in enumerate(ast_data):
            k = filt_names.index(name)
            has_ast[k] = True
            ast_series[k] = j

        # Store the unified layout on the solver.
        self.filt_names = filt_names
        self.n_filters = n_filters
        self.has_phot = has_phot
        self.has_ast = has_ast
        self.phot_series = phot_series
        self.ast_series = ast_series

        return None

    def resolve_obs_locations(self):
        """Turn ``data['obsLocation']`` into one body name per filter.

        ``data['obsLocation']`` may be a string, a sequence of str, a
        dict, or missing / None. ``None`` and a missing key both mean
        Earth for every filter. A string is repeated. A dict is keyed by
        filter name. A list is in unified filter order
        (``self.filt_names``).

        Returns
        -------
        None
            Sets ``self.obs_locations``: body name for each filter.
            Length is ``self.n_filters``, or ``['earth']`` when there are
            no filters.

        Raises
        ------
        ValueError
            The list length is wrong, or a dict is missing a filter.
        """
        obs_location = self.data.get('obsLocation', None)
        filt_names = self.filt_names
        n_filters = len(filt_names)

        # No filters at all: keep a single Earth entry for the model.
        if n_filters == 0:
            self.obs_locations = ['earth']

        # Default: every filter is observed from Earth.
        elif obs_location is None:
            self.obs_locations = ['earth'] * n_filters

        # One body name shared by every filter.
        elif isinstance(obs_location, str):
            self.obs_locations = [obs_location] * n_filters

        # Dict keyed by filter name; every filter must be present.
        elif isinstance(obs_location, dict):
            missing = [name for name in filt_names if name not in obs_location]
            if missing:
                raise ValueError(
                    'obsLocation is missing filters: ' + ', '.join(missing)
                )
            self.obs_locations = [str(obs_location[name]) for name in filt_names]

        # Otherwise a sequence in unified filter order; length must match.
        else:
            locations = list(obs_location)
            if len(locations) != n_filters:
                raise ValueError(
                    f'obsLocation has length {len(locations)}; expected {n_filters}'
                )
            self.obs_locations = [str(item) for item in locations]

        return None

    def pack_constructor_params(self, params):
        """Merge fitted values and fixed slots into constructor arguments.

        Parameters
        ----------
        params : dict
            Fitted name to value, from ``to_param_dict``.

        Returns
        -------
        arguments : list
            Positional constructor values, in
            ``self.model_class.fitter_param_names`` order. Filter-indexed
            entries are lists of length ``self.n_filters``.

        Notes
        -----
        Each filter slot is taken from ``params``, then from
        ``self.tied_params`` (suffixed target to suffixed source), then
        from ``self.fixed_dataset_params``. A shared parameter is taken
        from ``params``, or from ``self.fixed_dataset_params`` when
        ``fix_fit_param`` removed it from the fit. A missing name raises
        ``KeyError``.
        """
        fixed = self.fixed_dataset_params
        arguments = []

        # Build one constructor argument per class name, in constructor order.
        for name in self.model_class.fitter_param_names:
            # Shared parameter: fitted, or held by fix_fit_param.
            if name not in self.model_class.filt_param_names:
                arguments.append(params[name] if name in params else fixed[name])
                continue

            # Filter-indexed parameter: a list of length n_filters.
            sequence = []
            for filt in range(1, self.n_filters + 1):
                suffixed = f'{name}{filt}'

                # Priority: fitted, then tied to another fitted slot,
                # then fixed. A slot with none of these is an error.
                if suffixed in params:
                    sequence.append(params[suffixed])
                elif suffixed in self.tied_params:
                    sequence.append(params[self.tied_params[suffixed]])
                else:
                    sequence.append(fixed[suffixed])
            arguments.append(sequence)

        return arguments

    def pack_optional_param_dicts(self, params):
        """Group suffixed optional parameters into constructor dictionaries.

        Parameters
        ----------
        params : dict
            Fitted name to value, from ``to_param_dict``.

        Returns
        -------
        dicts : list of dict
            One dictionary per name in
            ``self.model_class.phot_optional_param_names``, keyed by the
            0-based filter index. Empty when none of those names were
            fitted. ``add_err`` and ``mult_err`` are not in this list;
            they are not constructor arguments.
        """
        # One dict per optional name, e.g. {'gp_log_rho': {0: ..., 2: ...}}.
        grouped = {name: {} for name in
                   getattr(self.model_class, 'phot_optional_param_names', [])}

        # Route each suffixed optional value into its dict. Dict keys are
        # 0-based filter indices; suffixes are 1-based.
        for name, value in params.items():
            base, filt_index = split_param_filter_index1(name)
            if filt_index is not None and base in grouped:
                grouped[base][filt_index - 1] = float(value)

        # Nothing fitted: pass no extra arguments rather than empty dicts.
        if not any(grouped.values()):
            return []
        return list(grouped.values())




    def warn_unmatched_suffixed_priors(self):
        """Warn when a suffixed prior in ``self.priors`` is not fitted.

        Compares the keys of ``self.priors`` (including ones the user
        assigned after the defaults) with ``self.fitter_param_names``
        (the names MultiNest, PyMC, and NumPyro actually sample).

        Returns
        -------
        None
        """
        priors = getattr(self, 'priors', None)
        if not priors:
            return None

        fit_names = [str(name) for name in self.fitter_param_names]
        fit_names_set = set(fit_names)
        for name in priors:
            # Only suffixed names that are missing from the cube matter.
            base, filt_index = split_param_filter_index1(str(name))
            if filt_index is None or name in fit_names_set:
                continue

            # Same base, different suffix: that is the name the user meant.
            matches = [
                other for other in fit_names
                if split_param_filter_index1(other)[0] == base
            ]
            if matches:
                have = ', '.join(matches)
            else:
                have = 'none'

            # Name the ignored prior and the fitted names it likely meant.
            warnings.warn(
                f'Prior {name!r} is not in the fitted cube, so it is '
                f'ignored and the default prior stays in effect. '
                f'Fitted {base} names: {have}.',
                UserWarning,
                stacklevel=4,
            )
        return None

    def longest_ast_series(self):
        """Pick the astrometric series with the longest time baseline.

        Uses ``self.ast_series`` (astrometric-list index for each unified
        filter) and the ``t_ast{j+1}`` arrays in ``self.data``.

        Returns
        -------
        series : int or None
            Index into ``ast_data``. None when no astrometry is present.
        """
        best = None
        best_span = -1.0
        for series in self.ast_series:
            # Filters without astrometry have no series.
            if series is None:
                continue

            # Time baseline (days) of this astrometric data set.
            times = np.asarray(self.data['t_ast' + str(int(series) + 1)],
                               dtype=float)
            if times.size == 0:
                span = 0.0
            else:
                span = float(np.nanmax(times) - np.nanmin(times))

            # Keep the first series with the longest baseline.
            if span > best_span:
                best_span = span
                best = int(series)
        return best

    def adapt_legacy_filter_columns(self, table):
        """Copy unsuffixed legacy columns onto every filter slot.

        Parameters
        ----------
        table : astropy.table.Table
            Chain table. May contain ``xS0_E``, ``xS0_N``, or
            ``pi_ref_frame`` without a filter suffix.

        Returns
        -------
        table : astropy.table.Table
            The same table. Each legacy origin column is duplicated
            as ``name1`` .. ``name{n_filters}``. ``pi_ref_frame`` is
            copied only when the destination class lists it in
            ``filt_param_names``.

        Raises
        ------
        ValueError
            The largest photometric suffix is not ``n_filters``, or a
            column is both unsuffixed and suffixed.
        """
        # Old chains store one xS0 / pi_ref_frame for every filter.
        n_filters = int(getattr(self, 'n_filters', 1) or 1)

        # Largest 1-based suffix on the photometric columns. No such
        # columns means there is nothing to check.
        phot_bases = (
            'b_sff', 'mag_src', 'mag_base', 'mag_src_pri',
            'mag_src_sec', 'fratio_bin', 'dmag_Lp_Ls', 'dmag_Lp_Lt', 'gamma',
            'gamma_pri', 'gamma_sec',
        )
        largest = 0
        for col in table.colnames:
            base, index = split_param_filter_index1(col)
            if base in phot_bases and index is not None and index > largest:
                largest = index
        if largest and largest != n_filters:
            raise ValueError(
                f'photometric suffix {largest} does not match '
                f'n_filters={n_filters}'
            )

        # pi_ref_frame is per-filter only on a RefPar class.
        model_class = getattr(self, 'model_class', None)
        filt_names = tuple(
            getattr(model_class, 'filt_param_names', ()) or ()
        )
        bases = ['xS0_E', 'xS0_N']
        if 'pi_ref_frame' in filt_names:
            bases.append('pi_ref_frame')

        # Only the per-filter origin and reference-frame columns changed names.
        for base in bases:
            suffixed = [f'{base}{k}' for k in range(1, n_filters + 1)]
            has_plain = base in table.colnames
            present = [name for name in suffixed if name in table.colnames]

            # Both forms in one table is ambiguous, so refuse it.
            if has_plain and present:
                raise ValueError(
                    f'{base} is both unsuffixed and suffixed ({present[0]})'
                )

            # Skip when there is no legacy column, or the table is already new.
            if not has_plain or present:
                continue

            # Warn once per legacy name for this process.
            if base not in _LEGACY_COLUMN_WARNED:
                warnings.warn(
                    f'Copying legacy column {base} onto every filter slot',
                    stacklevel=2,
                )
                _LEGACY_COLUMN_WARNED.add(base)

            # Every filter slot gets its own copy of the legacy column.
            for name in suffixed:
                table[name] = np.array(table[base], copy=True)
        return table

    def write_results_schema2(self, outroot):
        """Write schema-2 JSON and FITS extensions next to a results file.

        Parameters
        ----------
        outroot : str
            Results path without an extension. The JSON sidecar is
            ``outroot + '.json'`` and the FITS file is ``outroot + '.fits'``.

        Returns
        -------
        None

        Notes
        -----
        Records ``self.fitter_param_names`` (the chain columns),
        ``self.fixed_dataset_params`` (held slots, not chain columns),
        ``self.filt_names``, ``self.has_phot``, ``self.has_ast``, and
        ``self.obs_locations``. Missing attributes are written as empty.
        """
        from astropy.io import fits
        from astropy.table import Table

        # Everything needed to rebuild the cube layout without the fitter.
        fixed_dataset_params = getattr(self, 'fixed_dataset_params', {})
        payload = {
            'schema': RESULTS_SCHEMA,
            'fit_param_names': list(getattr(self, 'fitter_param_names', [])),
            'fixed': {
                str(key): float(val)
                for key, val in dict(fixed_dataset_params or {}).items()
            },
            'filt_names': list(getattr(self, 'filt_names', [])),
            'has_phot': [bool(flag) for flag in getattr(self, 'has_phot', [])],
            'has_ast': [bool(flag) for flag in getattr(self, 'has_ast', [])],
            'obs_locations': [
                str(loc) for loc in getattr(self, 'obs_locations', [])
            ],
        }

        # JSON sidecar: always written.
        with open(outroot + '.json', 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2)
            handle.write('\n')

        # FITS extensions: only when the results FITS file already exists.
        fits_path = outroot + '.fits'
        # Read fully into memory and rewrite: in-place updates need writable
        # mmap, which some filesystems (e.g. NERSC CFS/DVS) do not support.
        try:
            with fits.open(fits_path, memmap=False, lazy_load_hdus=False) as src:
                hdul = fits.HDUList([hdu.copy() for hdu in src])
        except FileNotFoundError:
            return None

        # Drop a previous copy of these extensions before appending.
        drop = [
            idx for idx, hdu in enumerate(hdul)
            if hdu.name in ('FIXED', 'FILTERS')
        ]
        for idx in reversed(drop):
            del hdul[idx]

        # Tag the primary header with the layout version.
        hdul[0].header['SCHEMA'] = RESULTS_SCHEMA

        # FIXED extension: one row per held filter slot.
        fixed_tab = Table(
            names=('name', 'value'),
            dtype=('U64', float),
        )
        for key, val in payload['fixed'].items():
            fixed_tab.add_row((key, val))

        # FILTERS extension: one row per unified filter.
        filt_tab = Table()
        filt_tab['name'] = payload['filt_names']
        filt_tab['has_phot'] = payload['has_phot']
        filt_tab['has_ast'] = payload['has_ast']
        filt_tab['obs_location'] = payload['obs_locations']

        # Append both extensions and flush to disk.
        hdul.append(fits.BinTableHDU(fixed_tab, name='FIXED'))
        hdul.append(fits.BinTableHDU(filt_tab, name='FILTERS'))
        hdul.writeto(fits_path, overwrite=True)
        return None

    def interleave_optional(self, fit_names, optional_by_filter, ast_optional):
        """Insert per-filter optional names after the last filter run.

        Parameters
        ----------
        fit_names : sequence of str
            Expanded names after fixed slots are removed.
        optional_by_filter : sequence of sequence of str
            Already-suffixed optional names, one list per filter
            (length ``self.n_filters``). Empty for a filter that has no
            photometry.
        ast_optional : sequence of str
            Already-suffixed astrometric optional names, appended at the end.

        Returns
        -------
        names : list of str
            Fitted cube order.

        Notes
        -----
        The last run is found in ``self.model_class.fitter_param_names``
        using ``self.model_class.filt_param_names``; there are
        ``self.n_filters`` filters.
        """
        # The last contiguous filter-indexed run (e.g. b_sff, mag_src) is
        # where the optional photometry names sit.
        last_run = []
        for is_filt, run in groupby(
                self.model_class.fitter_param_names,
                key=lambda n: n in self.model_class.filt_param_names):
            if is_filt:
                last_run = list(run)

        # Names outside the last run keep their order at the front;
        # last-run names are grouped by filter index.
        names = []
        groups = {}
        for name in fit_names:
            base, filt_index = split_param_filter_index1(name)
            if base in last_run and filt_index is not None:
                groups.setdefault(filt_index, []).append(name)
            else:
                names.append(name)

        # Per filter: its last-run names, then its optional names
        # (e.g. b_sff1, mag_src1, add_err1, b_sff2, mag_src2, add_err2, ...).
        for filt in range(1, self.n_filters + 1):
            names += groups.get(filt, []) + list(optional_by_filter[filt - 1])

        # Astrometric optional names go at the very end.
        names += ast_optional
        return names

    def check_data(self):
        if 't_ast1' in self.data.keys():
            if not self.model_class.paramAstromFlag or \
                    not self.model_class.astrometryFlag:
                print('***** WARNING: ASTROMETRY DATA WILL NOT BE FIT '
                      'BY %s *****' % str(self.model_class))
        else:
            if self.model_class.paramAstromFlag or \
                    self.model_class.astrometryFlag:
                raise RuntimeError('Astrometry data required to '
                                   'run %s' % str(self.model_class))

        if 't_phot1' in self.data.keys():
            if not self.model_class.paramPhotFlag or \
                    not self.model_class.photometryFlag:
                print('***** WARNING: PHOTOMETRY DATA WILL NOT BE FIT '
                      'BY %s *****' % str(self.model_class))
        else:
            if self.model_class.paramPhotFlag or \
                    self.model_class.photometryFlag:
                raise RuntimeError('Photometry data required to '
                                   'run %s' % str(self.model_class))

    def setup_params(self):
        """Build the fitted cube and the unified filter index.

        Returns
        -------
        None

        Notes
        -----
        ``map_phot_idx_to_ast_idx[j]`` is the unified filter index of
        astrometric series ``j``. It matches the old photometric index
        when that series is also in ``phot_data``. Fixed slots are
        omitted without renumbering and stored on
        ``fixed_dataset_params``.
        """
        use_phot = (
            self.model_class.paramPhotFlag or self.model_class.photometryFlag
        )
        use_ast = (
            self.model_class.paramAstromFlag or self.model_class.astrometryFlag
        )

        # Count data arrays only for the quantities this model fits.
        n_phot_sets = 0
        n_ast_sets = 0
        if use_phot:
            n_phot_sets = sum(
                1 for key in self.data.keys() if 't_phot' in key
            )
        if use_ast:
            n_ast_sets = sum(
                1 for key in self.data.keys() if 't_ast' in key
            )

        # A string such as 'sim' is a label, not a list of catalogs.
        phot_raw = self.data.get('phot_data') if use_phot else None
        ast_raw = self.data.get('ast_data') if use_ast else None
        phot_labeled = isinstance(phot_raw, (list, tuple))
        ast_labeled = isinstance(ast_raw, (list, tuple))
        if use_phot:
            if isinstance(phot_raw, (str, bytes)) or phot_raw is None:
                phot_names = [
                    'phot%d' % (i + 1) for i in range(n_phot_sets)
                ]
            else:
                phot_names = [str(item) for item in phot_raw]
                if len(phot_names) != n_phot_sets:
                    raise ValueError(
                        'phot_data length does not match the number of '
                        't_phot arrays'
                    )
        else:
            phot_names = []
        if use_ast:
            if isinstance(ast_raw, (str, bytes)) or ast_raw is None:
                ast_names = [
                    'ast%d' % (i + 1) for i in range(n_ast_sets)
                ]
            else:
                ast_names = [str(item) for item in ast_raw]
                if len(ast_names) != n_ast_sets:
                    raise ValueError(
                        'ast_data length does not match the number of '
                        't_ast arrays'
                    )
        else:
            ast_names = []

        # Unlabeled photometry and astrometry are one event, paired
        # in order. Named lists stay independent catalogs.
        if (
            use_phot and use_ast
            and not phot_labeled and not ast_labeled
        ):
            for i in range(min(n_phot_sets, n_ast_sets)):
                ast_names[i] = phot_names[i]

        # Unified filter list and per-filter flags, stored on self.
        self.build_filt_index(phot_names, ast_names)

        # Unified index of each astrometric series, in ast_data order.
        filt_for_ast = [None] * n_ast_sets
        for k, series in enumerate(self.ast_series):
            if series is not None:
                filt_for_ast[series] = k

        # Optional photometric names stay interleaved with the last
        # filter run. The suffix is the unified filter index.
        optional_by_filter = [[] for _ in range(self.n_filters)]
        warned_phot = False
        for i, name in enumerate(phot_names):
            k = self.filt_names.index(name)
            suffix = str(k + 1)
            for opt_phot_name in self.model_class.phot_optional_param_names:
                use = self.use_phot_optional_params
                if isinstance(use, (list, np.ndarray)):
                    enabled = bool(use[i])
                else:
                    enabled = bool(use)
                    if (not enabled) and (not warned_phot):
                        msg = 'WARNING: Your model supports optional '
                        msg += 'photometric parameters; but you have '
                        msg += 'disabled them for all filters. '
                        msg += 'Consider using a simpler model instead.'
                        print(msg)
                        warned_phot = True
                if not enabled:
                    continue
                if self.single_gp is True and i > 0:
                    continue
                optional_by_filter[k].append(opt_phot_name + suffix)

            if self.add_error_on_photometry:
                add = self.add_error_on_photometry
                if isinstance(add, (list, np.ndarray)):
                    if add[i]:
                        optional_by_filter[k].append('add_err' + suffix)
                else:
                    optional_by_filter[k].append('add_err' + suffix)

            if self.multiply_error_on_photometry:
                mult = self.multiply_error_on_photometry
                if isinstance(mult, (list, np.ndarray)):
                    if mult[i]:
                        optional_by_filter[k].append('mult_err' + suffix)
                else:
                    optional_by_filter[k].append('mult_err' + suffix)

        # Astrometric optional suffixes stay in ast_data order.
        ast_params = []
        warned_ast = False
        for j in range(n_ast_sets):
            for opt_ast_name in self.model_class.ast_optional_param_names:
                use = self.use_ast_optional_params
                if isinstance(use, (list, np.ndarray)):
                    enabled = bool(use[j])
                else:
                    enabled = bool(use)
                    if (not enabled) and (not warned_ast):
                        msg = 'WARNING: Your model supports optional '
                        msg += 'astrometric parameters; but you have '
                        msg += 'disabled them for all filters. '
                        msg += 'Consider using a simpler model instead.'
                        print(msg)
                        warned_ast = True
                if not enabled:
                    continue
                ast_params.append(opt_ast_name + str(j + 1))

        # Expand filter runs, drop slots without data, then place the
        # optional names to get the fitted cube order.
        fit_names, fixed = self.fixed_slots()
        self.fitter_param_names = self.interleave_optional(
            fit_names, optional_by_filter, ast_params
        )

        self.n_phot_sets = n_phot_sets
        self.n_ast_sets = n_ast_sets
        self.fixed_dataset_params = fixed
        self.tied_params = {}
        self.map_phot_idx_to_ast_idx = filt_for_ast
        self.resolve_obs_locations()


        # Is this necessary?
        if len(self.model_class.fixed_param_names) > 0:
            self.fixed_param_names = self.model_class.fixed_param_names

        if self.custom_additional_param_names is not None:
            self.additional_param_names = []
            for cc, param_name in enumerate(self.custom_additional_param_names):
                if param_name in self.multi_filt_params:
                    # Special handling for gp params 
                    if param_name in self.gp_params:
                        if self.use_phot_optional_params is True:
                            for ff in range(n_phot_sets):
                                # Only make one set of gp parameters if
                                # multiple phot sets but one set of gp params
                                if self.single_gp is True and ff > 1:
                                    continue
                                self.additional_param_names += [param_name + str(ff+1)]
                        elif self.use_phot_optional_params is False:
                            continue
                        else:
                            for ii, use in enumerate(self.use_phot_optional_params):
                                if use:
                                    self.additional_param_names += [param_name + str(ii+1)]
                else:
                    self.additional_param_names += [param_name]

        else:
            self.additional_param_names = []
            for i, param_name in enumerate(self.model_class.additional_param_names):
                if param_name in self.multi_filt_params:  
                    # Special handling for gp params 
                    if param_name in self.gp_params:
                        if self.use_phot_optional_params is True:
                            for nn in range(self.n_phot_sets):
                                # Only make one set of gp parameters if
                                # multiple phot sets but one set of gp params
                                if self.single_gp is True and nn > 0:
                                    continue
                                else:
                                    self.additional_param_names += [param_name + str(nn+1)]
                        elif self.use_phot_optional_params is False:
                            continue
                        else:
                            for ii, use in enumerate(self.use_phot_optional_params):
                                if use:
                                    self.additional_param_names += [param_name + str(ii+1)]
                else:
                    self.additional_param_names += [param_name]

        self.all_param_names = self.fitter_param_names + self.additional_param_names

        self.n_dims = len(self.fitter_param_names)
        self.n_params = len(self.all_param_names)  # cube dimensions
        self.n_clustering_params = self.n_dims

    def fix_fit_param(self, name, value):
        """Hold one fitted parameter at a constant.

        Parameters
        ----------
        name : str
            A name currently in ``fitter_param_names``.
        value : float
            Constant stored on ``fixed_dataset_params``. A length-1
            array is accepted as that scalar.

        Returns
        -------
        None

        Raises
        ------
        KeyError
            ``name`` is not in the fitted cube.
        ValueError
            ``value`` is not a single number.

        Notes
        -----
        Holding a suffix fixed is this method. Making two suffixes
        share one sampled value is ``tie_fit_param``. Call this
        before ``solve``. ``n_dims`` shrinks by one.
        """
        names = list(self.fitter_param_names)
        if name not in names:
            raise KeyError(name)

        held = np.asarray(value, dtype=float)
        if held.size == 1:
            held = float(held.reshape(-1)[0])
        if not isinstance(held, float):
            raise ValueError(f'{name} fixed value must be one number')

        names.remove(name)
        self.fitter_param_names = names
        self.fixed_dataset_params[str(name)] = held
        if name in self.priors:
            del self.priors[name]

        self.all_param_names = (
            list(self.fitter_param_names) + list(self.additional_param_names)
        )
        self.n_dims = len(self.fitter_param_names)
        self.n_params = len(self.all_param_names)
        self.n_clustering_params = self.n_dims
        return None

    def tie_fit_param(self, name, source):
        """Copy one fitted suffix from another on every model build.

        Parameters
        ----------
        name : str
            Suffix dropped from the cube, such as ``xS0_E3``.
        source : str
            Fitted suffix that supplies the value, such as
            ``xS0_E1``. It stays in the cube.

        Returns
        -------
        None

        Raises
        ------
        KeyError
            ``name`` or ``source`` is not in the fitted cube.
        ValueError
            The names are not the same parameter on two filters.

        Notes
        -----
        The target is not a fixed constant. ``get_model`` writes the
        source slot into the target slot, so the two stay equal as
        the source is fitted. Call this before ``solve``.
        ``n_dims`` shrinks by one.
        """
        names = list(self.fitter_param_names)
        if name not in names or source not in names:
            raise KeyError(name if name not in names else source)

        name_base, name_idx = split_param_filter_index1(str(name))
        source_base, source_idx = split_param_filter_index1(str(source))
        if (
            name_base != source_base
            or name_idx is None
            or source_idx is None
            or name == source
        ):
            raise ValueError(
                f'Cannot tie {name} to {source}; '
                'both must be different suffixes of one parameter'
            )

        names.remove(name)
        self.fitter_param_names = names
        self.tied_params[str(name)] = str(source)
        if name in self.priors:
            del self.priors[name]

        self.all_param_names = (
            list(self.fitter_param_names) + list(self.additional_param_names)
        )
        self.n_dims = len(self.fitter_param_names)
        self.n_params = len(self.all_param_names)
        self.n_clustering_params = self.n_dims
        return None

    def make_default_priors(self, stats_pkg=None):
        """
        Setup our prior distributions (i.e. random samplers). We will
        draw from these in the Prior() function. We set them up in advance
        because they depend on properties of the data. Also,
        they can be over-written by custom priors as desired.

        To make your own custom priors, use the make_gen() functions
        with different limits.

        Parameters
        ----------
        stats_pkg : {'scipy', 'pymc', 'numpyro'}, optional
            Statistics backend for ``make_*_gen``. Defaults to
            ``self.stats_pkg``. When given, also updates ``self.stats_pkg``.
        """
        if stats_pkg is not None:
            self.stats_pkg = stats_pkg
        stats_pkg = self.stats_pkg

        self.priors = {}
        for param_name in self.fitter_param_names:
            if any(x in param_name for x in self.multi_filt_params):
                priors_name, filt_index = split_param_filter_index1(param_name)
            else:
                priors_name = param_name
                filt_index = None
                
            # FIXME: can we write the code so it doesn't require the prior to exist here?
            foo = self.default_priors[priors_name]
            prior_type = foo[0]
            if prior_type == 'make_gen':
                prior_min = foo[1]
                prior_max = foo[2]
                # Phot+astrom radii are arcsec; phot-only are Einstein radii.
                if (
                    priors_name in ('radiusS', 'radiusS_pri', 'radiusS_sec')
                    and getattr(self.model_class, 'paramAstromFlag', False)
                ):
                    prior_min, prior_max = 1e-7, 1e-4
                self.priors[param_name] = make_gen(
                    param_name, prior_min, prior_max, stats_pkg=stats_pkg
                )

            if prior_type == 'make_norm_gen':
                prior_mean = foo[1]
                prior_std = foo[2]
                self.priors[param_name] = make_norm_gen(
                    param_name, prior_mean, prior_std, stats_pkg=stats_pkg
                )

            if prior_type == 'make_lognorm_gen':
                prior_mean = foo[1]
                prior_std = foo[2]
                self.priors[param_name] = make_lognorm_gen(
                    param_name, prior_mean, prior_std, stats_pkg=stats_pkg
                )

            if prior_type == 'make_truncnorm_gen':
                prior_mean = foo[1] 
                prior_std = foo[2]
                prior_lo_cut = foo[3]
                prior_hi_cut = foo[4]
                self.priors[param_name] = make_truncnorm_gen(
                    param_name, prior_mean, prior_std, prior_lo_cut,
                    prior_hi_cut, stats_pkg=stats_pkg
                )

            if prior_type == 'make_invgamma_gen':
                n_digits = len(param_name) - len(priors_name)
                # Get the right indices. 
                num = int(param_name[-n_digits:])
                self.priors[param_name] = make_invgamma_gen(
                    param_name, self.data['t_phot' + str(num)],
                    stats_pkg=stats_pkg
                )

            elif prior_type == 'make_t0_gen':
                if self.n_phot_sets:
                    self.priors[param_name] = make_t0_gen(
                        param_name, self.data['t_phot1'], self.data['mag1'],
                        stats_pkg=stats_pkg
                    )
                else:
                    times = np.asarray(self.data['t_ast1'], dtype=float)
                    self.priors[param_name] = make_gen(
                        param_name, float(np.min(times)), float(np.max(times)),
                        stats_pkg=stats_pkg
                    )

            elif prior_type == 'make_xS0_gen':
                # The suffix is the unified filter. Read that series.
                k = 0 if filt_index is None else int(filt_index) - 1
                series = self.ast_series[k]
                if series is None:
                    raise ValueError(
                        'xS0 prior for a filter with no astrometry: '
                        + param_name
                    )
                # xS0_E, xS0_com_E and xS0_p_E all read the East positions.
                if priors_name.endswith('_E'):
                    pos = self.data['xpos' + str(int(series) + 1)]
                elif priors_name.endswith('_N'):
                    if self.data.get('scan_angle' + str(int(series) + 1)) is None:
                        pos = self.data['ypos' + str(int(series) + 1)]
                    # For 1-d Gaia data, just use x for both
                    else:
                        pos = self.data['xpos' + str(int(series) + 1)]
                else:
                    raise ValueError(param_name)
                self.priors[param_name] = make_xS0_gen(
                    param_name, pos, stats_pkg=stats_pkg
                )

            elif prior_type == 'make_muS_EN_gen':
                series = self.longest_ast_series()
                if series is None:
                    series = 0
                if self.data.get('scan_angle' + str(int(series) + 1)) is None:
                    # East / North astrometry: straight-line fit to the data.
                    if param_name == 'muS_E':
                        pos = self.data['xpos' + str(int(series) + 1)]
                    elif param_name == 'muS_N':
                        pos = self.data['ypos' + str(int(series) + 1)]
                    else:
                        raise ValueError(param_name)
                    self.priors[param_name] = make_muS_EN_gen(
                        param_name, self.data['t_ast' + str(int(series) + 1)],
                        pos, scale_factor=muS_scale_factor, stats_pkg=stats_pkg
                    )
                elif 'pmra_gaia' in self.data:
                    # Gaia along-scan data: centre on the Gaia proper motion.
                    if param_name == 'muS_E':
                        pm = self.data['pmra_gaia']
                    elif param_name == 'muS_N':
                        pm = self.data['pmdec_gaia']
                    else:
                        raise ValueError(param_name + " Cannot set proper motion prior "
                                         "for Gaia data without pmra_gaia and pmdec_gaia.")
                    self.priors[param_name] = make_muS_EN_gen_from_pm(
                        param_name, pm, scale_factor=muS_scale_factor,
                        stats_pkg=stats_pkg)
            elif prior_type == 'make_piS':
                self.priors[param_name] = make_piS(
                    param_name, stats_pkg=stats_pkg
                )

            elif prior_type == 'make_mag_base_gen':
                k = 0 if filt_index is None else int(filt_index) - 1
                series = self.phot_series[k]
                self.priors[param_name] = make_mag_base_gen(
                    param_name, self.data['mag' + str(int(series) + 1)],
                    stats_pkg=stats_pkg
                )

            elif prior_type == 'make_mag_src_gen':
                k = 0 if filt_index is None else int(filt_index) - 1
                if priors_name == 'mag_src_sec' and not bool(self.has_phot[k]):
                    self.priors[param_name] = make_gen(-5.0, 5.0)
                else:
                    series = self.phot_series[k]
                    self.priors[param_name] = make_mag_src_gen(
                        param_name, self.data['mag' + str(int(series) + 1)],
                        stats_pkg=stats_pkg
                    )
                
        return

    def get_model(self, params):
        """Build a model from fitted values plus fixed filter slots.

        Parameters
        ----------
        params : dict, astropy.table.Row, or sequence
            Fitted parameters; see ``to_param_dict``. Not modified.

        Returns
        -------
        mod : object
            Model instance. Filter-indexed constructor arguments have
            length ``n_filters``, including zeros that were not fitted.
            ``obsLocation`` is the resolved body list.
        """
        # Fitted values keyed by name.
        params = self.to_param_dict(params)

        arguments = self.pack_constructor_params(params)
        # GP hyperparameters are fitted per filter but the constructor
        # takes one dictionary per name, keyed by the 0-based index.
        arguments.extend(self.pack_optional_param_dicts(params))
        # Fixed constructor keywords from the data, plus the resolved observers.
        fixed_params_dict = generate_fixed_params_dict(
            self.data, self.fixed_param_names
        )
        fixed_params_dict['obsLocation'] = list(self.obs_locations)

        mod = self.model_class(*arguments, **fixed_params_dict)

        return mod

    def _check_b_sff_upper_bound(self):
        """Raise if a phot+astrom ``b_sff`` prior exceeds 1.

        Parameters
        ----------
        self : MicrolensSolver
            Solver with ``priors`` and ``map_phot_idx_to_ast_idx`` set.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            ``b_sffN`` for a photometry dataset paired with astrometry
            has an upper bound above 1, or no finite upper bound.

        Notes
        -----
        Called once at the start of ``solve``. The default prior is
        already uniform on [0, 1]. Photometry-only fits are skipped.
        A suffixed prior that is not a cube name is reported here,
        after the caller has finished replacing defaults.
        """
        self.warn_unmatched_suffixed_priors()

        n_ast = int(self.n_ast_sets or 0)
        if n_ast == 0:
            return None

        # One photometry partner per astrometry dataset. A string-style
        # map can run past n_ast_sets; those extra entries are ignored.
        mapping = list(self.map_phot_idx_to_ast_idx or [])
        n_check = min(n_ast, len(mapping))
        for ast_i in range(n_check):
            name = f"b_sff{int(mapping[ast_i]) + 1}"
            if name not in self.priors:
                continue

            prior = self.priors[name]
            # scipy make_gen: ppf(1) is the upper edge. NumPyro Uniform
            # stores it on .high. Anything else is treated as unbounded.
            if callable(getattr(prior, "ppf", None)):
                upper = float(np.asarray(prior.ppf(1.0)).ravel()[0])
            elif getattr(prior, "high", None) is not None:
                upper = float(np.asarray(prior.high).ravel()[0])
            else:
                upper = np.inf

            if (not np.isfinite(upper)) or upper > 1.0:
                raise ValueError(
                    f"{name} prior upper bound is {upper}; photometry "
                    "paired with astrometry requires an upper bound "
                    "of 1 or less."
                )

        return None

    # FIXME: Is there a reason Prior takes ndim and nparams when those aren't used?
    # Is it the same reason as LogLikelihood?
    def Prior(self, cube, ndim=None, nparams=None):
        """Map the unit cube through each parameter's prior.

        Parameters
        ----------
        cube : array_like
            Unit-interval values, one per fitted name. PyMultiNest
            passes this as a ctypes pointer.
        ndim, nparams : int, optional
            Unused. PyMultiNest supplies them.

        Returns
        -------
        cube : array_like
            The same object, with one physical value written per slot.
        """
        for i, param_name in enumerate(self.fitter_param_names):
            cube[i] = self.priors[param_name].ppf(cube[i])

        return cube


    def Prior_copy(self, cube):
        """Map a unit cube to physical values plus derived parameters.

        Parameters
        ----------
        cube : array_like
            Unit-interval values, one per fitted name.

        Returns
        -------
        physical : numpy.ndarray, shape (n_params,)
            Fitted physical values followed by the derived parameters.
        """
        # Fitted physical values from each prior.
        physical = [self.priors[name].ppf(cube[i])
                    for i, name in enumerate(self.fitter_param_names)]

        # Derived parameters come from the model built at those values.
        model = self.get_model(physical)
        return np.append(physical, self.get_derived_param_values(model))

    # FIXME: I pass in ndim and nparams since that's what's done in Prior, but I don't think they're necessary?
    def Prior_from_post(self, cube, ndim=None, nparams=None):
        """Get the bin midpoints
        """
        binmids = []
        for bb in np.arange(len(self.post_param_bins)):
            binmids.append((self.post_param_bins[bb][:-1] + self.post_param_bins[bb][1:])/2)

        # Draw a random sample from the posteriors.
        post_params = self.sample_post(binmids, self.post_param_cdf, self.post_param_bininds) 

        # Make the cube by combining the posterior draws and the 1-D priors.
        for i, param_name in enumerate(self.fitter_param_names):
            if param_name in self.post_param_names:
                pdx = self.post_param_names.index(param_name)
                cube[i] = post_params[pdx]
            else:
                cube[i] = self.priors[param_name].ppf(cube[i])

        return cube

    def sample_post(self, binmids, cdf, bininds):  
        """Randomly sample from a multinest posterior distribution.

        Parameters
        ----------
        Nparams:
            number of parameters
        Nbins:
            number of histogram bins per dimension
        Nnzero:
            number of histogram bins with non-zero probability
        binmids : list of length N, each list entry is an array of shape (M, )
            The centers of the bins for each parameter
        cdf : (Nnzero, ) array
            CDF of the distribution. Only the non-zero probability entries.
        bininds : (Nnzero, Nparams) array
            Histogram indices of the non-zero probability entries.
        """
        # Make a random sample from the posterior using inverse transform sampling.
        rr = np.random.uniform()
        if len(np.where(cdf > rr)[0]) == 0:
            idx = 0
        else:
            idx = np.min(np.where(cdf > rr)[0])

        # Get the random sample.
        Npars = len(bininds[0])
        pars = np.empty(len(bininds[0]), dtype=float)
        for i in range(Npars):
            pars[i] = binmids[i][int(bininds[idx,i])]
            # Sample randomly within the bin width, so not just discreet points.
            pars[i] += np.random.uniform() * (binmids[i][1] - binmids[i][0]) 

        return pars 

    def LogLikelihood(self, cube, ndim=None, n_params=None):
        """Log-likelihood callback for PyMultiNest.

        Parameters
        ----------
        cube : ctypes pointer or array_like
            Fitted physical values, with room for the derived parameters
            after the first ``n_dims`` entries.
        ndim, n_params : int, optional
            Unused. PyMultiNest supplies them.

        Returns
        -------
        lnL : float
            Log-likelihood of the data for these parameters.

        Notes
        -----
        The derived parameters are written into ``cube`` after the fitted
        ones, which is where PyMultiNest reads them.
        """
        # Build the model once; it gives both lnL and the derived parameters.
        model = self.get_model(cube)
        lnL = self.log_likely(cube, verbose=self.verbose, model=model)

        for i, value in enumerate(self.get_derived_param_values(model)):
            cube[self.n_dims + i] = value

        return lnL

    def dyn_prior(self, cube):
        """Map a dynesty unit cube through each parameter's prior.

        Parameters
        ----------
        cube : array_like
            Unit-interval values, one per fitted name.

        Returns
        -------
        cube : array_like
            The same object, with one physical value per slot.
        """
        for i, param_name in enumerate(self.fitter_param_names):
            cube[i] = self.priors[param_name].ppf(cube[i])

        return cube

    def dyn_log_likely(self, cube):
        lnL = self.log_likely(cube, verbose=self.verbose)

        return lnL
        
    def log_likely_astrometry(self, model):
        if model.astrometryFlag:
            lnL_ast = 0.0
            
            # If no photometry
            if len(self.map_phot_idx_to_ast_idx) == 0:
                for i in range(self.n_ast_sets):
                    lnL_ast_i = model.log_likely_astrometry(self.data['t_ast' + str(i+1)],
                                                            self.data['xpos' + str(i+1)],
                                                            self.data.get('ypos' + str(i+1)),
                                                            self.data['xpos_err' + str(i+1)],
                                                            self.data.get('ypos_err' + str(i+1)),
                                                            filt_idx = i,
                                                            scan_angle = self.data.get('scan_angle' + str(i+1)))
                    lnL_ast += lnL_ast_i.sum() 

            # If photometry
            else:
                for i in range(self.n_ast_sets):
                    lnL_ast_i = model.log_likely_astrometry(self.data['t_ast' + str(i+1)],
                                                            self.data['xpos' + str(i+1)],
                                                            self.data.get('ypos' + str(i+1)),
                                                            self.data['xpos_err' + str(i+1)],
                                                            self.data.get('ypos_err' + str(i+1)),
                                                            filt_idx = self.map_phot_idx_to_ast_idx[i],
                                                            scan_angle = self.data.get('scan_angle' + str(i+1)))
                    lnL_ast += lnL_ast_i.sum() 
        else:
            lnL_ast = 0

        return lnL_ast

    def log_likely_photometry(self, model, params):
        """Photometric log-likelihood summed over the photometric data sets.

        Parameters
        ----------
        model : object
            Model built from ``params``.
        params : dict
            Fitted parameters from ``to_param_dict`` (for the error terms).

        Returns
        -------
        lnL_phot : float
            Photometric log-likelihood, 0 for a model without photometry.
        """
        if model.photometryFlag:
            lnL_phot = 0.0

            for i in range(self.n_phot_sets):
                t_phot = self.data['t_phot' + str(i + 1)]
                mag = self.data['mag' + str(i + 1)]
                
                # additive or multiplicative error
                mag_err = self.get_modified_mag_err(params, i)

                lnL_phot += model.log_likely_photometry(t_phot, mag, mag_err, i)
        else:
            lnL_phot = 0

        return lnL_phot
        

    def log_likely(self, cube, verbose=False, model=None):
        """Log-likelihood of the photometry and astrometry.

        Parameters
        ----------
        cube : dict, astropy.table.Row, or sequence
            Fitted parameters; see ``to_param_dict``.
        verbose : bool, optional
            Plot the model and print each parameter and lnL term.
        model : object, optional
            Model already built from ``cube``. Built here when None.

        Returns
        -------
        lnL : float
            Photometric plus astrometric log-likelihood.
        """
        params = self.to_param_dict(cube)
        if model is None:
            model = self.get_model(params)

        lnL_phot = self.log_likely_photometry(model, params)
        lnL_ast = self.log_likely_astrometry(model)
        lnL = lnL_phot + lnL_ast

        if verbose:
            self.plot_model_and_data(model)
            self.print_param_values(params, model, lnL_phot=lnL_phot,
                                    lnL_ast=lnL_ast, lnL=lnL)

        return lnL

    def print_param_values(self, params, model, **lnL_terms):
        """Print fitted and derived parameters, then the lnL terms.

        Parameters
        ----------
        params : dict
            Fitted parameters from ``to_param_dict``.
        model : object
            Model built from ``params``; supplies the derived parameters.
        **lnL_terms : float
            Log-likelihood terms to print after the parameters.

        Returns
        -------
        None
        """
        values = list(params.values()) + self.get_derived_param_values(model)
        for name, value in [*zip(self.all_param_names, values), *lnL_terms.items()]:
            print(f'{name:13s} = {value:f}')
        return None

    def evaluate_loglik_jax(self, cube):
        """Evaluate the explicit Param-mixin JAX log-likelihood.

        Parameters
        ----------
        cube : dict, astropy.table.Row, or array_like
            One parameter point (see ``to_param_dict``), or a batch of
            shape ``(n_points, n_dim)`` in ``fitter_param_names`` order.

        Returns
        -------
        loglike : float or ndarray, shape (n_points,)
            Log-likelihood. A scalar is returned for one point. For a
            batch, non-finite values are replaced by ``_LN_L_FLOOR``.

        Notes
        -----
        The batch path compiles ``jax.vmap`` of the cached likelihood
        once and stores it on ``_explicit_jax_loglik_vmap_cache``.
        Unsupported classes raise from
        :func:`build_explicit_jax_loglik_fn` (no host fallback).
        """
        fn, _ = build_explicit_jax_loglik_fn(self)
        batch = (getattr(cube, 'ndim', None) == 2
                 and not isinstance(cube, (dict, Row)))

        if batch:
            return self._loglik_jax_batch(fn, cube)

        # Fitted values as the float vector the JAX likelihood takes.
        vec = self.to_param_vector(self.to_param_dict(cube))
        return _floor_nonfinite_lnL(fn(vec))

    def _loglik_jax_batch(self, fn, theta):
        """Evaluate a cached, jitted vmap of the JAX log-likelihood.

        Parameters
        ----------
        fn : callable
            Scalar JAX log-likelihood from
            :func:`build_explicit_jax_loglik_fn`.
        theta : array_like, shape (n_points, n_dim)
            Physical parameter rows.

        Returns
        -------
        loglike : ndarray, shape (n_points,)
            Log-likelihood. Non-finite entries are ``_LN_L_FLOOR``.
        """
        theta = np.asarray(theta, dtype=np.float64)
        cached = getattr(self, '_explicit_jax_loglik_vmap_cache', None)

        # Rebuild only when the scalar likelihood object changes.
        if cached is None or cached[0] is not fn:
            vmapped = jax.jit(jax.vmap(fn))
            self._explicit_jax_loglik_vmap_cache = (fn, vmapped)
        else:
            vmapped = cached[1]

        values = np.asarray(vmapped(jnp.asarray(theta)), dtype=np.float64)
        values = np.where(np.isfinite(values), values, _LN_L_FLOOR)
        return values

    def grad_loglik_jax(self, cube):
        """Gradient of the log-likelihood with respect to fitter parameters.

        Parameters
        ----------
        cube : array_like or mapping
            Fitted values in ``fitter_param_names`` order, or a mapping
            keyed by those names. ``xS0_E`` and ``xS0_N`` are arrays
            with one entry per filter.

        Returns
        -------
        grad : ndarray
            Gradient of the log-likelihood. Shape is
            ``(len(fitter_param_names),)``.

        Raises
        ------
        NotImplementedError
            No JAX log-likelihood is registered for this fitter.
        """
        fn, _ = build_explicit_jax_loglik_fn(self)
        # Fitted values as the float vector the JAX likelihood takes.
        vec = self.to_param_vector(self.to_param_dict(cube))
        return np.asarray(jax.grad(fn)(vec), dtype=np.float64)

    def callback_plotter(self, nSamples, nlive, nPar,
                 physLive, posterior, stats, maxLogLike, logZ, logZerr, foo):
        # ideally this should work; but it looks like
        # it has been mangled by multinest.
        # p_mean = stats[0]
        # p_std = stats[1]
        # p_best = stats[2]
        # p_map = stats[3]

        # p_best = posterior.mean(axis=0)[0:-2]

        bdx = np.argmax(physLive[:, -1])
        p_best = physLive[bdx, 0:-1]
        print('')
        print('UPDATE: Current MaxLogLike = ', physLive[bdx, -1])
        print('')

        model = self.get_model(p_best)

        self.plot_model_and_data(model)

        return

    # Code for randomly sampling prior
#    def log_likely0(self, cube, verbose=False):
#        """
#        Parameters
#        _____________
#        cube : list or dict
#            The dictionary or cube of the model parameters.
#        """
#        model = self.get_model(cube)
#
#        with open("u0.txt", "a") as f:
#            t = cube[1]
#            f.write(str(t) + '\n')
#
#        with open("piEE.txt", "a") as f:
#            t = cube[5]
#            f.write(str(t) + '\n')
#
#        with open("piEN.txt", "a") as f:
#            t = cube[6]
#            f.write(str(t) + '\n')
#            
#        return -1


    def get_modified_mag_err(self, params, filt_index):
        """Photometric errors with any fitted additive and multiplicative terms.

        Parameters
        ----------
        params : dict
            Fitted parameters from ``to_param_dict``.
        filt_index : int
            0-based photometric data set index.

        Returns
        -------
        mag_err : numpy.ndarray
            ``mag_err{k}`` combined in quadrature with ``add_err{k}`` and
            then scaled by ``mult_err{k}``, for whichever of those is fitted.
        """
        suffix = str(filt_index + 1)
        mag_err = self.data['mag_err' + suffix]

        if 'add_err' + suffix in params:
            mag_err = np.hypot(mag_err, params['add_err' + suffix])

        if 'mult_err' + suffix in params:
            mag_err = mag_err * params['mult_err' + suffix]

        return mag_err


    def write_params_yaml(self):
        """
        Write a YAML file that contains the parameters to re-initialize
        this object, if desired. 
        """
        params = {}

        params['target'] = self.data['target']
        params['phot_data'] = self.data['phot_data']
        params['phot_files'] = self.data['phot_files']
        params['astrom_data'] = self.data['ast_data']
        params['astrom_files'] = self.data['ast_files']
        params['add_error_on_photometry'] = self.add_error_on_photometry
        params['multiply_error_on_photometry'] = self.multiply_error_on_photometry
        params['use_phot_optional_params'] = self.use_phot_optional_params
        params['use_ast_optional_params'] = self.use_ast_optional_params
        
        params['model'] = self.model_class.__name__
        params['custom_additional_param_names'] = self.custom_additional_param_names
        params['wrapped_params'] = self.wrapped_params
        params['run_date'] = str(date.today())

        with open(self.outputfiles_basename + 'params.yaml', 'w') as f:
            foo = yaml.dump(params, f)
        
        return

    def write_priors_pkl(self):
        """
        Save the priors dictionary to ``<basename>priors.pkl``.

        This is file output only. It does not rebuild or evaluate priors.

        Returns
        -------
        None
        """
        # Same pickle the NumPy fitter writes at the start of solve().
        with open(self.outputfiles_basename + 'priors.pkl', 'wb') as f:
            pickle.dump(self.priors, f)

        return None

    def load_priors(self):
        """
        Load priors from the pickle written by :meth:`write_priors_pkl`.

        Replaces ``self.priors``. Does not rebuild or evaluate them.

        Returns
        -------
        None
        """
        with open(self.outputfiles_basename + 'priors.pkl', 'rb') as f:
            self.priors = pickle.load(f)

        return None

    def solve(self):
        """
        Run a MultiNest fit to find the optimal parameters (and their
        posteriors) given the data.

        Note we will ALWAYS tell multinest to be verbose.
        """
        # Phot+astrom datasets cannot draw b_sff above 1.
        self._check_b_sff_upper_bound()

        self.write_params_yaml()
        self.write_priors_pkl()

        # Choose whether to use self.Prior or self.Prior_from_post depending
        # on whether self.post_param_names is none or not.
        use_prior = None
        if self.post_param_cdf is not None:
            use_prior = self.Prior_from_post
        else:
            use_prior = self.Prior
        print('*************************************************')
        print('*** Using', use_prior.__name__, 'for prior function. ***')
        print('*************************************************')

        pymultinest.run(self.LogLikelihood, use_prior, self.n_dims,
                        n_params=self.n_params,
                        n_clustering_params=self.n_clustering_params,
                        multimodal=self.multimodal,
                        importance_nested_sampling=self.importance_nested_sampling,
                        wrapped_params=self.wrapped_params,
                        const_efficiency_mode=self.const_efficiency_mode,
                        n_live_points=self.n_live_points,
                        evidence_tolerance=self.evidence_tolerance,
                        sampling_efficiency=self.sampling_efficiency,
                        n_iter_before_update=self.n_iter_before_update,
                        null_log_evidence=self.null_log_evidence,
                        max_modes=self.max_modes,
                        mode_tolerance=self.mode_tolerance,
                        outputfiles_basename=self.outputfiles_basename,
                        seed=self.seed,
                        # verbose=self.verbose,
                        verbose=True,
                        resume=self.resume,
                        context=self.context,
                        write_output=self.write_output,
                        log_zero=self.log_zero,
                        max_iter=self.max_iter,
                        init_MPI=self.init_MPI,
                        dump_callback=self.dump_callback)

        #if it's with MPI just
        # get the first rank to make tables
        try:
            from mpi4py import MPI
            comm = MPI.COMM_WORLD
            comm.Barrier()

            if comm.Get_rank() == 0:
                # Reload the results and summary FITS tables.
                self.load_mnest_results(remake_fits=True)
                self.load_mnest_summary(remake_fits=True)
        except:
            # Reload the results and summary FITS tables.
            self.load_mnest_results(remake_fits=True)
            self.load_mnest_summary(remake_fits=True)

        return

    def separate_modes(self):
        """
        Reads in the fits for the different modes (post_separate.dat)
        and splits it into a .dat file per mode.

        Is there a more intelligent way to deal with all the indices???
        Write better later, but it seems to work for now...
        """
        mode_file = self.outputfiles_basename + 'post_separate.dat'

        # Search for the empty lines (these separate the different modes)
        empty_lines = []
        with open(mode_file, 'r') as orig_file:
            for num, line in enumerate(orig_file, start=0):
                if line == '\n':
                    empty_lines.append(num)

        # Error checking
        if len(empty_lines) % 2 != 0:
            print('SOMETHING BAD HAPPENED!')

        # Figure out how many modes there are (# modes = idx_range)
        idx_range = int(len(empty_lines) / 2)

        # Split into the different files
        orig_tab = np.loadtxt(mode_file)
        for idx in np.arange(idx_range):
            start_idx = empty_lines[idx * 2 + 1] + 1 - 2 * (idx + 1)
            if idx != np.arange(idx_range)[-1]:
                end_idx = empty_lines[idx * 2 + 2] - 2 * (idx + 1)
                np.savetxt(
                    self.outputfiles_basename + 'mode' + str(idx) + '.dat',
                    orig_tab[start_idx:end_idx])
            else:
                np.savetxt(
                    self.outputfiles_basename + 'mode' + str(idx) + '.dat',
                    orig_tab[start_idx:])

        return

    def calc_best_fit(self, tab, smy, s_idx=0, def_best='maxl'):
        """Returns best-fit parameters, where best-fit can be
        median, maxl, or MAP. Default is maxl.

        If best-fit is median, then also return +/- 1 sigma
        uncertainties.

        If best-fit is MAP, then also need to indicate which row of
        summary table to use. Default is `s_idx = 0` (global solution).
        `s_idx = 1, 2, ... , n` for the n different modes.

        `tab = self.load_mnest_results()`
        `smy = self.load_mnest_summary()`

        Optional
        --------
        s_idx : int
            The index of the solution to evaluate (for multi-modal solutions).
        def_best : str
            One of 'maxL', 'map', 'mean', 'median'.
            If mean, then standard deviation uncertainties are also returned.
            If median, then 1, 2, 3 sigma uncertaintes are also returned.
        """

        params = self.all_param_names

        # Use Maximum Likelihood solution
        if def_best.lower() == 'maxl':
            best = np.argmax(tab['logLike'])
            _tab_best = tab[best][params]

            # Turn the astropy table row into a dictionary.
            tab_best = {}
            for colname in _tab_best.colnames:
                tab_best[colname] = _tab_best[colname]
            
            return tab_best

        # Use MAP solution
        if def_best.lower() == 'map':
            # tab_best = {}
            # for n in params:
            #     if (n != 'weights' and n != 'logLike'):
            #         tab_best[n] = smy['MAP_' + n][s_idx]
            
            # Recalculate ourselves. No dependence on smy.
            best = np.argmax(tab['weights'])
            _tab_best = tab[best][params]

            # Turn the astropy table row into a dictionary.
            tab_best = {}
            for colname in _tab_best.colnames:
                tab_best[colname] = _tab_best[colname]
            return tab_best

        # Use mean solution
        if def_best.lower() == 'mean':
            tab_best = {}
            tab_errors = {}
            
            for n in params:
                if (n != 'weights' and n != 'logLike'):
                    tab_best[n] = np.mean(tab[n])
                    tab_errors[n] = np.std(tab[n])
                    
            return tab_best, tab_errors

        # Use median solution
        if def_best.lower() == 'median':
            tab_best = {}
            med_errors = {}
            sumweights = np.sum(tab['weights'])
            weights = tab['weights'] / sumweights

            sig1 = 0.682689
            sig2 = 0.9545
            sig3 = 0.9973
            sig1_lo = (1. - sig1) / 2.
            sig2_lo = (1. - sig2) / 2.
            sig3_lo = (1. - sig3) / 2.
            sig1_hi = 1. - sig1_lo
            sig2_hi = 1. - sig2_lo
            sig3_hi = 1. - sig3_lo

            for n in params:
                # Calculate median, 1 sigma lo, and 1 sigma hi credible interval.
                tmp = weighted_quantile(tab[n], [0.5, sig1_lo, sig1_hi],
                                        sample_weight=weights)
                tab_best[n] = tmp[0]

                # Switch from values to errors.
                err_lo = tmp[0] - tmp[1]
                err_hi = tmp[2] - tmp[0]

                med_errors[n] = np.array([err_lo, err_hi])

            return tab_best, med_errors

    def get_best_fit(self, def_best='maxl'):
        """Returns best-fit parameters, where best-fit can be
        median, maxl, or MAP. Default is maxl.

        If def_best is median, then also return +/- 1 sigma
        uncertainties.

        Parameters
        ----------
        def_best : str
            One of 'maxL', 'map', 'mean', 'median'.
            If mean, then standard deviation uncertainties are also returned.
            If median, then 1, 2, 3 sigma uncertaintes are also returned.

        Returns
        -------
        Either a dicitonary or a tuple of length=2 holding 
        two dictionaries, one for values and one for uncertainty ranges. 
        See calc_best_fit() for details.
        """
        tab = self.load_mnest_results()
        smy = self.load_mnest_summary()

        best_fit = self.calc_best_fit(tab=tab, smy=smy, s_idx=0,
                                      def_best=def_best)

        return best_fit

    def get_best_fit_modes(self, def_best='maxl'):
        """Returns a list of best-fit parameters, where best-fit can be
        median, maxl, or MAP. Default is maxl.

        If def_best is median, then also return +/- 1 sigma
        uncertainties.

        Returns
        -------
        Either a list of dicitonaries or a list where each entry is
        a tuple of length=2 holding two dictionaries, one for values
        and one for uncertainty ranges. 
        See calc_best_fit() for details.
        """
        tab_list = self.load_mnest_modes()
        smy = self.load_mnest_summary()

        best_fit_list = []

        for ii, tab in enumerate(tab_list, 1):
            best_fit = self.calc_best_fit(tab=tab, smy=smy, s_idx=ii,
                                          def_best=def_best)
            best_fit_list.append(best_fit)

        return best_fit_list

    def get_best_fit_model(self, def_best='maxl'):
        """Identify best-fit model

        Parameters
        ----------
        def_best : str
            Choices are 'map' (maximum a posteriori), 'median', or
            'maxl' (maximum likelihood)

        """
        best = self.get_best_fit(def_best=def_best)
        if ((def_best == 'median') or (def_best == 'mean')):
            pspl_mod = self.get_model(best[0])
        else:
            pspl_mod = self.get_model(best)
        return pspl_mod

    def get_best_fit_modes_model(self, def_best='maxl'):
        best_list = self.get_best_fit_modes(def_best=def_best)
        pspl_mod_list = []

        for best in best_list:
            if ((def_best == 'median') or (def_best == 'mean')):
                pspl_mod = self.get_model(best[0])
            else:
                pspl_mod = self.get_model(best)
            pspl_mod_list.append(pspl_mod)

        return pspl_mod_list

    def load_mnest_results(self, remake_fits=False):
        """Load up the MultiNest results into an astropy table.
        """
        outroot = self.outputfiles_basename

        if remake_fits or not os.path.exists(outroot + '.fits'):
            # Load from text file (and make fits file)
            tab = Table.read(outroot + '.txt', format='ascii')

            # Convert to log(likelihood) since Multinest records -2*logLikelihood
            tab['col2'] /= -2.0

            # Rename the parameter columns. This is hard-coded to match the
            # above run() function.
            tab.rename_column('col1', 'weights')
            tab.rename_column('col2', 'logLike')

            for ff in range(len(self.all_param_names)):
                cc = 3 + ff
                tab.rename_column('col{0:d}'.format(cc), self.all_param_names[ff])

            # Derived parameters missing from the chains are computed here.
            if not self.derived_in_cube:
                tab = self.add_derived_params(tab)

            tab.write(outroot + '.fits', overwrite=True)
            self.write_results_schema2(outroot)
        else:
            # Load much faster from fits file.
            tab = Table.read(outroot + '.fits')

        # Old chains store one xS0 / pi_ref_frame for every filter.
        tab = self.adapt_legacy_filter_columns(tab)
        return tab

    def load_mnest_summary(self, remake_fits=False):
        """Load up the MultiNest results into an astropy table.
        """
        sum_root = self.outputfiles_basename + 'summary'

        if remake_fits or not os.path.exists(sum_root + '.fits'):
            # Load from text file (and make fits file)
            tab = Table.read(sum_root + '.txt', format='ascii')

            tab.rename_column('col' + str(len(tab.colnames) - 1), 'logZ')
            tab.rename_column('col' + str(len(tab.colnames)), 'maxlogL')

            for ff in range(len(self.all_param_names)):
                mean = 0 * len(self.all_param_names) + 1 + ff
                stdev = 1 * len(self.all_param_names) + 1 + ff
                maxlike = 2 * len(self.all_param_names) + 1 + ff
                maxapost = 3 * len(self.all_param_names) + 1 + ff
                tab.rename_column('col{0:d}'.format(mean),
                                  'Mean_' + self.all_param_names[ff])
                tab.rename_column('col{0:d}'.format(stdev),
                                  'StDev_' + self.all_param_names[ff])
                tab.rename_column('col{0:d}'.format(maxlike),
                                  'MaxLike_' + self.all_param_names[ff])
                tab.rename_column('col{0:d}'.format(maxapost),
                                  'MAP_' + self.all_param_names[ff])

            tab.write(sum_root + '.fits', overwrite=True)
        else:
            # Load from fits file, which is much faster.
            tab = Table.read(sum_root + '.fits')

        return tab

    def load_mnest_modes(self, remake_fits=False):
        """Load up the separate modes results into an astropy table.
        """
        # Get all the different mode files

        tab_list = []

        modes = glob.glob(self.outputfiles_basename + 'mode*.dat')
        if len(modes) < 1:
            # In rare cases, we don't have the .dat files (modified, re-split).
            # Then check the *.fits files.
            modes = glob.glob(self.outputfiles_basename + 'mode*.fits')
            
            if len(modes) < 1:
                print('No modes files! Did you run multinest_utils.separate_mode_files yet?')
            else:
                remake_fits = False

        for num, mode in enumerate(modes, start=0):
            mode_root = self.outputfiles_basename + 'mode' + str(num)

            if remake_fits or not os.path.exists(mode_root + '.fits'):
                # Load from text file (and make fits file)
                tab = Table.read(mode_root + '.dat', format='ascii')

                # Convert to log(likelihood) since Multinest records -2*logLikelihood
                tab['col2'] /= -2.0

                # Rename the parameter columns.
                tab.rename_column('col1', 'weights')
                tab.rename_column('col2', 'logLike')

                for ff in range(len(self.all_param_names)):
                    cc = 3 + ff
                    tab.rename_column('col{0:d}'.format(cc), self.all_param_names[ff])

                # Derived parameters missing from the chains are computed here.
                if not self.derived_in_cube:
                    tab = self.add_derived_params(tab)

                tab.write(mode_root + '.fits', overwrite=True)
            else:
                tab = Table.read(mode_root + '.fits')

            tab_list.append(tab)

        return tab_list

    def load_mnest_results_for_dynesty(self, remake_fits=False):
        """Make a Dynesty-style results object that can
        be used in the nicer plotting codes.
        """
        # Fetch the summary stats for the global solution
        stats = self.load_mnest_summary(remake_fits=remake_fits)
        stats = stats[0]

        # Load up all of the parameters. 
        data_tab = self.load_mnest_results(remake_fits=remake_fits)
            
        # Sort the samples by increasing log-like.
        sdx = data_tab['logLike'].argsort()
        data_tab = data_tab[sdx]

        weights = data_tab['weights']
        loglike = data_tab['logLike']
        
        samples = np.zeros((len(data_tab), len(self.all_param_names)), dtype=float)
        for ff in range(len(self.all_param_names)):
            samples[:, ff] = data_tab[self.all_param_names[ff]].astype(np.float64)

        logZ = stats['logZ']
        logvol = np.log(weights) - loglike + logZ
        logvol = logvol - logvol.max()
        # logwt = np.log(weights)

        results = dict(samples=samples, weights=weights,
                           logvol=logvol, loglike=loglike)
                           #logwt=logwt, logz=logZ)

        return results


    def load_mnest_modes_results_for_dynesty(self, remake_fits=False):
        """Make a Dynesty-style results object that can 
        be used in the nicer plotting codes. 
        """
        results_list = []

        # Load up the summary results and trim out the global mode.
        stats = self.load_mnest_summary(remake_fits=remake_fits)
        stats = stats[1:]

        # Load up all of the parameters. 
        modes_list = self.load_mnest_modes(remake_fits=remake_fits)

        for num, data_tab in enumerate(modes_list, start=0):
            # Sort the samples by increasing log-like.
            sdx = data_tab['logLike'].argsort()
            data_tab = data_tab[sdx]

            weights = data_tab['weights']
            loglike = data_tab['logLike']
            
            samples = np.zeros((len(data_tab), len(self.all_param_names)), dtype=float)
            for ff in range(len(self.all_param_names)):
                samples[:, ff] = data_tab[self.all_param_names[ff]].astype(np.float64)

            logZ = stats['logZ'][num] # are these in the same order? 
            logvol = np.log(weights) - loglike + logZ
            logvol = logvol - logvol.max()
            
            results = dict(samples=samples, weights=weights, logvol=logvol, loglike=loglike)

            results_list.append(results)

        return results_list

    def plot_ultranest_style(self, sim_vals=None, fit_vals=None,
                             remake_fits=False, dims=None, kde=True):
        """
        Trace plot using UltraNest instead of dynesty.

        ``load_mnest_results_for_dynesty`` already returns the
        ``(samples, logvol, weights)`` sequences UltraNest expects.

        Parameters
        ----------
        sim_vals : dict, optional
            Comparison values to overplot. One entry per parameter
            name, or omitted names are left blank.
        fit_vals : {'map', 'mean', 'maxl'}, optional
            Draw the global summary value instead of ``sim_vals``.
        remake_fits : bool, optional
            Rebuild the MultiNest FITS tables before plotting.
        dims : sequence of int, optional
            Parameter indices to keep. UltraNest has no ``dims``
            argument, so the samples are trimmed here.
        kde : bool, optional
            Passed through to UltraNest's trace plot.

        Returns
        -------
        None
        """
        from ultranest.plot import traceplot as un_traceplot

        res = self.load_mnest_results_for_dynesty(remake_fits=remake_fits)
        smy = self.load_mnest_summary(remake_fits=remake_fits)

        truths = None

        # sim_vals is a name-keyed dict; the plot wants parameter order.
        if sim_vals is not None:
            truths = []
            for param in self.all_param_names:
                if param in sim_vals:
                    truths.append(sim_vals[param])
                else:
                    truths.append(None)

        # A summary column replaces the simulated truths.
        if fit_vals == 'map':
            truths = [smy['MAP_' + param][0]
                      for param in self.all_param_names]
        if fit_vals == 'mean':
            truths = [smy['Mean_' + param][0]
                      for param in self.all_param_names]
        if fit_vals == 'maxl':
            truths = [smy['MaxLike_' + param][0]
                      for param in self.all_param_names]

        # Trim before the plot. UltraNest has no dims keyword.
        if dims is not None:
            labels = [self.all_param_names[i] for i in dims]
            res = dict(res, samples=res['samples'][:, dims])
            if truths is not None:
                truths = [truths[i] for i in dims]
        else:
            labels = self.all_param_names

        un_traceplot(results=res, labels=labels,
                     show_titles=True, truths=truths, kde=kde)
        plt.subplots_adjust(hspace=0.7)
        plt.savefig(self.outputfiles_basename + 'un_trace.png')
        plt.close()

        return None

    def plot_dynesty_style(self, sim_vals=None, fit_vals=None, remake_fits=False, dims=None,
                           traceplot=True, cornerplot=True, kde=True):
        """
        Parameters
        ----------
        sim_vals : dict
            Dictionary of simulated input or comparison values to 
            overplot on posteriors.

        fit_vals : str
            Choices are 'map' (maximum a posteriori), 'mean', or
            'maxl' (maximum likelihood)

        """
        res = self.load_mnest_results_for_dynesty(remake_fits=remake_fits)
        smy = self.load_mnest_summary(remake_fits=remake_fits)

        truths = None

        # Sort the parameters into the right order.
        if sim_vals != None:
            truths = []
            for param in self.all_param_names:
                if param in sim_vals:
                    truths.append(sim_vals[param])
                else:
                    truths.append(None)

        if fit_vals == 'map':
            truths = []
            for param in self.all_param_names:
                truths.append(smy['MAP_' + param][0])  # global best fit.

        if fit_vals == 'mean':
            truths = []
            for param in self.all_param_names:
                truths.append(smy['Mean_' + param][0])  # global best fit.

        if fit_vals == 'maxl':
            truths = []
            for param in self.all_param_names:
                truths.append(smy['MaxLike_' + param][0])  # global best fit.

        if dims is not None:
            labels=[self.all_param_names[i] for i in dims]
            truths=[truths[i] for i in dims]
        else:
            labels=self.all_param_names

        if traceplot:
            traceplot_custom([res], labels=labels, dims=dims,
                             show_titles=True, truths=truths, kde=kde)
            plt.subplots_adjust(hspace=0.7)
            plt.savefig(self.outputfiles_basename + 'dy_trace.png')
            plt.close()

        if cornerplot:
            cornerplot_custom([res], labels=labels, dims=dims,
                              show_titles=True, truths=truths,
                              label_kwargs={'fontsize' : 14},
                              title_kwargs={'fontsize' : 14},
                              quantiles=None,
                              number_fontsize=10, label_offset=-0.4)
            plt.savefig(self.outputfiles_basename + 'dy_corner.png')
            plt.close()

        return


    def plot_dynesty_style_hel_to_geo_phot(self, t0par, sim_vals=None, fit_vals=None,
                                           remake_fits=False, dims=None,
                                           traceplot=True, cornerplot=True, kde=True):
        """
        Parameters
        ----------
        sim_vals : dict
            Dictionary of simulated input or comparison values to 
            overplot on posteriors.

        fit_vals : str
            Choices are 'map' (maximum a posteriori), 'mean', or
            'maxl' (maximum likelihood)

        """
        res = self.load_mnest_results_for_dynesty(remake_fits=remake_fits)
        smy = self.load_mnest_summary(remake_fits=remake_fits)

        # FIXME: NEED TO GENERALIZE THIS.
        # THIS ASSUMES THE FIRST FIVE COLUMNS ARE t0, u0_amp, tE, piEE, piEN.
        # SHOULD LOOK THROUGH THE FITTER PARAM NAMES.
        _res = fconv.convert_helio_geo_phot(float(self.data['raL']), float(self.data['decL']),
                                            res['samples'][:,0],
                                            res['samples'][:,1],
                                            res['samples'][:,2],
                                            res['samples'][:,3],
                                            res['samples'][:,4],
                                            t0par, plot=False)
        # Edit the results.
        for ii in np.arange(5):
            res['samples'][:,ii] = _res[ii]

        truths = None

        # Sort the parameters into the right order.
        if sim_vals != None:
            truths = []
            for param in self.all_param_names:
                if param in sim_vals:
                    truths.append(sim_vals[param])
                else:
                    truths.append(None)

        if fit_vals == 'map':
            truths = []
            for param in self.all_param_names:
                truths.append(smy['MAP_' + param][0])  # global best fit.

        if fit_vals == 'mean':
            truths = []
            for param in self.all_param_names:
                truths.append(smy['Mean_' + param][0])  # global best fit.

        if fit_vals == 'maxl':
            truths = []
            for param in self.all_param_names:
                truths.append(smy['MaxLike_' + param][0])  # global best fit.

        if dims is not None:
            labels=[self.all_param_names[i] for i in dims]
            truths=[truths[i] for i in dims]
        else:
            labels=self.all_param_names

        if traceplot:
            # dyplot.traceplot(res, labels=labels, dims=dims,
            #                  show_titles=True, truths=truths, kde=kde)
            traceplot_custom([res], labels=labels, dims=dims,
                             show_titles=True, truths=truths, kde=kde)
            plt.subplots_adjust(hspace=0.7)
            plt.savefig(self.outputfiles_basename + 'geo_{0}_dy_trace.png'.format(str(t0par)))
            plt.close()

        if cornerplot:
            # dyplot.cornerplot(res, labels=labels, dims=dims,
            #                   show_titles=True, truths=truths)
            cornerplot_custom([res], labels=labels, dims=dims,
                              show_titles=True, truths=truths)
            ax = plt.gca()
            ax.tick_params(axis='both', which='major', labelsize=10)
            plt.savefig(self.outputfiles_basename + 'geo_{0}_dy_corner.png'.format(str(t0par)))
            plt.close()

        return

    
    def plot_model_and_data(self, model,
                            input_model=None, mnest_results=None, suffix='',
                            zoomx=None, zoomy=None, zoomy_res=None, fitter=None,
                            N_traces=50):
        """
        Make and save the model and data plots.

        zoomx, xoomy, zoomy_res : list the same length as `self.n_phot_sets`
        Each entry of the list is a list `[a, b]` cooresponding to the plot limits
        """

        # Plot out parameters (just record values)
        fig = plot_params(model)
        fig.savefig(f'{self.outputfiles_basename}parameters{suffix}.png')
        plt.close()

        # Plot photometry
        if model.photometryFlag:
            for i in range(self.n_phot_sets):
                if hasattr(model, 'use_gp_phot'):
                    if model.use_gp_phot[i]:
                        gp = True
                    else:
                        gp = False
                else:
                    gp = False

               # if gp:
               #     pointwise_likelihood(self.data, model, filt_index=i)
               #     debug_gp_nan(self.data, model, filt_index=i)

                fig = plot_photometry(self.data, model, input_model=input_model,
                                      dense_time=True, residuals=True,
                                      filt_index=i, mnest_results=mnest_results, gp=gp, fitter=fitter,
                                      N_traces=N_traces)
                fig.savefig(self.outputfiles_basename
                                + 'phot_and_residuals_'
                                + str(i + 1) + suffix + '.png')
                plt.close()

                if (zoomx is not None) or (zoomy is not None) or (zoomy_res is not None):
                    if zoomx is not None:
                        zoomxi=zoomx[i]
                    else:
                        zoomxi=None
    
                    if zoomy is not None:
                        zoomyi=zoomy[i]
                    else:
                        zoomyi=None
    
                    if zoomy_res is not None:
                        zoomy_resi=zoomy_res[i]
                    else:
                        zoomy_resi=None
    
                    fig = plot_photometry(self.data, model, input_model=input_model,
                                          dense_time=True, residuals=True,
                                          filt_index=i, mnest_results=mnest_results,
                                          zoomx=zoomxi, zoomy=zoomyi, zoomy_res=zoomy_resi, 
                                          gp=gp, fitter=fitter, N_traces=N_traces)
                    fig.savefig(self.outputfiles_basename
                                + 'phot_and_residuals_'
                                + str(i + 1) + suffix + 'zoom.png')
                    plt.close()

                if gp:
                    fig = plot_photometry_gp(self.data, model, input_model=input_model,
                                             dense_time=True, residuals=True,
                                             filt_index=i, gp=gp)
#                                             filt_index=i, mnest_results=mnest_results, gp=gp,
#                                             N_traces=N_traces, fitter=fitter)
                    if fig is not None:
                        fig.savefig(self.outputfiles_basename
                                    + 'phot_and_residuals_gp_'
                                    + str(i + 1) + suffix + '.png')
                        plt.close()
    
                    if (zoomx is not None) or (zoomy is not None) or (zoomy_res is not None):
                        if zoomx is not None:
                            zoomxi=zoomx[i]
                        else:
                            zoomxi=None
                            
                        if zoomy is not None:
                            zoomyi=zoomy[i]
                        else:
                            zoomyi=None
    
                        if zoomy_res is not None:
                            zoomy_resi=zoomy_res[i]
                        else:
                            zoomy_resi=None
    
                        fig = plot_photometry_gp(self.data, model, input_model=input_model,
                                                 dense_time=True, residuals=True,
                                                 filt_index=i, mnest_results=mnest_results,
                                                 zoomx=zoomxi, zoomy=zoomyi, zoomy_res=zoomy_resi, gp=gp,
                                                 N_traces=N_traces, fitter=fitter)
                        if fig is not None:
                            fig.savefig(self.outputfiles_basename
                                        + 'phot_and_residuals_gp_'
                                        + str(i + 1) + suffix + 'zoom.png')
                            plt.close()

        if model.astrometryFlag:
            for i in range(self.n_ast_sets):
                # Check index for photometry
                filt_index = i if (len(self.map_phot_idx_to_ast_idx) == 0) else self.map_phot_idx_to_ast_idx[i]
                fig_list = plot_astrometry(self.data, model,
                                           input_model=input_model,
                                           dense_time=True,
                                           n_phot_sets=self.n_phot_sets,
                                           data_filt_index=i,
                                           filt_index=filt_index,
                                           mnest_results=mnest_results, fitter=fitter,
                                           N_traces=N_traces)

                # Save all 2-d figures
                fig_list[0].savefig(
                    self.outputfiles_basename + 'astr_on_sky_' + str(i + 1) + suffix + '.png')
                fig_list[5].savefig(
                    self.outputfiles_basename + 'astr_remove_pm_' + str(i + 1) + suffix + '.png')
                fig_list[6].savefig(
                    self.outputfiles_basename + 'astr_on_sky_unlensed' + str(i + 1) + suffix + '.png')
                fig_list[9].savefig(
                    self.outputfiles_basename + 'astr_longtime_remove_pm' + str(i + 1) + suffix + '.png')
                    
                # Standard RA/Dec 1-d plots
                if self.data.get('scan_angle'+str(i+1)) is None:
                    fig_list[1].savefig(
                        self.outputfiles_basename + 'astr_time_RA_' + str(i + 1) + suffix + '.png')
                    fig_list[2].savefig(
                        self.outputfiles_basename + 'astr_time_Dec_' + str(i + 1) + suffix + '.png')
                    fig_list[3].savefig(
                        self.outputfiles_basename + 'astr_time_RA_remove_pm_' + str(i + 1) + suffix + '.png')
                    fig_list[4].savefig(
                        self.outputfiles_basename + 'astr_time_Dec_remove_pm_' + str(i + 1) + suffix + '.png')
                    fig_list[7].savefig(
                        self.outputfiles_basename + 'astr_longtime_RA_remove_pm' + str(i + 1) + suffix + '.png')
                    fig_list[8].savefig(
                        self.outputfiles_basename + 'astr_longtime_Dec_remove_pm' + str(i + 1) + suffix + '.png')
                    fig_list[10].savefig(
                        self.outputfiles_basename + 'astr_time_RA_remove_pm_keep_par_' + str(i + 1) + suffix + '.png')
                    fig_list[11].savefig(
                        self.outputfiles_basename + 'astr_time_Dec_remove_pm_keep_par_' + str(i + 1) + suffix + '.png')
                    
                # 1-d plots for scanning telescope (Gaia)
                else:
                    fig_list[1].savefig(
                        self.outputfiles_basename + 'astr_time_AL_' + str(i + 1) + suffix + '.png')
                    fig_list[3].savefig(
                        self.outputfiles_basename + 'astr_time_AL_remove_pm_' + str(i + 1) + suffix + '.png')
                    fig_list[10].savefig(
                        self.outputfiles_basename + 'astr_time_AL_remove_pm_keep_par_' + str(i + 1) + suffix + '.png')
                        
                    # Only save across-scan plots if the data exists
                    if self.data.get('ypos'+str(i+1)) is not None:
                        fig_list[2].savefig(
                            self.outputfiles_basename + 'astr_time_AC_' + str(i + 1) + suffix + '.png')
                        fig_list[4].savefig(
                            self.outputfiles_basename + 'astr_time_AC_remove_pm_' + str(i + 1) + suffix + '.png')
                        fig_list[11].savefig(
                            self.outputfiles_basename + 'astr_time_AC_remove_pm_keep_par_' + str(i + 1) + suffix + '.png')

                for fig in fig_list:
                    if fig is not None:
                        plt.close(fig)

                # Zoom limits of this data set. The lists have one entry per
                # photometric data set, so they can run out here.
                zoom = {key: lims[i] for key, lims in (('zoomx', zoomx),
                                                       ('zoomy', zoomy),
                                                       ('zoomy_res', zoomy_res))
                        if lims is not None and i < len(lims)}
                if zoom:
                    # filt_index was set above for this data set.
                    fig_list = plot_astrometry(self.data, model,
                                               input_model=input_model,
                                               dense_time=True,
                                               n_phot_sets=self.n_phot_sets,
                                               data_filt_index=i,
                                               filt_index=filt_index,
                                               mnest_results=mnest_results, fitter=fitter,
                                               N_traces=N_traces,
                                               **zoom)

                    # Zoomed 1-d figures: index in fig_list and file name.
                    if self.data.get('scan_angle' + str(i + 1)) is None:
                        zoom_figs = [(1, 'astr_time_RA_'),
                                     (2, 'astr_time_Dec_'),
                                     (3, 'astr_time_RA_remove_pm_'),
                                     (4, 'astr_time_Dec_remove_pm_'),
                                     (7, 'astr_longtime_RA_remove_pm'),
                                     (8, 'astr_longtime_Dec_remove_pm')]
                    # Scanning telescope (Gaia); across-scan only if there are data.
                    else:
                        zoom_figs = [(1, 'astr_time_AL_'),
                                     (3, 'astr_time_AL_remove_pm_')]
                        if self.data.get('ypos' + str(i + 1)) is not None:
                            zoom_figs += [(2, 'astr_time_AC_'),
                                          (4, 'astr_time_AC_remove_pm_')]

                    for idx, name in zoom_figs:
                        fig_list[idx].savefig(self.outputfiles_basename + name
                                              + str(i + 1) + suffix + 'zoom.png')

                    for fig in fig_list:
                        if fig is not None:
                            plt.close(fig)

        return

    def plot_model_and_data_modes(self, def_best='maxl'):
        """Plots photometry data, along with n random draws from the posterior.
        """
        pspl_mod_list = self.get_best_fit_modes_model(def_best=def_best)
        for num, pspl_mod in enumerate(pspl_mod_list, start=0):
            model = pspl_mod

            self.plot_model_and_data(model, suffix='_mode' + str(num))

        return

    def summarize_results(self, def_best='maxl', remake_fits=False):
        tab = self.load_mnest_results(remake_fits=remake_fits)
        smy = self.load_mnest_summary(remake_fits=remake_fits)

        if len(tab) < 1:
            print('Did you run multinest_utils.separate_mode_files yet?')

            # Which params to include in table
        parameters = tab.colnames
        parameters.remove('weights')
        parameters.remove('logLike')

        print('####################')
        print('Median Solution:')
        print('####################')
        fmt_med = '    {0:15s}  {1:10.3f} + {2:10.3f} - {3:10.3f}'
        fmt_other = '    {0:15s}  {1:10.3f}'

        best_arr = self.get_best_fit(def_best='median')
        best = best_arr[0]
        errs = best_arr[1]
        for n in parameters:
            print(fmt_med.format(n, best[n], errs[n][0], errs[n][1]))
        self.print_likelihood(params=best)
        print('')

        print('####################')
        print('Max-likelihood Solution:')
        print('####################')
        best = self.get_best_fit(def_best='maxl')
        for n in parameters:
            print(fmt_other.format(n, best[n]))
        self.print_likelihood(params=best)
        print('')

        print('####################')
        print('MAP Solution:')
        print('####################')
        best = self.get_best_fit(def_best='map')
        for n in parameters:
            print(fmt_other.format(n, best[n]))
        self.print_likelihood(params=best)
        print('')

        return

    def summarize_results_modes(self, remake_fits=False):
        tab_list = self.load_mnest_modes(remake_fits=remake_fits)
        smy = self.load_mnest_summary(remake_fits=remake_fits)

        if len(tab_list) < 1:
            print('Did you run multinest_utils.separate_mode_files yet?')

        print('Number of modes : ' + str(len(tab_list)))

        for ii, tab in enumerate(tab_list, 1):
            # Which params to include in table
            parameters = tab.colnames
            parameters.remove('weights')
            parameters.remove('logLike')

            print('####################')
            print('Median Solution:')
            print('####################')
            fmt_med = '    {0:15s}  {1:10.3f} + {2:10.3f} - {3:10.3f}'
            fmt_other = '    {0:15s}  {1:10.3f}'

            best_arr = self.calc_best_fit(tab=tab, smy=smy, s_idx=ii,
                                          def_best='median')
            best = best_arr[0]
            errs = best_arr[1]
            for n in parameters:
                print(fmt_med.format(n, best[n], errs[n][0], errs[n][1]))
            self.print_likelihood(params=best)
            print('')

            print('####################')
            print('Max-likelihood Solution:')
            print('####################')
            best = self.calc_best_fit(tab=tab, smy=smy, s_idx=ii,
                                      def_best='maxl')
            for n in parameters:
                print(fmt_other.format(n, best[n]))
            self.print_likelihood(params=best)
            print('')

            print('####################')
            print('MAP Solution:')
            print('####################')
            best = self.calc_best_fit(tab=tab, smy=smy, s_idx=ii,
                                      def_best='map')
            for n in parameters:
                print(fmt_other.format(n, best[n]))
            self.print_likelihood(params=best)
            print('')

        return

    def print_likelihood(self, params='best', def_best='maxl', verbose=True):
        """
        Print log-likelihood and chi-squared for one parameter set.

        Parameters
        ----------
        params : str, dict, astropy.table.Row or array_like, optional
            ``'best'`` loads the best solution. Otherwise the fitted
            parameters, as accepted by ``to_param_dict``: a dictionary
            or results-table row keyed by name, or values in
            ``fitter_param_names`` order.
        def_best : {'maxl', 'map', 'mean', 'median'}, optional
            Which best-fit definition ``get_best_fit`` uses when
            ``params`` is ``'best'``.
        verbose : bool, optional
            Passed to the likelihood and chi-squared printers.

        Returns
        -------
        None
        """
        # Only the string 'best' selects the best fit; an array
        # compared with a string would compare element by element.
        if isinstance(params, str) and params == 'best':
            params = self.get_best_fit(def_best=def_best)

        lnL = self.log_likely(params, verbose)
        chi2 = self.calc_chi2(params, verbose=verbose)

        print('logL :           {0:.1f}'.format(lnL))
        print('chi2 :           {0:.1f}'.format(chi2))

        return None

    def calc_chi2(self, params='best', def_best='maxl', verbose=False):
        """
        Chi-squared from the photometry and astrometry likelihoods.

        Parameters
        ----------
        params : str, dict, astropy.table.Row or array_like, optional
            ``'best'`` loads the best solution. Otherwise the fitted
            parameters, as accepted by ``to_param_dict``: a dictionary
            or results-table row keyed by name, or values in
            ``fitter_param_names`` order.
        def_best : {'maxl', 'map', 'mean', 'median'}, optional
            Which best-fit definition to use when ``params`` is ``'best'``.
        verbose : bool, optional
            Print the per-filter chi-squared terms.

        Returns
        -------
        chi2 : float
        """
        # Only the string 'best' selects the best fit; an array
        # compared with a string would compare element by element.
        if isinstance(params, str) and params == 'best':
            params = self.get_best_fit(def_best=def_best)

        # Fitted parameters keyed by name.
        params = self.to_param_dict(params)

        # Get likelihoods.
        pspl = self.get_model(params)
        lnL_phot = self.log_likely_photometry(pspl, params)
        lnL_ast = self.log_likely_astrometry(pspl)

        # Calculate constants needed to subtract from lnL to calculate chi2.
        if pspl.astrometryFlag:

            # Lists to store lnL, chi2, and constants for each filter.
            chi2_ast_filts = []
            lnL_const_ast_filts = []

            for nn in range(self.n_ast_sets):
                t_ast = self.data['t_ast' + str(nn + 1)]
                x = self.data['xpos' + str(nn + 1)]
                y = self.data.get('ypos' + str(nn + 1))
                xerr = self.data['xpos_err' + str(nn + 1)]
                yerr = self.data.get('ypos_err' + str(nn + 1))
                scan_angle = self.data.get('scan_angle' + str(nn + 1))

                # Calculate the lnL for just a single filter.
                # If no photometry
                if len(self.map_phot_idx_to_ast_idx) == 0:
                    lnL_ast_nn = pspl.log_likely_astrometry(t_ast, x, y, xerr, yerr, filt_idx=nn, scan_angle=scan_angle)
                # If photometry
                else:
                    lnL_ast_nn = pspl.log_likely_astrometry(t_ast, x, y, xerr, yerr, filt_idx=self.map_phot_idx_to_ast_idx[nn],
                                                                scan_angle=scan_angle)
                lnL_ast_nn = lnL_ast_nn.sum()

                # Calculate the chi2 and constants for just a single filter.
                lnL_const_ast_nn = -0.5 * np.log(2.0 * math.pi * xerr ** 2)
                if yerr is not None:
                    lnL_const_ast_nn += -0.5 * np.log(2.0 * math.pi * yerr ** 2)
                lnL_const_ast_nn = lnL_const_ast_nn.sum()
                chi2_ast_nn = (lnL_ast_nn - lnL_const_ast_nn) / -0.5
                # Save to our lists
                chi2_ast_filts.append(chi2_ast_nn)
                lnL_const_ast_filts.append(lnL_const_ast_nn)

            lnL_const_ast = sum(lnL_const_ast_filts)

        else:
            lnL_const_ast = 0

        if pspl.photometryFlag:

            # Lists to store lnL, chi2, and constants for each filter.
            chi2_phot_filts = []
            lnL_const_phot_filts = []
        
            for nn in range(self.n_phot_sets):
                if hasattr(pspl, 'use_gp_phot'):
                    if pspl.use_gp_phot[nn]:
                        gp = True
                    else:
                        gp = False
                else:
                    gp = False
                t_phot = self.data['t_phot' + str(nn + 1)]
                mag = self.data['mag' + str(nn + 1)]
                mag_err = self.get_modified_mag_err(params, nn)
                
                # Calculate the lnL for just a single filter.
                lnL_phot_nn = pspl.log_likely_photometry(t_phot, mag, mag_err, nn)

                # Calculate the chi2 and constants for just a single filter.
                if gp:
                    log_det = pspl.get_log_det_covariance(t_phot, mag, mag_err, nn)
                    lnL_const_phot_nn = -0.5 * log_det - 0.5 * np.log(2 * np.pi) * len(mag)
                else:
                    lnL_const_phot_nn = -0.5 * np.log(2.0 * math.pi * mag_err**2)
                    lnL_const_phot_nn = lnL_const_phot_nn.sum()
                
                chi2_phot_nn = (lnL_phot_nn - lnL_const_phot_nn) / -0.5
    
                # Save to our lists
                chi2_phot_filts.append(chi2_phot_nn)
                lnL_const_phot_filts.append(lnL_const_phot_nn)
    
            lnL_const_phot = sum(lnL_const_phot_filts)
    
        else:
            lnL_const_phot = 0

        # Calculate chi2.
        chi2_ast = (lnL_ast - lnL_const_ast) / -0.5
        chi2_phot = (lnL_phot - lnL_const_phot) / -0.5
        chi2 = chi2_ast + chi2_phot

        if verbose:
            fmt = '{0:13s} = {1:f} '
            if pspl.photometryFlag:
                for ff in range(self.n_phot_sets):
                    print(fmt.format('chi2_phot' + str(ff + 1), chi2_phot_filts[ff]))

            if pspl.astrometryFlag:
                for ff in range(self.n_ast_sets):
                    print(fmt.format('chi2_ast' + str(ff + 1), chi2_ast_filts[ff]))
                
            print(fmt.format('chi2_phot', chi2_phot))
            print(fmt.format('chi2_ast', chi2_ast))
            print(fmt.format('chi2', chi2))

        return chi2


    def calc_chi2_manual(self, params='best', def_best='maxl', verbose=False):
        """
        Chi-squared from the model positions and magnitudes directly.

        Parameters
        ----------
        params : str, dict, astropy.table.Row or array_like, optional
            ``'best'`` loads the best solution. Otherwise the fitted
            parameters, as accepted by ``to_param_dict``: a dictionary
            or results-table row keyed by name, or values in
            ``fitter_param_names`` order.
        def_best : {'maxl', 'map', 'mean', 'median'}, optional
            Which best-fit definition to use when ``params`` is ``'best'``.
        verbose : bool, optional
            Print the per-filter chi-squared terms.

        Returns
        -------
        chi2 : float
        """
        # Only the string 'best' selects the best fit; an array
        # compared with a string would compare element by element.
        if isinstance(params, str) and params == 'best':
            params = self.get_best_fit(def_best=def_best)

        # Fitted parameters keyed by name.
        params = self.to_param_dict(params)

        pspl = self.get_model(params)

        if pspl.astrometryFlag:

            # Lists to store lnL, chi2, and constants for each filter.
            chi2_ast_filts = []

            pspl = self.get_model(params)
        
            for nn in range(self.n_ast_sets):
                t_ast = self.data['t_ast' + str(nn + 1)]
                x = self.data['xpos' + str(nn + 1)]
                y = self.data.get('ypos' + str(nn + 1))
                xerr = self.data['xpos_err' + str(nn + 1)]
                yerr = self.data.get('ypos_err' + str(nn + 1))
                scan_angle = self.data.get('scan_angle' + str(nn + 1))

                # NOTE: WILL BREAK FOR LUMINOUS LENS. BREAKS FOR ASTROM AND PHOTOM??? ADD map_phot_
                pos_out = pspl.get_astrometry(t_ast, filt_idx=nn)

                # Model in the data frame (along-scan for 1-D Gaia data).
                x_mod, y_mod = _model_astrometry_in_data_frame(pos_out, y,
                                                               scan_angle)
                chi2_ast_nn = (x - x_mod)**2/xerr**2
                if y is not None:
                    chi2_ast_nn += (y - y_mod)**2/yerr**2

                chi2_ast_filts.append(np.nansum(chi2_ast_nn))
        else:
            chi2_ast_filts = [0]

        if pspl.photometryFlag:
            # Lists to store lnL, chi2, and constants for each filter.
            chi2_phot_filts = []

            for nn in range(self.n_phot_sets):
                if hasattr(pspl, 'use_gp_phot'):
                    if pspl.use_gp_phot[nn]:
                        gp = True
                    else:
                        gp = False
                else:
                    gp = False

                t_phot = self.data['t_phot' + str(nn + 1)]
                mag = self.data['mag' + str(nn + 1)]
                mag_err = self.get_modified_mag_err(params, nn)

                if gp:
                    print('GP')
                    mod_m_at_dat, mod_m_at_dat_std = pspl.get_photometry_with_gp(t_phot, mag, mag_err, nn)

                    print(pspl.get_log_det_covariance(t_phot, mag, mag_err, nn))
                    mag_out = mod_m_at_dat
                    mag_err_out = mod_m_at_dat_std
                    chi2_phot_nn = (mag - mag_out)**2/mag_err_out**2
                else:
                    mag_out = pspl.get_photometry(t_phot, nn)
                    chi2_phot_nn = (mag - mag_out)**2/mag_err**2
                
#                chi2_phot_nn = (mag - mag_out)**2/mag_err**2
                
                chi2_phot_filts.append(np.nansum(chi2_phot_nn))
                print('NANs : ' + str(np.sum(np.isnan(chi2_phot_nn))))

        else:
            chi2_phot_filts = [0]
        # Totals over the data sets.
        chi2_phot = np.sum(chi2_phot_filts)
        chi2_ast = np.sum(chi2_ast_filts)
        chi2 = chi2_phot + chi2_ast

        if verbose:
            fmt = '{0:13s} = {1:f} '
            if pspl.photometryFlag:
                for ff in range(self.n_phot_sets):
                    print(fmt.format('chi2_phot' + str(ff + 1), chi2_phot_filts[ff]))

            if pspl.astrometryFlag:
                for ff in range(self.n_ast_sets):
                    print(fmt.format('chi2_ast' + str(ff + 1), chi2_ast_filts[ff]))

#            print(fmt.format('chi2_phot', chi2_phot))
#            print(fmt.format('chi2_ast', chi2_ast))
#            print(fmt.format('chi2', chi2))
#
        return chi2

    def write_summary_maxL(self, return_mnest_results=False):
        tab = self.load_mnest_results()
        smy = self.load_mnest_summary()
        parameters = tab.colnames

        fmt   = '{0:15s}  {1:10.3f}'
        fmt_i = '{0:15s}  {1:10d}'

        k = self.n_dims
        n_phot = 0
        n_ast = 0
        for nn in range(self.n_phot_sets):
            n_phot += len(self.data['t_phot' + str(nn + 1)])
        if self.n_ast_sets > 0:
            for nn in range(self.n_ast_sets):
                n_ast += 2 * len(self.data['t_ast' + str(nn + 1)])
        n_tot = n_phot + n_ast

        maxlogL = smy['maxlogL'][0]
        aic = calc_AIC(k, maxlogL)
        bic = calc_BIC(n_tot, k, maxlogL)

        parameters.remove('weights')
        parameters.remove('logLike')

        best = self.get_best_fit(def_best='maxl')
        chi2 = self.calc_chi2(params=best, verbose=True)
        lnL = self.log_likely(cube
                                  =best, verbose=True)

        # Fetch the root name of the file.
        file_dir, name_str = os.path.split(self.outputfiles_basename)

        with open(name_str + 'maxL_summary.txt', 'w+') as myfile:
            myfile.write(file_dir + '\n')
            myfile.write(name_str + '\n')
            myfile.write(fmt.format('logL', maxlogL) + '\n')
            myfile.write(fmt.format('AIC', aic) + '\n')
            myfile.write(fmt.format('BIC', bic) + '\n')
            myfile.write(fmt.format('logL', lnL) + '\n')
            myfile.write(fmt.format('chi2', chi2) + '\n')
            myfile.write(fmt_i.format('n_tot', n_tot) + '\n')
            myfile.write('\n')
            for nn in parameters:
                myfile.write(fmt.format(nn, best[nn]) + '\n')

        if return_mnest_results:
            return tab
        else:
            return

    def plot_residual_cdf(self):
        chi_x_list, chi_y_list, chi_m_list = self.get_residual(params='best')

        sigma_axis = np.linspace(-5, 5, 100)
        bins = np.linspace(-5, 5, 21)
        
        # chi_x_list, chi_y_list are the same length.
        if len(chi_x_list) > 0:
            for ii, _ in enumerate(chi_x_list):
                plt.figure(1)
                plt.clf()
                plt.hist(chi_x_list[ii], bins=bins, histtype='step', label='X',
                         density=True, cumulative=True)
                plt.hist(chi_y_list[ii], bins=bins, histtype='step', label='Y',
                         density=True, cumulative=True)
                plt.plot(sigma_axis, norm.cdf(sigma_axis), color='k', label='Norm')
                plt.legend()
                plt.xlabel('Residual (sigma)')
                plt.ylabel('CDF')
                plt.savefig(self.outputfiles_basename + 'chi_xy_cdf_{0}.png'.format(ii))
                plt.close()

        if len(chi_m_list) > 0:
            for ii, _ in enumerate(chi_m_list):
                plt.figure(1)
                plt.clf()
                plt.hist(chi_m_list[ii], bins=bins, histtype='step', label='M',
                         density=True, cumulative=True)
                plt.plot(sigma_axis, norm.cdf(sigma_axis), color='k', label='Norm')
                plt.legend()
                plt.xlabel('Residual (sigma)')
                plt.ylabel('CDF')
                plt.savefig(self.outputfiles_basename + 'chi_m_cdf_{0}.png'.format(ii))
                plt.close()

    def get_residual(self, params='best', def_best='maxl'):
        """
        Normalized residuals, copied from the chi-squared data access.

        Parameters
        ----------
        params : str, dict, astropy.table.Row or array_like, optional
            ``'best'`` loads the best solution. Otherwise the fitted
            parameters, as accepted by ``to_param_dict``: a dictionary
            or results-table row keyed by name, or values in
            ``fitter_param_names`` order.
        def_best : {'maxl', 'map', 'mean', 'median'}, optional
            Which best-fit definition to use when ``params`` is ``'best'``.

        Returns
        -------
        chi_x_list, chi_y_list, chi_m_list : list
            Astrometric East and North residuals and photometric
            residuals, in units of the data uncertainty.
        """
        # Only the string 'best' selects the best fit; an array
        # compared with a string would compare element by element.
        if isinstance(params, str) and params == 'best':
            params = self.get_best_fit(def_best=def_best)

        # Fitted parameters keyed by name.
        params = self.to_param_dict(params)

        # Get model.
        pspl = self.get_model(params)

        # Calculate constants needed to subtract from lnL to calculate chi2.
        if pspl.astrometryFlag:
            
            chi_x_list = []
            chi_y_list = []

            for nn in range(self.n_ast_sets):                        
                t_ast = self.data['t_ast' + str(nn + 1)]
                x_obs = self.data['xpos' + str(nn + 1)]
                y_obs = self.data.get('ypos' + str(nn + 1))
                x_err_obs = self.data['xpos_err' + str(nn + 1)]
                y_err_obs = self.data.get('ypos_err' + str(nn + 1))
                scan_angle = self.data.get('scan_angle' + str(nn + 1))

                # Model in the data frame (along-scan for 1-D Gaia data).
                pos_model = pspl.get_astrometry(t_ast, filt_idx=nn)
                x_mod, y_mod = _model_astrometry_in_data_frame(
                    pos_model, y_obs, scan_angle)
                chi_x = (x_obs - x_mod) / x_err_obs
                if y_obs is not None:
                    chi_y = (y_obs - y_mod) / y_err_obs
                else:
                    chi_y = None

                # Save to our lists
                chi_x_list.append(chi_x)
                chi_y_list.append(chi_y)

        else:
            chi_x_list = []
            chi_y_list = []
                
        if pspl.photometryFlag:

            chi_m_list = []
            
            for nn in range(self.n_phot_sets):
                if hasattr(pspl, 'use_gp_phot'):
                    if pspl.use_gp_phot[nn]:
                        gp = True
                    else:
                        gp = False
                else:
                    gp = False
                    
                t_phot = self.data['t_phot' + str(nn + 1)]
                mag_obs = self.data['mag' + str(nn + 1)]
                mag_err_obs = self.get_modified_mag_err(params, nn)

                mag_model = pspl.get_photometry(t_phot, filt_idx=nn)
                chi_m = ((mag_obs - mag_model) / mag_err_obs)
                
                chi_m_list.append(chi_m)
        else:
            chi_m_list = []

        return chi_x_list, chi_y_list, chi_m_list


class MicrolensSolverJaxLike(MicrolensSolver):
    """MultiNest solver that evaluates the explicit JAX likelihood.

    Overrides :meth:`LogLikelihood` to call :meth:`evaluate_loglik_jax`
    and return a finite floor for non-finite or unphysical draws so
    PyMultiNest does not abort on NaN/Inf.

    Notes
    -----
    When both ``dL`` and ``dS`` appear in :attr:`fitter_param_names`
    (as on many PSBL PhotAstrom Param mixins), draws with
    ``dS <= dL`` or non-positive distances are rejected before the
    expensive JAX evaluation. Models that use ``dL_dS`` instead of
    free ``dS``, or that have no distance parameters, skip that guard.
    """

    # MultiNest aborts on NaN/Inf; keep a finite floor for bad draws.
    _LN_L_FLOOR = -1.0e300

    # LogLikelihood skips the derived parameters; they are added on load.
    derived_in_cube = False

    def _unphysical_distances(self, cube):
        """Return True if free ``dL``/``dS`` violate ``dS > dL > 0``.

        Parameters
        ----------
        cube : array_like
            Parameter vector in the same order as ``fitter_param_names``.

        Returns
        -------
        bad : bool
            True when both distances are free parameters and the
            ordering / positivity constraint fails. False when either
            name is absent from the cube (skip the check).
        """
        names = self.fitter_param_names

        # Only enforce when both distances are free on this model.
        if "dL" not in names or "dS" not in names:
            return False

        dL = float(cube[names.index("dL")])
        dS = float(cube[names.index("dS")])

        return not (dS > dL > 0.0)

    def LogLikelihood(self, cube, ndim=None, n_params=None):
        """Evaluate JAX lnL for PyMultiNest.

        Parameters
        ----------
        cube : array_like
            Current parameter vector (unit-cube transformed).
        ndim, n_params : int or None
            Unused PyMultiNest signature arguments.

        Returns
        -------
        lnL : float
            Joint photometry + astrometry log-likelihood (always finite).
        """
        # Reject unphysical dL/dS before the expensive JAX call.
        # Programming errors (KeyError, missing likelihood, etc.) must
        # propagate; only non-finite numerical lnL is floored below.
        if self._unphysical_distances(cube):
            return self._LN_L_FLOOR

        lnL = float(self.evaluate_loglik_jax(cube))

        if not np.isfinite(lnL):
            return self._LN_L_FLOOR

        return lnL


class MicrolensSolverWeighted(MicrolensSolver):
    """
    Soliver where the likelihood function has each data
    set weigthed equally (i.e. not the natural weighting by
    the number of points; but rather each contributes
    1/n_k where n is the number of data points and k is the data set. 
    """
    def __init__(self, data, model_class,
                 custom_additional_param_names=None,
                 add_error_on_photometry=False,
                 multiply_error_on_photometry=False,
                 use_phot_optional_params=True,
                 use_ast_optional_params=True,
                 wrapped_params=None,
                 importance_nested_sampling=False,
                 multimodal=True, const_efficiency_mode=False,
                 n_live_points=300,
                 evidence_tolerance=0.5, sampling_efficiency=0.8,
                 n_iter_before_update=100, null_log_evidence=-1e90,
                 max_modes=100, mode_tolerance=-1e90,
                 outputfiles_basename="chains/1-", seed=-1, verbose=False,
                 resume=False, context=0, write_output=True, log_zero=-1e100,
                 max_iter=0, init_MPI=False, dump_callback=None,
                 weights='phot_ast_equal'):
        """
        See documentation for PSPL_Solver. The only additional input parameter
        is weights which can be
        
            * 'phot_ast_equal'
            * 'all_equal'
            * list - length of number of photom + astrom data sets
            * array - length of number of photom + astrom data sets

        """
        
        super().__init__(data, model_class,
                 custom_additional_param_names=custom_additional_param_names,
                 add_error_on_photometry=add_error_on_photometry,
                 multiply_error_on_photometry=multiply_error_on_photometry,
                 use_phot_optional_params=use_phot_optional_params,
                 use_ast_optional_params=use_ast_optional_params,
                 wrapped_params=wrapped_params,
                 importance_nested_sampling=importance_nested_sampling,
                 multimodal=multimodal,
                 const_efficiency_mode=const_efficiency_mode,
                 n_live_points=n_live_points,
                 evidence_tolerance=evidence_tolerance,
                 sampling_efficiency=sampling_efficiency,
                 n_iter_before_update=n_iter_before_update,
                 null_log_evidence=null_log_evidence,
                 max_modes=max_modes,
                 mode_tolerance=mode_tolerance,
                 outputfiles_basename=outputfiles_basename,
                 seed=seed,
                 verbose=verbose,
                 resume=resume,
                 context=context,
                 write_output=write_output,
                 log_zero=log_zero,
                 max_iter=max_iter,
                 init_MPI=init_MPI,
                 dump_callback=dump_callback)

        self.weights = self.calc_weights(weights)

        print(self.weights)
        
        return
    
    def calc_weights(self, weights):
        """
        order of weight_arr is 
        `[phot_1, phot_2, ... phot_n, ast_1, ast_2, ... ast_n]`
        """
        weights_arr = np.ones(self.n_phot_sets + self.n_ast_sets)

        #####
        # No weights
        #####
        if weights is None:
            return weights_arr
        
        # Calculate the number of photometry and astrometry data points
        n_ast_data = 0
        for nn in range(self.n_ast_sets):
            n_ast_data += 2 * len(self.data['t_ast' + str(nn + 1)])
        n_phot_data = 0
        for i in range(self.n_phot_sets):
            n_phot_data += len(self.data['t_phot' + str(i + 1)])

        n_data = n_ast_data + n_phot_data
        n_sets = self.n_phot_sets + self.n_ast_sets
        

        #####
        # All the photometry is weighted equally to the astrometry.
        # The relative weights between the photometric data sets don't change.
        #####
        if weights == 'phot_ast_equal':
            denom = n_ast_data * self.n_phot_sets + n_phot_data * self.n_ast_sets
            
            # Photometry weights
            for i in range(self.n_phot_sets):
                weights_arr[i] = n_sets * n_ast_data / denom

            # Astrometry weights
            for i in range(self.n_ast_sets):
                weights_arr[self.n_phot_sets + i] = n_sets * n_phot_data / denom
            
            return weights_arr
        
        #####
        # Each data set is given equal weights, regardless of photometry
        # or astrometry.
        #####
        if weights == 'all_equal':
            weights_sum = 0.0
            
            # Photometry weights
            for i in range(self.n_phot_sets):
                n_i = len(self.data['t_phot' + str(i + 1)])
                weights_arr[i] = (1.0 / n_i)
                weights_sum += (1.0 / n_i)
                
            # Astrometry weight
            for i in range(self.n_ast_sets):
                n_i = 2*len(self.data['t_ast' + str(i + 1)])
                weights_arr[self.n_phot_sets + i] = (1.0 / n_i)
                weights_sum += (1.0 / n_i)

            return weights_arr * n_sets / weights_sum

        #####
        # Custom weights.
        #####
        else:
            # Check weight array is right length, all positive numbers.
            if not isinstance(weights, np.ndarray):
                raise Exception('weight needs to be a numpy array.')
            if len(weights_arr) != len(weights):
                raise Exception('weight array needs to be the same length as the number of data sets.')
            if len(np.where(weights < 0)[0]) > 0:
                raise Exception('weights must be positive.')

            return weights

            
    def log_likely_astrometry(self, model):
        """Weighted astrometric log-likelihood.

        Each astrometry dataset is scaled by its weight. The filter
        index matches ``MicrolensSolver``: the dataset index when there
        is no photometry, and ``map_phot_idx_to_ast_idx`` when there is.
        That index selects the filter's source flux fraction.

        Parameters
        ----------
        model : PSPL
            Microlensing model. Uses ``astrometryFlag``.

        Returns
        -------
        lnL_ast : float
            Sum of the weighted astrometric log-likelihoods.
        """
        if model.astrometryFlag:
            lnL_ast = 0.0

            for i in range(self.n_ast_sets):
                t_ast = self.data['t_ast' + str(i + 1)]
                xpos = self.data['xpos' + str(i + 1)]
                ypos = self.data.get('ypos' + str(i + 1))
                xpos_err = self.data['xpos_err' + str(i + 1)]
                ypos_err = self.data.get('ypos_err' + str(i + 1))
                scan_angle = self.data.get('scan_angle' + str(i + 1))

                weight = self.weights[self.n_phot_sets + i]

                # Unified filter index, including astrometry-only slots.
                if len(self.map_phot_idx_to_ast_idx) == 0:
                    filt_idx = i
                else:
                    filt_idx = self.map_phot_idx_to_ast_idx[i]

                lnL_ast_unwgt = model.log_likely_astrometry(
                    t_ast, xpos, ypos, xpos_err, ypos_err, filt_idx=filt_idx,
                    scan_angle = scan_angle
                )
                lnL_ast_i = lnL_ast_unwgt * weight
                lnL_ast += lnL_ast_i

                if self.verbose:
                    print(
                        f'lnL_ast: i = {i} '
                        f'L_unwgt = {lnL_ast_unwgt:15.1f}, '
                        f'L_wgt = {lnL_ast_i:15.1f}, '
                        f'weights = {weight:.1e}'
                    )
        else:
            lnL_ast = 0

        return lnL_ast


    def log_likely_photometry(self, model, params):
        """Photometric log-likelihood summed over the photometric data sets.

        Parameters
        ----------
        model : object
            Model built from ``params``.
        params : dict
            Fitted parameters from ``to_param_dict`` (for the error terms).

        Returns
        -------
        lnL_phot : float
            Photometric log-likelihood, 0 for a model without photometry.
        """
        if model.photometryFlag:
            lnL_phot = 0.0

            for i in range(self.n_phot_sets):
                t_phot = self.data['t_phot' + str(i + 1)]
                mag = self.data['mag' + str(i + 1)]
                
                # additive or multiplicative error
                mag_err = self.get_modified_mag_err(params, i)
                
                weight = self.weights[i]
                lnL_phot_unwgt = model.log_likely_photometry(t_phot, mag, mag_err, i)
                lnL_phot_i = lnL_phot_unwgt * weight
                lnL_phot += lnL_phot_i

                if self.verbose:
                    print(f'lnL_phot: i = {i} L_unwgt = {lnL_phot_unwgt:15.1f}, L_wgt = {lnL_phot_i:15.1f}, weight = {weight:.1e}')
                

        else:
            lnL_phot = 0

        return lnL_phot


class MicrolensSolverHobsonWeighted(MicrolensSolver):
    def log_likely(self, cube, verbose=False, model=None):
        """
        Compute a log-likelihood where there is a hyperparameter,
        alpha_k, that controls the weighting between each data k set. 
        This algorithm is described in Hobson et al. 2002.
       
        Specifically, we are implementing Eq. 35.

        Parameters
        ----------
        cube : dict, astropy.table.Row, or sequence
            Fitted parameters; see ``to_param_dict``.
        verbose : bool, optional
            Print each parameter and lnL term.
        model : object, optional
            Model already built from ``cube``. Built here when None.
        """
        # Fetch the model for these parameters.
        params = self.to_param_dict(cube)
        if model is None:
            model = self.get_model(params)

        # We are implementing the Hobson weighting scheme such that we
        # explore and then marginalize over the hyperparameter, alpha_k (ak),
        # where we have the kth data set, Dk.
        # see Hobson et al. 2002 for details.

        lnL = 0.0
        
        ##########
        # Photometry
        ##########
        if model.photometryFlag:
            for i in range(self.n_phot_sets):
                t_phot = self.data['t_phot' + str(i + 1)]
                mag = self.data['mag' + str(i + 1)]
                
                # additive or multiplicative error
                mag_err = self.get_modified_mag_err(params, i)

                nk = len(mag)
                nk21 = (nk / 2.0) + 1.0

                chi2_m = model.get_chi2_photometry(t_phot, mag, mag_err, filt_idx=i)

                lnL_const_standard = model.get_lnL_constant(mag_err)
                lnL_const_hobson = scipy.special.gammaln( nk21 ) + (nk21 * np.log(2))

                # Equation 35 from Hobson
                lnL_phot = lnL_const_standard.sum()
                lnL_phot += -1.0 * nk21 * np.log(chi2_m.sum() + 2)
                lnL_phot += lnL_const_hobson

                lnL += lnL_phot


        ##########
        # Astrometry
        ##########
        if model.astrometryFlag:
            for i in range(self.n_ast_sets):
                # If no photometry
                if len(self.map_phot_idx_to_ast_idx) == 0:
                    filt_idx = i
                else:
                    filt_idx = self.map_phot_idx_to_ast_idx[i]

                t_ast = self.data['t_ast' + str(i+1)]
                x_obs = self.data['xpos' + str(i+1)]
                y_obs = self.data.get('ypos' + str(i+1))
                x_err_obs = self.data['xpos_err' + str(i+1)]
                y_err_obs = self.data.get('ypos_err' + str(i+1))
                scan_angle = self.data.get('scan_angle' + str(i+1))
                
                chi2_xy = model.get_chi2_astrometry(t_ast, x_obs, y_obs, x_err_obs, y_err_obs,
                                    filt_idx=filt_idx, scan_angle=scan_angle)

                nk = len(x_obs)
                lnL_const_standard = model.get_lnL_constant(x_err_obs)
                if y_obs is not None:
                    nk += len(y_obs)
                    lnL_const_standard += model.get_lnL_constant(y_err_obs)
                nk21 = (nk / 2.0) + 1.0
                lnL_const_hobson = scipy.special.gammaln( nk21 ) + (nk21 * np.log(2))
                
                # Equation 35 from Hobson
                lnL_ast = lnL_const_standard.sum()
                lnL_ast += -1.0 * nk21 * np.log(chi2_xy.sum() + 2)#, where=chi2_xy.sum()>0)
                lnL_ast += lnL_const_hobson
                
                lnL += lnL_ast


        # Reporting
        if verbose:
            # self.plot_model_and_data(model)
            # pdb.set_trace()
            
            self.print_param_values(params, model, lnL_phot=lnL_phot,
                                    lnL_ast=lnL_ast, lnL=lnL)

        return lnL

    def hobson_weight_log_likely(self, ln_prob_dk_giv_ak_1):
        """
        Implement a data-set-specific weighting scheme by using
        a hyperparameter, alpha_k, for the kth data set as 
        described in Hobson et al. 2002.

        Specifically, we are implementing Eq. 16 and 23-27, with the
        prior described in Eq. 21.
 
        We are not using the simplifications in Section 5 for now.
        """
        # Get back to prob not ln(prob):
        prob_dk_giv_ak_1 = np.exp(ln_prob_dk_giv_ak_1)
        
        # Sample alpha_k hyperparameter
        alpha_k_prior = scipy.stats.expon()

        # print('Hobson: ', ln_prob_dk_giv_ak_1)

        def integrand(ak, prob_dk_giv_ak_1, ln_prob_dk_giv_ak_1, ii):
            # Prior probability for this ak
            prob_ak = alpha_k_prior.pdf(ak)
            ln_prob_ak = np.log(prob_ak)

            # Normalization (over all data) for this ak
            z_k_ak = np.sum(np.exp(ak * ln_prob_dk_giv_ak_1))
            ln_z_k_ak = np.log(z_k_ak)

            # Pull out just this single data point.
            ln_prob_di_ak_1 = ln_prob_dk_giv_ak_1[ii]

            ln_prob_d_ak = (ak * ln_prob_di_ak_1) + ln_prob_ak - ln_z_k_ak
            # print(f'ak = {ak:.4f}  ln_z_k_ak = {ln_z_k_ak} z_k_ak = {z_k_ak}  ln_prob_d_ak={ln_prob_d_ak}')

            prob_d_ak = np.exp(ln_prob_d_ak)

            return prob_d_ak

        prob_dk = np.zeros(len(prob_dk_giv_ak_1), dtype=float)
        # for ii in range(len(prob_d_each)):
        for ii in range(2):
            # pdb.set_trace()
            prob_dk[ii] = scipy.integrate.quad(integrand, 0, np.inf,
                                                   args=(prob_dk_giv_ak_1, ln_prob_dk_giv_ak_1, ii))[0]

        # print(f'  prob_dk = {prob_dk}')
        lnL_dk = np.log(prob_dk)

        return lnL_dk

    def get_hobson_effective_weights(self, cube):
        """
        Return the effective weights, alpha_k, for each
        data set. Photometry first, then astrometry.
        """
        eff_weights = np.empty(0, dtype=float)
        
        # Fetch the model for these parameters.
        params = self.to_param_dict(cube)
        model = self.get_model(params)

        # We are implementing the Hobson weighting scheme such that we
        # explore and then marginalize over the hyperparameter, alpha_k (ak),
        # where we have the kth data set, Dk.
        # see Hobson et al. 2002 for details.

        ##########
        # Photometry
        ##########
        if model.photometryFlag:
            for i in range(self.n_phot_sets):
                t_phot = self.data['t_phot' + str(i + 1)]
                mag = self.data['mag' + str(i + 1)]
                
                # additive or multiplicative error
                mag_err = self.get_modified_mag_err(params, i)

                nk = len(mag)

                chi2_m = model.get_chi2_photometry(t_phot, mag, mag_err, filt_idx=i)

                ak_eff = nk / chi2_m.sum()

                eff_weights = np.append(eff_weights, ak_eff)

        ##########
        # Astrometry
        ##########
        if model.astrometryFlag:
            for i in range(self.n_ast_sets):
                # If no photometry
                if len(self.map_phot_idx_to_ast_idx) == 0:
                    filt_idx = i
                else:
                    filt_idx = self.map_phot_idx_to_ast_idx[i]

                t_ast = self.data['t_ast' + str(i+1)]
                x_obs = self.data['xpos' + str(i+1)]
                y_obs = self.data.get('ypos' + str(i+1))
                x_err_obs = self.data['xpos_err' + str(i+1)]
                y_err_obs = self.data.get('ypos_err' + str(i+1))
                scan_angle = self.data.get('scan_angle' + str(i+1))

                nk = len(x_obs)
                if y_obs is not None:
                    nk += len(y_obs)
                    
                chi2_xy = model.get_chi2_astrometry(t_ast, x_obs, y_obs, x_err_obs, y_err_obs,
                                    filt_idx=filt_idx, scan_angle=scan_angle)
                                    
                ak_eff = nk / chi2_xy.sum()

                eff_weights = np.append(eff_weights, ak_eff)

        return eff_weights
        

#########################
### PyMC Solver       ###
#########################
import pymc as pm
import pytensor.tensor as pt
from pytensor.gradient import DisconnectedType
from pytensor.graph.op import Op
from pytensor.graph.basic import Apply
from pytensor.link.jax.ops import JAXOp
from pytensor.tensor.type import TensorType

def _prior_period(prior):
    """Infer period for wrapped angle parameters from prior support."""
    dist_name = prior.dist.name
    if dist_name == 'uniform':
        loc = prior.kwds.get('loc', 0.0)
        scale = prior.kwds.get('scale', 1.0)
        return scale, loc
    return 360.0, 0.0


def _apply_wrapped_transform(rv, prior, name):
    """Map a prior RV onto a periodic domain for angle parameters."""
    period, origin = _prior_period(prior)
    if period <= 0:
        return rv
    return pm.Deterministic(
        name,
        pm.math.mod(rv - origin, period) + origin,
    )


def scipy_to_pymc(prior, name, wrapped=False):
    """Convert a scipy.stats frozen distribution to a PyMC random variable."""
    dist_name = prior.dist.name

    if dist_name == 'uniform':
        loc = prior.kwds.get('loc', 0.0)
        scale = prior.kwds.get('scale', 1.0)
        rv = pm.Uniform(name, lower=loc, upper=loc + scale)

    elif dist_name == 'norm':
        loc = prior.kwds['loc']
        scale = prior.kwds['scale']
        rv = pm.Normal(name, mu=loc, sigma=scale)

    elif dist_name == 'lognorm':
        sigma = prior.kwds['s']
        mu = np.log(prior.kwds['scale'])
        rv = pm.LogNormal(name, mu=mu, sigma=sigma)

    elif dist_name == 'truncnorm':
        a, b = prior.args
        loc = prior.kwds['loc']
        scale = prior.kwds['scale']
        rv = pm.TruncatedNormal(
            name,
            mu=loc,
            sigma=scale,
            lower=loc + a * scale,
            upper=loc + b * scale,
        )

    elif dist_name == 'invgamma':
        alpha = prior.args[0]
        beta = prior.kwds['scale']
        rv = pm.InverseGamma(name, alpha=alpha, beta=beta)

    else:
        raise TypeError(
            f"Unsupported prior type '{dist_name}' for parameter '{name}'"
        )

    if wrapped:
        rv = _apply_wrapped_transform(rv, prior, name)

    return rv


class LogLikelihoodOp(Op):
    """PyTensor Op wrapping MicrolensSolver.log_likely().

    When ``use_jax_grad=True`` and the model is in
    :data:`bagle.model_jax.JAX_LIKELIHOOD_CLASSES`, evaluation and
    differentiation use a jitted closure. Unsupported configurations raise
    from :func:`build_explicit_jax_loglik_fn`, or use black-box
    ``log_likely`` when ``use_jax_grad=False``.
    """

    __props__ = ('fitter', 'param_names', 'use_jax_grad')

    def __init__(self, fitter, param_names, use_jax_grad=True):
        self.fitter = fitter
        self.param_names = tuple(param_names)
        self.use_jax_grad = bool(use_jax_grad)
        self._jax_loglik = None
        self._jax_ctx = None
        if self.use_jax_grad:
            self._jax_loglik, self._jax_ctx = build_explicit_jax_loglik_fn(
                fitter
            )

        return

    def make_node(self, param_vec):
        param_vec = pt.as_tensor_variable(param_vec)
        outputs = [pt.dscalar()]
        return Apply(self, [param_vec], outputs)

    def perform(self, node, inputs, output_storage):
        param_vec = np.asarray(inputs[0], dtype=np.float64)
        if self._jax_loglik is not None:
            logp = float(self._jax_loglik(param_vec))
        else:
            logp = self.fitter.log_likely(dict(zip(self.param_names, param_vec)))
        output_storage[0][0] = np.array(logp, dtype=np.float64)

        return

    def pullback(self, inputs, outputs, output_gradients):
        if self._jax_loglik is None:
            raise NotImplementedError(
                'No JAX gradient for this likelihood configuration '
                '(no explicit Param-mixin method or blocked parameters). '
                'Use use_jax_grad=False for unsupported models.'
            )
        if isinstance(output_gradients[0].type, DisconnectedType):
            return [DisconnectedType()()]

        n = len(self.param_names)
        input_type = TensorType('float64', shape=(n,))
        output_type = TensorType('float64', shape=())
        jax_loglik = self._jax_loglik

        def vjp_fn(param_vec, cotangent):
            def restricted(param_vec):
                return (jax_loglik(param_vec).astype('float64'),)

            _, vjp = jax.vjp(restricted, param_vec)
            return vjp((cotangent.astype('float64'),))

        vjp_op = JAXOp(
            [input_type, output_type],
            [input_type],
            vjp_fn,
            name='vjp_microlens_loglik',
        )
        return vjp_op(
            inputs[0],
            output_gradients[0],
            return_list=True,
        )


class MicrolensSolverPyMC2(MicrolensSolver):
    def __init__(
        self,
        data,
        model_class,
        custom_additional_param_names=None,
        add_error_on_photometry=False,
        multiply_error_on_photometry=False,
        use_phot_optional_params=True,
        use_ast_optional_params=True,
        wrapped_params=None,
        outputfiles_basename='chains/pymc-',
        verbose=False,
        draws=1000,
        tune=500,
        chains=2,
        cores=1,
        pymc_random_seed=0,
        sampler='metropolis',
        use_jax_grad=True,
        **kwargs,
    ):
        """
        Initialize the MicrolensSolverPyMC object.

        Parameters 
        ----------
        data : dict
            Data dictionary containing the data for the fit.
        model_class : ModelClassABC
            Model class name to use for the fit.
        custom_additional_param_names : list, optional
            Custom additional parameter names to add to the fit.
        add_error_on_photometry : bool, optional
            Add error on photometry.
        multiply_error_on_photometry : bool, optional
            Multiply error on photometry.
        use_phot_optional_params : bool, optional
            Use photometric optional parameters.
        use_ast_optional_params : bool, optional
            Use astrometric optional parameters.
        wrapped_params : list, optional
            Wrapped parameter names.
        outputfiles_basename : str, optional
            Output files basename.
        verbose : bool, optional
            Verbose output.
        draws : int, optional
            Number of draws.
        tune : int, optional
        chains : int, optional
            Number of chains.
        cores : int, optional
            Number of cores.
        pymc_random_seed : int, optional
            PyMC random seed.
        sampler : str, optional
            Sampler to use.
        use_jax_grad : bool, optional
            Use JAX gradients.
        **kwargs : dict, optional
            Additional keyword arguments.

        Returns
        -------
        MicrolensSolverPyMC
            MicrolensSolverPyMC object.
        """
        # This solver uses pyMC for all of the statistical distributions.
        self.stats_pkg = 'pymc'
        
        # Set the data, model, and error modes
        self.data = data
        self.model_class = model_class
        self.add_error_on_photometry = add_error_on_photometry
        self.multiply_error_on_photometry = multiply_error_on_photometry
        self.use_phot_optional_params = use_phot_optional_params
        self.use_ast_optional_params = use_ast_optional_params

        # Check the data
        self.check_data()

        # list of all possible multi-filt, multi-phot, multi-ast parameters that anyone
        # could ever possibly use.
        self.multi_filt_params = multi_filt_params

        self.gp_params = ['gp_log_sigma', 'gp_log_rho', 'gp_log_S0', 'gp_log_omega0', 'gp_rho',
                          'gp_log_omega0_S0', 'gp_log_omega04_S0', 'gp_log_omega0', 'gp_log_jit_sigma']

        # Set up parameterization of the model
        self.remove_digits = str.maketrans('', '', digits)  # removes nums from strings
        self.custom_additional_param_names = custom_additional_param_names
        self.n_phot_sets = None
        self.n_ast_sets = None
        self.single_gp = single_gp
        self.fitter_param_names = None
        self.fixed_param_names = None
        self.additional_param_names = None
        self.all_param_names = None
        self.n_dims = None
        self.n_params = None
        self.n_clustering_params = None

        # Sets up fitter_param_names, number of phot and astrom datasets, 
        # fixed_param_names, additional_param_names, and all_param_names.
        self.setup_params()

        # Set pyMC stuff
        self.wrapped_params = wrapped_params
        self.outputfiles_basename = outputfiles_basename

        # Setup the default priors
        self.priors = None
        self.make_default_priors()

        # Make the output directory if doesn't exist
        if os.path.dirname(outputfiles_basename) != '':
            os.makedirs(os.path.dirname(outputfiles_basename), exist_ok=True)

        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.cores = cores
        self.pymc_random_seed = pymc_random_seed
        self.sampler = sampler
        self.use_jax_grad = use_jax_grad
        self.idata = None
        self.pymc_model = None
        self._results_table = None
        self._summary_table = None

        with pm.Model() as model:

            # Setup the priors 
            param_vec = pt.stack([self.priors[param_name] for param_name in self.fitter_param_names])

            logp = LogLikelihoodOp(self, self.fitter_param_names, use_jax_grad=self.use_jax_grad)(param_vec)

            pm.Potential('likelihood', logp)

        self.pymc_model = model

        return

    def solve(self):
        """Run PyMC sampling to find optimal parameters and posteriors."""
        # Phot+astrom datasets cannot draw b_sff above 1.
        self._check_b_sff_upper_bound()

        self.write_params_yaml()

        print('*************************************************')
        print(f'*** Using PyMC ({sampler}) for sampling.     ***')
        print('*************************************************')

        self.pymc_model = MicrolensPyMCModel(
            self, use_jax_grad=self.use_jax_grad
        ).build()

        # Set up initialization by sampling from prior.
        initvals = {}
        for name in self.fitter_param_names:
            initvals[name] = float(self.priors[name].ppf(0.5))

        # Generate samples.
        with self.pymc_model:
            #step = pm.Metropolis()
            step = pm.NUTS()

            self.idata = pm.sample(
                draws=self.draws,
                tune=self.tune,
                chains=self.chains,
                cores=self.cores,
                step=step,
                initvals=initvals,
                random_seed=self.pymc_random_seed,
                progressbar=self.verbose,
                return_inferencedata=True,
            )

        self._results_table = None
        self._summary_table = None
        self._write_pymc_results()
        self.load_pymc_results(remake_fits=True)
        self.load_pymc_summary(remake_fits=True)

        return




class MicrolensPyMCModel:
    """Build a PyMC model from a MicrolensSolver configuration.

    Parameters
    ----------
    fitter : MicrolensSolver
        Configured solver with priors and parameter names.
    use_jax_grad : bool, optional
        When ``True``, use :mod:`bagle.kernels.jax_physics` for phot-only models that
        support autodiff.  GP and astrometry fits use the black-box likelihood.
    """

    def __init__(self, fitter, use_jax_grad=True):
        """Store the MicrolensSolver used to build the PyMC model.

        Parameters
        ----------
        fitter : MicrolensSolver
            Solver instance with ``priors`` and ``fitter_param_names``.
        use_jax_grad : bool, optional
            Enable JAX gradients in :class:`LogLikelihoodOp` when supported.
        """
        self.fitter = fitter
        self.use_jax_grad = use_jax_grad
        return None

    def build(self):
        """Construct a PyMC model with priors and likelihood.

        Returns
        -------
        pm.Model
            PyMC model with parameter priors and ``likelihood`` potential.
        """
        fitter = self.fitter
        names = fitter.fitter_param_names

        with pm.Model() as model:
            param_vars = {}
            for i, name in enumerate(names):
                wrapped = False
                if fitter.wrapped_params is not None:
                    wrapped = bool(fitter.wrapped_params[i])
                param_vars[name] = scipy_to_pymc(fitter.priors[name], name, wrapped=wrapped)

            param_vec = pt.stack([param_vars[n] for n in names])
            logp = LogLikelihoodOp(fitter, names, use_jax_grad=self.use_jax_grad)(param_vec)            
            pm.Potential('likelihood', logp)

        return model


class MicrolensSolverPyMC(MicrolensSolver):
    """MicrolensSolver that uses PyMC instead of MultiNest."""

    def __init__(
        self,
        data,
        model_class,
        custom_additional_param_names=None,
        add_error_on_photometry=False,
        multiply_error_on_photometry=False,
        use_phot_optional_params=True,
        use_ast_optional_params=True,
        wrapped_params=None,
        outputfiles_basename='chains/pymc-',
        verbose=False,
        draws=1000,
        tune=500,
        chains=2,
        cores=1,
        pymc_random_seed=0,
        sampler='nuts',
        use_jax_grad=True,
        de_lamb=None,
        de_scaling=0.001,
        de_tune_target='scaling',
        de_tune_interval=100,
        de_tune_drop_fraction=0.9,
        **kwargs,
    ):
        """
        Initialize the MicrolensSolverPyMC object.

        Parameters
        ----------
        data : dict
            Data dictionary containing the data for the fit.
        model_class : ModelClassABC
            Model class name to use for the fit.
        custom_additional_param_names : list, optional
            Custom additional parameter names to add to the fit.
        add_error_on_photometry : bool, optional
            Add error on photometry.
        multiply_error_on_photometry : bool, optional
            Multiply error on photometry.
        use_phot_optional_params : bool, optional
            Use photometric optional parameters.
        use_ast_optional_params : bool, optional
            Use astrometric optional parameters.
        wrapped_params : list, optional
            Wrapped parameter names.
        outputfiles_basename : str, optional
            Output files basename.
        verbose : bool, optional
            Verbose output.
        draws : int, optional
            MCMC draws, or SMC particle count when ``sampler='smc'``.
        tune : int, optional
            MCMC warmup steps (ignored by SMC).
        chains : int, optional
            Number of chains. DEMetropolisZ keeps a shared history
            across chains, so values of about 4 or more mix better.
        cores : int, optional
            Number of cores used by :func:`pymc.sample` / SMC.
        pymc_random_seed : int, optional
            PyMC random seed.
        sampler : {'nuts', 'metropolis', 'smc', 'demetropolisz'}, optional
            Inference backend. ``'smc'`` uses :func:`pymc.sample_smc`.
            ``'demetropolisz'`` (aliases ``'demetropolis_z'`` and
            ``'de_metropolis_z'``) is differential-evolution MCMC with
            a snooker-style history (the Z archive). It does not
            return logZ.
        use_jax_grad : bool, optional
            Use JAX gradients. DEMetropolisZ does not need them.
        de_lamb : float or None, optional
            DE jump scale. ``None`` uses ``2.38 / sqrt(2 * ndim)``.
        de_scaling : float, optional
            Initial scale of the DE noise term. Default 0.001.
        de_tune_target : {'scaling', 'lambda', None}, optional
            Which DE hyperparameter PyMC adapts during ``tune``.
        de_tune_interval : int, optional
            Steps between DE hyperparameter updates. Default 100.
        de_tune_drop_fraction : float, optional
            Fraction of tuning history dropped when tuning ends.
            Default 0.9.
        **kwargs : dict, optional
            Additional keyword arguments.

        Returns
        -------
        MicrolensSolverPyMC
            MicrolensSolverPyMC object.
        """

        super().__init__(
            data,
            model_class,
            custom_additional_param_names=custom_additional_param_names,
            add_error_on_photometry=add_error_on_photometry,
            multiply_error_on_photometry=multiply_error_on_photometry,
            use_phot_optional_params=use_phot_optional_params,
            use_ast_optional_params=use_ast_optional_params,
            wrapped_params=wrapped_params,
            outputfiles_basename=outputfiles_basename,
            verbose=verbose,
            dump_callback=None,
            **kwargs,
        )

        # Validate sampler choice up front.
        sampler = str(sampler).lower()
        if sampler in ('demetropolis_z', 'de_metropolis_z'):
            sampler = 'demetropolisz'
        if sampler not in ('nuts', 'metropolis', 'smc', 'demetropolisz'):
            raise ValueError(
                "sampler must be 'nuts', 'metropolis', 'smc', or "
                f"'demetropolisz', got {sampler!r}"
            )
        if de_tune_target not in (None, 'scaling', 'lambda'):
            raise ValueError(
                "de_tune_target must be 'scaling', 'lambda', or None, "
                f"got {de_tune_target!r}"
            )

        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.cores = cores
        self.pymc_random_seed = pymc_random_seed
        self.sampler = sampler
        self.use_jax_grad = use_jax_grad
        self.de_lamb = None if de_lamb is None else float(de_lamb)
        self.de_scaling = float(de_scaling)
        self.de_tune_target = de_tune_target
        self.de_tune_interval = int(de_tune_interval)
        self.de_tune_drop_fraction = float(de_tune_drop_fraction)
        self.idata = None
        self.pymc_model = None
        self._logZ = np.nan
        self._results_table = None
        self._summary_table = None
        return None

    def _demetropolis_initvals(self):
        """Scatter one start per chain inside the prior.

        Returns
        -------
        initvals : list of dict
            Length ``chains``. Each dict maps parameter names to floats.

        Notes
        -----
        DEMetropolisZ proposes jumps from the difference of past states.
        Starting every chain at the prior median leaves that archive
        with no diversity until noise accumulates.
        """
        rng = np.random.default_rng(int(self.pymc_random_seed))
        initvals = []

        for _chain in range(int(self.chains)):
            point = {}
            for name in self.fitter_param_names:
                # Stay off the prior boundary (ppf(0) / ppf(1)).
                quantile = float(rng.uniform(0.1, 0.9))
                point[name] = float(self.priors[name].ppf(quantile))
            initvals.append(point)

        return initvals

    def solve(self):
        """Run PyMC sampling to find optimal parameters and posteriors.

        Returns
        -------
        None
        """
        # Phot+astrom datasets cannot draw b_sff above 1.
        self._check_b_sff_upper_bound()

        self.write_params_yaml()

        print('*************************************************')
        print(f'*** Using PyMC ({self.sampler}) for sampling.     ***')
        print('*************************************************')

        self.pymc_model = MicrolensPyMCModel(
            self, use_jax_grad=self.use_jax_grad
        ).build()

        # Prior-median start for NUTS / Metropolis. SMC draws from
        # the prior. DE-Z gets one scattered start per chain.
        initvals = {}
        for name in self.fitter_param_names:
            initvals[name] = float(self.priors[name].ppf(0.5))

        with self.pymc_model:
            if self.sampler == 'smc':
                # Sequential Monte Carlo (IMH kernel); draws = particles.
                self.idata = pm.sample_smc(
                    draws=self.draws,
                    chains=self.chains,
                    cores=self.cores,
                    random_seed=self.pymc_random_seed,
                    progressbar=self.verbose,
                    return_inferencedata=True,
                )
                self._logZ = self._logZ_from_pymc_smc(self.idata)
            elif self.sampler == 'demetropolisz':
                # Differential evolution with a shared Z history.
                # No evidence estimate.
                step = pm.DEMetropolisZ(
                    lamb=self.de_lamb,
                    scaling=self.de_scaling,
                    tune=self.de_tune_target,
                    tune_interval=self.de_tune_interval,
                    tune_drop_fraction=self.de_tune_drop_fraction,
                )
                self.idata = pm.sample(
                    draws=self.draws,
                    tune=self.tune,
                    chains=self.chains,
                    cores=self.cores,
                    step=step,
                    initvals=self._demetropolis_initvals(),
                    random_seed=self.pymc_random_seed,
                    progressbar=self.verbose,
                    return_inferencedata=True,
                )
                self._logZ = np.nan
            else:
                # Gradient NUTS or random-walk Metropolis.
                if self.sampler == 'metropolis':
                    step = pm.Metropolis()
                else:
                    step = pm.NUTS()

                self.idata = pm.sample(
                    draws=self.draws,
                    tune=self.tune,
                    chains=self.chains,
                    cores=self.cores,
                    step=step,
                    initvals=initvals,
                    random_seed=self.pymc_random_seed,
                    progressbar=self.verbose,
                    return_inferencedata=True,
                )
                self._logZ = np.nan

        self._results_table = None
        self._summary_table = None
        self._write_pymc_results()
        self.load_pymc_results(remake_fits=True)
        self.load_pymc_summary(remake_fits=True)

        return None

    @staticmethod
    def _logZ_from_pymc_smc(idata):
        """Extract SMC log marginal likelihood from InferenceData/DataTree.

        Parameters
        ----------
        idata : arviz.InferenceData or xarray.DataTree
            Result of :func:`pymc.sample_smc`.

        Returns
        -------
        float
            Log evidence from finite ``log_marginal_likelihood`` entries
            (PyMC may pad intermediate stages with NaN), or ``nan``.
        """
        try:
            stats = idata.sample_stats
            if 'log_marginal_likelihood' not in stats:
                return np.nan
            vals = np.asarray(
                stats['log_marginal_likelihood'], dtype=float
            ).reshape(-1)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                return np.nan
            # Final tempered stage holds the cumulative log evidence.
            return float(finite[-1])
        except Exception:
            return np.nan

    def _samples_from_idata(self):
        stacked = []
        for name in self.fitter_param_names:
            stacked.append(self.idata.posterior[name].values.reshape(-1))
        return np.column_stack(stacked)

    def _build_results_table(self):
        if self.idata is None:
            raise RuntimeError('No PyMC results. Run solve() first.')

        samples = self._samples_from_idata()

        # One batched call. Falls back to log_likely if JAX is unavailable.
        loglikes = np.asarray(
            self.evaluate_loglik_jax(samples), dtype=float
        )
        return _build_posterior_table(self, samples, loglikes)

    def _write_pymc_results(self):
        _write_multinest_files(self, self._build_results_table())
        return None

    def load_pymc_results(self, remake_fits=False):
        if not remake_fits and self._results_table is not None:
            return self._results_table
        if self.idata is not None:
            self._results_table = self._build_results_table()
            return self._results_table

        outroot = self.outputfiles_basename
        if os.path.exists(outroot + '.fits'):
            self._results_table = Table.read(outroot + '.fits')
            self._results_table = self.adapt_legacy_filter_columns(
                self._results_table
            )
            return self._results_table

        raise RuntimeError('No PyMC results found.')

    def load_pymc_summary(self, remake_fits=False):
        if not remake_fits and self._summary_table is not None:
            return self._summary_table

        tab = self.load_pymc_results(remake_fits=remake_fits)
        logZ = float(getattr(self, '_logZ', np.nan))
        row = {'logZ': logZ, 'maxlogL': float(np.max(tab['logLike']))}

        best_idx = int(np.argmax(tab['logLike']))
        for name in self.all_param_names:
            vals = tab[name]
            row['Mean_' + name] = float(np.mean(vals))
            row['StDev_' + name] = float(np.std(vals))
            row['MaxLike_' + name] = float(vals[best_idx])
            row['MAP_' + name] = float(vals[best_idx])

        self._summary_table = Table([row])
        return self._summary_table

    def load_mnest_results(self, remake_fits=False):
        return self.load_pymc_results(remake_fits=remake_fits)

    def load_mnest_summary(self, remake_fits=False):
        return self.load_pymc_summary(remake_fits=remake_fits)


#########################
### NumPyro Solver    ###
#########################

def _is_scipy_frozen_prior(prior):
    """Return True if ``prior`` is a scipy frozen distribution."""
    # Frozen dists expose both the underlying family and ppf().
    return hasattr(prior, 'dist') and hasattr(prior, 'ppf')


def _is_numpyro_dist(prior):
    """Return True if ``prior`` is a NumPyro distribution object."""
    try:
        import numpyro.distributions as dist
    except ImportError:
        return False

    return isinstance(prior, dist.Distribution)


def _prior_period_any(prior):
    """Infer period and origin for wrapped angle parameters.

    Parameters
    ----------
    prior : scipy frozen dist or numpyro Distribution
        Prior used to infer the wrap interval.

    Returns
    -------
    period, origin : float
        Wrap period and origin.
    """
    # SciPy path reuses the PyMC helper.
    if _is_scipy_frozen_prior(prior):
        return _prior_period(prior)

    # NumPyro Uniform: wrap over [low, high).
    if _is_numpyro_dist(prior):
        import numpyro.distributions as dist
        if isinstance(prior, dist.Uniform):
            low = float(prior.low)
            high = float(prior.high)
            return high - low, low

    # Default: degrees on [0, 360).
    return 360.0, 0.0


def _systematic_resample(weights, seed):
    """Systematic resampling indices for SMC particles.

    Parameters
    ----------
    weights : array_like, shape (N,)
        Normalized particle weights (sum to 1).
    seed : int
        RNG seed for the uniform offset.

    Returns
    -------
    indices : ndarray, dtype=int, shape (N,)
        Parent indices into the particle array.
    """
    weights = np.asarray(weights, dtype=float)
    n = weights.size
    rng = np.random.default_rng(int(seed) % (2**31 - 1))
    positions = (np.arange(n) + rng.random()) / n
    cumsum = np.cumsum(weights)
    return np.searchsorted(cumsum, positions)


def scipy_to_numpyro_dist(prior):
    """Convert a scipy frozen distribution to a NumPyro distribution.

    Parameters
    ----------
    prior : scipy.stats frozen distribution
        Prior to convert.

    Returns
    -------
    dist : numpyro.distributions.Distribution
        Matching NumPyro distribution (unnamed).
    """
    import numpyro.distributions as dist

    # Family name from the scipy frozen dist.
    dist_name = prior.dist.name

    if dist_name == 'uniform':
        # scipy: loc=lower, scale=width.
        loc = prior.kwds.get('loc', 0.0)
        scale = prior.kwds.get('scale', 1.0)
        return dist.Uniform(float(loc), float(loc + scale))

    if dist_name == 'norm':
        return dist.Normal(float(prior.kwds['loc']), float(prior.kwds['scale']))

    if dist_name == 'lognorm':
        # scipy lognorm(s, scale=exp(mu)) <-> NumPyro LogNormal(mu, s).
        sigma = float(prior.kwds['s'])
        mu = float(np.log(prior.kwds['scale']))
        return dist.LogNormal(mu, sigma)

    if dist_name == 'truncnorm':
        # scipy a,b are in units of sigma; NumPyro wants absolute bounds.
        a, b = prior.args
        loc = float(prior.kwds['loc'])
        scale = float(prior.kwds['scale'])
        return dist.TruncatedNormal(
            loc, scale, low=loc + a * scale, high=loc + b * scale
        )

    if dist_name == 'invgamma':
        # scipy scale <-> NumPyro rate for InverseGamma.
        alpha = float(prior.args[0])
        beta = float(prior.kwds['scale'])
        return dist.InverseGamma(alpha, rate=beta)

    raise TypeError(
        f"Unsupported prior type '{dist_name}' for NumPyro conversion"
    )


def _numpyro_prior_init_value(prior):
    """Return a scalar init value near the prior center.

    Parameters
    ----------
    prior : scipy frozen dist or numpyro Distribution
        Prior object.

    Returns
    -------
    value : float
        Initialization value.
    """
    # SciPy: median via inverse CDF.
    if _is_scipy_frozen_prior(prior):
        return float(prior.ppf(0.5))

    if _is_numpyro_dist(prior):
        # Prefer analytic mean; fall back to median via icdf.
        try:
            mean = prior.mean
            mean_np = np.asarray(mean)
            if np.all(np.isfinite(mean_np)):
                return float(mean_np)
        except Exception:
            pass
        return float(np.asarray(prior.icdf(0.5)))

    raise TypeError(f'Unsupported prior type for init: {type(prior)!r}')


def _sample_numpyro_prior(prior, name, wrapped=False):
    """Sample one parameter site from a SciPy or NumPyro prior.

    Parameters
    ----------
    prior : scipy frozen dist or numpyro Distribution
        Prior for this parameter.
    name : str
        Sample / deterministic site name.
    wrapped : bool, optional
        If True, wrap onto the prior period via a deterministic.

    Returns
    -------
    value : jax.Array
        Sampled (optionally wrapped) parameter value.
    """
    import numpyro

    # Accept native NumPyro dists or convert scipy frozen priors.
    if _is_numpyro_dist(prior):
        base_dist = prior
    elif _is_scipy_frozen_prior(prior):
        base_dist = scipy_to_numpyro_dist(prior)
    else:
        raise TypeError(
            f'Prior for {name!r} must be scipy frozen or NumPyro dist, '
            f'got {type(prior)!r}'
        )

    # Non-periodic: sample under the physical parameter name.
    if not wrapped:
        return numpyro.sample(name, base_dist)

    # Periodic: sample an unconstrained site, then fold onto [origin, origin+P).
    period, origin = _prior_period_any(prior)
    raw = numpyro.sample(f'{name}__raw', base_dist)
    if period <= 0:
        return numpyro.deterministic(name, raw)

    return numpyro.deterministic(
        name, jnp.mod(raw - origin, period) + origin
    )


class MicrolensNumPyroModel:
    """Build a NumPyro model from a MicrolensSolver configuration.

    Priors are sampled from SciPy or NumPyro distributions. The likelihood
    is the differentiable JAX χ² log-likelihood (equivalent to iid
    ``Normal(pred, err)`` observations for non-GP models).

    Parameters
    ----------
    fitter : MicrolensSolver
        Configured solver with priors and parameter names.
    temperature : float, optional
        Likelihood tempering factor ``β`` for SMC (``β=1`` is posterior).
    """

    def __init__(self, fitter, temperature=1.0):
        """Store the solver used to build the NumPyro model.

        Parameters
        ----------
        fitter : MicrolensSolver
            Solver instance with ``priors`` and ``fitter_param_names``.
        temperature : float, optional
            Scale applied to the χ² log-likelihood factor.
        """
        self.fitter = fitter
        self.temperature = float(temperature)

        # Build the jitted Param-mixin χ² lnL once for NUTS / factor use.
        lnL, _ctx = build_explicit_jax_loglik_fn(fitter)
        if lnL is None:
            raise RuntimeError(
                'MicrolensSolverNumPyro requires a differentiable JAX '
                'likelihood (explicit Param-mixin jax_log_likely_* methods). '
                'Unsupported configurations include add_err/mult_err or '
                'models missing JAX likelihood methods.'
            )
        self._lnL = lnL
        return None

    def model(self):
        """NumPyro model: priors + tempered factor likelihood.

        Returns
        -------
        None
            Side-effecting NumPyro primitive calls.
        """
        import numpyro

        fitter = self.fitter
        names = fitter.fitter_param_names
        values = []

        # Sample each fit parameter (optionally wrapped) from its prior.
        for i, name in enumerate(names):
            wrapped = False
            if fitter.wrapped_params is not None:
                wrapped = bool(fitter.wrapped_params[i])
            values.append(
                _sample_numpyro_prior(
                    fitter.priors[name], name, wrapped=wrapped
                )
            )

        # Stack into the vector expected by build_explicit_jax_loglik_fn.
        param_vec = jnp.stack(values)

        # Tempered χ² lnL (β=1 recovers the usual posterior factor).
        numpyro.factor(
            'likelihood', self.temperature * self._lnL(param_vec)
        )
        return None


class MicrolensSolverNumPyro(MicrolensSolver):
    """MicrolensSolver using NumPyro NUTS, SA, SMC, jaxns, or replica exchange."""

    def __init__(
        self,
        data,
        model_class,
        custom_additional_param_names=None,
        add_error_on_photometry=False,
        multiply_error_on_photometry=False,
        use_phot_optional_params=True,
        use_ast_optional_params=True,
        wrapped_params=None,
        outputfiles_basename='chains/numpyro-',
        verbose=False,
        sampler='nuts',
        draws=1000,
        tune=500,
        chains=2,
        target_accept=0.9,
        max_tree_depth=10,
        chain_method='sequential',
        random_seed=0,
        n_live_points=500,
        max_samples=200_000,
        dlogz=None,
        posterior_samples=None,
        use_jax_grad=True,
        gradient_guided=True,
        n_temperatures=15,
        n_leapfrog=6,
        smc_rejuvenate_steps=1,
        **kwargs,
    ):
        """
        Initialize the MicrolensSolverNumPyro object.

        Parameters
        ----------
        data : dict
            Data dictionary containing the data for the fit.
        model_class : type
            Model class to use for the fit.
        custom_additional_param_names : list, optional
            Custom additional parameter names to add to the fit.
        add_error_on_photometry : bool, optional
            Add error on photometry.
        multiply_error_on_photometry : bool, optional
            Multiply error on photometry.
        use_phot_optional_params : bool, optional
            Use photometric optional parameters.
        use_ast_optional_params : bool, optional
            Use astrometric optional parameters.
        wrapped_params : list, optional
            Wrapped parameter flags.
        outputfiles_basename : str, optional
            Output files basename.
        verbose : bool, optional
            Verbose output / progress bars.
        sampler : {'nuts', 'sa', 'jaxns', 'smc_nuts', 'replica_exchange'}, optional
            Inference backend. ``'smc_nuts'`` runs tempered sequential
            Monte Carlo with NUTS rejuvenation at each temperature.
            ``'replica_exchange'`` (alias ``'parallel_tempering'``) runs
            HMC on a temperature ladder with non-reversible even/odd
            swaps (DEO). Hot chains cross modes; the cold chain
            (``β=1``) is the posterior. logZ is the thermodynamic
            integral of ``<lnL>_β``.
        draws : int, optional
            NUTS posterior draws (also default jaxns resample count).
        tune : int, optional
            NUTS warmup steps (also SMC-NUTS rejuvenation warmup).
        chains : int, optional
            Number of NUTS chains. Replica exchange uses this as the
            number of independent temperature ladders.
        target_accept : float, optional
            NUTS target acceptance probability.
        max_tree_depth : int, optional
            NUTS maximum tree depth.
        chain_method : str, optional
            NumPyro MCMC chain method.
        random_seed : int, optional
            PRNG seed.
        n_live_points : int, optional
            JAXNS live points, or SMC-NUTS particle count. JAXNS runs in
            parameter-estimation mode, which splits the live points into
            ``n_live_points / (n_params + 1)`` independent points; the count
            is raised (with a warning) to keep at least
            ``_JAXNS_MIN_INDEPENDENT_LIVE`` of them.
        max_samples : int, optional
            JAXNS maximum nested samples.
        dlogz : float, optional
            JAXNS evidence termination threshold.
        posterior_samples : int, optional
            Equal-weight resample count after JAXNS.
        use_jax_grad : bool, optional
            Must be True; both backends require JAX autodiff.
        gradient_guided : bool, optional
            Enable jaxns gradient-guided nested sampling (passed through
            NumPyro nested-sampling constructor kwargs).
        n_temperatures : int, optional
            Number of SMC tempering levels, or replica-exchange rungs,
            including ``β=0`` and ``β=1``.
        n_leapfrog : int, optional
            Leapfrog steps in each replica-exchange HMC proposal.
            Default 6. Per-rung step sizes adapt during ``tune``.
        smc_rejuvenate_steps : int, optional
            NUTS draws kept per particle after warmup at each SMC stage.
        **kwargs : dict, optional
            Additional keyword arguments passed to MicrolensSolver.

        Returns
        -------
        MicrolensSolverNumPyro
            Configured solver instance.
        """
        # Parent sets up data, params, and scipy default priors.
        super().__init__(
            data,
            model_class,
            custom_additional_param_names=custom_additional_param_names,
            add_error_on_photometry=add_error_on_photometry,
            multiply_error_on_photometry=multiply_error_on_photometry,
            use_phot_optional_params=use_phot_optional_params,
            use_ast_optional_params=use_ast_optional_params,
            wrapped_params=wrapped_params,
            outputfiles_basename=outputfiles_basename,
            verbose=verbose,
            dump_callback=None,
            **kwargs,
        )

        # Rebuild default priors as NumPyro distributions.
        self.make_default_priors(stats_pkg='numpyro')

        # Validate sampler and gradient requirements.
        sampler = str(sampler).lower()
        if sampler == 'parallel_tempering':
            sampler = 'replica_exchange'
        if sampler not in (
            'nuts', 'sa', 'jaxns', 'smc_nuts', 'replica_exchange'
        ):
            raise ValueError(
                "sampler must be 'nuts', 'sa', 'jaxns', 'smc_nuts', or "
                f"'replica_exchange', got {sampler!r}"
            )

        # NUTS / SMC-NUTS require autodiff; SA / jaxns evaluate lnL without
        # needing user-facing gradient_guided for the MCMC kernel itself.
        if sampler in ('nuts', 'smc_nuts') and not use_jax_grad:
            raise ValueError(
                f'sampler="{sampler}" requires use_jax_grad=True. '
                'Use sampler="sa" for gradient-free MCMC.'
            )

        # NUTS / SA / shared sampling knobs.
        self.sampler = sampler
        self.draws = int(draws)
        self.tune = int(tune)
        self.chains = int(chains)
        self.target_accept = float(target_accept)
        self.max_tree_depth = int(max_tree_depth)
        self.chain_method = chain_method
        self.random_seed = int(random_seed)

        # JAXNS nested-sampling knobs (n_live_points also sizes SMC).
        self.n_live_points = int(n_live_points)
        self.max_samples = int(max_samples)

        if dlogz is None:
            self.dlogz = float(np.log1p(1.0e-3))
        else:
            self.dlogz = float(dlogz)

        if posterior_samples is None:
            self.posterior_samples = int(draws)
        else:
            self.posterior_samples = int(posterior_samples)

        self.use_jax_grad = bool(use_jax_grad)
        self.gradient_guided = bool(gradient_guided)
        self.n_temperatures = max(2, int(n_temperatures))
        self.n_leapfrog = max(1, int(n_leapfrog))
        self.smc_rejuvenate_steps = max(1, int(smc_rejuvenate_steps))
        # Filled by replica exchange: per-gap swap rates and round trips.
        self._swap_accept_rate = None
        self._n_round_trips = 0

        # Runtime products filled by solve().
        self.mcmc = None
        self.nested_results = None
        self._samples_array = None
        self._loglikes = None
        self._logZ = np.nan
        self._results_table = None
        self._summary_table = None
        return None

    def solve(self):
        """Run NumPyro NUTS, SMC-NUTS, JAXNS, or replica exchange.

        Returns
        -------
        None
        """
        # Phot+astrom datasets cannot draw b_sff above 1.
        self._check_b_sff_upper_bound()

        import numpyro

        # jaxns preference for float64.
        numpyro.enable_x64()

        self.write_params_yaml()

        # Fail fast if autodiff likelihood is unavailable.
        lnL, _ctx = build_explicit_jax_loglik_fn(self)
        if lnL is None:
            raise RuntimeError(
                'MicrolensSolverNumPyro requires a differentiable JAX '
                'likelihood (explicit Param-mixin jax_log_likely_* methods). '
                'Unsupported configurations include add_err/mult_err or '
                'models missing JAX likelihood methods.'
            )

        print('*************************************************')
        print(f'*** Using NumPyro ({self.sampler}) for sampling. ***')
        print('*************************************************')

        # Dispatch to MCMC, tempered SMC, replica exchange, or nested sampling.
        if self.sampler in ('nuts', 'sa'):
            self._run_nuts()
        elif self.sampler == 'smc_nuts':
            self._run_smc_nuts()
        elif self.sampler == 'replica_exchange':
            self._run_replica_exchange()
        else:
            self._run_jaxns()

        # Write MultiNest-like products used by inherited analysis/plot APIs.
        self._results_table = None
        self._summary_table = None
        self._write_numpyro_results()
        self.load_numpyro_results(remake_fits=True)
        self.load_numpyro_summary(remake_fits=True)
        return None

    def _run_nuts(self):
        """Run NumPyro NUTS or SA MCMC.

        Returns
        -------
        None
        """
        from numpyro.infer import MCMC, NUTS, SA, init_to_value

        # Build the NumPyro model (priors + JAX χ² factor).
        model_builder = MicrolensNumPyroModel(self)

        # Initialize near the prior center for each parameter.
        init_values = {}
        for name in self.fitter_param_names:
            init_values[name] = _numpyro_prior_init_value(self.priors[name])

        # Wrapped sites sample ``name__raw``; point init at that site.
        if self.wrapped_params is not None:
            for i, name in enumerate(self.fitter_param_names):
                if self.wrapped_params[i]:
                    init_values[f'{name}__raw'] = init_values.pop(name)

        # NUTS uses autodiff; SA is gradient-free.
        if self.sampler == 'sa':
            kernel = SA(model_builder.model)
        else:
            kernel = NUTS(
                model_builder.model,
                target_accept_prob=self.target_accept,
                max_tree_depth=self.max_tree_depth,
                init_strategy=init_to_value(values=init_values),
            )

        mcmc = MCMC(
            kernel,
            num_warmup=self.tune,
            num_samples=self.draws,
            num_chains=self.chains,
            chain_method=self.chain_method,
            progress_bar=self.verbose,
        )

        # Retain diagnostics used for sampler health checks.
        if self.sampler == 'sa':
            mcmc.run(jax.random.PRNGKey(self.random_seed))
        else:
            mcmc.run(
                jax.random.PRNGKey(self.random_seed),
                extra_fields=('potential_energy', 'diverging', 'num_steps',
                              'accept_prob'),
            )
        self.mcmc = mcmc

        # Flatten chain/draw axes into (n_samples, n_params).
        samples = mcmc.get_samples()
        stacked = []
        for name in self.fitter_param_names:
            stacked.append(np.asarray(samples[name]).reshape(-1))

        self._samples_array = np.column_stack(stacked)
        # MCMC does not estimate evidence.
        self._logZ = np.nan
        self._loglikes = None
        return None

    def _run_smc_nuts(self):
        """Run tempered SMC with NUTS rejuvenation at each temperature.

        Particles are drawn from the prior at ``β=0``, then annealed to
        ``β=1`` with importance reweighting, systematic resampling, and a
        short NUTS chain per particle on the tempered posterior.

        Returns
        -------
        None
        """
        from numpyro.infer import MCMC, NUTS, Predictive
        from jax.scipy.special import logsumexp as jax_logsumexp

        names = list(self.fitter_param_names)
        n_particles = int(self.n_live_points)
        n_temps = int(self.n_temperatures)
        model_builder = MicrolensNumPyroModel(self, temperature=0.0)

        # Quadratic tempering schedule from prior (β=0) to posterior (β=1).
        betas = np.linspace(0.0, 1.0, n_temps) ** 2

        # Draw initial particles from the prior (temperature=0).
        rng_key = jax.random.PRNGKey(self.random_seed)
        rng_key, prior_key = jax.random.split(rng_key)
        predictive = Predictive(model_builder.model, num_samples=n_particles)
        prior_draws = predictive(prior_key)
        particles = np.column_stack(
            [np.asarray(prior_draws[name]).reshape(-1) for name in names]
        )

        logZ = 0.0

        for t in range(1, n_temps):
            dbeta = float(betas[t] - betas[t - 1])

            # Incremental importance weights ∝ exp(Δβ · lnL).
            lnL_vals = np.asarray(
                self.evaluate_loglik_jax(particles), dtype=float
            )
            log_w = dbeta * lnL_vals
            logZ += float(jax_logsumexp(log_w) - np.log(n_particles))

            # Normalize weights and systematically resample.
            log_w = log_w - float(jax_logsumexp(log_w))
            weights = np.exp(log_w)
            rng_key, rs_key = jax.random.split(rng_key)
            indices = _systematic_resample(
                weights, int(jax.random.randint(rs_key, (), 0, 2**31 - 1))
            )
            particles = particles[indices]

            # Rejuvenate on the tempered posterior at current β.
            model_builder.temperature = float(betas[t])
            rng_key, nuts_key = jax.random.split(rng_key)
            particles = self._smc_nuts_rejuvenate(
                model_builder, particles, names, nuts_key
            )

            if self.verbose:
                print(
                    f'SMC-NUTS stage {t}/{n_temps - 1}: '
                    f'β={betas[t]:.4f}, logZ≈{logZ:.3f}'
                )

        # Final untempered lnL for MultiNest-like products.
        self._loglikes = np.asarray(
            self.evaluate_loglik_jax(particles), dtype=float
        )
        self._samples_array = np.asarray(particles, dtype=float)
        self._logZ = float(logZ)
        self.mcmc = None
        return None

    def _smc_nuts_rejuvenate(self, model_builder, particles, names, rng_key):
        """Run short NUTS chains from each SMC particle.

        Parameters
        ----------
        model_builder : MicrolensNumPyroModel
            Model whose ``temperature`` is already set for this stage.
        particles : ndarray, shape (n_particles, n_params)
            Current particle locations.
        names : list of str
            Parameter names matching columns of ``particles``.
        rng_key : jax.Array
            PRNG key for MCMC.

        Returns
        -------
        ndarray, shape (n_particles, n_params)
            Rejuvenated particle locations (last NUTS draw per chain).

        Notes
        -----
        Each particle is rejuvenated in its own 1-chain NUTS run with
        ``init_to_value``. Batched multi-chain ``init_params`` is avoided
        because the JAX microlensing likelihood is not safely vmap'd over
        an extra chain axis for these Param-mixin methods.
        """
        from numpyro.infer import MCMC, NUTS, init_to_value

        n_particles = particles.shape[0]
        out = np.empty_like(particles, dtype=float)
        keys = jax.random.split(rng_key, n_particles)

        for i in range(n_particles):
            # Point-init this particle on the tempered posterior.
            init_values = {
                name: float(particles[i, jj])
                for jj, name in enumerate(names)
            }
            kernel = NUTS(
                model_builder.model,
                target_accept_prob=self.target_accept,
                max_tree_depth=self.max_tree_depth,
                init_strategy=init_to_value(values=init_values),
            )
            mcmc = MCMC(
                kernel,
                num_warmup=self.tune,
                num_samples=self.smc_rejuvenate_steps,
                num_chains=1,
                progress_bar=False,
            )
            mcmc.run(keys[i])

            # Keep the final draw as the updated particle.
            samples = mcmc.get_samples()
            for jj, name in enumerate(names):
                out[i, jj] = float(np.asarray(samples[name]).reshape(-1)[-1])

        return out

    def _run_jaxns(self):
        """Run nested sampling via ``numpyro.contrib.nested_sampling``.

        Reuses :class:`MicrolensNumPyroModel` (same priors + χ² factor as
        NUTS). NumPyro reparametrizes sites to the unit cube and calls jaxns;
        tensorflow-probability remains a transitive dependency of that stack.

        Returns
        -------
        None
        """
        # Lazy import: jaxns (+ TFP) are optional bagle[jaxns] deps.
        try:
            from numpyro.contrib.nested_sampling import NestedSampler
        except (ImportError, AttributeError) as error:
            raise ImportError(
                'JAXNS nested sampling requires jaxns and '
                'tensorflow-probability. Install with: '
                'pip install \"bagle[jaxns]\" '
                '(or pip install jaxns tensorflow-probability). '
                'On Python 3.14, jaxns<=2.6.9 may fail to import due to a '
                'typing.Union __doc__ assignment bug.'
            ) from error

        # Same NumPyro model / factors as the NUTS path.
        model_builder = MicrolensNumPyroModel(self)

        # Parameter-estimation mode keeps k = n_params phantom samples per
        # live point, so only n_live / (k + 1) live points are independent.
        # Too few (c <~ 3) breaks jaxns' live-point count and gives NaN logZ.
        n_phantom = len(self.fitter_param_names)
        n_live = max(self.n_live_points,
                     _JAXNS_MIN_INDEPENDENT_LIVE * (n_phantom + 1))
        if n_live > self.n_live_points:
            warnings.warn(
                f'JAXNS: raising n_live_points from {self.n_live_points} to '
                f'{n_live} so parameter-estimation mode keeps at least '
                f'{_JAXNS_MIN_INDEPENDENT_LIVE} independent live points for '
                f'{n_phantom} parameters.')

        # Forward BAGLE knobs into jaxns DefaultNestedSampler.
        constructor_kwargs = dict(
            num_live_points=n_live,
            max_samples=self.max_samples,
            devices=jax.devices('cpu')[:1],
            difficult_model=True,
            parameter_estimation=True,
            gradient_guided=self.gradient_guided,
            verbose=self.verbose,
        )
        termination_kwargs = dict(dlogZ=self.dlogz)

        ns = NestedSampler(
            model_builder.model,
            constructor_kwargs=constructor_kwargs,
            termination_kwargs=termination_kwargs,
        )

        # Separate keys for nested sampling vs equal-weight resampling.
        run_key, resample_key = jax.random.split(
            jax.random.PRNGKey(self.random_seed)
        )
        ns.run(run_key)

        # Retain jaxns NestedSamplerResults for logZ / diagnostics.
        self.nested_results = ns._results
        if ns._results is not None:
            self._logZ = float(np.asarray(ns._results.log_Z_mean))
        else:
            self._logZ = np.nan

        # Equal-weight draws for MultiNest-like tables.
        samples = ns.get_samples(
            resample_key, num_samples=self.posterior_samples
        )
        stacked = []
        for name in self.fitter_param_names:
            stacked.append(np.asarray(samples[name]).reshape(-1))

        self._samples_array = np.column_stack(stacked)
        self._loglikes = None
        return None

    def _run_replica_exchange(self):
        """Run HMC parallel tempering and keep the cold-chain posterior.

        Returns
        -------
        None

        Notes
        -----
        ``chains`` independent ladders are vectorized together. Each
        ladder has ``n_temperatures`` HMC replicas. Swaps follow the
        deterministic even/odd (DEO) schedule. Samples are the
        ``β=1`` chain. ``_logZ`` is a thermodynamic integral.
        ``_swap_accept_rate`` has one entry per neighboring gap.
        """
        if int(self.n_temperatures) < 2:
            raise ValueError(
                'replica_exchange needs n_temperatures >= 2 '
                '(include the cold posterior and a hotter rung).'
            )
        if int(self.chains) < 1:
            raise ValueError('replica_exchange needs chains >= 1.')

        from bagle.jax.replica_exchange import replica_exchange_sample

        lnL_fn, _ctx = build_explicit_jax_loglik_fn(self)
        if lnL_fn is None:
            raise RuntimeError(
                'Replica exchange needs the differentiable JAX likelihood.'
            )
        log_prior_fn = _build_jax_log_prior(self)

        n_ladders = int(self.chains)
        n_temps = int(self.n_temperatures)
        n_dim = len(self.fitter_param_names)
        rng = np.random.default_rng(int(self.random_seed))
        pos_np = _draw_prior_samples(self, n_ladders * n_temps, rng)
        init_pos = pos_np.reshape(n_ladders, n_temps, n_dim)
        width = np.array(
            [
                _prior_width(self.priors[name])
                for name in self.fitter_param_names
            ],
            dtype=np.float64,
        )
        samples, logz, swap_rate, n_trips = replica_exchange_sample(
            lnL_fn,
            log_prior_fn,
            init_pos,
            width,
            n_tune=int(self.tune),
            n_draws=int(self.draws),
            n_leapfrog=int(self.n_leapfrog),
            seed=int(self.random_seed),
            verbose=bool(self.verbose),
        )
        self._samples_array = np.asarray(samples, dtype=float)
        self._logZ = float(logz)
        self._swap_accept_rate = np.asarray(swap_rate, dtype=float)
        self._n_round_trips = int(n_trips)
        self._loglikes = None
        self.mcmc = None
        return None

    def _evaluate_loglikes(self, samples):
        """Evaluate lnL at each posterior sample.

        Parameters
        ----------
        samples : ndarray, shape (n_samples, n_params)
            Parameter samples.

        Returns
        -------
        loglikes : ndarray, shape (n_samples,)
            Log-likelihood values.
        """
        # One batched evaluation. Non-finite rows become -1e300.
        loglikes = np.asarray(
            self.evaluate_loglik_jax(np.asarray(samples, dtype=np.float64)),
            dtype=float,
        )
        return loglikes.reshape(-1)

    def _build_results_table(self):
        """Build an Astropy table of posterior samples and derived params.

        Returns
        -------
        tab : astropy.table.Table
            Columns: weights, logLike, fit params, derived params.
        """
        if self._samples_array is None:
            raise RuntimeError('No NumPyro results. Run solve() first.')

        # Cache lnL evaluations for summary / MaxLike selection.
        loglikes = _ensure_loglikes(self, self._samples_array)
        return _build_posterior_table(
            self, self._samples_array, loglikes
        )

    def _write_numpyro_results(self):
        """Write MultiNest-like ``.txt`` and ``.fits`` result files.

        Returns
        -------
        None
        """
        _write_multinest_files(self, self._build_results_table())
        return None

    def load_numpyro_results(self, remake_fits=False):
        """Load NumPyro posterior results table.

        Parameters
        ----------
        remake_fits : bool, optional
            Rebuild the table from in-memory samples when True.

        Returns
        -------
        tab : astropy.table.Table
            Posterior results.
        """
        return _load_posterior_table(
            self, remake_fits, 'No NumPyro results found.'
        )

    def load_numpyro_summary(self, remake_fits=False):
        """Build a MultiNest-like summary table from NumPyro samples.

        Parameters
        ----------
        remake_fits : bool, optional
            Rebuild when True.

        Returns
        -------
        tab : astropy.table.Table
            One-row summary with mean/std/MAP and logZ when available.
        """
        if not remake_fits and self._summary_table is not None:
            return self._summary_table

        tab = self.load_numpyro_results(remake_fits=remake_fits)

        # logZ is finite for jaxns, SMC-NUTS, and replica exchange.
        row = _multinest_summary_row(self, tab)

        # Replica exchange: per-gap DEO swap rates and round trips.
        rates = getattr(self, '_swap_accept_rate', None)
        if rates is not None:
            row['n_round_trips'] = int(getattr(self, '_n_round_trips', 0))
            for gap, rate in enumerate(np.asarray(rates, dtype=float)):
                row['swap_accept_' + str(gap)] = float(rate)

        self._summary_table = Table([row])
        return self._summary_table

    def load_mnest_results(self, remake_fits=False):
        return self.load_numpyro_results(remake_fits=remake_fits)

    def load_mnest_summary(self, remake_fits=False):
        return self.load_numpyro_summary(remake_fits=remake_fits)



def _prior_ppf(prior, quantile):
    """Inverse-CDF of a SciPy or NumPyro prior.

    Parameters
    ----------
    prior : scipy frozen distribution or numpyro Distribution
        Independent prior for one parameter.
    quantile : array_like
        Quantiles in ``(0, 1)``.

    Returns
    -------
    value : ndarray
        Physical parameter values, same shape as ``quantile``.
    """
    quantile = np.clip(np.asarray(quantile, dtype=float), 1.0e-8, 1.0 - 1.0e-8)

    if _is_scipy_frozen_prior(prior):
        return np.asarray(prior.ppf(quantile), dtype=float)

    if _is_numpyro_dist(prior):
        return np.asarray(prior.icdf(quantile), dtype=float)

    raise TypeError(
        'Prior must be a scipy frozen distribution or a NumPyro '
        f'distribution, got {type(prior)!r}.'
    )


def _prior_width(prior):
    """Central 68% width of one prior, used as a step scale.

    Parameters
    ----------
    prior : scipy frozen distribution or numpyro Distribution
        Independent prior.

    Returns
    -------
    width : float
        ``ppf(0.84) - ppf(0.16)``, floored at ``1e-8``.
    """
    hi = float(np.asarray(_prior_ppf(prior, 0.84)).reshape(-1)[0])
    lo = float(np.asarray(_prior_ppf(prior, 0.16)).reshape(-1)[0])
    return max(hi - lo, 1.0e-8)


def _prior_bounds(prior):
    """Support endpoints of one prior, including infinities.

    Parameters
    ----------
    prior : scipy frozen distribution or numpyro Distribution
        Independent prior.

    Returns
    -------
    low, high : float
        ``ppf(0)`` and ``ppf(1)`` for SciPy. Unbounded priors return
        infinities so pocoMC does not treat them as a finite box.
    """
    # Do not route through ``_prior_ppf``: that helper clips quantiles
    # and would turn a normal prior into a finite box.
    if _is_scipy_frozen_prior(prior):
        low = float(np.asarray(prior.ppf(0.0)).reshape(-1)[0])
        high = float(np.asarray(prior.ppf(1.0)).reshape(-1)[0])
        return low, high

    if _is_numpyro_dist(prior):
        low = getattr(prior, 'low', None)
        high = getattr(prior, 'high', None)
        if low is not None and high is not None:
            low_f = float(np.asarray(low).reshape(-1)[0])
            high_f = float(np.asarray(high).reshape(-1)[0])
            if np.isfinite(low_f) and np.isfinite(high_f):
                return low_f, high_f
        low_f = float(np.asarray(prior.icdf(0.0)).reshape(-1)[0])
        high_f = float(np.asarray(prior.icdf(1.0)).reshape(-1)[0])
        return low_f, high_f

    raise TypeError(
        'Prior must be a scipy frozen distribution or a NumPyro '
        f'distribution, got {type(prior)!r}.'
    )


def _unit_cube_to_physical(fitter, unit):
    """Map unit-cube coordinates through each parameter's inverse CDF.

    Parameters
    ----------
    fitter : MicrolensSolver
        Solver whose ``priors`` define the transform. Same mapping as
        :meth:`MicrolensSolver.Prior`.
    unit : array_like, shape (n_dim,) or (n_points, n_dim)
        Coordinates in the unit hypercube.

    Returns
    -------
    theta : ndarray
        Physical parameters. Shape matches ``unit``.

    Notes
    -----
    This is the prior transform passed to nautilus. pocoMC draws from
    the same inverse CDFs via :class:`_IndependentPrior`.
    """
    unit = np.asarray(unit, dtype=float)
    single = unit.ndim == 1
    if single:
        unit = unit.reshape(1, -1)

    names = list(fitter.fitter_param_names)
    if unit.shape[-1] != len(names):
        raise ValueError(
            f'unit cube has {unit.shape[-1]} dims, expected {len(names)}.'
        )

    theta = np.empty(unit.shape, dtype=float)
    for i, name in enumerate(names):
        theta[:, i] = np.asarray(
            _prior_ppf(fitter.priors[name], unit[:, i]), dtype=float
        ).reshape(-1)

    if single:
        return theta[0]
    return theta


def _draw_prior_samples(fitter, n_draw, rng):
    """Draw independent samples from the fitter priors.

    Parameters
    ----------
    fitter : MicrolensSolver
        Solver whose ``priors`` are sampled.
    n_draw : int
        Number of draws.
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    samples : ndarray, shape (n_draw, n_dim)
        Physical parameter draws, column order ``fitter_param_names``.
    """
    unit = rng.random((int(n_draw), len(fitter.fitter_param_names)))
    return _unit_cube_to_physical(fitter, unit)


def _numpyro_log_prob_in_support(dist, value):
    """Prior log density on the support, ``-inf`` outside it.

    Parameters
    ----------
    dist : numpyro.distributions.Distribution
        One-dimensional prior. ``validate_args`` may be off, in
        which case ``log_prob`` itself stays finite outside a box.
    value : jax.Array
        Scalar parameter. Under ``jax.vmap`` this is one batch row.

    Returns
    -------
    logp : jax.Array
        ``dist.log_prob(value)`` when ``value`` is inside
        ``dist.support``. ``-inf`` otherwise. The gradient is
        finite inside and outside the support, including under
        ``jax.vmap``.
    """
    inside = dist.support.check(value)
    # ``vmap`` implements ``lax.cond`` as a select, so both branches
    # would run. ``log_prob`` is called on an in-support stand-in.
    # The stand-in does not depend on an outside ``value``, and the
    # following ``where`` keeps that tangent finite.
    safe = jnp.where(
        inside, value, dist.support.feasible_like(value)
    )
    logp = dist.log_prob(safe)
    return jnp.where(
        inside, logp, jnp.asarray(-jnp.inf, dtype=jnp.float64)
    )


def _build_jax_log_prior(fitter):
    """Build a JIT-friendly sum of independent prior log-densities.

    Parameters
    ----------
    fitter : MicrolensSolver
        Solver with ``priors`` aligned to ``fitter_param_names``.

    Returns
    -------
    log_prior : callable
        ``log_prior(theta)`` for ``theta`` of shape ``(n_dim,)``.
        ``-inf`` when any coordinate is outside its prior support.
        Inside the support the value matches ``dist.log_prob``.

    Notes
    -----
    SciPy frozen priors are converted with
    :func:`scipy_to_numpyro_dist` so the density traces under JAX.
    Replica exchange and BlackJAX both call this function. NumPyro
    ``sample`` sites do not: those draws already lie on the support.
    """
    dists = []
    for name in fitter.fitter_param_names:
        prior = fitter.priors[name]
        if _is_numpyro_dist(prior):
            dists.append(prior)
        elif _is_scipy_frozen_prior(prior):
            dists.append(scipy_to_numpyro_dist(prior))
        else:
            raise TypeError(
                f'Prior for {name!r} must be scipy or NumPyro, '
                f'got {type(prior)!r}.'
            )

    def log_prior(theta):
        """Sum log prior densities at one parameter vector.

        Parameters
        ----------
        theta : array_like, shape (n_dim,)
            Physical parameters.

        Returns
        -------
        logp : jax.Array
            Scalar log density. ``-inf`` if any coordinate is
            outside its prior support.
        """
        theta = jnp.asarray(theta, dtype=jnp.float64)
        logp = jnp.asarray(0.0, dtype=jnp.float64)
        for i, dist_i in enumerate(dists):
            logp = logp + _numpyro_log_prob_in_support(dist_i, theta[i])
        return logp

    return log_prior


class _IndependentPrior:
    """Independent BAGLE priors with the pocoMC ``logpdf`` / ``rvs`` API.

    Parameters
    ----------
    fitter : MicrolensSolver
        Solver whose ``priors`` are independent 1-D distributions.

    Notes
    -----
    ``rvs`` draws the unit hypercube and applies the same inverse-CDF
    transform as :func:`_unit_cube_to_physical`.
    """

    def __init__(self, fitter):
        """Store priors and their support bounds.

        Parameters
        ----------
        fitter : MicrolensSolver
            Solver with ``priors`` and ``fitter_param_names``.
        """
        self.fitter = fitter
        self.names = list(fitter.fitter_param_names)
        self.dists = [fitter.priors[name] for name in self.names]
        bounds = [_prior_bounds(prior) for prior in self.dists]
        self.bounds = np.asarray(bounds, dtype=float)
        self.dim = len(self.dists)
        return None

    def logpdf(self, x):
        """Sum of independent log prior densities.

        Parameters
        ----------
        x : array_like, shape (n_dim,) or (n_points, n_dim)
            Physical parameters.

        Returns
        -------
        logp : ndarray, shape (n_points,)
            Log prior density of each row.
        """
        x = np.atleast_2d(np.asarray(x, dtype=float))
        logp = np.zeros(x.shape[0], dtype=float)

        for i, prior in enumerate(self.dists):
            if _is_scipy_frozen_prior(prior):
                logp += np.asarray(prior.logpdf(x[:, i]), dtype=float)
            elif _is_numpyro_dist(prior):
                logp += np.asarray(prior.log_prob(x[:, i]), dtype=float)
            else:
                raise TypeError(
                    f'Prior for {self.names[i]!r} must be scipy or '
                    f'NumPyro, got {type(prior)!r}.'
                )

        return logp

    def rvs(self, size=1):
        """Draw ``size`` samples via the unit-cube inverse CDF.

        Parameters
        ----------
        size : int, optional
            Number of draws.

        Returns
        -------
        samples : ndarray, shape (size, n_dim)
            Physical parameter draws.
        """
        # pocoMC seeds the global NumPy RNG before calling rvs.
        unit = np.random.random((int(size), self.dim))
        return _unit_cube_to_physical(self.fitter, unit)


def _import_nautilus():
    """Import nautilus or raise a message that names the extra.

    Returns
    -------
    module
        The ``nautilus`` module.

    Raises
    ------
    ImportError
        ``nautilus-sampler`` is not installed.
    """
    try:
        import nautilus
    except ImportError as error:
        raise ImportError(
            'nautilus sampling requires nautilus-sampler. Install with: '
            'pip install "bagle[nautilus]" '
            '(or pip install nautilus-sampler).'
        ) from error
    return nautilus


def _import_pocomc():
    """Import pocoMC or raise a message that names the extra.

    Returns
    -------
    module
        The ``pocomc`` module.

    Raises
    ------
    ImportError
        ``pocomc`` is not installed.
    """
    try:
        import pocomc
    except ImportError as error:
        raise ImportError(
            'pocoMC sampling requires pocomc. Install with: '
            'pip install "bagle[pocomc]" (or pip install pocomc).'
        ) from error
    return pocomc


def _import_blackjax():
    """Import BlackJAX or raise a message that names the extra.

    Returns
    -------
    module
        The ``blackjax`` module.

    Raises
    ------
    ImportError
        ``blackjax`` is not installed.
    """
    try:
        import blackjax
    except ImportError as error:
        raise ImportError(
            'BlackJAX sampling requires blackjax. Install with: '
            'pip install "bagle[blackjax]" '
            '(or pip install "blackjax>=1.6,<1.7").'
        ) from error
    return blackjax


# Fitter held by each likelihood pool worker; set by _init_loglik_worker.
_WORKER_FITTER = None


def _init_loglik_worker(fitter):
    """Keep one copy of the fitter in this pool worker.

    Parameters
    ----------
    fitter : MicrolensSolver
        Solver with ``evaluate_loglik_jax``. Its cached JIT functions must
        be empty, because they cannot be pickled.

    Returns
    -------
    None

    Notes
    -----
    Runs once when the worker starts. The compiled likelihood is cached on
    the fitter, so keeping the fitter lets the worker compile only once.
    """
    global _WORKER_FITTER

    # Match the parent process, which samples in float64.
    jax.config.update('jax_enable_x64', True)
    _WORKER_FITTER = fitter
    return None


def _worker_loglik(cube):
    """Evaluate the likelihood with the fitter held by this pool worker.

    Parameters
    ----------
    cube : array_like, shape (n_dim,) or (n_points, n_dim)
        Physical parameters in ``fitter_param_names`` order.

    Returns
    -------
    loglike : float or ndarray, shape (n_points,)
        See ``evaluate_loglik_jax``.
    """
    return _WORKER_FITTER.evaluate_loglik_jax(cube)


def _spawn_pool(n_workers, fitter):
    """Open a spawn-context likelihood pool, or return None for one worker.

    Parameters
    ----------
    n_workers : int
        Process count. ``<= 1`` stays in-process.
    fitter : MicrolensSolver
        Solver sent to each worker once. Map :func:`_worker_loglik` over
        the pool, not a method of the fitter: a method is pickled again
        with every task, and each new copy recompiles the likelihood.

    Returns
    -------
    pool : multiprocessing.pool.Pool or None
        Caller closes the pool after sampling.

    Notes
    -----
    Spawn avoids forking a process that has already initialized JAX.
    """
    if int(n_workers) <= 1:
        return None

    import multiprocessing
    ctx = multiprocessing.get_context('spawn')
    return ctx.Pool(int(n_workers), initializer=_init_loglik_worker,
                    initargs=(fitter,))


def _equal_weight_resample(samples, weights, loglikes, n_out, rng):
    """Draw an equal-weight subset of weighted posterior samples.

    Parameters
    ----------
    samples : array_like, shape (n_weighted, n_dim)
        Weighted parameter rows.
    weights : array_like, shape (n_weighted,)
        Non-negative importance weights. They are normalized here.
    loglikes : array_like, shape (n_weighted,)
        Log-likelihood of each row.
    n_out : int
        Number of equal-weight draws (with replacement).
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    samples_eq : ndarray, shape (n_out, n_dim)
        Resampled parameters.
    loglikes_eq : ndarray, shape (n_out,)
        Log-likelihood of each resampled row.
    """
    samples = np.asarray(samples, dtype=float)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    loglikes = np.asarray(loglikes, dtype=float).reshape(-1)
    weights = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)

    total = float(weights.sum())
    if total <= 0.0 or samples.shape[0] == 0:
        raise RuntimeError('Importance sampler returned no weighted samples.')

    weights = weights / total
    idx = rng.choice(
        samples.shape[0], size=int(n_out), replace=True, p=weights
    )
    return samples[idx], loglikes[idx]


def _ensure_loglikes(fitter, samples):
    """Evaluate lnL for each row when the fitter has not cached them.

    Parameters
    ----------
    fitter : MicrolensSolver
        Solver with ``evaluate_loglik_jax`` and ``_loglikes``.
    samples : array_like, shape (n_samples, n_dim)
        Physical parameter rows.

    Returns
    -------
    loglikes : ndarray, shape (n_samples,)
        Cached or newly evaluated log-likelihoods. The batch path
        replaces non-finite values with ``-1e300``.
    """
    if fitter._loglikes is None:
        # One batched call. Falls back to log_likely without JAX.
        fitter._loglikes = np.asarray(
            fitter.evaluate_loglik_jax(
                np.asarray(samples, dtype=np.float64)
            ),
            dtype=float,
        ).reshape(-1)
    return np.asarray(fitter._loglikes, dtype=float).reshape(-1)


def _build_posterior_table(fitter, samples, loglikes):
    """Build the shared MultiNest-style posterior table.

    Parameters
    ----------
    fitter : MicrolensSolver
        Solver used to evaluate derived parameters.
    samples : array_like, shape (n_samples, n_dim)
        Physical parameter rows in ``fitter_param_names`` order.
    loglikes : array_like, shape (n_samples,)
        Log-likelihood of each row.

    Returns
    -------
    tab : astropy.table.Table
        Columns: weights, logLike, fit params, derived params.
        Weights are equal.
    """
    samples = np.asarray(samples, dtype=float)
    loglikes = np.asarray(loglikes, dtype=float).reshape(-1)
    n_samples = samples.shape[0]
    weights = np.ones(n_samples, dtype=float) / n_samples

    tab = Table()
    tab['weights'] = weights
    tab['logLike'] = loglikes

    for jj, name in enumerate(fitter.fitter_param_names):
        tab[name] = samples[:, jj]

    # Derived parameters from the model built at each sample.
    return fitter.add_derived_params(tab)


def _write_multinest_files(fitter, tab):
    """Write a posterior table as MultiNest ``.txt`` and ``.fits``.

    Parameters
    ----------
    fitter : MicrolensSolver
        Solver whose ``outputfiles_basename`` is the file root.
    tab : astropy.table.Table
        Table from :func:`_build_posterior_table`.

    Returns
    -------
    None
    """
    outroot = fitter.outputfiles_basename
    with open(outroot + '.txt', 'w') as handle:
        for row in tab:
            line = [row['weights'], -2.0 * row['logLike']]
            for name in fitter.all_param_names:
                line.append(row[name])
            handle.write(' '.join(f'{val:.12e}' for val in line) + '\n')

    tab.write(outroot + '.fits', overwrite=True)
    fitter._results_table = tab
    return None


def _load_posterior_table(fitter, remake_fits, missing):
    """Return a cached, rebuilt, or on-disk posterior table.

    Parameters
    ----------
    fitter : MicrolensSolver
        Solver with ``_results_table``, ``_samples_array``, and
        ``_build_results_table``.
    remake_fits : bool
        Rebuild from in-memory samples when True.
    missing : str
        Error text when no samples and no FITS file exist.

    Returns
    -------
    tab : astropy.table.Table
        Posterior results.
    """
    if not remake_fits and fitter._results_table is not None:
        return fitter._results_table

    if fitter._samples_array is not None:
        fitter._results_table = fitter._build_results_table()
        return fitter._results_table

    outroot = fitter.outputfiles_basename
    if os.path.exists(outroot + '.fits'):
        # Old chains store one xS0 / pi_ref_frame for every filter.
        fitter._results_table = fitter.adapt_legacy_filter_columns(
            Table.read(outroot + '.fits'))
        return fitter._results_table

    raise RuntimeError(missing)


def _multinest_summary_row(fitter, tab):
    """One summary row: logZ, max lnL, and mean / std / MAP columns.

    Parameters
    ----------
    fitter : MicrolensSolver
        Solver whose ``_logZ`` is copied into the row.
    tab : astropy.table.Table
        Posterior table with ``logLike`` and parameter columns.

    Returns
    -------
    row : dict
        Keys ``logZ``, ``maxlogL``, and ``Mean_`` / ``StDev_`` /
        ``MaxLike_`` / ``MAP_`` for each name in ``all_param_names``.
    """
    row = {
        'logZ': float(fitter._logZ),
        'maxlogL': float(np.max(tab['logLike'])),
    }
    best_idx = int(np.argmax(tab['logLike']))
    for name in fitter.all_param_names:
        vals = tab[name]
        row['Mean_' + name] = float(np.mean(vals))
        row['StDev_' + name] = float(np.std(vals))
        row['MaxLike_' + name] = float(vals[best_idx])
        row['MAP_' + name] = float(vals[best_idx])
    return row


class MicrolensSolverImportance(MicrolensSolver):
    """nautilus and pocoMC importance sampling.

    Both use the inverse-CDF prior transform. ``n_workers`` is the
    process-pool size. Results are written in the MultiNest ``.txt`` /
    ``.fits`` layout, with finite ``logZ``. BlackJAX samplers live on
    :class:`MicrolensSolverBlackJAX`.
    """

    def __init__(
        self,
        data,
        model_class,
        custom_additional_param_names=None,
        add_error_on_photometry=False,
        multiply_error_on_photometry=False,
        use_phot_optional_params=True,
        use_ast_optional_params=True,
        wrapped_params=None,
        outputfiles_basename='chains/importance-',
        verbose=False,
        sampler='nautilus',
        n_workers=1,
        posterior_samples=500,
        random_seed=0,
        n_live=400,
        n_networks=4,
        f_live=0.01,
        n_eff=1000,
        n_effective=256,
        n_active=128,
        n_total=1024,
        n_evidence=512,
        precondition=True,
        flow='nsf6',
        **kwargs,
    ):
        """
        Initialize a nautilus or pocoMC solver.

        Parameters
        ----------
        data : dict
            Data dictionary containing the data for the fit.
        model_class : type
            Model class to use for the fit.
        custom_additional_param_names : list, optional
            Custom additional parameter names to add to the fit.
        add_error_on_photometry : bool, optional
            Add error on photometry.
        multiply_error_on_photometry : bool, optional
            Multiply error on photometry.
        use_phot_optional_params : bool, optional
            Use photometric optional parameters.
        use_ast_optional_params : bool, optional
            Use astrometric optional parameters.
        wrapped_params : list, optional
            Wrapped parameter flags.
        outputfiles_basename : str, optional
            Output files basename.
        verbose : bool, optional
            Verbose sampler output.
        sampler : {'nautilus', 'pocomc'}, optional
            ``'nautilus'`` is neural-network importance nested sampling.
            ``'pocomc'`` is preconditioned / flow-assisted SMC.
        n_workers : int, optional
            Process-pool size for nautilus and pocoMC. ``1`` runs
            in-process.
        posterior_samples : int, optional
            Equal-weight rows written to the result table.
        random_seed : int, optional
            Seed for the sampler and the equal-weight resample.
        n_live : int, optional
            Nautilus live points. Default 400.
        n_networks : int, optional
            Nautilus networks per bound. Default 4.
        f_live : float, optional
            Stopping fraction of evidence left in the live set.
            Used by nautilus.
        n_eff : int, optional
            Nautilus effective-sample stopping size.
        n_effective : int, optional
            pocoMC effective particle count. Default 256.
        n_active : int, optional
            pocoMC active particles. Use a multiple of ``n_workers``.
            With ``n_workers>1`` the likelihood is mapped one point at
            a time so the pool is used. ``n_workers=1`` evaluates the
            JAX likelihood in batches.
        n_total : int, optional
            pocoMC total ESS target passed to ``Sampler.run``.
        n_evidence : int, optional
            pocoMC importance samples used for logZ. ``0`` skips it.
        precondition : bool, optional
            pocoMC normalizing-flow preconditioning. Default True.
        flow : str, optional
            pocoMC flow architecture (``'nsf3'``, ``'nsf6'``, ...).
            Default ``'nsf6'``.
        **kwargs : dict, optional
            Passed to :class:`MicrolensSolver`.

        Returns
        -------
        MicrolensSolverImportance
            Configured solver instance.
        """
        super().__init__(
            data,
            model_class,
            custom_additional_param_names=custom_additional_param_names,
            add_error_on_photometry=add_error_on_photometry,
            multiply_error_on_photometry=multiply_error_on_photometry,
            use_phot_optional_params=use_phot_optional_params,
            use_ast_optional_params=use_ast_optional_params,
            wrapped_params=wrapped_params,
            outputfiles_basename=outputfiles_basename,
            verbose=verbose,
            dump_callback=None,
            **kwargs,
        )

        sampler = str(sampler).lower()
        if sampler not in ('nautilus', 'pocomc'):
            raise ValueError(
                "sampler must be 'nautilus' or 'pocomc', "
                f"got {sampler!r}"
            )

        self.sampler = sampler
        self.n_workers = max(1, int(n_workers))
        self.posterior_samples = int(posterior_samples)
        self.random_seed = int(random_seed)
        self.n_live = int(n_live)
        self.n_networks = int(n_networks)
        self.f_live = float(f_live)
        self.n_eff = int(n_eff)
        self.n_effective = int(n_effective)
        self.n_active = int(n_active)
        self.n_total = int(n_total)
        self.n_evidence = int(n_evidence)
        self.precondition = bool(precondition)
        self.flow = str(flow)

        self._samples_array = None
        self._loglikes = None
        self._logZ = np.nan
        self._logZ_err = np.nan
        self._results_table = None
        self._summary_table = None
        return None

    def solve(self):
        """Run nautilus or pocoMC.

        Returns
        -------
        None
        """
        self._check_b_sff_upper_bound()
        self.write_params_yaml()

        # Match the NumPyro solvers' float64 likelihood.
        jax.config.update('jax_enable_x64', True)

        print('*************************************************')
        print(f'*** Using {self.sampler} for sampling.           ***')
        print('*************************************************')

        # Drop cached JIT closures so a process pool can pickle self.
        self._explicit_jax_loglik_cache = None
        self._explicit_jax_loglik_vmap_cache = None

        if self.sampler == 'nautilus':
            self._run_nautilus()
        else:
            self._run_pocomc()

        self._results_table = None
        self._summary_table = None
        self._write_importance_results()
        self.load_importance_results(remake_fits=True)
        self.load_importance_summary(remake_fits=True)
        return None

    def _prior_for_nautilus(self, unit):
        """Unit-cube prior transform for nautilus.

        Parameters
        ----------
        unit : array_like, shape (n_dim,) or (n_points, n_dim)
            Unit-hypercube coordinates.

        Returns
        -------
        theta : ndarray
            Physical parameters, same shape as ``unit``.
        """
        return _unit_cube_to_physical(self, unit)

    def _run_nautilus(self):
        """Run nautilus and store equal-weight posterior rows.

        Returns
        -------
        None
        """
        nautilus = _import_nautilus()
        pool = _spawn_pool(self.n_workers, self)

        # Workers evaluate with the fitter they already hold.
        loglik = self.evaluate_loglik_jax if pool is None else _worker_loglik

        try:
            sampler = nautilus.Sampler(
                self._prior_for_nautilus,
                loglik,
                n_dim=len(self.fitter_param_names),
                n_live=self.n_live,
                n_networks=self.n_networks,
                vectorized=True,
                pool=pool,
                seed=self.random_seed,
                resume=False,
            )
            sampler.run(
                f_live=self.f_live,
                n_eff=self.n_eff,
                verbose=self.verbose,
            )
        finally:
            if pool is not None:
                pool.close()
                pool.join()

        points, log_w, log_l = sampler.posterior()
        log_w = np.asarray(log_w, dtype=float)
        # Stable conversion from nautilus log-weights.
        log_w = log_w - np.max(log_w[np.isfinite(log_w)])
        weights = np.exp(log_w)
        weights = np.where(np.isfinite(weights), weights, 0.0)

        rng = np.random.default_rng(self.random_seed)
        samples, loglikes = _equal_weight_resample(
            np.asarray(points, dtype=float),
            weights,
            np.asarray(log_l, dtype=float),
            self.posterior_samples,
            rng,
        )
        self._samples_array = samples
        self._loglikes = loglikes
        self._logZ = float(sampler.log_z)
        return None

    def _run_pocomc(self):
        """Run pocoMC and store equal-weight posterior rows.

        Returns
        -------
        None
        """
        pocomc = _import_pocomc()
        pool = _spawn_pool(self.n_workers, self)

        # Workers evaluate with the fitter they already hold.
        loglik = self.evaluate_loglik_jax if pool is None else _worker_loglik
        state_dir = self.outputfiles_basename + 'pocomc_states'

        try:
            # A vectorized likelihood skips pocoMC's process pool.
            # Use the pool only when the user asked for extra workers.
            use_pool = pool is not None
            sampler = pocomc.Sampler(
                _IndependentPrior(self),
                loglik,
                n_effective=self.n_effective,
                n_active=self.n_active,
                vectorize=not use_pool,
                pool=pool,
                precondition=self.precondition,
                flow=self.flow,
                random_state=self.random_seed,
                output_dir=state_dir,
                output_label='pocomc',
                pytorch_threads=1,
            )
            sampler.run(
                n_total=self.n_total,
                n_evidence=self.n_evidence,
                progress=self.verbose,
            )
            samples, weights, logl, _logp = sampler.posterior()
            logz, logz_err = sampler.evidence()
        finally:
            if pool is not None:
                pool.close()
                pool.join()

        rng = np.random.default_rng(self.random_seed)
        samples_eq, loglikes = _equal_weight_resample(
            np.asarray(samples, dtype=float),
            np.asarray(weights, dtype=float),
            np.asarray(logl, dtype=float),
            self.posterior_samples,
            rng,
        )
        self._samples_array = samples_eq
        self._loglikes = loglikes
        self._logZ = float(logz)
        self._logZ_err = float(logz_err)
        return None

    def _build_results_table(self):
        """Build an Astropy table of posterior samples and derived params.

        Returns
        -------
        tab : astropy.table.Table
            Columns: weights, logLike, fit params, derived params.
        """
        if self._samples_array is None:
            raise RuntimeError('No importance samples. Run solve() first.')

        loglikes = _ensure_loglikes(self, self._samples_array)
        return _build_posterior_table(
            self, self._samples_array, loglikes
        )

    def _write_importance_results(self):
        """Write MultiNest-like ``.txt`` and ``.fits`` result files.

        Returns
        -------
        None
        """
        _write_multinest_files(self, self._build_results_table())
        return None

    def load_importance_results(self, remake_fits=False):
        """Load the importance-sampler posterior table.

        Parameters
        ----------
        remake_fits : bool, optional
            Rebuild from in-memory samples when True.

        Returns
        -------
        tab : astropy.table.Table
            Posterior results.
        """
        return _load_posterior_table(
            self, remake_fits, 'No importance-sampler results found.'
        )

    def load_importance_summary(self, remake_fits=False):
        """Build a one-row summary including logZ.

        Parameters
        ----------
        remake_fits : bool, optional
            Rebuild when True.

        Returns
        -------
        tab : astropy.table.Table
            One row with logZ, maxlogL, and mean / std / MAP columns.
        """
        if not remake_fits and self._summary_table is not None:
            return self._summary_table

        tab = self.load_importance_results(remake_fits=remake_fits)
        self._summary_table = Table([_multinest_summary_row(self, tab)])
        return self._summary_table

    def load_mnest_results(self, remake_fits=False):
        """Alias so plotting and time-test code can load these samples.

        Parameters
        ----------
        remake_fits : bool, optional
            Passed to :meth:`load_importance_results`.

        Returns
        -------
        tab : astropy.table.Table
            Posterior results.
        """
        return self.load_importance_results(remake_fits=remake_fits)

    def load_mnest_summary(self, remake_fits=False):
        """Alias so plotting and time-test code can load the summary.

        Parameters
        ----------
        remake_fits : bool, optional
            Passed to :meth:`load_importance_summary`.

        Returns
        -------
        tab : astropy.table.Table
            One-row summary.
        """
        return self.load_importance_summary(remake_fits=remake_fits)


class MicrolensSolverBlackJAX(MicrolensSolver):
    """BlackJAX NUTS, MCLMC, adaptive SMC, or nested sampling.

    The target density is the cached JAX log-likelihood from
    :func:`build_explicit_jax_loglik_fn` plus :func:`_build_jax_log_prior`.
    NUTS and MCLMC sample unconstrained coordinates. Each parameter
    uses ``biject_to`` on the same NumPyro prior, and the target adds
    ``log|det J|``. SMC and nested sampling stay in the physical box.
    Posterior tables use the batch path of
    :meth:`evaluate_loglik_jax`. Initial positions use the same
    inverse-CDF prior transform as nautilus. Chains are mapped with
    ``jax.vmap``, and with ``jax.pmap`` when more than one device is
    available. Nested sampling is one live set (``blackjax.ns.nss``).
    """

    def __init__(
        self,
        data,
        model_class,
        custom_additional_param_names=None,
        add_error_on_photometry=False,
        multiply_error_on_photometry=False,
        use_phot_optional_params=True,
        use_ast_optional_params=True,
        wrapped_params=None,
        outputfiles_basename='chains/blackjax-',
        verbose=False,
        sampler='nuts',
        draws=1000,
        tune=500,
        chains=2,
        target_accept=0.80,
        max_num_doublings=10,
        initial_step_size=0.5,
        random_seed=0,
        posterior_samples=500,
        n_live=400,
        f_live=0.01,
        smc_inner='hmc',
        smc_particles=200,
        smc_target_ess=0.5,
        smc_mcmc_steps=10,
        smc_integration_steps=8,
        smc_max_iter=25,
        ns_inner_steps=None,
        ns_num_delete=1,
        ns_max_iter=None,
        ns_max_slice_steps=10,
        ns_max_shrinkage=100,
        **kwargs,
    ):
        """
        Initialize a BlackJAX solver.

        Parameters
        ----------
        data : dict
            Data dictionary containing the data for the fit.
        model_class : type
            Model class to use for the fit.
        custom_additional_param_names : list, optional
            Custom additional parameter names to add to the fit.
        add_error_on_photometry : bool, optional
            Add error on photometry.
        multiply_error_on_photometry : bool, optional
            Multiply error on photometry.
        use_phot_optional_params : bool, optional
            Use photometric optional parameters.
        use_ast_optional_params : bool, optional
            Use astrometric optional parameters.
        wrapped_params : list, optional
            Wrapped parameter flags.
        outputfiles_basename : str, optional
            Output files basename.
        verbose : bool, optional
            Print nested-sampling progress.
        sampler : {'nuts', 'mclmc', 'smc', 'ns'}, optional
            ``'nuts'`` is window-adapted NUTS. ``'mclmc'`` is
            microcanonical Langevin Monte Carlo with BlackJAX's tuner.
            ``'smc'`` is adaptive tempered SMC and returns logZ.
            ``'ns'`` is nested slice sampling (``blackjax.ns.nss``)
            and returns logZ.
        draws : int, optional
            Draws kept per chain for NUTS and MCLMC. Default 1000.
        tune : int, optional
            NUTS window-adaptation steps per chain. Default 500.
        chains : int, optional
            Independent chains for NUTS, MCLMC, and SMC. Default 2.
            Nested sampling uses one live set instead.
        target_accept : float, optional
            NUTS dual-averaging target acceptance. Default 0.80.
        max_num_doublings : int, optional
            NUTS trajectory cap, including the SMC inner kernel.
            Default 10.
        initial_step_size : float, optional
            NUTS warmup seed and the fixed SMC step, in inverse-mass
            units. The diagonal inverse mass is the square of each
            prior's central width. NUTS adapts the step. SMC does not;
            about 0.05 kept the PSPL test stable. Default 0.5.
        random_seed : int, optional
            PRNG seed. Default 0.
        posterior_samples : int, optional
            Equal-weight rows kept for SMC and nested sampling.
            Default 500. NUTS and MCLMC keep every draw.
        n_live : int, optional
            Nested-sampling live points. Default 400.
        f_live : float, optional
            Nested sampling stops when the live evidence fraction
            drops below this. Default 0.01.
        smc_inner : {'hmc', 'nuts'}, optional
            SMC rejuvenation kernel. Default ``'hmc'``.
        smc_particles : int, optional
            Particles in each SMC chain. Default 200.
        smc_target_ess : float, optional
            Target ESS fraction for the next SMC temperature.
            Default 0.5.
        smc_mcmc_steps : int, optional
            Inner MCMC steps per SMC stage. Default 10.
        smc_integration_steps : int, optional
            Leapfrog steps when ``smc_inner='hmc'``. Default 8.
        smc_max_iter : int, optional
            Maximum SMC tempering stages. Default 25.
        ns_inner_steps : int or None, optional
            Slice steps per deletion. ``None`` uses ``max(5, n_dim)``.
        ns_num_delete : int, optional
            Live points removed at each nested-sampling step.
            Default 1.
        ns_max_iter : int or None, optional
            Maximum nested-sampling steps. ``None`` uses
            ``30 * n_live / ns_num_delete``.
        ns_max_slice_steps : int, optional
            Cap on slice stepping-out expansions. Default 10.
        ns_max_shrinkage : int, optional
            Cap on slice shrinkage evaluations. Default 100.
        **kwargs : dict, optional
            Passed to :class:`MicrolensSolver`.

        Returns
        -------
        MicrolensSolverBlackJAX
            Configured solver instance.
        """
        super().__init__(
            data,
            model_class,
            custom_additional_param_names=custom_additional_param_names,
            add_error_on_photometry=add_error_on_photometry,
            multiply_error_on_photometry=multiply_error_on_photometry,
            use_phot_optional_params=use_phot_optional_params,
            use_ast_optional_params=use_ast_optional_params,
            wrapped_params=wrapped_params,
            outputfiles_basename=outputfiles_basename,
            verbose=verbose,
            dump_callback=None,
            **kwargs,
        )

        sampler = str(sampler).lower()
        if sampler not in ('nuts', 'mclmc', 'smc', 'ns'):
            raise ValueError(
                "sampler must be 'nuts', 'mclmc', 'smc', or 'ns', "
                f"got {sampler!r}"
            )
        smc_inner = str(smc_inner).lower()
        if smc_inner not in ('hmc', 'nuts'):
            raise ValueError(
                "smc_inner must be 'hmc' or 'nuts', "
                f"got {smc_inner!r}"
            )

        self.sampler = sampler
        self.draws = int(draws)
        self.tune = int(tune)
        self.chains = max(1, int(chains))
        self.target_accept = float(target_accept)
        self.max_num_doublings = int(max_num_doublings)
        self.initial_step_size = float(initial_step_size)
        self.random_seed = int(random_seed)
        self.posterior_samples = int(posterior_samples)
        self.n_live = int(n_live)
        self.f_live = float(f_live)
        self.smc_inner = smc_inner
        self.smc_particles = int(smc_particles)
        self.smc_target_ess = float(smc_target_ess)
        self.smc_mcmc_steps = int(smc_mcmc_steps)
        self.smc_integration_steps = int(smc_integration_steps)
        self.smc_max_iter = int(smc_max_iter)
        self.ns_inner_steps = ns_inner_steps
        self.ns_num_delete = max(1, int(ns_num_delete))
        self.ns_max_iter = ns_max_iter
        self.ns_max_slice_steps = max(1, int(ns_max_slice_steps))
        self.ns_max_shrinkage = max(1, int(ns_max_shrinkage))

        self._samples_array = None
        self._loglikes = None
        self._logZ = np.nan
        self._logZ_err = np.nan
        self._diagnostics = None
        self._results_table = None
        self._summary_table = None
        return None

    def solve(self):
        """Run the selected BlackJAX sampler and write result files.

        Returns
        -------
        None
        """
        self._check_b_sff_upper_bound()
        self.write_params_yaml()

        # Match the other JAX solvers' float64 likelihood.
        jax.config.update('jax_enable_x64', True)
        _import_blackjax()

        print('*************************************************')
        print(f'*** Using BlackJAX ({self.sampler}) for sampling. ***')
        print('*************************************************')

        _logdensity_fn, logprior_fn, loglikelihood_fn = (
            self._jax_densities()
        )
        if self.sampler == 'nuts':
            self._run_nuts(logprior_fn, loglikelihood_fn)
        elif self.sampler == 'mclmc':
            self._run_mclmc(logprior_fn, loglikelihood_fn)
        elif self.sampler == 'smc':
            self._run_smc(logprior_fn, loglikelihood_fn)
        else:
            self._run_ns(logprior_fn, loglikelihood_fn)

        self._results_table = None
        self._summary_table = None
        _write_multinest_files(self, self._build_results_table())
        self.load_mnest_results(remake_fits=True)
        self.load_mnest_summary(remake_fits=True)
        return None

    def _jax_densities(self):
        """Cached JAX log posterior, log prior, and log likelihood.

        Returns
        -------
        logdensity_fn, logprior_fn, loglikelihood_fn : callable
            Each accepts ``theta`` of shape ``(n_dim,)``. A non-finite
            likelihood is replaced by ``-1e300``. The log prior keeps
            ``-inf`` outside the prior support. ``logdensity_fn`` is
            log likelihood plus log prior inside that support, and
            ``-inf`` outside it. Outside, the likelihood is evaluated
            at a fixed in-support point so the ``vmap``'d gradient
            stays finite.
        """
        lnL_fn, _ctx = build_explicit_jax_loglik_fn(self)
        if lnL_fn is None:
            raise RuntimeError(
                'MicrolensSolverBlackJAX requires the differentiable '
                'JAX likelihood.'
            )
        log_prior_fn = _build_jax_log_prior(self)
        # Fixed in-support vector. Used when ``theta`` leaves the box
        # so the likelihood Jacobian is not evaluated there.
        safe_coords = []
        for name in self.fitter_param_names:
            prior = self.priors[name]
            if _is_numpyro_dist(prior):
                dist_i = prior
            else:
                dist_i = scipy_to_numpyro_dist(prior)
            point = dist_i.support.feasible_like(
                jnp.zeros((), dtype=jnp.float64)
            )
            safe_coords.append(jnp.asarray(point, dtype=jnp.float64))
        theta_safe = jnp.stack(safe_coords)

        def loglikelihood_fn(theta):
            """Floored JAX log-likelihood of one point.

            Parameters
            ----------
            theta : jax.Array, shape (n_dim,)
                Physical parameters.

            Returns
            -------
            loglike : jax.Array
                Scalar log-likelihood.
            """
            val = lnL_fn(theta)
            return jnp.where(jnp.isfinite(val), val, -1.0e300)

        def logprior_fn(theta):
            """JAX log-prior of one point.

            Parameters
            ----------
            theta : jax.Array, shape (n_dim,)
                Physical parameters.

            Returns
            -------
            logprior : jax.Array
                Scalar log prior. ``-inf`` outside the support is
                kept, so the prior is zero there rather than a flat
                finite floor.
            """
            return log_prior_fn(theta)

        def logdensity_fn(theta):
            """JAX log posterior of one point.

            Parameters
            ----------
            theta : jax.Array, shape (n_dim,)
                Physical parameters.

            Returns
            -------
            logposterior : jax.Array
                Log likelihood plus log prior inside the support.
                ``-inf`` outside it. The likelihood and prior that
                enter the ``where`` are evaluated at an in-support
                point, so the gradient is finite under ``jax.vmap``.
            """
            logprior = logprior_fn(theta)
            inside = jnp.isfinite(logprior)
            safe = jnp.where(inside, theta, theta_safe)
            # Both densities at ``safe`` are finite. ``where`` then
            # writes ``-inf`` outside the box.
            logp = loglikelihood_fn(safe) + logprior_fn(safe)
            return jnp.where(
                inside, logp, jnp.asarray(-jnp.inf, dtype=jnp.float64)
            )

        return logdensity_fn, logprior_fn, loglikelihood_fn

    def _prior_width_vector(self):
        """Central 68% prior width of each fit parameter.

        Returns
        -------
        width : ndarray, shape (n_dim,)
            Column order is ``fitter_param_names``.
        """
        width = [
            _prior_width(self.priors[name])
            for name in self.fitter_param_names
        ]
        return np.asarray(width, dtype=np.float64)

    def _init_positions(self, n_draw):
        """Draw ``n_draw`` points through the inverse-CDF prior.

        Parameters
        ----------
        n_draw : int
            Number of rows.

        Returns
        -------
        positions : ndarray, shape (n_draw, n_dim)
            Physical parameters.
        """
        rng = np.random.default_rng(int(self.random_seed))
        return _draw_prior_samples(self, int(n_draw), rng)

    def _store_result(self, result):
        """Keep samples, logZ, and sampler diagnostics.

        Parameters
        ----------
        result : dict
            Return value of a ``sample_*`` helper. Weighted rows are
            resampled to ``posterior_samples`` equal-weight draws.

        Returns
        -------
        None
        """
        samples = np.asarray(result['samples'], dtype=float)
        loglikes = result['loglikes']
        weights = result['weights']
        if weights is not None:
            if loglikes is None:
                loglikes = np.asarray(
                    self.evaluate_loglik_jax(samples), dtype=float
                )
            rng = np.random.default_rng(int(self.random_seed))
            samples, loglikes = _equal_weight_resample(
                samples,
                np.asarray(weights, dtype=float),
                np.asarray(loglikes, dtype=float),
                self.posterior_samples,
                rng,
            )

        self._samples_array = samples
        if loglikes is None:
            self._loglikes = None
        else:
            self._loglikes = np.asarray(loglikes, dtype=float)
        self._logZ = float(result['logz'])
        self._logZ_err = np.nan
        self._diagnostics = {
            'mean_accept': float(result['mean_accept']),
            'step_size': float(result['step_size']),
            'rhat_max': float(result['rhat_max']),
            'ess_min': float(result['ess_min']),
            'L': float(result['L']),
            'beta': float(result.get('beta', np.nan)),
        }
        return None

    def _unconstrained_target(self, logprior_fn, loglikelihood_fn):
        """Physical posterior pushed to unconstrained coordinates.

        Parameters
        ----------
        logprior_fn, loglikelihood_fn : callable
            Scalar JAX densities of one physical vector, shape
            ``(n_dim,)``. The same priors as
            :func:`_build_jax_log_prior`.

        Returns
        -------
        target : dict
            ``logdensity(z)`` is ``logL(T(z)) + log_prior(T(z)) +
            log|det dT/dz|``. ``to_physical`` and ``to_unconstrained``
            map one vector. ``log_abs_det`` is the summed Jacobian
            term. ``inverse_mass`` has shape ``(n_dim,)``. It is the
            squared prior width in z, the physical 68% width divided
            by ``|dT/dz|`` at the prior median.

        Notes
        -----
        ``T`` is ``numpyro.distributions.transforms.biject_to`` on
        each prior support. No custom bijector is built here.
        """
        from numpyro.distributions.transforms import biject_to

        bijs = []
        for name in self.fitter_param_names:
            prior = self.priors[name]
            if _is_numpyro_dist(prior):
                dist_i = prior
            else:
                dist_i = scipy_to_numpyro_dist(prior)
            bijs.append(biject_to(dist_i.support))

        def to_physical(z):
            """Map one unconstrained vector into the prior support.

            Parameters
            ----------
            z : jax.Array, shape (n_dim,)
                Unconstrained coordinates.

            Returns
            -------
            theta : jax.Array, shape (n_dim,)
                Physical parameters ``T(z)``.
            """
            z = jnp.asarray(z, dtype=jnp.float64)
            cols = [bij(z[i]) for i, bij in enumerate(bijs)]
            return jnp.stack(cols)

        def to_unconstrained(theta):
            """Inverse of :func:`to_physical` for one vector.

            Parameters
            ----------
            theta : jax.Array, shape (n_dim,)
                Physical parameters.

            Returns
            -------
            z : jax.Array, shape (n_dim,)
                Unconstrained coordinates. A non-finite inverse
                (a draw on the boundary) is replaced by 0.
            """
            theta = jnp.asarray(theta, dtype=jnp.float64)
            cols = []
            for i, bij in enumerate(bijs):
                z_i = bij.inv(theta[i])
                z_i = jnp.where(
                    jnp.isfinite(z_i), z_i, jnp.asarray(0.0)
                )
                cols.append(z_i)
            return jnp.stack(cols)

        def log_abs_det(z):
            """Sum of ``log|dT_i/dz_i|`` at one unconstrained vector.

            Parameters
            ----------
            z : jax.Array, shape (n_dim,)
                Unconstrained coordinates.

            Returns
            -------
            logdet : jax.Array
                Scalar ``log|det dT/dz|``.
            """
            z = jnp.asarray(z, dtype=jnp.float64)
            theta = to_physical(z)
            logdet = jnp.asarray(0.0, dtype=jnp.float64)
            for i, bij in enumerate(bijs):
                logdet = logdet + bij.log_abs_det_jacobian(
                    z[i], theta[i]
                )
            return logdet

        def logdensity(z):
            """Unconstrained log posterior of one vector.

            Parameters
            ----------
            z : jax.Array, shape (n_dim,)
                Unconstrained coordinates.

            Returns
            -------
            logp : jax.Array
                ``logL(T(z)) + log_prior(T(z)) + log|det dT/dz|``.
            """
            theta = to_physical(z)
            return (
                loglikelihood_fn(theta)
                + logprior_fn(theta)
                + log_abs_det(z)
            )

        # Prior width in z: physical width / |dT/dz| at the median.
        width = self._prior_width_vector()
        inverse_mass = np.ones(len(bijs), dtype=np.float64)
        for i, name in enumerate(self.fitter_param_names):
            median = _prior_ppf(self.priors[name], 0.5)
            theta_i = jnp.asarray(
                float(np.asarray(median).reshape(-1)[0]),
                dtype=jnp.float64,
            )
            z_i = bijs[i].inv(theta_i)
            z_i = jnp.where(jnp.isfinite(z_i), z_i, jnp.asarray(0.0))
            theta_hat = bijs[i](z_i)
            scale = bijs[i].log_abs_det_jacobian(z_i, theta_hat)
            scale_f = float(jnp.exp(scale))
            if np.isfinite(scale_f) and scale_f > 0.0:
                z_width = float(width[i]) / scale_f
                inverse_mass[i] = max(z_width, 1.0e-3) ** 2

        return {
            'logdensity': logdensity,
            'to_physical': to_physical,
            'to_unconstrained': to_unconstrained,
            'log_abs_det': log_abs_det,
            'inverse_mass': inverse_mass,
        }

    def _samples_to_physical(self, samples_z, to_physical):
        """Map unconstrained MCMC draws back to physical parameters.

        Parameters
        ----------
        samples_z : array_like, shape (n_chains * n_draws, n_dim)
            Draws in chain-major order, as returned by the BlackJAX
            helpers.
        to_physical : callable
            ``to_physical(z)`` for one vector of shape ``(n_dim,)``.

        Returns
        -------
        samples, rhat_max, ess_min
            Physical draws, same shape as ``samples_z``, plus
            rank-normalized diagnostics on those draws.
        """
        from bagle.jax.blackjax_samplers import _chain_diagnostics

        samples_z = np.asarray(samples_z, dtype=np.float64)
        n_chains = int(self.chains)
        n_draws = int(samples_z.shape[0] // n_chains)
        flat = jnp.asarray(samples_z, dtype=jnp.float64)
        physical = np.asarray(jax.vmap(to_physical)(flat), dtype=float)
        shaped = physical.reshape(n_chains, n_draws, -1)
        rhat_max, ess_min = _chain_diagnostics(shaped)
        return physical, rhat_max, ess_min

    def _run_nuts(self, logprior_fn, loglikelihood_fn):
        """Run window-adapted NUTS in unconstrained coordinates.

        Parameters
        ----------
        logprior_fn, loglikelihood_fn : callable
            Scalar JAX densities of one physical vector.

        Returns
        -------
        None
        """
        from bagle.jax.blackjax_samplers import sample_nuts

        target = self._unconstrained_target(
            logprior_fn, loglikelihood_fn
        )
        physical = jnp.asarray(
            self._init_positions(self.chains), dtype=jnp.float64
        )
        positions = jax.vmap(target['to_unconstrained'])(physical)
        result = sample_nuts(
            target['logdensity'],
            positions,
            n_warmup=self.tune,
            n_draws=self.draws,
            seed=self.random_seed,
            target_accept=self.target_accept,
            max_num_doublings=self.max_num_doublings,
            initial_step_size=self.initial_step_size,
            inverse_mass_matrix=target['inverse_mass'],
        )
        samples, rhat, ess = self._samples_to_physical(
            result['samples'], target['to_physical']
        )
        result['samples'] = samples
        result['rhat_max'] = rhat
        result['ess_min'] = ess
        self._store_result(result)
        return None

    def _run_mclmc(self, logprior_fn, loglikelihood_fn):
        """Run tuned MCLMC in unconstrained coordinates.

        Parameters
        ----------
        logprior_fn, loglikelihood_fn : callable
            Scalar JAX densities of one physical vector.

        Returns
        -------
        None
        """
        from bagle.jax.blackjax_samplers import sample_mclmc

        target = self._unconstrained_target(
            logprior_fn, loglikelihood_fn
        )
        n_ess = min(50, max(10, int(self.draws) // 2))
        physical = jnp.asarray(
            self._init_positions(self.chains), dtype=jnp.float64
        )
        positions = jax.vmap(target['to_unconstrained'])(physical)
        result = sample_mclmc(
            target['logdensity'],
            positions,
            n_draws=self.draws,
            seed=self.random_seed,
            num_effective_samples=n_ess,
            inverse_mass_matrix=target['inverse_mass'],
            initial_step_size=min(self.initial_step_size, 0.2),
        )
        samples, rhat, ess = self._samples_to_physical(
            result['samples'], target['to_physical']
        )
        result['samples'] = samples
        result['rhat_max'] = rhat
        result['ess_min'] = ess
        self._store_result(result)
        return None

    def _run_smc(self, logprior_fn, loglikelihood_fn):
        """Run adaptive tempered SMC.

        Parameters
        ----------
        logprior_fn, loglikelihood_fn : callable
            Scalar JAX densities.

        Returns
        -------
        None
        """
        from bagle.jax.blackjax_samplers import sample_smc

        n_particles = int(self.smc_particles)
        positions = self._init_positions(self.chains * n_particles)
        particles = positions.reshape(self.chains, n_particles, -1)
        result = sample_smc(
            logprior_fn,
            loglikelihood_fn,
            particles,
            seed=self.random_seed,
            step_size=self.initial_step_size,
            inverse_mass_matrix=self._prior_width_vector() ** 2,
            inner=self.smc_inner,
            n_mcmc_steps=self.smc_mcmc_steps,
            n_integration_steps=self.smc_integration_steps,
            max_num_doublings=self.max_num_doublings,
            target_ess=self.smc_target_ess,
            max_iter=self.smc_max_iter,
        )
        self._store_result(result)
        return None

    def _run_ns(self, logprior_fn, loglikelihood_fn):
        """Run nested slice sampling.

        Parameters
        ----------
        logprior_fn, loglikelihood_fn : callable
            Scalar JAX densities.

        Returns
        -------
        None
        """
        from bagle.jax.blackjax_samplers import sample_ns

        n_dim = len(self.fitter_param_names)
        if self.ns_inner_steps is None:
            n_inner = max(5, n_dim)
        else:
            n_inner = max(1, int(self.ns_inner_steps))

        n_delete = int(self.ns_num_delete)
        if self.ns_max_iter is None:
            max_iter = max(1, (30 * int(self.n_live)) // n_delete)
        else:
            max_iter = max(1, int(self.ns_max_iter))

        positions = self._init_positions(self.n_live)
        result = sample_ns(
            logprior_fn,
            loglikelihood_fn,
            positions,
            seed=self.random_seed,
            n_inner=n_inner,
            n_delete=n_delete,
            max_iter=max_iter,
            max_slice_steps=self.ns_max_slice_steps,
            max_shrinkage=self.ns_max_shrinkage,
            f_live=self.f_live,
            n_posterior=self.posterior_samples,
            verbose=self.verbose,
        )
        self._store_result(result)
        return None

    def _build_results_table(self):
        """Build an Astropy table of posterior samples and derived params.

        Returns
        -------
        tab : astropy.table.Table
            Columns: weights, logLike, fit params, derived params.
        """
        if self._samples_array is None:
            raise RuntimeError('No BlackJAX results. Run solve() first.')

        loglikes = _ensure_loglikes(self, self._samples_array)
        return _build_posterior_table(
            self, self._samples_array, loglikes
        )

    def load_blackjax_results(self, remake_fits=False):
        """Load the BlackJAX posterior table.

        Parameters
        ----------
        remake_fits : bool, optional
            Rebuild from in-memory samples when True.

        Returns
        -------
        tab : astropy.table.Table
            Posterior results.
        """
        return _load_posterior_table(
            self, remake_fits, 'No BlackJAX results found.'
        )

    def load_blackjax_summary(self, remake_fits=False):
        """Build a one-row summary with logZ and MCMC diagnostics.

        Parameters
        ----------
        remake_fits : bool, optional
            Rebuild when True.

        Returns
        -------
        tab : astropy.table.Table
            One row with logZ, maxlogL, mean / std / MAP, and
            ``mean_accept``, ``step_size``, ``rhat_max``, ``ess_min``.
            MCLMC also stores ``mclmc_L``.
        """
        if not remake_fits and self._summary_table is not None:
            return self._summary_table

        tab = self.load_blackjax_results(remake_fits=remake_fits)
        row = _multinest_summary_row(self, tab)
        diag = self._diagnostics or {}
        row['mean_accept'] = float(diag.get('mean_accept', np.nan))
        row['step_size'] = float(diag.get('step_size', np.nan))
        row['rhat_max'] = float(diag.get('rhat_max', np.nan))
        row['ess_min'] = float(diag.get('ess_min', np.nan))
        if self.sampler == 'mclmc':
            row['mclmc_L'] = float(diag.get('L', np.nan))
        if self.sampler == 'smc':
            row['smc_beta'] = float(diag.get('beta', np.nan))

        self._summary_table = Table([row])
        return self._summary_table

    def load_mnest_results(self, remake_fits=False):
        """Alias so plotting and time-test code can load these samples.

        Parameters
        ----------
        remake_fits : bool, optional
            Passed to :meth:`load_blackjax_results`.

        Returns
        -------
        tab : astropy.table.Table
            Posterior results.
        """
        return self.load_blackjax_results(remake_fits=remake_fits)

    def load_mnest_summary(self, remake_fits=False):
        """Alias so plotting and time-test code can load the summary.

        Parameters
        ----------
        remake_fits : bool, optional
            Passed to :meth:`load_blackjax_summary`.

        Returns
        -------
        tab : astropy.table.Table
            One-row summary.
        """
        return self.load_blackjax_summary(remake_fits=remake_fits)


#########################
### For backwards compatibility
#########################
class PSPL_Solver(MicrolensSolver):
    pass

class PSPL_Solver_weighted(MicrolensSolverWeighted):
    pass

class PSPL_Solver_Hobson_weighted(MicrolensSolverHobsonWeighted):
    pass

#########################
### PRIOR GENERATORS  ###
#########################

def _unsupported_stats_pkg(stats_pkg):
    """Raise for an unrecognized prior statistics backend.

    Parameters
    ----------
    stats_pkg : str
        Requested statistics package name.

    Raises
    ------
    ValueError
        Always raised with the unsupported name.
    """
    raise ValueError(
        f"Unsupported stats_pkg={stats_pkg!r}; "
        "expected 'scipy', 'pymc', or 'numpyro'"
    )


def make_gen(param_name, min, max, stats_pkg='scipy'):
    """Build a uniform prior for one parameter.

    Parameters
    ----------
    param_name : str
        Parameter name (used by PyMC RVs; unused for scipy/numpyro).
    min, max : float or array_like
        Inclusive bounds. A length-1 array is stored as a Python
        float. A longer array stays vectorized on the scipy path.
    stats_pkg : {'scipy', 'pymc', 'numpyro'}, optional
        Statistics backend.

    Returns
    -------
    prior
        Frozen scipy dist, PyMC RV, or NumPyro distribution.
    """
    # A length-1 bound is one number. A longer array stays vectorized
    # on the scipy path; NumPyro and PyMC still need scalars.
    lo = np.asarray(min, dtype=float)
    hi = np.asarray(max, dtype=float)
    if lo.size == 1:
        lo = float(lo.reshape(-1)[0])
    if hi.size == 1:
        hi = float(hi.reshape(-1)[0])
    if stats_pkg == 'scipy':
        return scipy.stats.uniform(loc=lo, scale=hi - lo)
    elif stats_pkg == 'pymc':
        return pm.Uniform(param_name, lower=lo, upper=hi)
    elif stats_pkg == 'numpyro':
        import numpyro.distributions as dist
        return dist.Uniform(float(lo), float(hi))
    _unsupported_stats_pkg(stats_pkg)


def make_norm_gen(param_name, mean, std, stats_pkg='scipy'):
    """Build a normal prior for one parameter.

    Parameters
    ----------
    param_name : str
        Parameter name (used by PyMC RVs; unused for scipy/numpyro).
    mean, std : float
        Mean and standard deviation.
    stats_pkg : {'scipy', 'pymc', 'numpyro'}, optional
        Statistics backend.

    Returns
    -------
    prior
        Frozen scipy dist, PyMC RV, or NumPyro distribution.
    """
    if stats_pkg == 'scipy':
        return scipy.stats.norm(loc=mean, scale=std)
    elif stats_pkg == 'pymc':
        return pm.Normal(param_name, mu=mean, sigma=std)
    elif stats_pkg == 'numpyro':
        import numpyro.distributions as dist
        return dist.Normal(float(mean), float(std))
    _unsupported_stats_pkg(stats_pkg)


def make_lognorm_gen(param_name, mean, std, stats_pkg='scipy'):
    """Make a natural-log normal distribution for a variable.

    The specified mean and std should be in the ln() space.

    Parameters
    ----------
    param_name : str
        Parameter name (used by PyMC RVs; unused for scipy/numpyro).
    mean, std : float
        Mean and std of the underlying normal in ln space.
    stats_pkg : {'scipy', 'pymc', 'numpyro'}, optional
        Statistics backend.

    Returns
    -------
    prior
        Frozen scipy dist, PyMC RV, or NumPyro distribution.
    """
    if stats_pkg == 'scipy':
        return scipy.stats.lognorm(s=std, scale=np.exp(mean))
    elif stats_pkg == 'pymc':
        return pm.LogNormal(param_name, mu=mean, sigma=std)
    elif stats_pkg == 'numpyro':
        import numpyro.distributions as dist
        return dist.LogNormal(float(mean), float(std))
    _unsupported_stats_pkg(stats_pkg)


def make_log10norm_gen(param_name, mean_in_log10, std_in_log10,
                       stats_pkg='scipy'):
    """Scale lognorm from natural log to base 10.

    Note the mean and std should be in the log10() space already.

    Parameters
    ----------
    param_name : str
        Parameter name (used by PyMC RVs; unused for scipy/numpyro).
    mean_in_log10 : float
        Mean of the underlying log10 gaussian.
    std_in_log10 : float
        Std of the underlying log10 gaussian.
    stats_pkg : {'scipy', 'pymc', 'numpyro'}, optional
        Statistics backend.

    Returns
    -------
    prior
        Frozen scipy dist, PyMC RV, or NumPyro distribution.
    """
    # Convert mean and std from log10 to ln.
    mu_ln = mean_in_log10 * np.log(10)
    sigma_ln = std_in_log10 * np.log(10)
    if stats_pkg == 'scipy':
        return scipy.stats.lognorm(s=sigma_ln, scale=np.exp(mu_ln))
    elif stats_pkg == 'pymc':
        return pm.LogNormal(param_name, mu=mu_ln, sigma=sigma_ln)
    elif stats_pkg == 'numpyro':
        import numpyro.distributions as dist
        return dist.LogNormal(float(mu_ln), float(sigma_ln))
    _unsupported_stats_pkg(stats_pkg)


def make_truncnorm_gen(param_name, mean, std, lo_cut, hi_cut,
                       stats_pkg='scipy'):
    """Build a truncated-normal prior (cuts in units of sigma).

    Parameters
    ----------
    param_name : str
        Parameter name (used by PyMC RVs; unused for scipy/numpyro).
    mean, std : float
        Untruncated mean and standard deviation.
    lo_cut, hi_cut : float
        Truncation bounds in units of ``std`` relative to ``mean``.
    stats_pkg : {'scipy', 'pymc', 'numpyro'}, optional
        Statistics backend.

    Returns
    -------
    prior
        Frozen scipy dist, PyMC RV, or NumPyro distribution.
    """
    if stats_pkg == 'scipy':
        return scipy.stats.truncnorm(lo_cut, hi_cut, loc=mean, scale=std)
    elif stats_pkg == 'pymc':
        return pm.TruncatedNormal(
            param_name, mu=mean, sigma=std, lower=lo_cut, upper=hi_cut
        )
    elif stats_pkg == 'numpyro':
        import numpyro.distributions as dist
        # NumPyro uses absolute truncation bounds.
        return dist.TruncatedNormal(
            float(mean), float(std),
            low=float(mean + lo_cut * std),
            high=float(mean + hi_cut * std),
        )
    _unsupported_stats_pkg(stats_pkg)


def make_truncnorm_gen_with_bounds(param_name, mean, std, low_bound,
                                   hi_bound, stats_pkg='scipy'):
    """Build a truncated-normal prior with absolute bounds.

    Parameters
    ----------
    param_name : str
        Parameter name (used by PyMC RVs; unused for scipy/numpyro).
    mean, std : float
        Untruncated mean and standard deviation.
    low_bound, hi_bound : float
        Absolute truncation bounds (same units as mean).
    stats_pkg : {'scipy', 'pymc', 'numpyro'}, optional
        Statistics backend.

    Returns
    -------
    prior
        Frozen scipy dist, PyMC RV, or NumPyro distribution.
    """
    assert hi_bound > low_bound
    clipped_mean = min(max(mean, low_bound), hi_bound)

    if clipped_mean == low_bound:
        low_sigma = -0.01 * std
        hi_sigma = (hi_bound - clipped_mean) / std
    elif clipped_mean == hi_bound:
        low_sigma = (low_bound - clipped_mean) / std
        hi_sigma = 0.01 * std
    else:
        low_sigma = (low_bound - clipped_mean) / std
        hi_sigma = (hi_bound - clipped_mean) / std

    if stats_pkg == 'scipy':
        return scipy.stats.truncnorm(
            low_sigma, hi_sigma, loc=clipped_mean, scale=std
        )
    elif stats_pkg == 'pymc':
        return pm.TruncatedNormal(
            param_name, mu=clipped_mean, sigma=std,
            lower=low_sigma, upper=hi_sigma
        )
    elif stats_pkg == 'numpyro':
        import numpyro.distributions as dist
        return dist.TruncatedNormal(
            float(clipped_mean), float(std),
            low=float(low_bound), high=float(hi_bound),
        )
    _unsupported_stats_pkg(stats_pkg)


def make_t0_gen(param_name, t, mag, stats_pkg='scipy'):
    """Get a t0 prior byfinding the brightest point
    and then searching days where flux is higher than 80% of this peak.
    Then return a uniform prior. 
    """
    mag_min = np.min(mag)  # min mag = brightest
    delta_mag = np.max(mag) - mag_min
    idx = np.where(mag < (mag_min + (0.2 * delta_mag)))[0]
    t0_min = t[idx].min()
    t0_max = t[idx].max()

    # Pad by and extra 40% in case of gaps.
    t0_min -= 0.4 * (t0_max - t0_min)
    t0_max += 0.4 * (t0_max - t0_min)

    return make_gen(param_name, t0_min, t0_max, stats_pkg=stats_pkg)

def make_mag_base_gen(param_name, mag, stats_pkg='scipy'):
    """
    Make a prior for baseline magnitude using the data.
    """
    mean, med, std = sigma_clipped_stats(mag, sigma_lower=2, sigma_upper=4)
    
    gen = make_truncnorm_gen(param_name, mean, 3 * std, -5, 5, stats_pkg=stats_pkg)

    return gen

def make_mag_src_gen(param_name, mag, stats_pkg='scipy'):
    """
    Make a prior for source magnitude using the data.
    Allow negative blending.
    """
    mean, med, std = sigma_clipped_stats(mag, sigma_lower=2, sigma_upper=4)

    gen = make_gen(param_name, mean - 1, mean + 5, stats_pkg=stats_pkg) 

    return gen


def make_xS0_gen(param_name, pos, verbose = False, stats_pkg='scipy'):
    posmin = pos.min() - 5 * pos.std()
    posmax = pos.max() + 5 * pos.std()

    if verbose:
        print('make_xS0_gen')
        print('posmin : ', posmin)
        print('posmax : ', posmax)
        print('         ')
    return make_gen(param_name, posmin, posmax, stats_pkg=stats_pkg)

def make_xS0_norm_gen(param_name, pos, verbose = False, stats_pkg='scipy'):
    posmid = 0.5 * (pos.min() + pos.max())
    poswidth = np.abs(pos.max() - pos.min())

    if verbose:
        print('make_xS0_norm_gen')
        print('posmid : ', posmid)
        print('poswidth : ', poswidth)
        print('         ')
    return make_norm_gen(param_name, posmid, poswidth, stats_pkg=stats_pkg)


def make_muS_EN_gen(param_name, t, pos, scale_factor=100.0, verbose = False, stats_pkg='scipy'):
    """Get an approximate muS search range by looking at the best fit
    straight line to the astrometry. Then allows lots of free space.

    Parameters
    ----------
    t: 
        array of times in days
    pos: 
        array of positions in arcsec

    Returns
    -------
    gen:
        uniform generator for velocity in mas/yr
    """
    # Convert t to years temporarily.
    t_yr = t / mmodel.days_per_year

    # Reshaping stuff... convert (1,N) array into (N,) array
    if (t_yr.ndim == 2 and t_yr.shape[0] == 1):
        t_yr = t_yr.reshape(len(t_yr[0]))
        pos = pos.reshape(len(pos[0]))

    par, cov = np.polyfit(t_yr, pos, 1, cov=True)
    vel = par[0] * 1e3  # mas/yr
    vel_err = (cov[0][0] ** 0.5) * 1e3  # mas/yr

    vel_lo = vel - scale_factor * vel_err
    vel_hi = vel + scale_factor * vel_err

    if verbose:
        print('make_muS_EN_gen')
        print('vel_lo : ', vel_lo)
        print('vel_hi : ', vel_hi)
        print('         ')
    return make_gen(param_name, vel_lo, vel_hi, stats_pkg=stats_pkg)


def make_muS_EN_gen_from_pm(param_name, pm, scale_factor=100.0, verbose=False,
                            stats_pkg='scipy'):
    """
    Source proper-motion prior from a measured proper motion (e.g. Gaia).

    JAX-fitter twin of :func:`bagle.model_fitter.make_muS_EN_gen_from_pm`
    (Mace Huston): a normal prior centred on the measured value with width
    ``scale_factor`` times its uncertainty.

    Parameters
    ----------
    param_name : str
        Prior name (``'muS_E'`` or ``'muS_N'``).
    pm : tuple of float
        ``(value, uncertainty)`` in mas/yr.
    scale_factor : float, optional
        Prior width in units of the uncertainty.
    verbose : bool, optional
        Print the prior centre and width.
    stats_pkg : str, optional
        Distribution package (see :func:`make_norm_gen`).

    Returns
    -------
    gen
        Normal generator for the proper motion in mas/yr.
    """
    vel, vel_err = pm

    if verbose:
        print('make_muS_EN_gen_from_pm')
        print('vel : ', vel)
        print('vel_1sigma : ', scale_factor * vel_err)
        print('         ')

    return make_norm_gen(param_name, vel, scale_factor * vel_err,
                         stats_pkg=stats_pkg)


def make_muS_EN_norm_gen(param_name, t, pos, n_use=None, scale_factor=10.0, stats_pkg='scipy'):
    """Get an approximate muS search range by looking at the best fit
    straight line to the astrometry. Then allows lots of free space.

    Parameters
    ----------
    t: 
        array of times in days
    pos: 
        array of positions in arcsec

    Returns
    -------
    gen:
        uniform generator for velocity in mas/yr
    """
    # Convert t to years temporarily.
    t_yr = t / mmodel.days_per_year
    if n_use is None:
        par, cov = np.polyfit(t_yr, pos, 1, cov=True)
    else:
        print(t_yr)
        print(t_yr[-n_use:])
        par, cov = np.polyfit(t_yr[-n_use:], pos[-n_use:], 1, cov=True)
    vel = par[0] * 1e3  # mas/yr
    vel_err = (cov[0][0] ** 0.5) * 1e3  # mas/yr

    print('make_muS_EN_norm_gen')
    print('vel : ', vel)
    print('vel_1sigma : ', scale_factor * vel_err)
    print('         ')
    return make_norm_gen(param_name, vel, scale_factor * vel_err, stats_pkg=stats_pkg)


def calc_muS_EN_norm_gen(t, pos, n_use=None):
    """Get an approximate muS search range by looking at the best fit
    straight line to the astrometry. Then allows lots of free space.

    Inputs
    ------
    t: array of times in days
    pos: array of positions in arcsec

    Return
    ------
    uniform generator for velocity in mas/yr
    """
    # Convert t to years temporarily.
    t_yr = t / mmodel.days_per_year
    if n_use is None:
        par, cov = np.polyfit(t_yr, pos, 1, cov=True)
    else:
        print(t_yr)
        print(t_yr[-n_use:])
        par, cov = np.polyfit(t_yr[-n_use:], pos[-n_use:], 1, cov=True)
    vel = par[0] * 1e3  # mas/yr
    vel_err = (cov[0][0] ** 0.5) * 1e3  # mas/yr

    return vel


def make_invgamma_gen(param_name, t_arr, stats_pkg='scipy'):
    """Build an inverse-gamma prior from a time array.

    Parameters
    ----------
    param_name : str
        Parameter name (used by PyMC RVs; unused for scipy/numpyro).
    t_arr : array_like
        Time array used to set inv-gamma shape/scale.

    Returns
    -------
    prior
        Frozen scipy dist, PyMC RV, or NumPyro distribution.
    """
    a, b = compute_invgamma_params(t_arr)

    if stats_pkg == 'scipy':
        return scipy.stats.invgamma(a, scale=b)
    elif stats_pkg == 'pymc':
        return pm.InverseGamma(param_name, alpha=a, beta=b)
    elif stats_pkg == 'numpyro':
        import numpyro.distributions as dist
        return dist.InverseGamma(float(a), rate=float(b))
    _unsupported_stats_pkg(stats_pkg)


def compute_invgamma_params(t_arr):
    """Based on function of same name from  Fran Bartolic's ``caustic`` package:

    https://github.com/fbartolic/caustic

    Returns parameters of an inverse gamma distribution s.t.
     * 1% of total prob. mass is assigned to values of :math:`t < t_{min}` and
     * 1% of total prob. masss  to values greater than t_{tmax}.
 
    `t_{min}` is defined to be the median spacing between consecutive
    data points in the time series and t_{max} is the total duration
    of the time series.
    
    Parameters
    ----------
    t_arr : array
        Array of times

    Returns
    -------
    invgamma_a, invgamma_b : float (?)
        The parameters a,b of the inverse gamma function.

    """
    def solve_for_params(params, x_min, x_max):
        lower_mass = 0.01
        upper_mass = 0.99

        # Trial parameters
        alpha, beta = params

        # Equation for the roots defining params which satisfy the constraint
        cdf_l = scipy.stats.invgamma.cdf(x_min, alpha, scale=beta) - lower_mass,
        cdf_u = scipy.stats.invgamma.cdf(x_max, alpha, scale=beta) - upper_mass,

        return np.array([cdf_l, cdf_u]).reshape((2,))

    # Compute parameters for the prior on GP hyperparameters
    med_sep = np.median(np.diff(t_arr))
    tot_dur = t_arr[-1] - t_arr[0]
    invgamma_a, invgamma_b = scipy.optimize.fsolve(solve_for_params,
                                                   (0.001, 0.001),
                                                   (med_sep, tot_dur))

    return invgamma_a, invgamma_b

def make_piS(param_name, stats_pkg='scipy'):
    # piS prior comes from PopSyCLE:
    # We will assume a truncated normal distribution with only a small-side truncation at ~20 kpc.
    piS_mean = 0.1126  # mas
    piS_std = 0.0213  # mas
    piS_lo_cut = (0.05 - piS_mean) / piS_std  # sigma
    piS_hi_cut = 90.  # sigma

    return make_truncnorm_gen(param_name, piS_mean, piS_std, piS_lo_cut, piS_hi_cut, stats_pkg=stats_pkg)


def weighted_quantile(values, quantiles, sample_weight=None,
                      values_sorted=False, old_style=False, stats_pkg='scipy'):
    """ Very close to numplt.percentile, but supports weights.
    
    Parameters
    ----------
    values: 
        numplt.array with data
    quantiles: 
        array-like with many quantiles needed
    sample_weight:  
        array-like of the same length as `array`
    values_sorted: bool, 
        if True, then will avoid sorting of initial array
    old_style: 
        if True, will correct output to be consistent with numplt.percentile.
   
    Returns
    -------
    arr:
        numplt.array with computed quantiles.

    Notes 
    -----

    .. note:: quantiles should be in [0, 1]!
    """
    values = np.array(values)
    quantiles = np.array(quantiles)
    if sample_weight is None:
        sample_weight = np.ones(len(values))
    sample_weight = np.array(sample_weight)
    assert np.all(quantiles >= 0) and np.all(
        quantiles <= 1), 'quantiles should be in [0, 1]'

    if not values_sorted:
        sorter = np.argsort(values)
        values = values[sorter]
        sample_weight = sample_weight[sorter]

    weighted_quantiles = np.cumsum(sample_weight) - 0.5 * sample_weight
    if old_style:
        # To be convenient with np.percentile
        weighted_quantiles -= weighted_quantiles[0]
        weighted_quantiles /= weighted_quantiles[-1]
    else:
        weighted_quantiles /= np.sum(sample_weight)

    return np.interp(quantiles, weighted_quantiles, values)

def split_param_filter_index1(s):
    """
    Split a parameter name into the <string><number> components
    where <string> is the parameter name and <number> is the filter
    index (1-based). If there is no number at the end for a filter
    index, then return None for the second argument.

    Returns
    -------
    param_name : str
        The name of the parameter.
    filt_index : int (or None)
        The 1-based filter index. A trailing integer of 1 or more
        is the index, including 10 and 20. A trailing 0 is part of
        the name (``t0``, ``u0``).

    """
    end = len(s)
    while end > 0 and s[end - 1].isdigit():
        end -= 1
    digits = s[end:]
    if not digits:
        return s, None
    # A leading 0 in the digit run is part of the name (t0, gp_log_S0).
    # The digits after that 0 are the filter (gp_log_S01 -> S0, filter 1).
    # 10 and 20 have no leading 0, so the whole run is the filter.
    rest = digits.lstrip('0')
    if not rest:
        return s, None
    filt_index = int(rest)
    if filt_index < 1:
        return s, None
    return s[:end + (len(digits) - len(rest))], filt_index

def generate_params_dict(params, fitter_param_names):
    """
    Take a list, dictionary, or astropy Row of fit parameters
    and extra parameters and convert it into a well-formed dictionary 
    that can be fed straight into a model object.

    The output object will only contain parameters specified
    by name in fitter_param_names. Multi-filter photometry
    parameters are treated specially and grouped together into an
    array such as ['mag_src'] = [mag_src1, mag_src2].

    Parameters
    ----------
    params : list, dict, Row
        Contains values of parameters. Note that if the
        params are in a list, they need to be in the same
        order as fitter_param_names. If the params are in 
        a dict or Row, then order is irrelevant.

    fitter_param_names : list
        The names of the parameters that will be
        delivered, in order, in the output. 

    Returns
    -------
    params_dict : dict
        Dictionary of the parameter names and values.

    """
    skip_list = ['weights', 'logLike', 'add_err', 'mult_err']
    multi_list = ['mag_src', 'mag_base', 'b_sff', 'mag_src_pri', 'mag_src_sec', 'fratio_bin', 'dmag_Lp_Ls',
                  'dmag_Lp_Lt', 'gamma', 'gamma_pri', 'gamma_sec']
    multi_dict = ['gp_log_rho', 'gp_log_S0', 'gp_log_sigma', 'gp_rho', 'gp_log_omega0_S0',
                  'gp_log_omega04_S0', 'gp_log_omega0', 'gp_log_jit_sigma']
    
    params_dict = {}
    for i, param_name in enumerate(fitter_param_names):
        # Skip some parameters.
        if any([x in param_name for x in skip_list]):
            continue
        if isinstance(params, (dict, Row)):
            key = param_name
        else:
            key = i

        # Check to see if this is a multi-filter parameter. None if not.
        filt_param, filt_idx = split_param_filter_index1(param_name)

        # Handle global parameters (not filter dependent)
        if filt_idx == None:
            params_dict[param_name] = params[key]
        else:
            # Handle filter dependent parameters... 2 cases (list=required vs. dict=optional)
            
            if filt_param in multi_list:
                # Handle the filter-dependent fit parameters (required params).  
                # They need to be grouped as a list for input into a model.
                if filt_param not in params_dict:
                    params_dict[filt_param] = []
                    
                # Add this filter to our list.
                params_dict[filt_param].append(params[key])
            if filt_param in multi_dict:
                # Handle the optional filter-dependent fit parameters (required params).  
                # They need to be grouped as a dicionary for input into a model.
                if filt_param not in params_dict:
                    params_dict[filt_param] = {}

                # Add this filter to our dict. Note the switch to 0-based here.
                params_dict[filt_param][filt_idx-1] = params[key]

    return params_dict
                    

def generate_fixed_params_dict(data, fixed_param_names):
    """Collect the model's fixed (not fitted) constructor keywords from the data.

    Parameters
    ----------
    data : dict
        Data dictionary holding one entry per fixed parameter name.
    fixed_param_names : sequence of str or None
        Names of the model's fixed parameters. None or empty means the
        model has none.

    Returns
    -------
    param_dict : dict
        Fixed parameter name to its value in ``data``. Empty when there
        are no fixed parameters.

    Notes
    -----
    A missing ``obsLocation`` is skipped so the model default (Earth)
    applies. A missing ``n_outline`` is skipped so the FSPL / BFSPL
    constructor default (50) applies.
    """
    param_dict = {}
    for name in (fixed_param_names or []):
        # Optional fixed keys: use the constructor default when absent.
        if name == 'obsLocation' and 'obsLocation' not in data:
            continue
        if name == 'n_outline' and 'n_outline' not in data:
            continue
        param_dict[name] = data[name]

    return param_dict

########################################
### GENERAL USE AND SHARED FUNCTIONS ###
########################################

def pointwise_likelihood(data, model, filt_index=0):
    """Makes some plots to diagnose weirdness in GP fits.
    """
    # Get the data out.
    dat_t = data['t_phot' + str(filt_index + 1)]
    dat_m = data['mag' + str(filt_index + 1)]
    dat_me = data['mag_err' + str(filt_index + 1)]

    # Make models.
    # Decide if we sample the models at a denser time, or just the
    # same times as the measurements.
    pw_logL = np.zeros(len(dat_t))

    for tt, time in enumerate(dat_t):
        pw_logL[tt] = model.log_likely_photometry([dat_t[tt]], [dat_m[tt]], [dat_me[tt]], filt_index)

    return pw_logL

def debug_gp_nan(data, model, filt_index=0):
    """Makes some plots to diagnose weirdness in GP fits.
    """
    # Get the data out.
    dat_t = data['t_phot' + str(filt_index + 1)]
    dat_m = data['mag' + str(filt_index + 1)]
    dat_me = data['mag_err' + str(filt_index + 1)]

    # Make models.
    # Decide if we sample the models at a denser time, or just the
    # same times as the measurements.
    mod_m_out, mod_m_out_std = model.get_photometry_with_gp(dat_t, dat_m, dat_me, filt_index, dat_t)
    if mod_m_out is None:
        print('GP not working at prediction times!')
        mod_m_out = model.get_photometry(dat_t, filt_index)

    mod_m_at_dat, mod_m_at_dat_std = model.get_photometry_with_gp(dat_t, dat_m, dat_me, filt_index)
    bad_idx = np.nonzero(np.isnan(mod_m_at_dat))[0]
    print('Number of nan: ', str(len(bad_idx)))
    plt.figure(100, figsize=(10,10))
    plt.clf()
    plt.errorbar(dat_t, dat_m, yerr=dat_me, fmt='k.', alpha=0.2)
    plt.errorbar(dat_t[bad_idx], dat_m[bad_idx], yerr=dat_me[bad_idx], fmt='ro', alpha=1)
    plt.gca().invert_yaxis()
    plt.xlabel('Time')
    plt.ylabel('Mag')
    plt.savefig('nans.png')
    
    # Magnitude errors
    plt.figure(101, figsize=(6,6))
    plt.clf()
    plt.hist(dat_me, label='All', bins=np.linspace(0, np.max(dat_me), 50), alpha=0.5)
    plt.hist(dat_me[bad_idx], label='Bad', bins=np.linspace(0, np.max(dat_me), 50), alpha=0.5)
    plt.yscale('log')
    plt.xlabel('mag err')
    plt.legend()
    plt.savefig('nans_me_hist.png')
    
    # Difference between time of point N and point N-1.
    plt.figure(102, figsize=(6,6))
    plt.clf()
    plt.hist(dat_t[bad_idx] - dat_t[bad_idx-1], bins=np.logspace(-2, 2, 50), label='Bad', alpha=0.5)
    plt.hist(dat_t[1:] - dat_t[:-1], bins=np.logspace(-2, 2, 50), label='All', alpha=0.5)
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('delta t (days)')
    plt.legend()
    plt.savefig('nans_deltat_hist.png')


def make_sed_distance_gen(csv_file, prob_col='P_SEDdust_XP',
                          param='dS', distance_unit='kpc'):
    """
    Build a source-distance or source-parallax prior from a SED PDF.

    Copied from ``model_fitter.make_sed_distance_gen``. The CSV is the
    declens ``sed_distance_prior.py`` format: 0.1 kpc bins with
    ``D_lo_kpc`` / ``D_hi_kpc`` and a probability column that already
    sums to 1. This re-normalizes that column and returns a
    piecewise-constant PDF.

    For ``param='piS'``, each distance bin maps to parallax with
    pi_S = 1/D (D in kpc, pi_S in mas) and the bin probability is
    conserved.

    Parameters
    ----------
    csv_file : str
        Path to the SED distance-prior CSV.
    prob_col : str, optional
        Probability column. Default is ``P_SEDdust_XP``.
    param : {'dS', 'piS'}, optional
        ``'dS'`` is source distance; ``'piS'`` is source parallax in mas.
    distance_unit : {'pc', 'kpc'}, optional
        Unit of the returned distribution when ``param='dS'``. Ignored
        for ``param='piS'``.

    Returns
    -------
    dist : scipy.stats.rv_histogram
        Frozen distribution with ``pdf``, ``logpdf``, ``ppf``, and ``rvs``.
    """
    tab = Table.read(csv_file, format='ascii.csv')
    if prob_col not in tab.colnames:
        raise ValueError(
            f"Column '{prob_col}' not found in {csv_file}. "
            f"Available columns: {tab.colnames}")
    for edge_col in ('D_lo_kpc', 'D_hi_kpc'):
        if edge_col not in tab.colnames:
            raise ValueError(
                f"Column '{edge_col}' not found in {csv_file}.")
    if param not in ('dS', 'piS'):
        raise ValueError("param must be 'dS' or 'piS'.")

    d_lo = np.asarray(tab['D_lo_kpc'], dtype=float)
    d_hi = np.asarray(tab['D_hi_kpc'], dtype=float)
    prob = np.asarray(tab[prob_col], dtype=float)

    if len(prob) == 0:
        raise ValueError(f"No rows found in {csv_file}.")
    if np.any(~np.isfinite(prob)) or np.any(prob < 0):
        raise ValueError(
            f"Column '{prob_col}' must be finite and non-negative.")
    if np.sum(prob) <= 0:
        raise ValueError(
            f"Column '{prob_col}' has zero total probability.")
    if np.any(d_hi <= d_lo):
        raise ValueError("Each bin must have D_hi_kpc > D_lo_kpc.")
    if np.any(d_lo <= 0):
        raise ValueError(
            "Distance bins must be positive to convert to piS.")

    # Contiguous edges: [D_lo_0, D_lo_1, ..., D_lo_n, D_hi_n]
    bin_edges_kpc = np.append(d_lo, d_hi[-1])
    if not np.allclose(d_hi[:-1], d_lo[1:]):
        raise ValueError("Distance bins in the CSV must be contiguous.")

    # Probability per bin, then a density so the pdf integrates to 1.
    prob = prob / prob.sum()

    if param == 'piS':
        # pi_S (mas) = 1 / D (kpc). Reverse so the edges increase.
        bin_edges = 1.0 / bin_edges_kpc[::-1]
        prob = prob[::-1]
    elif distance_unit == 'pc':
        bin_edges = bin_edges_kpc * 1000.0
    elif distance_unit == 'kpc':
        bin_edges = bin_edges_kpc
    else:
        raise ValueError("distance_unit must be 'pc' or 'kpc'.")

    density = prob / np.diff(bin_edges)

    return scipy.stats.rv_histogram((density, bin_edges), density=True)


def make_fdfdt():
    """
    Unit-normal prior on the time derivative of the blend fraction.

    The scale is 1/365.25 so a draw of order 1 per year is order 1 per day
    after the caller converts.

    Returns
    -------
    dist : scipy.stats.rv_continuous
        Frozen normal with location 0 and scale ``1/365.25``.
    """
    return scipy.stats.norm(loc=0, scale=1 / 365.25)


def random_prob(generator, x):
    """
    Draw a prior value from a unit-interval sample and its log density.

    Parameters
    ----------
    generator : scipy.stats.rv_frozen
        Distribution with ``ppf`` and ``logpdf``.
    x : float
        Sample on [0, 1], as MultiNest passes into the prior.

    Returns
    -------
    value : float
        ``generator.ppf(x)``.
    ln_prob : float
        ``generator.logpdf(value)``.
    """
    value = generator.ppf(x)
    ln_prob = generator.logpdf(value)

    return value, ln_prob


def save_params(model, file):
    """
    Write model parameters to a text file.

    Filter-indexed names in ``fitter_param_names`` are written one line
    per filter. A length-1 sequence is printed as a scalar.

    Parameters
    ----------
    model : object
        Instantiated BAGLE model.
    file : file-like
        Open text file.

    Returns
    -------
    None
    """
    def get_param_value(pname):
        # East/North and log10(thetaE) are stored under a different name.
        if pname.endswith('_E') or pname.endswith('_N'):
            pname_act = pname[:-2]
        elif pname == 'log10_thetaE':
            pname_act = 'thetaE_amp'
        elif pname == 'thetaE':
            pname_act = 'thetaE_amp'
        else:
            pname_act = pname

        pvalue = getattr(model, pname_act)
        if pname.endswith('_E'):
            pvalue = pvalue[0]
        if pname.endswith('_N'):
            pvalue = pvalue[1]
        if pname == 'log10_thetaE':
            pvalue = np.log10(pvalue)

        return pvalue

    # One line per filter. A length-1 sequence stays a scalar.
    filt_names = set(getattr(model, 'filt_param_names', []) or [])
    for pname in model.fitter_param_names:
        fmt_str = '{0:s} = {1:.2f}'
        if pname.startswith('x'):
            fmt_str = '{0:s} = {1:.4f}'

        if pname == 'thetaE':
            pvalu = get_param_value(pname)
            print(f'thetaE = {np.around(pvalu, 2)}', file=file)
            continue

        if pname in filt_names:
            values = np.asarray(
                getattr(model, pname), dtype=float).reshape(-1)
        else:
            values = np.asarray(
                get_param_value(pname), dtype=float).reshape(-1)

        if values.size == 1:
            print(fmt_str.format(pname, float(values[0])), file=file)
            continue

        for rr, value in enumerate(values):
            print(fmt_str.format(f'{pname}{rr + 1}', float(value)),
                  file=file)

    for ff in range(len(model.phot_param_names)):
        pname = model.phot_param_names[ff]
        pvalu = np.array(get_param_value(pname))
        for rr in range(len(pvalu)):
            print(f'{pname + str(rr + 1)} = {np.around(pvalu[rr], 2)}',
                  file=file)

    for ff in range(len(model.additional_param_names)):
        pname = model.additional_param_names[ff]
        pvalu = get_param_value(pname)
        fmt_str = '{0:s} = {1:.2f}'
        if pname in multi_filt_params:
            for rr in range(len(pvalu)):
                print(fmt_str.format(pname + str(rr + 1), pvalu[rr]),
                      file=file)
        else:
            print(fmt_str.format(pname, pvalu), file=file)

    return None


def plot_params(model):
    """Print parameters
    """
    x0 = 0.05
    y0 = 0.95
    dy = 0.03

    fig = plt.figure(1, figsize=(10, 10))
    plt.subplots_adjust(left=0.1, top=0.95, bottom=0.05, right=0.95)
    ax_lab = fig.add_subplot(111)
    ax_lab.xaxis.set_visible(False)
    ax_lab.yaxis.set_visible(False)
    ax_lab.set_axis_off()

    ax_lab.text(x0, y0 - 0 * dy, 'Model Parameters:', fontsize=10)

    def get_param_value(pname):
        if pname.endswith('_E') or pname.endswith('_N'):
            pname_act = pname[:-2]
        elif pname == 'log10_thetaE':
            pname_act = 'thetaE_amp'
        elif pname == 'thetaE':
            pname_act = 'thetaE_amp'
        else:
            pname_act = pname

        pvalue = getattr(model, pname_act)
        #pdb.set_trace()
        if pname.endswith('_E'):
            pvalue = pvalue[0]
        if pname.endswith('_N'):
            pvalue = pvalue[1]
        if pname == 'log10_thetaE':
            pvalue = np.log10(pvalue)

        return pvalue

    # Filter-indexed names now live in fitter_param_names, so b_sff
    # and xS0_E are sequences. One line per filter, and a length-1
    # sequence is still printed as a scalar.
    filt_names = set(getattr(model, 'filt_param_names', []) or [])
    row = 0
    for pname in model.fitter_param_names:
        fmt_str = '{0:s} = {1:.2f}'
        if pname.startswith('x'):
            fmt_str = '{0:s} = {1:.4f}'

        if pname == 'thetaE':
            pvalu = get_param_value(pname)
            ax_lab.text(x0, y0 - (row + 1) * dy,
                    f'thetaE = {np.around(pvalu, 2)}',
                    fontsize=10)
            row += 1
            continue

        if pname in filt_names:
            values = np.asarray(getattr(model, pname), dtype=float).reshape(-1)
        else:
            values = np.asarray(get_param_value(pname), dtype=float).reshape(-1)

        if values.size == 1:
            ax_lab.text(x0, y0 - (row + 1) * dy,
                        fmt_str.format(pname, float(values[0])),
                        fontsize=10)
            row += 1
            continue

        for rr, value in enumerate(values):
            ax_lab.text(x0, y0 - (row + 1) * dy,
                        fmt_str.format(f'{pname}{rr + 1}', float(value)),
                        fontsize=10)
            row += 1
    nrow = row
    for ff in range(len(model.phot_param_names)):
        pname = model.phot_param_names[ff]
        pvalu = np.array(get_param_value(pname))
        fmt_str = '{0:s} = {1:.2f}'
        #pdb.set_trace()
        for rr in range(len(pvalu)):
            ax_lab.text(x0, y0 - (nrow + 1) * dy,
                        f'{pname + str(rr+1)} = {np.around(pvalu[rr], 2)}',
                        fontsize=10)
            nrow += 1


    #nrow = 0
    for ff in range(len(model.additional_param_names)):
        pname = model.additional_param_names[ff]
        pvalu = get_param_value(pname)
        fmt_str = '{0:s} = {1:.2f}'
        if pname in multi_filt_params:
            for rr in range(len(pvalu)):
                ax_lab.text(x0, y0 - (nrow + 1) * dy,
                            fmt_str.format(pname + str(rr + 1), pvalu[rr]),
                            fontsize=10)
                nrow += 1
        else:
            ax_lab.text(x0 + 0.5, y0 - (ff + 1) * dy,
                    fmt_str.format(pname, pvalu),
                    fontsize=10)
            nrow += 1

    return fig

def plot_photometry(data, model, input_model=None, dense_time=True, residuals=True,
                    filt_index=0, zoomx=None, zoomy=None, zoomy_res=None, mnest_results=None,
                    N_traces=50, gp=False, fitter=None):
    """Get the data out.
    """
    dat_t = data['t_phot' + str(filt_index + 1)]
    dat_m = data['mag' + str(filt_index + 1)]
    dat_me = data['mag_err' + str(filt_index + 1)]

    # Make models.
    # Decide if we sample the models at a denser time, or just the
    # same times as the measurements.
    if dense_time:
        # 1 day sampling over whole range
        #mod_t = np.arange(dat_t.min(), dat_t.max(), 0.1) #end model at last photometry data point
        obs_location = getattr(model, 'obsLocation', 'earth')
        if not isinstance(obs_location, str):
            obs_location = obs_location[filt_index]
        mod_t = _observer_limited_plot_times(
            dat_t, 2000, obs_location, step=0.1)

    else:
        mod_t = dat_t
    if gp:
        mod_m_out, mod_m_out_std = model.get_photometry_with_gp(dat_t, dat_m, dat_me, filt_index, mod_t)
        if mod_m_out is None:
            print('GP not working at prediction times!')
            mod_m_out = model.get_photometry(mod_t, filt_index)
        mod_m_at_dat, mod_m_at_dat_std = model.get_photometry_with_gp(dat_t, dat_m, dat_me, filt_index)
        if mod_m_at_dat is None:
            print('GP not working at data times!')
            mod_m_at_dat = model.get_photometry(dat_t, filt_index)
    else:
        mod_m_out = model.get_photometry(mod_t, filt_index)
        mod_m_at_dat = model.get_photometry(dat_t, filt_index)
        
    # Input Model
    if input_model != None:
        mod_m_in = input_model.get_photometry(mod_t, filt_index)

#    fig = plt.figure(1, figsize=(15,15))
    fig = plt.figure(1, figsize=(10,10))
    plt.clf()
#    plt.subplots_adjust(bottom=0.2, left=0.2)
    plt.subplots_adjust(bottom=0.2, left=0.3)

    # Decide if we are plotting residuals
    if residuals:
#        f1 = plt.gcf().add_axes([0.1, 0.3, 0.8, 0.6])
#        f1 = plt.gcf().add_axes([0.1, 0.35, 0.8, 0.55])
#        f2 = plt.gcf().add_axes([0.1, 0.1, 0.8, 0.2])
        f1 = plt.gcf().add_axes([0.2, 0.45, 0.7, 0.45])
        f2 = plt.gcf().add_axes([0.2, 0.15, 0.7, 0.25])
    else:
        plt.gca()

    #####
    # Data
    #####
    f1.errorbar(dat_t, dat_m, yerr=dat_me, fmt='k.', alpha=0.2, label='Data')
    if input_model != None:
        f1.plot(mod_t, mod_m_in, 'g-', label='Input')
    f1.plot(mod_t, mod_m_out, 'r-', label='Model')
    if gp and mod_m_out_std is not None:
        f1.fill_between(mod_t, mod_m_out+mod_m_out_std, mod_m_out-mod_m_out_std, 
                        color='r', alpha=0.3, edgecolor="none")
    f1.set_ylabel('I (mag)')
    f1.invert_yaxis()
    f1.set_title('Input Data and Output Model')
    f1.get_xaxis().set_visible(False)
    f1.set_xlabel('t - t0 (days)')
    f1.legend()
    if zoomx is not None:
        f1.set_xlim(zoomx[0], zoomx[1])

    if zoomy is not None:
        f1.set_ylim(zoomy[0], zoomy[1])
    #####
    # Traces
    #####
    if mnest_results is not None:
        idx_arr = np.random.choice(np.arange(len(mnest_results['weights'])),
                                   p=mnest_results['weights'],
                                   size=N_traces)
        trace_times = []
        trace_magnitudes = []
        for idx in idx_arr:
            print('Trace draw {0}.'.format(idx))
#            # FIXME: This doesn't work if there are additional_param_names in the model
#            # You will have extra arguments when passing in **params_dict into the model class.
#            # FIXME 2: there needs to be a way to deal with multiples in additional_param_names
#            params_dict = generate_params_dict(mnest_results[idx],
#                                               mnest_results.colnames)
#            
#            trace_mod = model.__class__(**params_dict,
#                                        raL=model.raL,
#                                        decL=model.decL)

            trace_mod = fitter.get_model(mnest_results[idx])

            if gp:
                trace_mag, trace_mag_std = trace_mod.get_photometry_with_gp(dat_t, dat_m, dat_me, filt_index, mod_t)
                if trace_mag_std is None:
                    print('GP is not working at model times!')
                    continue
            else:
                trace_mag = trace_mod.get_photometry(mod_t, filt_index)

            trace_times.append(mod_t)
            trace_magnitudes.append(trace_mag)
#            f1.plot(mod_t, trace_mag,
#                    color='c',
#                    alpha=0.5,
#                    linewidth=1,
#                    zorder=-1)
            f1.plot(mod_t, trace_mag,
                    color='c',
                    alpha=0.5,
                    linewidth=1)
#            import pdb
#            pdb.set_trace()
    #####
    # Residuals
    #####
    if residuals:
        f1.sharex(f2)
        f2.errorbar(dat_t, dat_m - mod_m_at_dat,
                    yerr=dat_me, fmt='k.', alpha=0.2)
        f2.axhline(0, linestyle='--', color='r')
        f2.set_xlabel('Time (HJD)')
        f2.set_ylabel('Obs - Mod')
        if zoomx is not None:
            f2.set_xlim(zoomx[0], zoomx[1])
        if zoomy is not None:
            f2.set_ylim(zoomy[0], zoomy[1])
        if zoomy_res is not None:
            f2.set_ylim(zoomy_res[0], zoomy_res[1])

    return fig


def plot_photometry_gp(data, model, input_model=None, dense_time=True, residuals=True,
                    filt_index=0, zoomx=None, zoomy=None, zoomy_res=None, mnest_results=None,
                       N_traces=50, gp=False, fitter=None):

    gs_kw = dict(height_ratios=[1,2,1])
    fig, (ax1, ax2, ax3) = plt.subplots(nrows=3, ncols=1, sharex=True, 
                                        figsize=(15,15),
                                        gridspec_kw=gs_kw)
#    plt.clf()
    plt.subplots_adjust(bottom=0.1, left=0.1)

    # Get the data out.
    dat_t = data['t_phot' + str(filt_index + 1)]
    dat_m = data['mag' + str(filt_index + 1)]
    dat_me = data['mag_err' + str(filt_index + 1)]

    # Make models.
    # Decide if we sample the models at a denser time, or just the
    # same times as the measurements.
    if dense_time:
        # 1 day sampling over whole range
        #mod_t = np.arange(dat_t.min(), dat_t.max(), 1)
        obs_location = getattr(model, 'obsLocation', 'earth')
        if not isinstance(obs_location, str):
            obs_location = obs_location[filt_index]
        mod_t = _observer_limited_plot_times(
            dat_t, 2000, obs_location, step=0.1)
    else:
        mod_t = dat_t

    mod_m_out_gp, mod_m_out_std_gp = model.get_photometry_with_gp(dat_t, dat_m, dat_me, filt_index, mod_t)
    mod_m_at_dat_gp, mod_m_at_dat_std_gp = model.get_photometry_with_gp(dat_t, dat_m, dat_me, filt_index)
    mod_m_out = model.get_photometry(mod_t, filt_index)
    mod_m_at_dat = model.get_photometry(dat_t, filt_index)
    if mod_m_out_gp is not None:
        # Input Model
        if input_model != None:
            mod_m_in = input_model.get_photometry(mod_t, filt_index)
    
        #####
        # Data only
        #####
        ax1.errorbar(dat_t, dat_m, yerr=dat_me, fmt='k.', alpha=0.2, label='Raw Data')
        ax1.set_ylabel('I (mag)')
        ax1.invert_yaxis()
        ax1.get_xaxis().set_visible(False)
        ax1.legend()
        
        #####
        # Data minus model (just GP)
        #####
        ax2.errorbar(dat_t, dat_m - (mod_m_at_dat_gp - mod_m_at_dat), yerr=dat_me, fmt='k.', alpha=0.2, label='Detrended data')
        ax2.plot(mod_t, mod_m_out, 'r-', label='Model', lw=1)
        ax2.set_ylabel('I (mag)')
        ax2.invert_yaxis()
        ax2.get_xaxis().set_visible(False)
        ax2.legend()
    
        #####
        # Data minus GP (just model/detrended data)
        #####
        ax3.axhline(y=0, color='dimgray', ls=':', alpha=0.8)
        ax3.errorbar(dat_t, dat_m - mod_m_at_dat, yerr=dat_me, fmt='k.', alpha=0.2, label='Correlated Noise')
        ax3.plot(mod_t, mod_m_out_gp - mod_m_out, 'r-', label='GP', lw=1, zorder=5000)
        ax3.set_ylabel('I (mag)')
        ax3.invert_yaxis()
        ax3.set_xlabel('Time (HJD)')
        ax3.legend()

        #####
        # Traces
        #####
        if mnest_results is not None:
            idx_arr = np.random.choice(np.arange(len(mnest_results['weights'])),
                                       p=mnest_results['weights'],
                                       size=N_traces)
            trace_times = []
            trace_magnitudes = []
            for idx in idx_arr:
                print('GP Trace draw {0}.'.format(idx))
                
                trace_mod = fitter.get_model(mnest_results[idx])

                trace_mag, trace_mag_std = trace_mod.get_photometry_with_gp(dat_t, dat_m, dat_me, filt_index, mod_t)
                if trace_mag_std is None:
                    print('GP is not working at model times!')
                    continue
    
                trace_times.append(mod_t)
                trace_magnitudes.append(trace_mag)
                ax3.plot(mod_t, trace_mag - mod_m_out,
                         color='c',
                         alpha=0.8,
                         linewidth=1)
        
        if zoomx is not None:
            ax1.set_xlim(zoomx[0], zoomx[1])
            ax2.set_xlim(zoomx[0], zoomx[1])
            ax3.set_xlim(zoomx[0], zoomx[1])
        if zoomy is not None:
            ax1.set_ylim(zoomy[0], zoomy[1])
            ax2.set_ylim(zoomy[0], zoomy[1])
        if zoomy_res is not None:
            ax3.set_ylim(zoomy_res[0], zoomy_res[1])
    
        return fig
    else:    
        return None

def _scan_frame_to_sky(along_scan, across_scan, scan_angle):
    angle = np.deg2rad(scan_angle)
    return (along_scan * np.sin(angle) - across_scan * np.cos(angle),
            along_scan * np.cos(angle) + across_scan * np.sin(angle))


def _plot_scan_error_segments(ax, x, y, al_err, scan_angle, ac_err=None,
                              colors='k'):
    angle = np.deg2rad(scan_angle)
    al_vectors = np.column_stack((np.sin(angle), np.cos(angle)))
    ac_vectors = np.column_stack((-np.cos(angle), np.sin(angle)))
    color_array = np.asarray(colors)

    for tt in range(len(x)):
        if isinstance(colors, str) or color_array.ndim == 1:
            color = colors
        else:
            color = color_array[tt]
        for errors, vectors in ((al_err, al_vectors), (ac_err, ac_vectors)):
            if errors is None:
                continue
            dx = errors[tt] * vectors[tt, 0]
            dy = errors[tt] * vectors[tt, 1]
            ax.plot([x[tt] - dx, x[tt] + dx],
                    [y[tt] - dy, y[tt] + dy], color=color)


def plot_astrometry(data, model, input_model=None, dense_time=True,
                    residuals=True, n_phot_sets=0, data_filt_index=0, filt_index=0,
                    mnest_results=None, N_traces=50, fitter=None,
                    zoomx=None, zoomy=None, zoomy_res=None):
    """Astrometry on the sky

    Parameters
    ----------
    data : dict
        Data dictionary.
    model : bagle.model.Model
        BAGLE microlens model class instance.
    data_filt_index : int
        Index number of the dataset.
    filt_index : int
        Filter index into the model object.
    zoomx, zoomy, zoomy_res : [float, float], optional
        Axis limits for the panels plotted against time: time range, position
        range (mas) and residual range (mas).
    """
    #### Get the data out. Input data should be in arcseconds; convert to milliarcseconds.
    dat_x = data['xpos' + str(data_filt_index + 1)] * 1e3
    dat_xe = data['xpos_err' + str(data_filt_index + 1)] * 1e3
    if data.get('ypos' + str(data_filt_index + 1)) is not None:
        dat_y = data['ypos' + str(data_filt_index + 1)] * 1e3
        dat_ye = data['ypos_err' + str(data_filt_index + 1)] * 1e3
        use_dat_y = np.any(np.isfinite(dat_y))
    else:
        use_dat_y=False
        dat_y, dat_ye = np.full_like(dat_x, np.nan), np.full_like(dat_x, np.nan)
    dat_t = data['t_ast' + str(data_filt_index + 1)]
    dat_scan_angle = data.get('scan_angle' + str(data_filt_index + 1))

    if (dat_xe.ndim == 2 and dat_xe.shape[0] == 1):
        dat_t = dat_t.reshape(len(dat_t[0]))
        dat_x = dat_x.reshape(len(dat_x[0]))
        dat_y = dat_y.reshape(len(dat_y[0]))
        dat_xe = dat_xe.reshape(len(dat_xe[0]))
        dat_ye = dat_ye.reshape(len(dat_ye[0]))

    ### Setup time arrays
    #
    # Decide if we sample the models at a denser time, or just the
    # same times as the measurements.
    if dense_time:
        # 1 day sampling over whole range
        t_mod = np.arange(dat_t.min(), dat_t.max(), 1)
    else:
        t_mod = dat_t

    # Long time
    # baseline = np.max((2*(dat_t.max() - dat_t.min()), 5*model.tE))
    # longtime = np.arange(model.t0 - baseline, model.t0 + baseline, 1)
    # Note: can't use arbitrary times for scanning telescope
    baseline = 3*(dat_t.max() - dat_t.min())
    obs_location = getattr(model, 'obsLocation', 'earth')
    if not isinstance(obs_location, str):
        obs_location = obs_location[filt_index]
    t_long = _observer_limited_plot_times(t_mod, baseline, obs_location)

    #### Models
    #
    # Model
    p_mod_lens_tdat = model.get_astrometry(dat_t, filt_idx=filt_index) # arcsec
    p_mod_lens_tmod = model.get_astrometry(t_mod, filt_idx=filt_index)
    p_mod_lens_tlon = model.get_astrometry(t_long, filt_idx=filt_index)

    p_mod_unlens_tdat = model.get_astrometry_unlensed(dat_t, filt_idx=filt_index) # arcsec
    p_mod_unlens_tmod = model.get_astrometry_unlensed(t_mod, filt_idx=filt_index)
    p_mod_unlens_tlon = model.get_astrometry_unlensed(t_long, filt_idx=filt_index)
    
    if dat_scan_angle is None:
        dat_y_for_plot = dat_y
        data_label = 'Data'
    else:
        scan_angle_rad = np.deg2rad(dat_scan_angle)
        scan_sin = np.sin(scan_angle_rad)
        scan_cos = np.cos(scan_angle_rad)
        p_mod_lens_tdat_scan = np.array(fconv.convert_astrometry_to_scan_frame(p_mod_lens_tdat[:,0],
                            p_mod_lens_tdat[:,1], dat_scan_angle)).T
        p_mod_unlens_tdat_scan = np.array(fconv.convert_astrometry_to_scan_frame(p_mod_unlens_tdat[:,0],
                            p_mod_unlens_tdat[:,1], dat_scan_angle)).T
        w_unit_vector = np.column_stack((scan_sin, scan_cos))
        z_unit_vector = np.column_stack((-scan_cos, scan_sin))
        if use_dat_y:
            dat_y_for_plot = dat_y
            data_label = 'Data'
        else:
            dat_y_for_plot = p_mod_lens_tdat_scan[:, 1] * 1e3
            data_label = 'Data (model AC)'
        dat_ra = dat_x*scan_sin - dat_y_for_plot*scan_cos
        dat_dec = dat_x*scan_cos + dat_y_for_plot*scan_sin

    def plot_scan_error_segments(ax, x, y, al_err, ac_err=None, colors='k'):
        for tt in range(len(dat_t)):
            color = colors if isinstance(colors, str) else colors[tt]
            for errors, unit_vectors in ((al_err, w_unit_vector),
                                         (ac_err, z_unit_vector)):
                if errors is None:
                    continue
                dx = errors[tt] * unit_vectors[tt, 0]
                dy = errors[tt] * unit_vectors[tt, 1]
                ax.plot([x[tt] - dx, x[tt] + dx],
                        [y[tt] - dy, y[tt] + dy], color=color)

    # Input model
    if input_model != None:
        p_in_lens_tmod = input_model.get_astrometry(t_mod, filt_idx=filt_index) # arcsec
        p_in_lens_tlon = input_model.get_astrometry(t_long, filt_idx=filt_index)
        p_in_unlens_tmod = input_model.get_astrometry_unlensed(
            t_mod, filt_idx=filt_index)
        p_in_unlens_tlon = input_model.get_astrometry_unlensed(
            t_long, filt_idx=filt_index)
            
        if dat_scan_angle is None:
            p_in_lens_tdat_scan = None
            p_in_unlens_tdat_scan = None
        else:
            p_in_lens_tdat = input_model.get_astrometry(dat_t, filt_idx=filt_index)
            p_in_unlens_tdat = input_model.get_astrometry_unlensed(
                dat_t, filt_idx=filt_index)
                
            p_in_lens_tdat_scan = np.array(fconv.convert_astrometry_to_scan_frame(p_in_lens_tdat[:,0],
                            p_in_lens_tdat[:,1], dat_scan_angle)).T
            p_in_unlens_tdat_scan = np.array(fconv.convert_astrometry_to_scan_frame(p_in_unlens_tdat[:,0],
                            p_in_unlens_tdat[:,1], dat_scan_angle)).T

    # Get trace models and positions if we will be plotting traces
    if mnest_results is None:
        N_traces = 0

    if N_traces > 0:
        idx_arr = np.random.choice(np.arange(len(mnest_results['weights'])),
                                   p=mnest_results['weights'],
                                   size=N_traces)
        trace_models = []
        p_tr_lens_tdat = []
        p_tr_lens_tmod = []
        p_tr_lens_tlon = []
        p_tr_lens_tdat_scan = []
        for idx in idx_arr:
            trace_model = fitter.get_model(mnest_results[idx])
            trace_models.append(trace_model)

            pos_tr = trace_model.get_astrometry(dat_t, filt_idx=filt_index)
            p_tr_lens_tdat.append(pos_tr)
            if dat_scan_angle is None:
                pos_tr_scan = None
                pos_tr_unlens_scan = None
            else:
                pos_tr_scan = np.array(fconv.convert_astrometry_to_scan_frame(
                    pos_tr[:,0], pos_tr[:,1], dat_scan_angle)).T
            p_tr_lens_tdat_scan.append(pos_tr_scan)

            pos_tr = trace_model.get_astrometry(t_mod, filt_idx=filt_index)
            p_tr_lens_tmod.append(pos_tr)
            
            pos_tr = trace_model.get_astrometry(t_long, filt_idx=filt_index) # arcsec
            p_tr_lens_tlon.append(pos_tr)

    #####
    # AST FIG 1: Plot On-Sky Astrometry
    #####
    # Setup figure
    fig_list = []
    plt.close(n_phot_sets + 1)
    fig = plt.figure(n_phot_sets + 1, figsize=(10, 10))  # PLOT 1
    fig_list.append(fig)
    plt.clf()
    
    # Data
    if dat_scan_angle is None:
        plt.errorbar(dat_x, dat_y, xerr=dat_xe, yerr=dat_ye,
                 fmt='k.', alpha=0.2, label='Data')
    else:
        plt.plot(dat_ra, dat_dec, 'k.', label=data_label)
        plot_scan_error_segments(plt.gca(), dat_ra, dat_dec, dat_xe,
                                 dat_ye if use_dat_y else None)

    # Model - usually from fitter
    plt.plot(p_mod_lens_tmod[:, 0] * 1e3, p_mod_lens_tmod[:, 1] * 1e3, 'r-', label='Model')

    # Input model
    if input_model != None:
        plt.plot(p_in_lens_tmod[:, 0] * 1e3, p_in_lens_tmod[:, 1] * 1e3, 'g-', label='Input Model')

    # Trace models
    for tt in range(N_traces):
        pos_tr = p_tr_lens_tmod[tt]
        plt.plot(pos_tr[:, 0] * 1e3, pos_tr[:, 1] * 1e3,
                 color='c', alpha=0.5, linewidth=1, zorder=-1)
        
    plt.gca().invert_xaxis()
    plt.xlabel(r'$\Delta \alpha^*$ (mas)')
    plt.ylabel(r'$\Delta \delta$ (mas)')
    plt.legend(fontsize=12)


    #####
    # Astrometry vs. time
    # x = RA, y = Dec
    #####

    ### AST FIG 2: X vs. time
    plt.close(n_phot_sets + 2)
    fig = plt.figure(n_phot_sets + 2, figsize=(10, 10))  # PLOT 2
    fig_list.append(fig)
    plt.clf()
    plt.subplots_adjust(bottom=0.25, left=0.25)

    # Decide if we're plotting residuals
    if residuals:
        f1 = plt.gcf().add_axes([0.15, 0.3, 0.8, 0.6])
        f2 = plt.gcf().add_axes([0.15, 0.1, 0.8, 0.2])
    else:
        f1 = plt.gca()

    # Data
    f1.errorbar(dat_t, dat_x, yerr=dat_xe, fmt='k.', alpha=0.2, label='Data')
    
    # Model
    if dat_scan_angle is None:
        f1.plot(t_mod, p_mod_lens_tmod[:, 0] * 1e3, 'r-', label='Model')
    else:
        f1.plot(dat_t, p_mod_lens_tdat_scan[:,0] * 1e3, 'r-', label='Model')
    
    # Input Model
    if input_model != None:
        if dat_scan_angle is None:
            f1.plot(t_mod, p_in_lens_tmod[:, 0] * 1e3, 'g-', label='Input Model')
        else:
            f1.plot(dat_t, p_in_lens_tdat_scan[:, 0] * 1e3, 'g-', label='Input Model')
            
    # Trace Plots
    for tt in range(N_traces):
        if dat_scan_angle is None:
            t_tr = t_mod
            pos_tr = p_tr_lens_tmod[tt]
        else:
            t_tr = dat_t
            pos_tr = p_tr_lens_tdat_scan[tt]
        f1.plot(t_tr, pos_tr[:, 0] * 1e3,
                color='c', alpha=0.5, linewidth=1, zorder=-1)

    f1.set_xlabel('t - t0 (days)')
    if dat_scan_angle is None:
        f1.set_ylabel(r'$\Delta \alpha^*$ (mas)')
    else:
        f1.set_ylabel(r'$\Delta w$ (mas)')
    f1.legend()
    if zoomx is not None:
        f1.set_xlim(zoomx[0], zoomx[1])
    if zoomy is not None:
        f1.set_ylim(zoomy[0], zoomy[1])

    if residuals:
        f1.get_xaxis().set_visible(False)
        f1.sharex(f2)
        if dat_scan_angle is None:
            x_resid = dat_x - p_mod_lens_tdat[:,0] * 1e3
        else:
            x_resid = dat_x - p_mod_lens_tdat_scan[:,0] * 1e3
        f2.errorbar(dat_t, x_resid,
                    yerr=dat_xe, fmt='k.', alpha=0.2)

        # Input model minus model, in the frame of the data.
        if input_model is not None:
            if dat_scan_angle is None:
                f2.plot(t_mod, (p_in_lens_tmod[:, 0] - p_mod_lens_tmod[:, 0]) * 1e3,
                        'g--')
            else:
                f2.plot(dat_t, (p_in_lens_tdat_scan[:, 0]
                                - p_mod_lens_tdat_scan[:, 0]) * 1e3, 'g--')

        f2.axhline(0, linestyle='--', color='r')
        f2.set_xlabel('Time (HJD)')
        f2.set_ylabel('Obs - Mod')
        if zoomx is not None:
            f2.set_xlim(zoomx[0], zoomx[1])
        if zoomy is not None:
            f2.set_ylim(zoomy[0], zoomy[1])
        if zoomy_res is not None:
            f2.set_ylim(zoomy_res[0], zoomy_res[1])

    ### AST FIG 3: Y vs. time
    plt.close(n_phot_sets + 3)
    fig = plt.figure(n_phot_sets + 3, figsize=(10, 10))  # PLOT 3
    fig_list.append(fig)
    plt.clf()
    plt.subplots_adjust(bottom=0.25, left=0.25)

    # Decide if we're plotting residuals
    if residuals:
        f1 = plt.gcf().add_axes([0.15, 0.3, 0.8, 0.6])
        f2 = plt.gcf().add_axes([0.15, 0.1, 0.8, 0.2])
    else:
        f1 = plt.gca()

    if use_dat_y:
        # Data
        f1.errorbar(dat_t, dat_y, yerr=dat_ye, fmt='k.', alpha=0.2, label='Data')
        
        # Model
        if dat_scan_angle is None:
            f1.plot(t_mod, p_mod_lens_tmod[:, 1] * 1e3, 'r-', label='Model')
        else:
            f1.plot(dat_t, p_mod_lens_tdat_scan[:, 1] * 1e3, 'r-', label='Model')
            
        # Input Model
        if input_model != None:
            if dat_scan_angle is None:
                f1.plot(t_mod, p_in_lens_tmod[:, 1] * 1e3, 'g-', label='Input')
            else:
                f1.plot(dat_t, p_in_lens_tdat_scan[:, 1] * 1e3, 'g-', label='Input')
            
        # Trace Plots
        for tt in range(N_traces):
            if dat_scan_angle is None:
                t_tr = t_mod
                pos_tr = p_tr_lens_tmod[tt]
            else:
                t_tr = dat_t
                pos_tr = p_tr_lens_tdat_scan[tt]
            f1.plot(t_tr, pos_tr[:, 1] * 1e3,
                    color='c', alpha=0.5, linewidth=1, zorder=-1)

        f1.set_xlabel('t - t0 (days)')
        if dat_scan_angle is None:
            f1.set_ylabel(r'$\Delta \delta$ (mas)')
        else:
            f1.set_ylabel(r'$\Delta z$ (mas)')
        f1.legend()
        if zoomx is not None:
            f1.set_xlim(zoomx[0], zoomx[1])
        if zoomy is not None:
            f1.set_ylim(zoomy[0], zoomy[1])

        if residuals:
            f1.get_xaxis().set_visible(False)
            f1.sharex(f2)
            if dat_scan_angle is None:
                y_resid = dat_y - p_mod_lens_tdat[:,1] * 1e3
            else:
                y_resid = dat_y - p_mod_lens_tdat_scan[:,1] * 1e3
            f2.errorbar(dat_t, y_resid,
                        yerr=dat_ye, fmt='k.', alpha=0.2)

            # Input model minus model, in the frame of the data.
            if input_model is not None:
                if dat_scan_angle is None:
                    f2.plot(t_mod, (p_in_lens_tmod[:, 1]
                                    - p_mod_lens_tmod[:, 1]) * 1e3, 'g--')
                else:
                    f2.plot(dat_t, (p_in_lens_tdat_scan[:, 1]
                                    - p_mod_lens_tdat_scan[:, 1]) * 1e3, 'g--')

            f2.axhline(0, linestyle='--', color='r')
            f2.set_xlabel('Time (HJD)')
            f2.set_ylabel('Obs - Mod')
            if zoomx is not None:
                f2.set_xlim(zoomx[0], zoomx[1])
            if zoomy is not None:
                f2.set_ylim(zoomy[0], zoomy[1])
            if zoomy_res is not None:
                f2.set_ylim(zoomy_res[0], zoomy_res[1])

    #####
    # Remove the unlensed motion (proper motion)
    # astrometry vs. time
    #
    # ALWAYS subtract the same proper motion.
    #####
    # Make the model unlensed points matched to the data.

    # Data
    if dat_scan_angle is None:
        x_mod_tdat = p_mod_unlens_tdat[:, 0]
        y_mod_tdat = p_mod_unlens_tdat[:, 1]
    else:
        x_mod_tdat = p_mod_unlens_tdat_scan[:, 0]
        y_mod_tdat = p_mod_unlens_tdat_scan[:, 1]
    x_no_pm = dat_x/1e3 - x_mod_tdat
    y_no_pm = dat_y_for_plot/1e3 - y_mod_tdat
    if dat_scan_angle is None:
        x_no_pm_sky, y_no_pm_sky = x_no_pm, y_no_pm
    else:
        x_no_pm_sky, y_no_pm_sky = fconv.convert_astrometry_to_scan_frame(
            x_no_pm, y_no_pm, dat_scan_angle, inverse=True)

    # Dense sampled model
    dp_tmod_unlens = p_mod_lens_tmod - p_mod_unlens_tmod
    if dat_scan_angle is None:
        x_mod_no_pm = dp_tmod_unlens[:, 0]
        y_mod_no_pm = dp_tmod_unlens[:, 1]
    else:
        dp_tdat_unlens = p_mod_lens_tdat_scan - p_mod_unlens_tdat_scan
        x_mod_no_pm = dp_tdat_unlens[:, 0]
        y_mod_no_pm = dp_tdat_unlens[:, 1]
    x_mod_no_pm_sky_tmod = dp_tmod_unlens[:, 0]
    y_mod_no_pm_sky_tmod = dp_tmod_unlens[:, 1]

    # Long time sampled model
    dp_tmod_unlens_longtime = p_mod_lens_tlon - p_mod_unlens_tlon # arcsec
    x_mod_no_pm_longtime = dp_tmod_unlens_longtime[:, 0] # arcsec
    y_mod_no_pm_longtime = dp_tmod_unlens_longtime[:, 1] # arcsec

    # Make the dense sampled model for the same plot for INPUT model
    if input_model != None:
        if dat_scan_angle is None:
            dp_tmod_unlens_in = p_in_lens_tmod - p_mod_unlens_tmod
            x_mod_no_pm_in = dp_tmod_unlens_in[:, 0]
            y_mod_no_pm_in = dp_tmod_unlens_in[:, 1]
        else:
            dp_tdat_unlens_in = p_in_lens_tdat_scan - p_in_unlens_tdat_scan
            x_mod_no_pm_in = dp_tdat_unlens_in[:, 0]
            y_mod_no_pm_in = dp_tdat_unlens_in[:, 1]

    if (x_no_pm.ndim == 2 and x_no_pm.shape[0] == 1):
        x_no_pm = x_no_pm.reshape(len(x_no_pm[0])) # arcsec
        y_no_pm = y_no_pm.reshape(len(y_no_pm[0])) # arcsec

    # Prep some colorbar stuff
    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=dat_t.min(), vmax=dat_t.max())
    smap = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    smap.set_array([])

    
    ##### AST FIG 4: Setup X - PM vs. t figure
    plt.close(n_phot_sets + 4)
    fig = plt.figure(n_phot_sets + 4, figsize=(10, 10))  # PLOT 4
    fig_list.append(fig)
    plt.clf()

    # Plot data
    plt.errorbar(dat_t, x_no_pm * 1e3, yerr=dat_xe,
                 fmt='k.', alpha=0.2, label='Data')

    # plot model
    if dat_scan_angle is None:
        plt.plot(t_mod, x_mod_no_pm * 1e3, 'r-', label='Model')
    else:
        plt.plot(dat_t, x_mod_no_pm * 1e3, 'r-', label='Model')

    # Trace models
    for tt in range(N_traces):
        if dat_scan_angle is None:
            pos_no_pm_tr = p_tr_lens_tmod[tt] - p_mod_unlens_tmod
            plt.plot(t_mod, pos_no_pm_tr[:, 0] * 1e3,
                color='c', alpha=0.5, linewidth=1, zorder=-1)
        else:
            pos_no_pm_tr = p_tr_lens_tdat_scan[tt] - p_mod_unlens_tdat_scan
            plt.plot(dat_t, pos_no_pm_tr[:, 0] * 1e3,
                color='c', alpha=0.5, linewidth=1, zorder=-1)

    # Input model
    if input_model != None:
        if dat_scan_angle is None:
            plt.plot(t_mod, x_mod_no_pm_in * 1e3, 'g-', label='Input')
        else:
            plt.plot(dat_t, x_mod_no_pm_in * 1e3, 'g-', label='Input')
        
    plt.xlabel('t - t0 (days)')
    if dat_scan_angle is None:
        plt.ylabel(r'$\Delta \alpha^*$ - $\Delta \alpha^*_{unlensed}$ (mas)')
    else:
        plt.ylabel(r'$\Delta w$ - $\Delta w_{unlensed}$ (mas)')
    plt.legend()
    if zoomx is not None:
        plt.xlim(zoomx[0], zoomx[1])
    if zoomy is not None:
        plt.ylim(zoomy[0], zoomy[1])

    ##### AST FIG 5: Setup Y - PM vs. t figure
    plt.close(n_phot_sets + 5)
    fig = plt.figure(n_phot_sets + 5, figsize=(10, 10))  # PLOT 5
    fig_list.append(fig)
    plt.clf()

    # Data
    plt.errorbar(dat_t, y_no_pm * 1e3,
                 yerr=dat_ye if use_dat_y else None,
                 fmt='k.', alpha=0.2, label=data_label)
    # Model
    if dat_scan_angle is None:
        plt.plot(t_mod, y_mod_no_pm * 1e3, 'r-', label='Model')
    else:
        plt.plot(dat_t, y_mod_no_pm * 1e3, 'r-', label='Model')

    # Trace models
    for tt in range(N_traces):
        if dat_scan_angle is None:
            pos_no_pm_tr = p_tr_lens_tmod[tt] - p_mod_unlens_tmod
            plt.plot(t_mod, pos_no_pm_tr[:, 1] * 1e3,
                color='c', alpha=0.5, linewidth=1, zorder=-1)
        else:
            pos_no_pm_tr = p_tr_lens_tdat_scan[tt] - p_mod_unlens_tdat_scan
            plt.plot(dat_t, pos_no_pm_tr[:, 1] * 1e3,
                color='c', alpha=0.5, linewidth=1, zorder=-1)

    # Input model
    if input_model != None:
        if dat_scan_angle is None:
            plt.plot(t_mod, y_mod_no_pm_in * 1e3, 'g-', label='Input')
        else:
            plt.plot(dat_t, y_mod_no_pm_in * 1e3, 'g-', label='Input')
        
    plt.xlabel('t - t0 (days)')
    if dat_scan_angle is None:
        plt.ylabel(r'$\Delta \delta$ - $\Delta \delta_{unlensed}$ (mas)')
    else:
        plt.ylabel(r'$\Delta z$ - $\Delta z_{unlensed}$ (mas)')
    plt.legend()
    if zoomx is not None:
        plt.xlim(zoomx[0], zoomx[1])
    if zoomy is not None:
        plt.ylim(zoomy[0], zoomy[1])

    ##### AST FIG 6: Setup X - PM vs. Y - PM
    plt.close(n_phot_sets + 6)
    fig = plt.figure(n_phot_sets + 6)  # PLOT 6
    fig_list.append(fig)
    plt.clf()

    # Data
    plt.scatter(x_no_pm_sky * 1e3, y_no_pm_sky * 1e3, c=dat_t,
                cmap=cmap, norm=norm, s=5, alpha=0.2)
    if dat_scan_angle is None:
        plt.errorbar(x_no_pm_sky * 1e3, y_no_pm_sky * 1e3,
                     xerr=dat_xe, yerr=dat_ye,
                     fmt='none', ecolor=smap.to_rgba(dat_t), alpha=0.2)
    else:
        plot_scan_error_segments(plt.gca(), x_no_pm_sky * 1e3,
                                 y_no_pm_sky * 1e3, dat_xe,
                                 dat_ye if use_dat_y else None,
                                 colors=smap.to_rgba(dat_t))
    # Model
    plt.scatter(x_mod_no_pm_sky_tmod * 1e3, y_mod_no_pm_sky_tmod * 1e3, c=t_mod, cmap=cmap,
                norm=norm, zorder=10)

    # Trace models
    for tt in range(N_traces):
        pos_no_pm_tr = p_tr_lens_tmod[tt] - p_mod_unlens_tmod
        plt.plot(pos_no_pm_tr[:, 0] * 1e3, pos_no_pm_tr[:, 1] * 1e3,
                color='c', alpha=0.5, linewidth=1, zorder=-1)

    plt.gca().invert_xaxis()
    plt.axis('equal')
    plt.xlabel(r'$\Delta \alpha^*$ - $\Delta \alpha^*_{unlensed}$ (mas)')
    plt.ylabel(r'$\Delta \delta$ - $\Delta \delta_{unlensed}$ (mas)')
    plt.colorbar()

    
    #####
    # Astrometry on the sky -- LONG TIME
    #####
    # AST FIG 7: X vs. Y
    plt.close(n_phot_sets + 7)
    fig = plt.figure(n_phot_sets + 7, figsize=(10, 10))  # PLOT 7
    fig_list.append(fig)
    plt.clf()

    # Data
    if dat_scan_angle is None:
        plt.errorbar(dat_x, dat_y, xerr=dat_xe, yerr=dat_ye,
                     fmt='k.', alpha=0.2, label='Data')
    else:
        plt.plot(dat_ra, dat_dec, 'k.', label=data_label)
        plot_scan_error_segments(plt.gca(), dat_ra, dat_dec, dat_xe,
                                 dat_ye if use_dat_y else None)

    # Model
    plt.plot(p_mod_lens_tlon[:, 0] * 1e3, p_mod_lens_tlon[:, 1] * 1e3, 'r-', label='Model')
    plt.plot(p_mod_unlens_tlon[:, 0] * 1e3, p_mod_unlens_tlon[:, 1] * 1e3, 'b:', label='Model unlensed')

    # Input model
    if input_model != None:
        plt.plot(p_in_lens_tlon[:, 0] * 1e3, p_in_lens_tlon[:, 1] * 1e3, 'g-', label='Input Model')

    # Trace models
    for tt in range(N_traces):
        plt.plot(p_tr_lens_tlon[tt][:, 0] * 1e3, p_tr_lens_tlon[tt][:, 1] * 1e3,
                color='c', alpha=0.5, linewidth=1, zorder=-1)

    plt.gca().invert_xaxis()
    plt.xlabel(r'$\Delta \alpha^*$ (mas)')
    plt.ylabel(r'$\Delta \delta$ (mas)')
    plt.legend(fontsize=12)


    # AST FIG 8: X vs. T longtime -- Proper motion removed
    plt.close(n_phot_sets + 8)
    fig = plt.figure(n_phot_sets + 8, figsize=(10, 10))  # PLOT 8
    fig_list.append(fig)
    plt.clf()

    # Data
    plt.errorbar(dat_t, x_no_pm * 1e3,
                 yerr=dat_xe, fmt='k.', alpha=0.2, label='Data')

    # model
    plt.plot(t_long, x_mod_no_pm_longtime * 1e3, 'r-', label='Model')
    
    # Trace models
    for tt in range(N_traces):
        pos_no_pm_tr = p_tr_lens_tlon[tt] - p_mod_unlens_tlon
        plt.plot(t_long, pos_no_pm_tr[:, 0] * 1e3,
                color='c', alpha=0.5, linewidth=1, zorder=-1)

    plt.xlabel('t - t0 (days)')
    plt.ylabel(r'$\Delta \alpha^*$ - $\Delta \alpha^*_{unlensed}$ (mas)')
    plt.legend()


    
    # AST FIG 9: Y vs. T longtime -- Proper motion removed
    plt.close(n_phot_sets + 9)
    fig = plt.figure(n_phot_sets + 9, figsize=(10, 10))  # PLOT 9
    fig_list.append(fig)
    plt.clf()

    # Data
    plt.errorbar(dat_t, y_no_pm_sky * 1e3,
                 yerr=dat_ye if use_dat_y else None,
                 fmt='k.', alpha=0.2, label=data_label)
    
    # Model
    plt.plot(t_long, y_mod_no_pm_longtime * 1e3, 'r-', label='Model')

    # Trace models
    for tt in range(N_traces):
        pos_no_pm_tr = p_tr_lens_tlon[tt] - p_mod_unlens_tlon
        plt.plot(t_long, pos_no_pm_tr[:, 1] * 1e3,
                 color='c', alpha=0.5, linewidth=1, zorder=-1)

    plt.xlabel('t - t0 (days)')
    plt.ylabel(r'$\Delta \delta$ (mas) - $\Delta \delta_{unlensed}$')
    plt.legend()
    if zoomx is not None:
        plt.xlim(zoomx[0], zoomx[1])
    if zoomy is not None:
        plt.ylim(zoomy[0], zoomy[1])

    if dat_scan_angle is None:
        pass
    else:
        plt.close(fig_list[7])
        plt.close(fig_list[8])
        fig_list[7] = None
        fig_list[8] = None

    # Astrometry on sky, proper motion removed, in Color-time
    # Prep some colorbar stuff
    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=t_long.min(), vmax=t_long.max())
    smap = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    smap.set_array([])

    # AST FIG 10: X - PM vs Y - PM
    plt.close(n_phot_sets + 10)
    fig = plt.figure(n_phot_sets + 10)  # PLOT 10
    fig_list.append(fig)
    plt.clf()

    # Data
    plt.scatter(x_no_pm_sky * 1e3, y_no_pm_sky * 1e3, c=dat_t,
                cmap=cmap, norm=norm, s=5, alpha=0.2)
    if dat_scan_angle is None:
        plt.errorbar(x_no_pm_sky * 1e3, y_no_pm_sky * 1e3,
                     xerr=dat_xe, yerr=dat_ye,
                     fmt='none', ecolor=smap.to_rgba(dat_t), alpha=0.2)
    else:
        plot_scan_error_segments(plt.gca(), x_no_pm_sky * 1e3,
                                 y_no_pm_sky * 1e3, dat_xe,
                                 dat_ye if use_dat_y else None,
                                 colors=smap.to_rgba(dat_t))
    plt.colorbar()

    # model
    plt.scatter(x_mod_no_pm_longtime * 1e3, y_mod_no_pm_longtime * 1e3,
                c=t_long, cmap=cmap, norm=norm, s=1)
 
    # Trace models
    for tt in range(N_traces):
        pos_no_pm_tr = p_tr_lens_tlon[tt] - p_mod_unlens_tlon
        plt.plot(pos_no_pm_tr[:, 0] * 1e3, pos_no_pm_tr[:, 1] * 1e3,
                color='c', alpha=0.5, linewidth=1, zorder=-1)

    plt.gca().invert_xaxis()
    plt.axis('equal')
    plt.xlabel(r'$\Delta \alpha^*$ (mas) - $\Delta \alpha^*_{unlensed}$')
    plt.ylabel(r'$\Delta \delta$ (mas) - $\Delta \delta_{unlensed}$')

    #####
    # Proper motion subtracted, parallax kept (and lensing kept).
    # Unlike the "remove_pm" / unlensed-subtracted panels above (which remove
    # PM + parallax), subtract only the no-parallax unlensed trajectory.
    #####
    p_linear_tdat = model.get_astrometry_unlensed_noparallax(dat_t, filt_idx=filt_index)
    if dat_scan_angle is None:
        x_keep_par = data['xpos' + str(data_filt_index + 1)] - p_linear_tdat[:, 0]
        y_keep_par = data['ypos' + str(data_filt_index + 1)] - p_linear_tdat[:, 1]
    else:
        p_linear_tdat_scan = np.array(fconv.convert_astrometry_to_scan_frame(
            p_linear_tdat[:, 0], p_linear_tdat[:, 1], dat_scan_angle)).T
        x_keep_par = data['xpos' + str(data_filt_index + 1)] - p_linear_tdat_scan[:, 0]
        if use_dat_y:
            y_keep_par = data['ypos' + str(data_filt_index + 1)] - p_linear_tdat_scan[:, 1]
        else:
            y_keep_par = np.full_like(x_keep_par, np.nan)

    if (x_keep_par.ndim == 2 and x_keep_par.shape[0] == 1):
        x_keep_par = x_keep_par.reshape(len(x_keep_par[0]))
        y_keep_par = y_keep_par.reshape(len(y_keep_par[0]))

    if dat_scan_angle is None:
        p_mod_keep_par_tmod = model.get_astrometry_pm_removed(t_mod, filt_idx=filt_index)
        p_mod_keep_par_tdat_scan = None
    else:
        p_mod_keep_par_tmod = None
        p_mod_keep_par_tdat = model.get_astrometry_pm_removed(dat_t, filt_idx=filt_index)
        p_mod_keep_par_tdat_scan = np.array(fconv.convert_astrometry_to_scan_frame(
            p_mod_keep_par_tdat[:, 0], p_mod_keep_par_tdat[:, 1], dat_scan_angle)).T
    if input_model is not None:
        if dat_scan_angle is None:
            p_in_keep_par_tmod = input_model.get_astrometry_pm_removed(t_mod, filt_idx=filt_index)
            p_in_keep_par_tdat_scan = None
        else:
            p_in_keep_par_tmod = None
            p_in_keep_par_tdat = input_model.get_astrometry_pm_removed(dat_t, filt_idx=filt_index)
            p_in_keep_par_tdat_scan = np.array(fconv.convert_astrometry_to_scan_frame(
                p_in_keep_par_tdat[:, 0], p_in_keep_par_tdat[:, 1], dat_scan_angle)).T

    p_tr_keep_par_tmod = []
    p_tr_keep_par_tdat_scan = []
    for tt in range(N_traces):
        if dat_scan_angle is None:
            trace_keep_par_tmod = trace_models[tt].get_astrometry_pm_removed(t_mod, filt_idx=filt_index)
            p_tr_keep_par_tmod.append(trace_keep_par_tmod)
            p_tr_keep_par_tdat_scan.append(None)
        else:
            p_tr_keep_par_tmod.append(None)
            trace_keep_par_tdat = trace_models[tt].get_astrometry_pm_removed(dat_t, filt_idx=filt_index)
            p_tr_keep_par_tdat_scan.append(np.array(fconv.convert_astrometry_to_scan_frame(
                trace_keep_par_tdat[:, 0], trace_keep_par_tdat[:, 1], dat_scan_angle)).T)

    # AST FIG 11: RA vs time -- PM removed, parallax kept
    plt.close(n_phot_sets + 11)
    fig = plt.figure(n_phot_sets + 11, figsize=(10, 10))  # PLOT 11
    fig_list.append(fig)
    plt.clf()

    plt.errorbar(dat_t, x_keep_par * 1e3,
                 yerr=dat_xe, fmt='k.', label='Data')
    if dat_scan_angle is None:
        plt.plot(t_mod, p_mod_keep_par_tmod[:, 0] * 1e3, 'r-', label='Model')
    else:
        plt.plot(dat_t, p_mod_keep_par_tdat_scan[:, 0] * 1e3, 'r-', label='Model')

    for tt in range(N_traces):
        if dat_scan_angle is None:
            plt.plot(t_mod, p_tr_keep_par_tmod[tt][:, 0] * 1e3,
                     color='c', alpha=0.5, linewidth=1, zorder=-1)
        else:
            plt.plot(dat_t, p_tr_keep_par_tdat_scan[tt][:, 0] * 1e3,
                     color='c', alpha=0.5, linewidth=1, zorder=-1)

    if input_model is not None:
        if dat_scan_angle is None:
            plt.plot(t_mod, p_in_keep_par_tmod[:, 0] * 1e3, 'g-', label='Input')
        else:
            plt.plot(dat_t, p_in_keep_par_tdat_scan[:, 0] * 1e3, 'g-', label='Input')

    plt.xlabel('t - t0 (days)')
    if dat_scan_angle is None:
        plt.ylabel(r'$\Delta \alpha^*$ - linear PM (mas)')
    else:
        plt.ylabel(r'$\Delta w$ - linear PM (mas)')
    plt.legend()

    # AST FIG 12: Dec vs time -- PM removed, parallax kept
    plt.close(n_phot_sets + 12)
    fig = plt.figure(n_phot_sets + 12, figsize=(10, 10))  # PLOT 12
    fig_list.append(fig)
    plt.clf()

    if use_dat_y:
        plt.errorbar(dat_t, y_keep_par * 1e3,
                     yerr=dat_ye, fmt='k.', label='Data')
    if dat_scan_angle is None:
        plt.plot(t_mod, p_mod_keep_par_tmod[:, 1] * 1e3, 'r-', label='Model')
    else:
        plt.plot(dat_t, p_mod_keep_par_tdat_scan[:, 1] * 1e3, 'r-', label='Model')

    for tt in range(N_traces):
        if dat_scan_angle is None:
            plt.plot(t_mod, p_tr_keep_par_tmod[tt][:, 1] * 1e3,
                     color='c', alpha=0.5, linewidth=1, zorder=-1)
        else:
            plt.plot(dat_t, p_tr_keep_par_tdat_scan[tt][:, 1] * 1e3,
                     color='c', alpha=0.5, linewidth=1, zorder=-1)

    if input_model is not None:
        if dat_scan_angle is None:
            plt.plot(t_mod, p_in_keep_par_tmod[:, 1] * 1e3, 'g-', label='Input')
        else:
            plt.plot(dat_t, p_in_keep_par_tdat_scan[:, 1] * 1e3, 'g-', label='Input')

    plt.xlabel('t - t0 (days)')
    if dat_scan_angle is None:
        plt.ylabel(r'$\Delta \delta$ - linear PM (mas)')
    else:
        plt.ylabel(r'$\Delta z$ - linear PM (mas)')
    plt.legend()

    return fig_list


def plot_astrometry_multi_filt(data, model, fitter, long_time=False):
    """Astrometry on the sky in all available filters.
    """
    # Setup all the figures
    N_figures = 6
    fig_list = []

    for ff in range(N_figures):
        plt.close(ff + 1)
        fig = plt.figure(ff + 1, figsize=(6, 6))
        fig_list.append(fig)
        plt.clf()

    ### Setup time arrays
    #
    # Decide if we sample the models at a denser time, or just the
    # same times as the measurements.
    t_dat = []  # Temporary to get all times.
    for ff in range(fitter.n_ast_sets):
        t_dat = np.append(t_dat, data['t_ast' + str(ff + 1)].tolist())
    tdat_min = t_dat.min()
    tdat_max = t_dat.max()
    
    if long_time:
        baseline = 3 * (tdat_max - tdat_min)
        t_mod = np.arange(tdat_min - baseline, tdat_max + baseline, 1)
    else:
        t_mod = np.arange(tdat_min, tdat_max, 1)

    def get_dat_mod_index(filt_index):
        ff_dat = filt_index + 1
        if len(fitter.map_phot_idx_to_ast_idx) == 0:
            ff_mod = filt_index
        else:
            ff_mod = fitter.map_phot_idx_to_ast_idx[filt_index]
            
        return ff_dat, ff_mod
        
        
    #### Models
    #
    # Save the models for each filter.
    t_dat = []
    p_dat = []
    pe_dat = []
    p_mod_lens_tdat = []
    p_mod_lens_tmod = []
    p_mod_unlens_tdat = []
    p_mod_unlens_tmod = []
    scan_angles = []
    p_dat_scan = []
    p_mod_lens_tdat_scan = []
    p_mod_unlens_tdat_scan = []
    p_mod_pm_tdat = []
    p_mod_pm_tmod = []

    for ff in range(fitter.n_ast_sets):
        ff_dat, ff_mod = get_dat_mod_index(ff)
        dd = str(ff_dat)

        # Data
        t_dat_i = np.asarray(data['t_ast' + dd])
        t_dat.append(t_dat_i)
        x_dat = np.asarray(data['xpos' + dd]) * 1e3
        x_err = np.asarray(data['xpos_err' + dd]) * 1e3
        y_values = data.get('ypos' + dd)
        y_errors = data.get('ypos_err' + dd)
        scan_angle = data.get('scan_angle' + dd)
        if scan_angle is None:
            scan_angles.append(None)
            y_dat = np.asarray(y_values) * 1e3
            y_err = np.asarray(y_errors) * 1e3
            p_dat.append(np.column_stack((x_dat, y_dat)))
            pe_dat.append(np.column_stack((x_err, y_err)))
            p_dat_scan.append(None)
            p_mod_lens_tdat_scan.append(None)
            p_mod_unlens_tdat_scan.append(None)
        else:
            scan_angle = np.asarray(scan_angle)
            scan_angles.append(scan_angle)
            if y_values is None:
                y_dat = None
                y_err = None
            else:
                y_dat = np.asarray(y_values) * 1e3
                y_err = np.asarray(y_errors) * 1e3
            pe_dat.append((x_err, y_err))
            p_dat_scan.append((x_dat, y_dat))
            p_dat.append(None)

        # Model lensed astrometry
        p_mod_lens_tdat.append( model.get_astrometry(t_dat[ff], filt_idx=ff_mod) * 1e3 )
        p_mod_lens_tmod.append( model.get_astrometry(t_mod, filt_idx=ff_mod) * 1e3 )

        # Model unlensed astrometry
        p_mod_unlens_tdat.append(
            model.get_astrometry_unlensed(t_dat[ff], filt_idx=ff_mod) * 1e3
        )
        p_mod_unlens_tmod.append(
            model.get_astrometry_unlensed(t_mod, filt_idx=ff_mod) * 1e3
        )

        if scan_angle is None:
            p_mod_lens_tdat_scan.append(None)
            p_mod_unlens_tdat_scan.append(None)
        else:
            model_lens_scan = np.array(fconv.convert_astrometry_to_scan_frame(
                p_mod_lens_tdat[ff][:, 0], p_mod_lens_tdat[ff][:, 1],
                scan_angle)).T
            model_unlens_scan = np.array(fconv.convert_astrometry_to_scan_frame(
                p_mod_unlens_tdat[ff][:, 0], p_mod_unlens_tdat[ff][:, 1],
                scan_angle)).T
            if y_dat is None:
                y_dat = model_lens_scan[:, 1]
                p_dat_scan[-1] = (x_dat, y_dat)
            p_dat[-1] = np.column_stack(_scan_frame_to_sky(
                x_dat, y_dat, scan_angle))
            p_mod_lens_tdat_scan.append(model_lens_scan)
            p_mod_unlens_tdat_scan.append(model_unlens_scan)

    if any(scan_angle is not None for scan_angle in scan_angles):
        warnings.warn(
            'Scan-angle datasets are shown in the sky-coordinate plots but '
            'omitted from the multi-filter versus-time plots.',
            UserWarning, stacklevel=2)

    # Setup colors for each astrometry filter.
    norm = plt.Normalize()
    # colors = plt.cm.jet(np.linspace(0, 1, fitter.n_ast_sets))
    colors = ['red', 'blue', 'yellow']
    markers = ['s', 'o', 'x', '^']
    linestyles = ['-', '--', '-.', '..']
    cmaps = ['viridis', 'inferno', 'cividis']
    alphas = np.arange(1, fitter.n_ast_sets+1) / fitter.n_ast_sets
    alphas = alphas[::-1]
    

    #####
    # Plot On-Sky Astrometry
    #####
    fig = fig_list[0]
    ax = fig.gca()
    for ff in range(fitter.n_ast_sets):
        # Data
        if scan_angles[ff] is None:
            ax.errorbar(p_dat[ff][:, 0], p_dat[ff][:, 1],
                         xerr=pe_dat[ff][:, 0], yerr=pe_dat[ff][:, 1],
                         color=colors[ff], marker=markers[ff], ls='none',
                         label=f'Data {ff+1}')
        else:
            ax.plot(p_dat[ff][:, 0], p_dat[ff][:, 1], color=colors[ff],
                    marker=markers[ff], ls='none', label=f'Data {ff+1}')
            al_err, ac_err = pe_dat[ff]
            _plot_scan_error_segments(
                ax, p_dat[ff][:, 0], p_dat[ff][:, 1], al_err,
                scan_angles[ff], ac_err=ac_err, colors=colors[ff])

        # Model - usually from fitter
        ax.plot(p_mod_lens_tmod[ff][:, 0], p_mod_lens_tmod[ff][:, 1],
                 color=colors[ff], linestyle='-',
                 label=f'Model {ff+1}')

    ax.invert_xaxis()
    ax.set_xlabel(r'$\Delta \alpha^*$ (mas)')
    ax.set_ylabel(r'$\Delta \delta$ (mas)')
    ax.legend(fontsize=12)


    #####
    # Astrometry vs. time
    # x = RA, y = Dec
    #####
    ### X vs. time
    fig = fig_list[1]
    f1 = fig.add_axes([0.15, 0.3, 0.8, 0.6])
    f2 = fig.add_axes([0.15, 0.1, 0.8, 0.2])

    for ff in range(fitter.n_ast_sets):
        if scan_angles[ff] is not None:
            continue
        data_x = p_dat[ff][:, 0]
        err_x = pe_dat[ff][:, 0]
        model_x = p_mod_lens_tdat[ff][:, 0]
        model_x_dense = p_mod_lens_tmod[ff][:, 0]
        f1.errorbar(t_dat[ff], data_x, yerr=err_x,
                linestyle='none', marker=markers[ff], color=colors[ff],
                label=f'Data {ff+1}')
        f1.plot(t_mod, model_x_dense, linestyle='-', marker=None,
            color=colors[ff], label=f'Model {ff+1}')
        f2.errorbar(t_dat[ff], data_x - model_x, yerr=err_x,
                linestyle='none', marker=markers[ff], color=colors[ff])
        
    
    f1.set_xlabel('t - t0 (days)')
    f1.set_ylabel(r'$\Delta \alpha^*$ (mas)')
    f1.legend()
    
    f1.get_xaxis().set_visible(False)
    f1.sharex(f2)
    f2.axhline(0, linestyle='--', color='r')
    f2.set_xlabel('Time (HJD)')
    f2.set_ylabel('Obs - Mod')

    ### Y vs. time
    fig = fig_list[2]
    f1 = fig.add_axes([0.15, 0.3, 0.8, 0.6])
    f2 = fig.add_axes([0.15, 0.1, 0.8, 0.2])

    for ff in range(fitter.n_ast_sets):
        if scan_angles[ff] is not None:
            continue
        data_y = p_dat[ff][:, 1]
        err_y = pe_dat[ff][:, 1]
        model_y = p_mod_lens_tdat[ff][:, 1]
        model_y_dense = p_mod_lens_tmod[ff][:, 1]
        f1.errorbar(t_dat[ff], data_y, yerr=err_y,
                linestyle='none', marker=markers[ff], color=colors[ff],
                label=f'Data {ff+1}')
        f1.plot(t_mod, model_y_dense, linestyle='-', marker=None,
            color=colors[ff], label=f'Model {ff+1}')
        f2.errorbar(t_dat[ff], data_y - model_y, yerr=err_y,
                linestyle='none', marker=markers[ff], color=colors[ff])
            
        
    f1.set_xlabel('t - t0 (days)')
    f1.set_ylabel(r'$\Delta \delta$ (mas)')
    f1.legend()

    f1.get_xaxis().set_visible(False)
    f1.sharex(f2)
    f2.axhline(0, linestyle='--', color='r')
    f2.set_xlabel('Time (HJD)')
    f2.set_ylabel('Obs - Mod')

    #####
    # Remove the unlensed motion (proper motion and parallax)
    # astrometry vs. time
    #
    # ALWAYS subtract the same unlensed model for all data/models.
    #####

    ##### X - PM vs. t figure
    fig = fig_list[3]
    ax = fig.gca()

    for ff in range(fitter.n_ast_sets):
        if scan_angles[ff] is not None:
            continue
        data_x = p_dat[ff][:, 0] - p_mod_unlens_tdat[ff][:, 0]
        err_x = pe_dat[ff][:, 0]
        model_x = p_mod_lens_tmod[ff][:, 0] - p_mod_unlens_tmod[ff][:, 0]
        ax.errorbar(t_dat[ff], data_x, yerr=err_x,
                    linestyle='none', marker=markers[ff], color=colors[ff],
                    label=f'Data {ff+1}')
        ax.plot(t_mod, model_x, linestyle='-', marker=None,
                color=colors[ff], label=f'Model {ff+1}')

    ax.set_xlabel('t - t0 (days)')
    ax.set_ylabel(r'$\Delta \alpha^*$ - $\Delta \alpha^*_{unlensed}$ (mas)')
    ax.legend()

    ##### Setup Y - PM vs. t figure
    fig = fig_list[4]
    ax = fig.gca()

    for ff in range(fitter.n_ast_sets):
        if scan_angles[ff] is not None:
            continue
        data_y = p_dat[ff][:, 1] - p_mod_unlens_tdat[ff][:, 1]
        err_y = pe_dat[ff][:, 1]
        model_y = p_mod_lens_tmod[ff][:, 1] - p_mod_unlens_tmod[ff][:, 1]
        ax.errorbar(t_dat[ff], data_y, yerr=err_y,
                    linestyle='none', marker=markers[ff], color=colors[ff],
                    label=f'Data {ff+1}')
        ax.plot(t_mod, model_y, linestyle='-', marker=None,
                color=colors[ff], label=f'Model {ff+1}')

    ax.set_xlabel('t - t0 (days)')
    ax.set_ylabel(r'$\Delta \delta$ - $\Delta \delta_{unlensed}$ (mas)')
    ax.legend()

    ##### Setup X - PM vs. Y - PM -- in color-time
    fig = fig_list[5]
    ax = fig.gca()

    from matplotlib.collections import LineCollection
    
    for ff in range(fitter.n_ast_sets):
        cmap = cmaps[0]
        norm = plt.Normalize(vmin=tdat_min, vmax=tdat_max)
        smap = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        smap.set_array([])
                
        # Data
        data_x = p_dat[ff][:, 0] - p_mod_unlens_tdat[ff][:, 0]
        data_y = p_dat[ff][:, 1] - p_mod_unlens_tdat[ff][:, 1]
        cc = ax.scatter(data_x, data_y,
                   c=t_dat[ff], marker=markers[ff],
                   cmap=cmap, norm=norm, s=50,
                     label=f'Data {ff+1}')
        if scan_angles[ff] is None:
            ax.errorbar(data_x, data_y, xerr=pe_dat[ff][:, 0],
                        yerr=pe_dat[ff][:, 1], fmt='none',
                        ecolor=smap.to_rgba(t_dat[ff]), alpha=alphas[ff])
        else:
            al_err, ac_err = pe_dat[ff]
            _plot_scan_error_segments(
                ax, data_x, data_y, al_err, scan_angles[ff], ac_err=ac_err,
                colors=smap.to_rgba(t_dat[ff]))
        
        # Model
        points = np.array([p_mod_lens_tmod[ff][:, 0] - p_mod_unlens_tmod[ff][:, 0],
                           p_mod_lens_tmod[ff][:, 1] - p_mod_unlens_tmod[ff][:, 1]]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        print(linestyles[ff])
        lc = LineCollection(segments, cmap=cmap, norm=norm, linestyle='-', alpha=alphas[ff],
                            label=f'Model {ff+1}')
        
        # Set the values used for colormapping
        lc.set_array(t_mod)
        lc.set_linewidth(3)
        line = ax.add_collection(lc)

    ax.invert_xaxis()
    ax.axis('equal')
    ax.legend()
    ax.set_xlabel(r'$\Delta \alpha^*$ - $\Delta \alpha^*_{unlensed}$ (mas)')
    ax.set_ylabel(r'$\Delta \delta$ - $\Delta \delta_{unlensed}$ (mas)')
    fig.colorbar(cc)

    return fig_list

def plot_astrometry_on_sky(data, model, data_filt_index=0):
    suff = str(data_filt_index + 1)
    dat_t = data['t_ast' + suff]
    dat_x = data['xpos' + suff] * 1e3
    dat_xe = data['xpos_err' + suff] * 1e3
    dat_y_raw = data.get('ypos' + suff)
    dat_ye_raw = data.get('ypos_err' + suff)
    scan_angle = data.get('scan_angle' + suff)

    if (np.ndim(dat_xe) == 2 and dat_xe.shape[0] == 1):
        dat_t = dat_t.reshape(len(dat_t[0]))
        dat_x = dat_x.reshape(len(dat_x[0]))
        dat_xe = dat_xe.reshape(len(dat_xe[0]))
        if dat_y_raw is not None:
            dat_y_raw = dat_y_raw.reshape(len(dat_y_raw[0]))
            dat_ye_raw = dat_ye_raw.reshape(len(dat_ye_raw[0]))

    t_mod = np.arange(dat_t.min() - 300.0, dat_t.max() + 300.0, 5.0)
    lens_in = model.get_lens_astrometry(t_mod)
    pos_out = model.get_astrometry(t_mod, filt_idx=data_filt_index)
    pos_in = model.get_astrometry_unlensed(t_mod, filt_idx=data_filt_index)

    plt.close(1)
    fig = plt.figure(1, figsize=(16, 4))
    plt.subplots_adjust(wspace=0.5, top=0.90)
    ax_x = fig.add_subplot(131)
    ax_y = fig.add_subplot(132)
    ax_sky = fig.add_subplot(133)

    if scan_angle is None:
        dat_y = dat_y_raw * 1e3
        dat_ye = dat_ye_raw * 1e3
        ax_x.errorbar(dat_t, dat_x, yerr=dat_xe, marker='.', color='maroon',
                      ls='none', label=data['ast_data'][data_filt_index])
        ax_x.plot(t_mod, pos_out[:, 0] * 1e3, 'r-', label='Src-Lensed')
        ax_x.plot(t_mod, pos_in[:, 0] * 1e3, 'r--', label='Src-Unlensed')
        ax_x.plot(t_mod, lens_in[:, 0] * 1e3, 'k-.', label='Lens')

        ax_y.errorbar(dat_t, dat_y, yerr=dat_ye, marker='.', color='maroon',
                      ls='none')
        ax_y.plot(t_mod, pos_out[:, 1] * 1e3, 'r-')
        ax_y.plot(t_mod, pos_in[:, 1] * 1e3, 'r--')
        ax_y.plot(t_mod, lens_in[:, 1] * 1e3, 'k-.')
        ax_sky.errorbar(dat_x, dat_y, xerr=dat_xe, yerr=dat_ye,
                        marker='.', color='maroon', ls='none')
    else:
        pos_lens_dat = model.get_astrometry(dat_t, filt_idx=data_filt_index)
        pos_unlens_dat = model.get_astrometry_unlensed(
            dat_t, filt_idx=data_filt_index)
        lens_dat = model.get_lens_astrometry(dat_t)
        model_w, model_z = fconv.convert_astrometry_to_scan_frame(
            pos_lens_dat[:, 0] * 1e3, pos_lens_dat[:, 1] * 1e3, scan_angle)
        unlens_w, unlens_z = fconv.convert_astrometry_to_scan_frame(
            pos_unlens_dat[:, 0] * 1e3, pos_unlens_dat[:, 1] * 1e3, scan_angle)
        lens_w, lens_z = fconv.convert_astrometry_to_scan_frame(
            lens_dat[:, 0] * 1e3, lens_dat[:, 1] * 1e3, scan_angle)

        ax_x.errorbar(dat_t, dat_x, yerr=dat_xe, marker='.', color='maroon',
                      ls='none', label=data['ast_data'][data_filt_index])
        ax_x.plot(dat_t, model_w, 'r-', label='Src-Lensed')
        ax_x.plot(dat_t, unlens_w, 'r--', label='Src-Unlensed')
        ax_x.plot(dat_t, lens_w, 'k-.', label='Lens')

        if dat_y_raw is not None:
            dat_y = dat_y_raw * 1e3
            dat_ye = dat_ye_raw * 1e3
            sky_y = dat_y
            ax_y.errorbar(dat_t, dat_y, yerr=dat_ye, marker='.',
                          color='maroon', ls='none')
            ax_y.plot(dat_t, model_z, 'r-')
            ax_y.plot(dat_t, unlens_z, 'r--')
            ax_y.plot(dat_t, lens_z, 'k-.')
        else:
            sky_y = model_z
            ax_y.set_visible(False)

        sky_ra, sky_dec = _scan_frame_to_sky(dat_x, sky_y, scan_angle)
        ax_sky.plot(sky_ra, sky_dec, marker='.', color='maroon', ls='none')
        _plot_scan_error_segments(
            ax_sky, sky_ra, sky_dec, dat_xe, scan_angle,
            ac_err=(dat_ye if dat_y_raw is not None else None))

    ax_sky.plot(pos_out[:, 0] * 1e3, pos_out[:, 1] * 1e3, 'r-')
    ax_sky.plot(pos_in[:, 0] * 1e3, pos_in[:, 1] * 1e3, 'r--')
    ax_sky.plot(lens_in[:, 0] * 1e3, lens_in[:, 1] * 1e3, 'k-.')

    ax_x.set_xlabel('Time (MJD)')
    ax_y.set_xlabel('Time (MJD)')
    ax_sky.set_xlabel(r'$\Delta \alpha$ (mas)')
    ax_sky.set_ylabel(r'$\Delta \delta$ (mas)')
    ax_sky.invert_xaxis()
    ax_sky.axis('equal')
    if scan_angle is None:
        ax_x.set_ylabel(r'$\Delta \alpha$ (mas)')
        ax_y.set_ylabel(r'$\Delta \delta$ (mas)')
    else:
        ax_x.set_ylabel(r'$\Delta w$ (mas)')
        if dat_y_raw is not None:
            ax_y.set_ylabel(r'$\Delta z$ (mas)')
    fig.legend(loc='lower center', ncol=5, bbox_to_anchor=(0.55, 0.95))
    return fig


def plot_astrometry_proper_motion_removed(data, model, data_filt_index=0):
    """Proper Motion Subtracted
    """
    suff = str(data_filt_index + 1)
    dat_t = data['t_ast' + suff]
    raw_x = np.asarray(data['xpos' + suff])
    x_err = np.asarray(data['xpos_err' + suff]) * 1e3
    y_values = data.get('ypos' + suff)
    y_errors = data.get('ypos_err' + suff)
    scan_angle = data.get('scan_angle' + suff)

    t_mod = np.arange(dat_t.min() - 300.0, dat_t.max() + 300.0, 5.0)
    pm_mod = (model.muS[np.newaxis, :] * 1e-3
              * (t_mod[:, np.newaxis] - model.t0) / 365.25)

    lens_in = model.get_lens_astrometry(t_mod) - pm_mod
    pos_out = model.get_astrometry(t_mod, filt_idx=data_filt_index) - pm_mod
    pos_in = model.get_astrometry_unlensed(
        t_mod, filt_idx=data_filt_index) - pm_mod

    plt.close('all')
    fig = plt.figure(figsize=(16, 4))
    plt.subplots_adjust(wspace=0.5, top=0.90)
    ax_x = fig.add_subplot(131)
    ax_y = fig.add_subplot(132)
    ax_sky = fig.add_subplot(133)
    if scan_angle is None:
        raw_y = np.asarray(y_values)
        y_err = np.asarray(y_errors) * 1e3
        pm_data = (model.muS[np.newaxis, :] * 1e-3
                   * (dat_t[:, np.newaxis] - model.t0) / 365.25)
        x_pm = raw_x - pm_data[:, 0]
        y_pm = raw_y - pm_data[:, 1]
        ax_x.errorbar(dat_t, x_pm * 1e3, yerr=x_err, marker='.',
                      color='maroon', ls='none',
                      label=data['ast_data'][data_filt_index])
        ax_x.plot(t_mod, pos_out[:, 0] * 1e3, 'r-', label='Src-Lensed')
        ax_x.plot(t_mod, pos_in[:, 0] * 1e3, ls='--', color='orange',
                  label='Src-Unlensed')
        ax_x.plot(t_mod, lens_in[:, 0] * 1e3, 'k-.', label='Lens')

        ax_y.errorbar(dat_t, y_pm * 1e3, yerr=y_err, marker='.',
                      color='maroon', ls='none')
        ax_y.plot(t_mod, pos_out[:, 1] * 1e3, 'r-')
        ax_y.plot(t_mod, pos_in[:, 1] * 1e3, ls='--', color='orange')
        ax_y.plot(t_mod, lens_in[:, 1] * 1e3, 'k-.')
        ax_sky.errorbar(x_pm * 1e3, y_pm * 1e3, xerr=x_err, yerr=y_err,
                        marker='.', color='maroon', ls='none')
    else:
        scan_angle = np.asarray(scan_angle)
        pm_data = (model.muS[np.newaxis, :] * 1e-3
                   * (dat_t[:, np.newaxis] - model.t0) / 365.25)
        pm_x, pm_y = fconv.convert_astrometry_to_scan_frame(
            pm_data[:, 0], pm_data[:, 1], scan_angle)
        data_x = raw_x - pm_x
        pos_lens_dat = model.get_astrometry(dat_t, filt_idx=data_filt_index)
        pos_unlens_dat = model.get_astrometry_unlensed(
            dat_t, filt_idx=data_filt_index)
        lens_dat = model.get_lens_astrometry(dat_t)
        pos_lens_dat = pos_lens_dat - pm_data
        pos_unlens_dat = pos_unlens_dat - pm_data
        lens_dat = lens_dat - pm_data
        model_x, model_y = fconv.convert_astrometry_to_scan_frame(
            pos_lens_dat[:, 0], pos_lens_dat[:, 1], scan_angle)
        unlens_x, unlens_y = fconv.convert_astrometry_to_scan_frame(
            pos_unlens_dat[:, 0], pos_unlens_dat[:, 1], scan_angle)
        lens_x, lens_y = fconv.convert_astrometry_to_scan_frame(
            lens_dat[:, 0], lens_dat[:, 1], scan_angle)

        ax_x.errorbar(dat_t, data_x * 1e3, yerr=x_err, marker='.',
                      color='maroon', ls='none',
                      label=data['ast_data'][data_filt_index])
        ax_x.plot(dat_t, model_x * 1e3, 'r-', label='Src-Lensed')
        ax_x.plot(dat_t, unlens_x * 1e3, ls='--', color='orange',
                  label='Src-Unlensed')
        ax_x.plot(dat_t, lens_x * 1e3, 'k-.', label='Lens')

        if y_values is not None:
            y_err = np.asarray(y_errors) * 1e3
            data_y = np.asarray(y_values) - pm_y
            ax_y.errorbar(dat_t, data_y * 1e3, yerr=y_err, marker='.',
                          color='maroon', ls='none')
            ax_y.plot(dat_t, model_y * 1e3, 'r-')
            ax_y.plot(dat_t, unlens_y * 1e3, ls='--', color='orange')
            ax_y.plot(dat_t, lens_y * 1e3, 'k-.')
            sky_y = data_y * 1e3
        else:
            sky_y = model_y * 1e3
            ax_y.set_visible(False)

        sky_ra, sky_dec = _scan_frame_to_sky(data_x * 1e3, sky_y, scan_angle)
        ax_sky.plot(sky_ra, sky_dec, marker='.', color='maroon', ls='none')
        _plot_scan_error_segments(
            ax_sky, sky_ra, sky_dec, x_err, scan_angle,
            ac_err=(y_err if y_values is not None else None))

    ax_sky.plot(pos_out[:, 0] * 1e3, pos_out[:, 1] * 1e3, 'r-')
    ax_sky.plot(pos_in[:, 0] * 1e3, pos_in[:, 1] * 1e3,
                ls='--', color='orange')
    ax_sky.plot(lens_in[:, 0] * 1e3, lens_in[:, 1] * 1e3, 'k-.')

    ax_x.set_xlabel('Time (MJD)')
    ax_y.set_xlabel('Time (MJD)')
    ax_sky.set_xlabel(r'$\Delta \alpha$ - PM (mas)')
    ax_sky.set_ylabel(r'$\Delta \delta$ - PM (mas)')
    ax_sky.axis('equal')
    ax_sky.invert_xaxis()
    if scan_angle is None:
        ax_x.set_ylabel(r'$\Delta \alpha$ - PM (mas)')
        ax_y.set_ylabel(r'$\Delta \delta$ - PM (mas)')
    else:
        ax_x.set_ylabel(r'$\Delta w$ - PM (mas)')
        if y_values is not None:
            ax_y.set_ylabel(r'$\Delta z$ - PM (mas)')
    fig.legend(loc='lower center', ncol=5, bbox_to_anchor=(0.55, 0.95))
    return fig


def quantiles(mnest_results, sigma=1):
    """
    Calculate the median and N sigma credicble interval.

    Parameters
    ----------
    mnest_results : astropy table
        The table that comes out of load_mnest_results.
    sigma : int, optional
        1, 2, or 3 sigma to determine which credible interval
        to return.
    """

    pars = mnest_results.colnames

    weights = mnest_results['weights']
    sumweights = np.sum(weights)
    weights = weights / sumweights

    sigmas = {1: 0.682689,
              2: 0.9545,
              3: 0.9973}

    sig = sigmas[sigma]
    sig_lo = (1.0 - sig) / 2.0
    sig_hi = 1.0 - sig_lo

    # Calculate the median and quantiles.
    med_vals = {}
    for n in pars:
        # Calculate median, sigma lo, and sigma hi credible interval.
        med_vals[n] = weighted_quantile(mnest_results[n],
                                        [0.5, sig_lo, sig_hi],
                                        sample_weight=weights)
        # Switch from values to errors.
        med_vals[n][1] = med_vals[n][0] - med_vals[n][1]
        med_vals[n][2] = med_vals[n][2] - med_vals[n][0]

    return pars, med_vals


def get_mnest_results(root_name, parameters):
    """
    Parameters
    ----------
    root_name : str
        The directory and base name of the MultiNest output.

    parameters : list or array
        A list of strings with the parameter names to be displayed.
        There should be one name for each parameter in MultiNest and
        in the order that they appeared in the hyper-cube.
    """
    prefix = root_name
    print('model "%s"' % prefix)

    n_params = len(parameters)

    a = pymultinest.Analyzer(n_params=n_params, outputfiles_basename=prefix)
    s = a.get_stats()

    json.dump(s, open(prefix + 'stats.json', 'w'), indent=4)

    print('  marginal likelihood:')
    print('    ln Z = %.1f +- %.1f' % (
        s['global evidence'], s['global evidence error']))
    print('  parameters:')
    for p, m in zip(parameters, s['marginals']):
        lo, hi = m['1sigma']
        med = m['median']
        sigma = (hi - lo) / 2
        if sigma == 0:
            i = 3
        else:
            i = max(0, int(-np.floor(np.log10(sigma))) + 1)
        fmt = '%%.%df' % i
        fmts = '\t'.join(['    %-15s' + fmt + " +- " + fmt])
        print(fmts % (p, med, sigma))

    data = a.get_data()
    i = data[:, 1].argsort()[::-1]
    samples = data[i, 2:]
    weights = data[i, 0]
    loglike = data[i, 1]
    Z = s['global evidence']
    logvol = np.log(weights) + 0.5 * loglike + Z
    logvol = logvol - logvol.max()

    results = dict(samples=samples, weights=weights, logvol=logvol)

    return results


def calc_AIC(k, maxlogL):
    """
    | Calculate Akaike Information Criterion.
    | k = number of parameters
    | maxlogL = maximum log likelihood
    """
    aic = 2 * (k - maxlogL)

    return aic


def calc_BIC(n, k, maxlogL):
    """
    | Calculate Bayesian Information Criterion.
    | n = sample size
    | k = number of parameters
    maxlogL = maximum log likelihood
    """
    bic = np.log(n) * k - 2 * maxlogL

    return bic

# Custom dynesty plotting.
def postplot(results, span=None, quantiles=[0.025, 0.5, 0.975], q_color = 'gray', smooth=0.02,
             post_color='blue', post_kwargs=None, kde=True, nkde=1000,
             max_n_ticks=5, use_math_text=False,
             labels=None, label_kwargs=None,
             show_titles=False, title_fmt=".2f", title_kwargs=None,
             truths1=None, truths2=None, truth_color1='red', truth_color2='blue',
             truth_kwargs1=None, truth_kwargs2=None, 
             verbose=False, fig=None):
    """
    Plot marginalized posteriors for each parameter.
    Basically copied half of traceplot.

    Parameters
    ----------
    results : :class:`~dynesty.results.Results` instance
        A :class:`~dynesty.results.Results` instance from a nested
        sampling run. **Compatible with results derived from**
        `nestle <http://kylebarbary.com/nestle/>`_.

    span : iterable with shape (ndim,), optional
        A list where each element is either a length-2 tuple containing
        lower and upper bounds or a float from `(0., 1.]` giving the
        fraction of (weighted) samples to include. If a fraction is provided,
        the bounds are chosen to be equal-tailed. An example would be:
        
        .. code::

            span = [(0., 10.), 0.95, (5., 6.)]
            

        Default is `0.999999426697` (5-sigma credible interval) for each
        parameter.

    quantiles : iterable, optional
        A list of fractional quantiles to overplot on the 1-D marginalized
        posteriors as vertical dashed lines. Default is `[0.025, 0.5, 0.975]`
        (the 95%/2-sigma credible interval).

    smooth : float or iterable with shape (ndim,), optional
        The standard deviation (either a single value or a different value for
        each subplot) for the Gaussian kernel used to smooth the 1-D
        marginalized posteriors, expressed as a fraction of the span.
        Default is `0.02` (2% smoothing). If an integer is provided instead,
        this will instead default to a simple (weighted) histogram with
        `bins=smooth`.

    post_color : str or iterable with shape (ndim,), optional
        A `~matplotlib`-style color (either a single color or a different
        value for each subplot) used when plotting the histograms.
        Default is `'blue'`.

    post_kwargs : dict, optional
        Extra keyword arguments that will be used for plotting the
        marginalized 1-D posteriors.

    kde : bool, optional
        Whether to use kernel density estimation to estimate and plot
        the PDF of the importance weights as a function of log-volume
        (as opposed to the importance weights themselves). Default is
        `True`.

    nkde : int, optional
        The number of grid points used when plotting the kernel density
        estimate. Default is `1000`.

    max_n_ticks : int, optional
        Maximum number of ticks allowed. Default is `5`.

    use_math_text : bool, optional
        Whether the axis tick labels for very large/small exponents should be
        displayed as powers of 10 rather than using `e`. Default is `False`.

    labels : iterable with shape (ndim,), optional
        A list of names for each parameter. If not provided, the default name
        used when plotting will follow :math:`x_i` style.

    label_kwargs : dict, optional
        Extra keyword arguments that will be sent to the
        `~matplotlib.axes.Axes.set_xlabel` and
        `~matplotlib.axes.Axes.set_ylabel` methods.

    show_titles : bool, optional
        Whether to display a title above each 1-D marginalized posterior
        showing the 0.5 quantile along with the upper/lower bounds associated
        with the 0.025 and 0.975 (95%/2-sigma credible interval) quantiles.
        Default is `True`.

    title_fmt : str, optional
        The format string for the quantiles provided in the title. Default is
        `'.2f'`.

    title_kwargs : dict, optional
        Extra keyword arguments that will be sent to the
        `~matplotlib.axes.Axes.set_title` command.

    truths : iterable with shape (ndim,), optional
        A list of reference values that will be overplotted on the traces and
        marginalized 1-D posteriors as solid horizontal/vertical lines.
        Individual values can be exempt using `None`. Default is `None`.

    truth_color : str or iterable with shape (ndim,), optional
        A `~matplotlib`-style color (either a single color or a different
        value for each subplot) used when plotting `truths`.
        Default is `'red'`.

    truth_kwargs : dict, optional
        Extra keyword arguments that will be used for plotting the vertical
        and horizontal lines with `truths`.

    verbose : bool, optional
        Whether to print the values of the computed quantiles associated with
        each parameter. Default is `False`.

    fig : (`~matplotlib.figure.Figure`, `~matplotlib.axes.Axes`), optional
        If provided, overplot the traces and marginalized 1-D posteriors
        onto the provided figure. Otherwise, by default an
        internal figure is generated.

    Returns
    -------
    traceplot : (`~matplotlib.figure.Figure`, `~matplotlib.axes.Axes`)
        Output trace plot.

    """

    # Initialize values.
    if title_kwargs is None:
        title_kwargs = dict()
    if label_kwargs is None:
        label_kwargs = dict()
    if post_kwargs is None:
        post_kwargs = dict()
    if truth_kwargs1 is None:
        truth_kwargs1 = dict()
    if truth_kwargs2 is None:
        truth_kwargs2 = dict()

    # Set defaults.
    post_kwargs['alpha'] = post_kwargs.get('alpha', 0.6)
    truth_kwargs1['linestyle'] = truth_kwargs1.get('linestyle', 'solid')
    truth_kwargs1['linewidth'] = truth_kwargs1.get('linewidth', 2)
    truth_kwargs1['alpha'] = truth_kwargs1.get('alpha', 0.7)
    truth_kwargs2['linestyle'] = truth_kwargs2.get('linestyle', 'dashed')
    truth_kwargs2['linewidth'] = truth_kwargs2.get('linewidth', 2)
    truth_kwargs2['alpha'] = truth_kwargs2.get('alpha', 0.7)

    # Extract weighted samples.
    samples = results['samples']
    logvol = results['logvol']
    try:
        weights = np.exp(results['logwt'] - results['logz'][-1])
    except:
        weights = results['weights']
    if kde:
        # Derive kernel density estimate.
        wt_kde = gaussian_kde(resample_equal(-logvol, weights))  # KDE
        logvol_grid = np.linspace(logvol[0], logvol[-1], nkde)  # resample
        wt_grid = wt_kde.pdf(-logvol_grid)  # evaluate KDE PDF
        wts = np.interp(-logvol, -logvol_grid, wt_grid)  # interpolate
    else:
        wts = weights

    # Deal with 1D results. A number of extra catches are also here
    # in case users are trying to plot other results besides the `Results`
    # instance generated by `dynesty`.
    samples = np.atleast_1d(samples)
    if len(samples.shape) == 1:
        samples = np.atleast_2d(samples)
    else:
        assert len(samples.shape) == 2, "Samples must be 1- or 2-D."
        samples = samples.T
    assert samples.shape[0] <= samples.shape[1], "There are more " \
                                                 "dimensions than samples!"
    ndim, nsamps = samples.shape

    # Check weights.
    if weights.ndim != 1:
        raise ValueError("Weights must be 1-D.")
    if nsamps != weights.shape[0]:
        raise ValueError("The number of weights and samples disagree!")

    # Check ln(volume).
    if logvol.ndim != 1:
        raise ValueError("Ln(volume)'s must be 1-D.")
    if nsamps != logvol.shape[0]:
        raise ValueError("The number of ln(volume)'s and samples disagree!")

    # Determine plotting bounds for marginalized 1-D posteriors.
    if span is None:
        span = [0.999999426697 for i in range(ndim)]
    span = list(span)
    if len(span) != ndim:
        raise ValueError("Dimension mismatch between samples and span.")
    for i, _ in enumerate(span):
        try:
            xmin, xmax = span[i]
        except:
            q = [0.5 - 0.5 * span[i], 0.5 + 0.5 * span[i]]
            span[i] = _quantile(samples[i], q, weights=weights)

    # Setting up labels.
    if labels is None:
        labels = [r"$x_{"+str(i+1)+"}$" for i in range(ndim)]

    # Setting up smoothing.
    if (isinstance(smooth, int_type) or isinstance(smooth, float_type)):
        smooth = [smooth for i in range(ndim)]
    
    # Setting up default plot layout.
    if fig is None:
        fig, axes = plt.subplots(ndim, 1, figsize=(6, 2.5*ndim))
    else:
        fig, axes = fig
        try:
            axes.reshape(ndim, 1)
        except:
            raise ValueError("Provided axes do not match the required shape "
                             "for plotting samples.")

    # Format figure.
    fig.subplots_adjust(bottom=0.05, top=0.95, 
                        left = 0.1, right = 0.9, 
                        hspace=0.7)

    # Plot marginalized 1-D posterior.
    for i, x in enumerate(samples):
        # Establish axes.
        ax = axes[i]

        # Set color(s).
        if isinstance(post_color, str_type):
            color = post_color
        else:
            color = post_color[i]
        # Setup axes
        ax.set_xlim(span[i])
        if max_n_ticks == 0:
            ax.xaxis.set_major_locator(NullLocator())
            ax.yaxis.set_major_locator(NullLocator())
        else:
            ax.xaxis.set_major_locator(MaxNLocator(max_n_ticks))
            ax.yaxis.set_major_locator(NullLocator())
        # Label axes.
        sf = ScalarFormatter(useMathText=use_math_text)
        ax.xaxis.set_major_formatter(sf)
        ax.set_xlabel(labels[i], **label_kwargs)
        # Generate distribution.
        s = smooth[i]
        if isinstance(s, int_type):
            # If `s` is an integer, plot a weighted histogram with
            # `s` bins within the provided bounds.
            n, b, _ = ax.hist(x, bins=s, weights=weights, color=color,
                              range=np.sort(span[i]), **post_kwargs)
            x0 = np.array(list(zip(b[:-1], b[1:]))).flatten()
            y0 = np.array(list(zip(n, n))).flatten()
        else:
            # If `s` is a float, oversample the data relative to the
            # smoothing filter by a factor of 10, then use a Gaussian
            # filter to smooth the results.
            bins = int(round(10. / s))
            n, b = np.histogram(x, bins=bins, weights=weights,
                                range=np.sort(span[i]))
            n = norm_kde(n, 10.)
            x0 = 0.5 * (b[1:] + b[:-1])
            y0 = n
            ax.fill_between(x0, y0, color=color, **post_kwargs)
        ax.set_ylim([0., max(y0) * 1.05])
        # Plot quantiles.
        if quantiles is not None and len(quantiles) > 0:
            qs = _quantile(x, quantiles, weights=weights)
            for q in qs:
                ax.axvline(q, lw=2, ls=":", color=q_color)
            if verbose:
                print("Quantiles:")
                print(labels[i], [blob for blob in zip(quantiles, qs)])
        # Add truth value(s) for Mode 1.
        if truths1 is not None and truths1[i] is not None:
            try:
                [ax.axvline(t, color=truth_color1, **truth_kwargs1)
                 for t in truths1[i]]
            except:
                ax.axvline(truths1[i], color=truth_color1, **truth_kwargs1)
        # Add truth value(s) for Mode 2.
        if truths2 is not None and truths2[i] is not None:
            try:
                [ax.axvline(t, color=truth_color2, **truth_kwargs2)
                 for t in truths2[i]]
            except:
                ax.axvline(truths2[i], color=truth_color2, **truth_kwargs2)
        # Set titles.
        if show_titles:
            title = None
            if title_fmt is not None:
                ql, qm, qh = _quantile(x, [0.025, 0.5, 0.975], weights=weights)
                q_minus, q_plus = qm - ql, qh - qm
                fmt = "{{0:{0}}}".format(title_fmt).format
                title = r"${{{0}}}_{{-{1}}}^{{+{2}}}$"
                title = title.format(fmt(qm), fmt(q_minus), fmt(q_plus))
                title = "{0} = {1}".format(labels[i], title)
                ax.set_title(title, **title_kwargs)

    return fig, axes


def cornerplot_2truth(results, dims=None, span=None, quantiles=[0.025, 0.5, 0.975],
                      color='black', smooth=0.02, quantiles_2d=None, hist_kwargs=None,
                      hist2d_kwargs=None, labels=None, label_kwargs=None,
                      show_titles=False, title_fmt=".2f", title_kwargs=None,
                      truths1=None, truth_color1='red', truth_kwargs1=None,
                      truths2=None, truth_color2='blue', truth_kwargs2=None,
                      max_n_ticks=5, top_ticks=False, use_math_text=False,
                      verbose=False, fig=None):
    """
    Generate a corner plot of the 1-D and 2-D marginalized posteriors.

    Parameters
    ----------
    results : :class:`~dynesty.results.Results` instance
        A :class:`~dynesty.results.Results` instance from a nested
        sampling run. **Compatible with results derived from**
        `nestle <http://kylebarbary.com/nestle/>`_.

    dims : iterable of shape (ndim,), optional
        The subset of dimensions that should be plotted. If not provided,
        all dimensions will be shown.

    span : iterable with shape (ndim,), optional
        A list where each element is either a length-2 tuple containing
        lower and upper bounds or a float from `(0., 1.]` giving the
        fraction of (weighted) samples to include. If a fraction is provided,
        the bounds are chosen to be equal-tailed. An example would be::
        
        .. code::

            span = [(0., 10.), 0.95, (5., 6.)]
            

        Default is `0.999999426697` (5-sigma credible interval).

    quantiles : iterable, optional
        A list of fractional quantiles to overplot on the 1-D marginalized
        posteriors as vertical dashed lines. Default is `[0.025, 0.5, 0.975]`
        (spanning the 95%/2-sigma credible interval).

    color : str or iterable with shape (ndim,), optional
        A `~matplotlib`-style color (either a single color or a different
        value for each subplot) used when plotting the histograms.
        Default is `'black'`.

    smooth : float or iterable with shape (ndim,), optional
        The standard deviation (either a single value or a different value for
        each subplot) for the Gaussian kernel used to smooth the 1-D and 2-D
        marginalized posteriors, expressed as a fraction of the span.
        Default is `0.02` (2% smoothing). If an integer is provided instead,
        this will instead default to a simple (weighted) histogram with
        `bins=smooth`.

    quantiles_2d : iterable with shape (nquant,), optional
        The quantiles used for plotting the smoothed 2-D distributions.
        If not provided, these default to 0.5, 1, 1.5, and 2-sigma contours
        roughly corresponding to quantiles of `[0.1, 0.4, 0.65, 0.85]`.

    hist_kwargs : dict, optional
        Extra keyword arguments to send to the 1-D (smoothed) histograms.

    hist2d_kwargs : dict, optional
        Extra keyword arguments to send to the 2-D (smoothed) histograms.

    labels : iterable with shape (ndim,), optional
        A list of names for each parameter. If not provided, the default name
        used when plotting will follow :math:`x_i` style.

    label_kwargs : dict, optional
        Extra keyword arguments that will be sent to the
        `~matplotlib.axes.Axes.set_xlabel` and
        `~matplotlib.axes.Axes.set_ylabel` methods.

    show_titles : bool, optional
        Whether to display a title above each 1-D marginalized posterior
        showing the 0.5 quantile along with the upper/lower bounds associated
        with the 0.025 and 0.975 (95%/2-sigma credible interval) quantiles.
        Default is `True`.

    title_fmt : str, optional
        The format string for the quantiles provided in the title. Default is
        `'.2f'`.

    title_kwargs : dict, optional
        Extra keyword arguments that will be sent to the
        `~matplotlib.axes.Axes.set_title` command.

    truths : iterable with shape (ndim,), optional
        A list of reference values that will be overplotted on the traces and
        marginalized 1-D posteriors as solid horizontal/vertical lines.
        Individual values can be exempt using `None`. Default is `None`.

    truth_color : str or iterable with shape (ndim,), optional
        A `~matplotlib`-style color (either a single color or a different
        value for each subplot) used when plotting `truths`.
        Default is `'red'`.

    truth_kwargs : dict, optional
        Extra keyword arguments that will be used for plotting the vertical
        and horizontal lines with `truths`.

    max_n_ticks : int, optional
        Maximum number of ticks allowed. Default is `5`.

    top_ticks : bool, optional
        Whether to label the top (rather than bottom) ticks. Default is
        `False`.

    use_math_text : bool, optional
        Whether the axis tick labels for very large/small exponents should be
        displayed as powers of 10 rather than using `e`. Default is `False`.

    verbose : bool, optional
        Whether to print the values of the computed quantiles associated with
        each parameter. Default is `False`.

    fig : (`~matplotlib.figure.Figure`, `~matplotlib.axes.Axes`), optional
        If provided, overplot the traces and marginalized 1-D posteriors
        onto the provided figure. Otherwise, by default an
        internal figure is generated.

    Returns
    -------
    cornerplot : (`~matplotlib.figure.Figure`, `~matplotlib.axes.Axes`)
        Output corner plot.

    """

    # Initialize values.
    if quantiles is None:
        quantiles = []
    if truth_kwargs1 is None:
        truth_kwargs1 = dict()
    if truth_kwargs2 is None:
        truth_kwargs2 = dict()
    if label_kwargs is None:
        label_kwargs = dict()
    if title_kwargs is None:
        title_kwargs = dict()
    if hist_kwargs is None:
        hist_kwargs = dict()
    if hist2d_kwargs is None:
        hist2d_kwargs = dict()

    # Set defaults.
    hist_kwargs['alpha'] = hist_kwargs.get('alpha', 0.6)
    hist2d_kwargs['alpha'] = hist2d_kwargs.get('alpha', 0.6)
    hist2d_kwargs['levels'] = hist2d_kwargs.get('levels', quantiles_2d)
    truth_kwargs1['linestyle'] = truth_kwargs1.get('linestyle', 'solid')
    truth_kwargs1['linewidth'] = truth_kwargs1.get('linewidth', 2)
    truth_kwargs1['alpha'] = truth_kwargs1.get('alpha', 0.7)
    truth_kwargs2['linestyle'] = truth_kwargs2.get('linestyle', 'dashed')
    truth_kwargs2['linewidth'] = truth_kwargs2.get('linewidth', 2)
    truth_kwargs2['alpha'] = truth_kwargs2.get('alpha', 0.7)

    # Extract weighted samples.
    samples = results['samples']
    try:
        weights = np.exp(results['logwt'] - results['logz'][-1])
    except:
        weights = results['weights']

    # Deal with 1D results. A number of extra catches are also here
    # in case users are trying to plot other results besides the `Results`
    # instance generated by `dynesty`.
    samples = np.atleast_1d(samples)
    if len(samples.shape) == 1:
        samples = np.atleast_2d(samples)
    else:
        assert len(samples.shape) == 2, "Samples must be 1- or 2-D."
        samples = samples.T
    assert samples.shape[0] <= samples.shape[1], "There are more " \
                                                 "dimensions than samples!"

    # Slice samples based on provided `dims`.
    if dims is not None:
        samples = samples[dims]
    ndim, nsamps = samples.shape

    # Check weights.
    if weights.ndim != 1:
        raise ValueError("Weights must be 1-D.")
    if nsamps != weights.shape[0]:
        raise ValueError("The number of weights and samples disagree!")

    # Determine plotting bounds.
    if span is None:
        span = [0.999999426697 for i in range(ndim)]
    span = list(span)
    if len(span) != ndim:
        raise ValueError("Dimension mismatch between samples and span.")
    for i, _ in enumerate(span):
        try:
            xmin, xmax = span[i]
        except:
            q = [0.5 - 0.5 * span[i], 0.5 + 0.5 * span[i]]
            span[i] = _quantile(samples[i], q, weights=weights)

    # Set labels
    if labels is None:
        labels = [r"$x_{"+str(i+1)+"}$" for i in range(ndim)]

    # Setting up smoothing.
    if (isinstance(smooth, int_type) or isinstance(smooth, float_type)):
        smooth = [smooth for i in range(ndim)]

    # Setup axis layout (from `corner.py`).
    factor = 2.0  # size of side of one panel
    lbdim = 0.5 * factor  # size of left/bottom margin
    trdim = 0.2 * factor  # size of top/right margin
    whspace = 0.05  # size of width/height margin
    plotdim = factor * ndim + factor * (ndim - 1.) * whspace  # plot size
    dim = lbdim + plotdim + trdim  # total size

    # Initialize figure.
    if fig is None:
        fig, axes = plt.subplots(ndim, ndim, figsize=(dim, dim))
    else:
        try:
            fig, axes = fig
            axes = np.array(axes).reshape((ndim, ndim))
        except:
            raise ValueError("Mismatch between axes and dimension.")

    # Format figure.
    lb = lbdim / dim
    tr = (lbdim + plotdim) / dim
    fig.subplots_adjust(left=lb, bottom=lb, right=tr, top=tr,
                        wspace=whspace, hspace=whspace)

    # Plotting.
    for i, x in enumerate(samples):
        if np.shape(samples)[0] == 1:
            ax = axes
        else:
            ax = axes[i, i]

        # Plot the 1-D marginalized posteriors.

        # Setup axes
        ax.set_xlim(span[i])
        if max_n_ticks == 0:
            ax.xaxis.set_major_locator(NullLocator())
            ax.yaxis.set_major_locator(NullLocator())
        else:
            ax.xaxis.set_major_locator(MaxNLocator(max_n_ticks,
                                                   prune="lower"))
            ax.yaxis.set_major_locator(NullLocator())
        # Label axes.
        sf = ScalarFormatter(useMathText=use_math_text)
        ax.xaxis.set_major_formatter(sf)
        if i < ndim - 1:
            if top_ticks:
                ax.xaxis.set_ticks_position("top")
                [l.set_rotation(45) for l in ax.get_xticklabels()]
            else:
                ax.set_xticklabels([])
        else:
            [l.set_rotation(45) for l in ax.get_xticklabels()]
            ax.set_xlabel(labels[i], **label_kwargs)
            ax.xaxis.set_label_coords(0.5, -0.3)
        # Generate distribution.
        sx = smooth[i]
        if isinstance(sx, int_type):
            # If `sx` is an integer, plot a weighted histogram with
            # `sx` bins within the provided bounds.
            n, b, _ = ax.hist(x, bins=sx, weights=weights, color=color,
                              range=np.sort(span[i]), **hist_kwargs)
        else:
            # If `sx` is a float, oversample the data relative to the
            # smoothing filter by a factor of 10, then use a Gaussian
            # filter to smooth the results.
            bins = int(round(10. / sx))
            n, b = np.histogram(x, bins=bins, weights=weights,
                                range=np.sort(span[i]))
            n = norm_kde(n, 10.)
            b0 = 0.5 * (b[1:] + b[:-1])
            n, b, _ = ax.hist(b0, bins=b, weights=n,
                              range=np.sort(span[i]), color=color,
                              **hist_kwargs)
        ax.set_ylim([0., max(n) * 1.05])
        # Plot quantiles.
        if quantiles is not None and len(quantiles) > 0:
            qs = _quantile(x, quantiles, weights=weights)
            for q in qs:
                ax.axvline(q, lw=2, ls="dashed", color=color)
            if verbose:
                print("Quantiles:")
                print(labels[i], [blob for blob in zip(quantiles, qs)])
        # Add truth value(s) for mode 1.
        if truths1 is not None and truths1[i] is not None:
            try:
                [ax.axvline(t, color=truth_color1, **truth_kwargs1)
                 for t in truths1[i]]
            except:
                ax.axvline(truths1[i], color=truth_color1, **truth_kwargs1)
        # Add truth value(s) for mode 2.
        if truths2 is not None and truths2[i] is not None:
            try:
                [ax.axvline(t, color=truth_color2, **truth_kwargs2)
                 for t in truths2[i]]
            except:
                ax.axvline(truths2[i], color=truth_color2, **truth_kwargs2)
        # Set titles.
        if show_titles:
            title = None
            if title_fmt is not None:
                ql, qm, qh = _quantile(x, [0.025, 0.5, 0.975], weights=weights)
                q_minus, q_plus = qm - ql, qh - qm
                fmt = "{{0:{0}}}".format(title_fmt).format
                title = r"${{{0}}}_{{-{1}}}^{{+{2}}}$"
                title = title.format(fmt(qm), fmt(q_minus), fmt(q_plus))
                title = "{0} = {1}".format(labels[i], title)
                ax.set_title(title, **title_kwargs)

        for j, y in enumerate(samples):
            if np.shape(samples)[0] == 1:
                ax = axes
            else:
                ax = axes[i, j]

            # Plot the 2-D marginalized posteriors.

            # Setup axes.
            if j > i:
                ax.set_frame_on(False)
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            elif j == i:
                continue

            if max_n_ticks == 0:
                ax.xaxis.set_major_locator(NullLocator())
                ax.yaxis.set_major_locator(NullLocator())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(max_n_ticks,
                                                       prune="lower"))
                ax.yaxis.set_major_locator(MaxNLocator(max_n_ticks,
                                                       prune="lower"))
            # Label axes.
            sf = ScalarFormatter(useMathText=use_math_text)
            ax.xaxis.set_major_formatter(sf)
            ax.yaxis.set_major_formatter(sf)
            if i < ndim - 1:
                ax.set_xticklabels([])
            else:
                [l.set_rotation(45) for l in ax.get_xticklabels()]
                ax.set_xlabel(labels[j], **label_kwargs)
                ax.xaxis.set_label_coords(0.5, -0.3)
            if j > 0:
                ax.set_yticklabels([])
            else:
                [l.set_rotation(45) for l in ax.get_yticklabels()]
                ax.set_ylabel(labels[i], **label_kwargs)
                ax.yaxis.set_label_coords(-0.3, 0.5)
            # Generate distribution.
            sy = smooth[j]
            check_ix = isinstance(sx, int_type)
            check_iy = isinstance(sy, int_type)
            if check_ix and check_iy:
                fill_contours = False
                plot_contours = False
            else:
                fill_contours = True
                plot_contours = True
            hist2d_kwargs['fill_contours'] = hist2d_kwargs.get('fill_contours',
                                                               fill_contours)
            hist2d_kwargs['plot_contours'] = hist2d_kwargs.get('plot_contours',
                                                               plot_contours)
            contour2d_alpha(y, x, ax=ax, span=[span[j], span[i]],
                    weights=weights, color=color, smooth=[sy, sx],
                    **hist2d_kwargs)
            # dyplot._hist2d(y, x, ax=ax, span=[span[j], span[i]],
            #         weights=weights, color=color, smooth=[sy, sx],
            #         **hist2d_kwargs)
            # Add truth values for mode 1.
            if truths1 is not None:
                if truths1[j] is not None:
                    try:
                        [ax.axvline(t, color=truth_color1, **truth_kwargs1)
                         for t in truths1[j]]
                    except:
                        ax.axvline(truths1[j], color=truth_color1,
                                   **truth_kwargs1)
                if truths1[i] is not None:
                    try:
                        [ax.axhline(t, color=truth_color1, **truth_kwargs1)
                         for t in truths1[i]]
                    except:
                        ax.axhline(truths1[i], color=truth_color1,
                                   **truth_kwargs1)
            # Add truth values for mode 2.
            if truths2 is not None:
                if truths2[j] is not None:
                    try:
                        [ax.axvline(t, color=truth_color2, **truth_kwargs2)
                         for t in truths2[j]]
                    except:
                        ax.axvline(truths2[j], color=truth_color2,
                                   **truth_kwargs2)
                if truths2[i] is not None:
                    try:
                        [ax.axhline(t, color=truth_color2, **truth_kwargs2)
                         for t in truths2[i]]
                    except:
                        ax.axhline(truths2[i], color=truth_color2,
                                   **truth_kwargs2)

    return (fig, axes)


def contour2d_alpha(x, y, smooth=0.02, span=None, weights=None, sigma_levels=[1, 2, 3],
                    ax=None, color='gray', 
                    plot_density=True,
                    plot_contours=True, 
                    contour_kwargs=None, 
                    **kwargs):
    """
    Simplified/modified from dynesty's plotting._hist2d function.
    Plots non-filled 2D contours, where the contours are the 
    0.5, 1, 1.5, 2 sigma contours (note this)

    Parameters
    ----------
    x : interable with shape (nsamps,)
       Sample positions in the first dimension.

    y : iterable with shape (nsamps,)
       Sample positions in the second dimension.

    span : iterable with shape (ndim,), optional
        A list where each element is either a length-2 tuple containing
        lower and upper bounds or a float from `(0., 1.]` giving the
        fraction of (weighted) samples to include. If a fraction is provided,
        the bounds are chosen to be equal-tailed. An example would be:
        
        .. code::

            `span = [(0., 10.), 0.95, (5., 6.)]`
            

        Default is `0.999999426697` (5-sigma credible interval).

    weights : iterable with shape (nsamps,)
        Weights associated with the samples. Default is `None` (no weights).

    sigma_levels : iterable, optional
        The contour levels to draw. Default are `[1, 2, 3]`-sigma.
        UNITS ARE IN SIGMA

    ax : `~matplotlib.axes.Axes`, optional
        An `~matplotlib.axes.axes` instance on which to add the 2-D histogram.
        If not provided, a figure will be generated.

    color : str, optional
        The `~matplotlib`-style color used to draw lines and color cells
        and contours. Default is `'gray'`.

    plot_density : bool, optional
        Whether to draw the density colormap. Default is `True`.

    plot_contours : bool, optional
        Whether to draw the contours. Default is `True`.

    contour_kwargs : dict
        Any additional keyword arguments to pass to the `contour` method.

    data_kwargs : dict
        Any additional keyword arguments to pass to the `plot` method when
        adding the individual data points.

    """
    if ax is None:
        ax = plt.gca()

    # Determine plotting bounds.
    data = [x, y]
    if span is None:
        span = [0.999999426697 for i in range(2)]
    span = list(span)
    if len(span) != 2:
        raise ValueError("Dimension mismatch between samples and span.")
    for i, _ in enumerate(span):
        try:
            xmin, xmax = span[i]
        except:
            q = [0.5 - 0.5 * span[i], 0.5 + 0.5 * span[i]]
            span[i] = _quantile(data[i], q, weights=weights)

    # Get the contour levels
    levels = []
    for sigma in sigma_levels:
        level = 1.0 - np.exp(-0.5 * np.array([sigma]) ** 2)
        levels.append(level)
                              
    # Color map for the density plot, over-plotted to indicate the
    # density of the points near the center.
    density_cmap = LinearSegmentedColormap.from_list(
        "density_cmap", [color, (1, 1, 1, 0)])

    # Color map used to hide the points at the high density areas.
    white_cmap = LinearSegmentedColormap.from_list(
        "white_cmap", [(1, 1, 1), (1, 1, 1)], N=2)

    # Initialize smoothing.
    if (isinstance(smooth, int_type) or isinstance(smooth, float_type)):
        smooth = [smooth, smooth]
    bins = []
    svalues = []
    for s in smooth:
        if isinstance(s, int_type):
            # If `s` is an integer, the weighted histogram has
            # `s` bins within the provided bounds.
            bins.append(s)
            svalues.append(0.)
        else:
            # If `s` is a float, oversample the data relative to the
            # smoothing filter by a factor of 2, then use a Gaussian
            # filter to smooth the results.
            bins.append(int(round(2. / s)))
            svalues.append(2.)

    # We'll make the 2D histogram to directly estimate the density.
    try:
        H, X, Y = np.histogram2d(x.flatten(), y.flatten(), bins=bins,
                                 range=list(map(np.sort, span)),
                                 weights=weights)
    except ValueError:
        raise ValueError("It looks like at least one of your sample columns "
                         "have no dynamic range.")

    # Smooth the results.
    if not np.all(svalues == 0.):
        H = norm_kde(H, svalues)

    # Compute the density levels.
    Hflat = H.flatten()
    inds = np.argsort(Hflat)[::-1]
    Hflat = Hflat[inds]
    sm = np.cumsum(Hflat)
    sm /= sm[-1]

    Vs = []
    for level in levels:
        V = np.empty(len(level))
        for i, v0 in enumerate(level):
            try:
                V[i] = Hflat[sm <= v0][-1]
            except:
                V[i] = Hflat[0]
        V.sort()
        m = (np.diff(V) == 0)
        if np.any(m) and plot_contours:
            logging.warning("Too few points to create valid contours.")
        while np.any(m):
            V[np.where(m)[0][0]] *= 1.0 - 1e-4
            m = (np.diff(V) == 0)
        V.sort()        
        Vs.append(V)

    # Compute the bin centers.
    X1, Y1 = 0.5 * (X[1:] + X[:-1]), 0.5 * (Y[1:] + Y[:-1])

    # Extend the array for the sake of the contours at the plot edges.
    H2 = H.min() + np.zeros((H.shape[0] + 4, H.shape[1] + 4))
    H2[2:-2, 2:-2] = H
    H2[2:-2, 1] = H[:, 0]
    H2[2:-2, -2] = H[:, -1]
    H2[1, 2:-2] = H[0]
    H2[-2, 2:-2] = H[-1]
    H2[1, 1] = H[0, 0]
    H2[1, -2] = H[0, -1]
    H2[-2, 1] = H[-1, 0]
    H2[-2, -2] = H[-1, -1]
    X2 = np.concatenate([X1[0] + np.array([-2, -1]) * np.diff(X1[:2]), X1,
                         X1[-1] + np.array([1, 2]) * np.diff(X1[-2:])])
    Y2 = np.concatenate([Y1[0] + np.array([-2, -1]) * np.diff(Y1[:2]), Y1,
                         Y1[-1] + np.array([1, 2]) * np.diff(Y1[-2:])])

    if plot_density:
        ax.pcolor(X, Y, H.max() - H.T, cmap=density_cmap)

    if plot_contours:
        if contour_kwargs is None:
            contour_kwargs = dict()
            alphas = np.linspace(0.2, 1, len(levels))[::-1]
            for ii, V in enumerate(Vs):
#                contour_kwargs['alpha'] = contour_kwargs.get('alpha', alphas[ii])
#                ax.contour(X2, Y2, H2.T, V, colors = color, contour_kwargs=contour_kwargs, **kwargs) # alpha = alphas[ii], 
                ax.contour(X2, Y2, H2.T, V, colors = color, alpha = alphas[ii])

        else:
            for ii, V in enumerate(Vs):
                ax.contour(X2, Y2, H2.T, V, colors = color, **contour_kwargs, **kwargs)

    ax.set_xlim(span[0])
    ax.set_ylim(span[1])

    return ax


def traceplot_custom(results_list, quantiles=[0.025, 0.5, 0.975],
                     smooth=0.02, thin=1, dims=None,
                     contour_labels_list=None,
                     post_color_list=['blue'], post_kwargs=None, kde=True, nkde=1000,
                     trace_cmap='plasma', trace_color=None, trace_kwargs=None,
                     connect=False, connect_highlight=10, connect_color='red',
                     connect_kwargs=None, max_n_ticks=5, use_math_text=False,
                     labels=None, label_kwargs=None,
                     show_titles=False, title_fmt=".2f", title_kwargs=None,
                     truths=None, truth_color='red', truth_kwargs=None,
                     verbose=False, fig=None):
    """
    Plot traces and marginalized posteriors for each parameter.
    Allows you to plot multiple trace plots on top of each other.
    The keywords are mostly the same as the dynesty default, only listing the new keywords here.

    Parameters
    ----------
    results_list : list of :class:`~dynesty.results.Results` instance
        A :class:`~dynesty.results.Results` instance from a nested
        sampling run. **Compatible with results derived from**
        `nestle <http://kylebarbary.com/nestle/>`_.

    post_color_list : list of length the same as results_list
        List of `~matplotlib`-style colors.
    
    contour_labels_list : list of length the same as results_list
        List of strings for labelling each contour.

    Returns
    -------
    traceplot : (`~matplotlib.figure.Figure`, `~matplotlib.axes.Axes`)
        Output trace plot.

    """

    # Initialize values.
    if title_kwargs is None:
        title_kwargs = dict()
    if label_kwargs is None:
        label_kwargs = dict()
    if trace_kwargs is None:
        trace_kwargs = dict()
    if connect_kwargs is None:
        connect_kwargs = dict()
    if post_kwargs is None:
        post_kwargs = dict()
    if truth_kwargs is None:
        truth_kwargs = dict()

    # Set defaults.
    connect_kwargs['alpha'] = connect_kwargs.get('alpha', 0.7)
    post_kwargs['alpha'] = post_kwargs.get('alpha', 0.6)
    trace_kwargs['s'] = trace_kwargs.get('s', 3)
    trace_kwargs['edgecolor'] = trace_kwargs.get('edgecolor', None)
    trace_kwargs['edgecolors'] = trace_kwargs.get('edgecolors', None)
    truth_kwargs['linestyle'] = truth_kwargs.get('linestyle', 'solid')
    truth_kwargs['linewidth'] = truth_kwargs.get('linewidth', 2)

    samples_list = []
    weights_list = []
    span_list_lo = []
    span_list_hi = []

    for results in results_list:
        # Extract weighted samples.
        samples = results['samples']
        logvol = results['logvol']
        try:
            weights = np.exp(results['logwt'] - results['logz'][-1])
        except:
            weights = results['weights']
        if kde:
            # Derive kernel density estimate.
            wt_kde = gaussian_kde(resample_equal(-logvol, weights))  # KDE
            logvol_grid = np.linspace(logvol[0], logvol[-1], nkde)  # resample
            wt_grid = wt_kde.pdf(-logvol_grid)  # evaluate KDE PDF
            wts = np.interp(-logvol, -logvol_grid, wt_grid)  # interpolate
        else:
            wts = weights

        # Deal with 1D results. A number of extra catches are also here
        # in case users are trying to plot other results besides the `Results`
        # instance generated by `dynesty`.
        samples = np.atleast_1d(samples)
        if len(samples.shape) == 1:
            samples = np.atleast_2d(samples)
        else:
            assert len(samples.shape) == 2, "Samples must be 1- or 2-D."
            samples = samples.T
        assert samples.shape[0] <= samples.shape[1], "There are more " \
                                                 "dimensions than samples!"

        # Slice samples based on provided `dims`.
        if dims is not None:
            samples = samples[dims]
        ndim, nsamps = samples.shape

        # Check weights.
        if weights.ndim != 1:
            raise ValueError("Weights must be 1-D.")
        if nsamps != weights.shape[0]:
            raise ValueError("The number of weights and samples disagree!")

        # Check ln(volume).
        if logvol.ndim != 1:
            raise ValueError("Ln(volume)'s must be 1-D.")
        if nsamps != logvol.shape[0]:
            raise ValueError("The number of ln(volume)'s and samples disagree!")

        # Check sample IDs.
        if connect:
            try:
                samples_id = results['samples_id']
                uid = np.unique(samples_id)
            except:
                raise ValueError("Sample IDs are not defined!")
            try:
                ids = connect_highlight[0]
                ids = connect_highlight
            except:
                ids = np.random.choice(uid, size=connect_highlight, replace=False)

        # Determine plotting bounds for marginalized 1-D posteriors.
        span = [0.999999426697 for i in range(ndim)]
        span = list(span)
        span_lo = list(span)
        span_hi = list(span)
        if len(span) != ndim:
            raise ValueError("Dimension mismatch between samples and span.")
        for i, _ in enumerate(span):
            try:
                xmin, xmax = span[i]
            except:
                q = [0.5 - 0.5 * span[i], 0.5 + 0.5 * span[i]]
                span_lo[i] = _quantile(samples[i], q, weights=weights)[0]
                span_hi[i] = _quantile(samples[i], q, weights=weights)[1]

        samples_list.append(samples)
        weights_list.append(weights)
        span_list_hi.append(span_hi)
        span_list_lo.append(span_lo)

    span = []
    for param in np.arange(len(span_list_hi[0])):
        list_hi = []
        list_lo = []
        for nres in np.arange(len(span_list_hi)):
            list_hi.append(span_list_hi[nres][param])
            list_lo.append(span_list_lo[nres][param])
        hi = np.max(list_hi)
        lo = np.min(list_lo)
        span.append([lo, hi])

    # Setting up labels.
    if labels is None:
        labels = [r"$x_{"+str(i+1)+"}$" for i in range(ndim)]

    # Setting up smoothing.
    if (isinstance(smooth, int_type) or isinstance(smooth, float_type)):
        smooth = [smooth for i in range(ndim)]

    # Setting up default plot layout.
    if fig is None:
        fig, axes = plt.subplots(ndim, 2, figsize=(12, 3*ndim))
    else:
        fig, axes = fig
        try:
            axes.reshape(ndim, 2)
        except:
            raise ValueError("Provided axes do not match the required shape "
                             "for plotting samples.")

    # Plotting.
    for j, samples in enumerate(samples_list):
        weights = weights_list[j]
        color = post_color_list[j]
        if contour_labels_list is not None:
            contour_label = contour_labels_list[j]
        for i, x in enumerate(samples):

            #
            # Plot trace.
            #
    
            # Establish axes.
            if np.shape(samples)[0] == 1:
                ax = axes[1]
            else:
                ax = axes[i, 0]
            # Set color(s)/colormap(s).
            if trace_color is not None:
                if isinstance(trace_color, str_type):
                    color = trace_color
                else:
                    color = trace_color[j]
            else:
                color = wts[::thin]
            if isinstance(trace_cmap, str_type):
                cmap = trace_cmap
            else:
                cmap = trace_cmap[j]
            # Setup axes.
            ax.set_xlim([0., -min(logvol)])
            ax.set_ylim([min(x), max(x)])
            if max_n_ticks == 0:
                ax.xaxis.set_major_locator(NullLocator())
                ax.yaxis.set_major_locator(NullLocator())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(max_n_ticks))
                ax.yaxis.set_major_locator(MaxNLocator(max_n_ticks))
            # Label axes.
            sf = ScalarFormatter(useMathText=use_math_text)
            ax.yaxis.set_major_formatter(sf)
            ax.set_xlabel(r"$-\ln X$", **label_kwargs)
            ax.set_ylabel(labels[i], **label_kwargs)
            # Generate scatter plot.
            ax.scatter(-logvol[::thin], x[::thin], c=color, cmap=cmap,
                       **trace_kwargs)
            if connect:
                # Add lines highlighting specific particle paths.
                for j in ids:
                    sel = (samples_id[::thin] == j)
                    ax.plot(-logvol[::thin][sel], x[::thin][sel],
                            color=connect_color, **connect_kwargs)
            # Add truth value(s).
            if truths is not None and truths[i] is not None:
                try:
                    [ax.axhline(t, color=truth_color, **truth_kwargs)
                     for t in truths[i]]
                except:
                    ax.axhline(truths[i], color=truth_color, **truth_kwargs)
    
            # Plot marginalized 1-D posterior.
    
            # Establish axes.
            if np.shape(samples)[0] == 1:
                ax = axes[0]
            else:
                ax = axes[i, 1]
            # Set color(s).
            if isinstance(post_color_list, str_type):
                color = post_color_list
            else:
                color = post_color_list[j]
            # Setup axes
            ax.set_xlim(span[i])
            if max_n_ticks == 0:
                ax.xaxis.set_major_locator(NullLocator())
                ax.yaxis.set_major_locator(NullLocator())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(max_n_ticks))
                ax.yaxis.set_major_locator(NullLocator())
            # Label axes.
            sf = ScalarFormatter(useMathText=use_math_text)
            ax.xaxis.set_major_formatter(sf)
            ax.set_xlabel(labels[i], **label_kwargs)
            # Generate distribution.
            s = smooth[i]
            if isinstance(s, int_type):
                # If `s` is an integer, plot a weighted histogram with
                # `s` bins within the provided bounds.
                n, b, _ = ax.hist(x, bins=s, weights=weights, color=color,
                                  range=np.sort(span[i]), **post_kwargs)
                x0 = np.array(list(zip(b[:-1], b[1:]))).flatten()
                y0 = np.array(list(zip(n, n))).flatten()
            else:
                # If `s` is a float, oversample the data relative to the
                # smoothing filter by a factor of 10, then use a Gaussian
                # filter to smooth the results.
                bins = int(round(10. / s))
                n, b = np.histogram(x, bins=bins, weights=weights,
                                    range=np.sort(span[i]))
                n = norm_kde(n, 10.)
                x0 = 0.5 * (b[1:] + b[:-1])
                y0 = n
                ax.fill_between(x0, y0, color=color, **post_kwargs)
            ax.set_ylim([0., max(y0) * 1.05])
            # Plot quantiles.
            if quantiles is not None and len(quantiles) > 0:
                qs = _quantile(x, quantiles, weights=weights)
                for q in qs:
                    ax.axvline(q, lw=2, ls="dashed", color=color)
                if verbose:
                    print("Quantiles:")
                    print(labels[i], [blob for blob in zip(quantiles, qs)])
            # Add truth value(s).
            if truths is not None and truths[i] is not None:
                try:
                    [ax.axvline(t, color=truth_color, **truth_kwargs)
                     for t in truths[i]]
                except:
                    ax.axvline(truths[i], color=truth_color, **truth_kwargs)
            # Set titles.
            if show_titles:
                title = None
                if title_fmt is not None:
                    ql, qm, qh = _quantile(x, [0.025, 0.5, 0.975], weights=weights)
                    q_minus, q_plus = qm - ql, qh - qm
                    fmt = "{{0:{0}}}".format(title_fmt).format
                    title = r"${{{0}}}_{{-{1}}}^{{+{2}}}$"
                    title = title.format(fmt(qm), fmt(q_minus), fmt(q_plus))
                    title = "{0} = {1}".format(labels[i], title)
                    ax.set_title(title, **title_kwargs)
    
    return fig, axes


def cornerplot_custom(results_list, dims=None, quantiles=[0.025, 0.5, 0.975],
                      color_list=['blue'], smooth=0.02, quantiles_2d=None, hist_kwargs=None,
                      hist2d_kwargs=None, labels=None, label_kwargs=None,
                      contour_labels_list=None,
                      show_titles=False, title_fmt=".2f", title_kwargs=None,
                      truths=None, truth_color='red', truth_kwargs=None,
                      max_n_ticks=5, top_ticks=False, use_math_text=False,
                      verbose=False, fig=None,
                      number_fontsize=10, label_offset=-0.4):
    """
    Generate a corner plot of the 1-D and 2-D marginalized posteriors.
    Allows you to plot multiple corner plots on top of each other.
    The keywords are mostly the same as dynesty default, only listing the new keywords here.

    Parameters
    ----------
    results_list : list of  :class:`~dynesty.results.Results` instance
        A :class:`~dynesty.results.Results` instance from a nested
        sampling run. **Compatible with results derived from**
        `nestle <http://kylebarbary.com/nestle/>`_.

    color_list : list of length the same as results_list
        List of `~matplotlib`-style colors.
    
    contour_labels_list : list of length the same as results_list
        List of strings for labelling each contour.

    Returns
    -------
    cornerplot : (`~matplotlib.figure.Figure`, `~matplotlib.axes.Axes`)
        Output corner plot.

    """

    # Initialize values.
    if quantiles is None:
        quantiles = []
    if truth_kwargs is None:
        truth_kwargs = dict()
    if label_kwargs is None:
        label_kwargs = dict()
    if title_kwargs is None:
        title_kwargs = dict()
    if hist_kwargs is None:
        hist_kwargs = dict()
    if hist2d_kwargs is None:
        hist2d_kwargs = dict()

    # Set defaults.
    hist_kwargs['alpha'] = hist_kwargs.get('alpha', 0.6)
    hist2d_kwargs['alpha'] = hist2d_kwargs.get('alpha', 0.6)
    hist2d_kwargs['levels'] = hist2d_kwargs.get('levels', quantiles_2d)
    truth_kwargs['linestyle'] = truth_kwargs.get('linestyle', 'solid')
    truth_kwargs['linewidth'] = truth_kwargs.get('linewidth', 2)
    truth_kwargs['alpha'] = truth_kwargs.get('alpha', 0.7)

    samples_list = []
    weights_list = []
    span_list_lo = []
    span_list_hi = []

    for results in results_list:
        # Extract weighted samples.
        samples = results['samples']
        try:
            weights = np.exp(results['logwt'] - results['logz'][-1])
        except:
            weights = results['weights']
    
        # Deal with 1D results. A number of extra catches are also here
        # in case users are trying to plot other results besides the `Results`
        # instance generated by `dynesty`.
        samples = np.atleast_1d(samples)
        if len(samples.shape) == 1:
            samples = np.atleast_2d(samples)
        else:
            assert len(samples.shape) == 2, "Samples must be 1- or 2-D."
            samples = samples.T
        assert samples.shape[0] <= samples.shape[1], "There are more " \
                                                     "dimensions than samples!"
    
        # Slice samples based on provided `dims`.
        if dims is not None:
            samples = samples[dims]
        ndim, nsamps = samples.shape
    
        # Check weights.
        if weights.ndim != 1:
            raise ValueError("Weights must be 1-D.")
        if nsamps != weights.shape[0]:
            raise ValueError("The number of weights and samples disagree!")
    
        # Determine plotting bounds.
        span = [0.999999426697 for i in range(ndim)]
        span = list(span)
        span_lo = list(span)
        span_hi = list(span)
        if len(span) != ndim:
            raise ValueError("Dimension mismatch between samples and span.")
        for i, _ in enumerate(span):
            try:
                xmin, xmax = span[i]
            except:
                q = [0.5 - 0.5 * span[i], 0.5 + 0.5 * span[i]]
                span_lo[i] = _quantile(samples[i], q, weights=weights)[0]
                span_hi[i] = _quantile(samples[i], q, weights=weights)[1]
        
        samples_list.append(samples)
        weights_list.append(weights)
        span_list_hi.append(span_hi)
        span_list_lo.append(span_lo)

    span = []
    for param in np.arange(len(span_list_hi[0])):
        list_hi = []
        list_lo = []
        for nres in np.arange(len(span_list_hi)):
            list_hi.append(span_list_hi[nres][param])
            list_lo.append(span_list_lo[nres][param])
        hi = np.max(list_hi)
        lo = np.min(list_lo)
        span.append([lo, hi])
        
    # Set labels
    if labels is None:
        labels = [r"$x_{"+str(i+1)+"}$" for i in range(ndim)]
    
    # Setting up smoothing.
    if (isinstance(smooth, int_type) or isinstance(smooth, float_type)):
        smooth = [smooth for i in range(ndim)]
    
    # Setup axis layout (from `corner.py`).
    factor = 2.0  # size of side of one panel
    lbdim = 0.5 * factor  # size of left/bottom margin
    trdim = 0.2 * factor  # size of top/right margin
    whspace = 0.05  # size of width/height margin
    plotdim = factor * ndim + factor * (ndim - 1.) * whspace  # plot size
    dim = lbdim + plotdim + trdim  # total size

    # Initialize figure.
    if fig is None:
        fig, axes = plt.subplots(ndim, ndim, figsize=(dim, dim))
    else:
        try:
            fig, axes = fig
            axes = np.array(axes).reshape((ndim, ndim))
        except:
            raise ValueError("Mismatch between axes and dimension.")

    # Format figure.
    lb = lbdim / dim
    tr = (lbdim + plotdim) / dim
    fig.subplots_adjust(left=lb, bottom=lb, right=tr, top=tr,
                        wspace=whspace, hspace=whspace)

    # Plotting.
    for j, samples in enumerate(samples_list):
        weights = weights_list[j]
        color = color_list[j]
        if contour_labels_list is not None:
            contour_label = contour_labels_list[j]
        for i, x in enumerate(samples):
            if np.shape(samples)[0] == 1:
                ax = axes
            else:
                ax = axes[i, i]

            # Plot the 1-D marginalized posteriors.
    
            # Setup axes
            ax.set_xlim(span[i])
            if max_n_ticks == 0:
                ax.xaxis.set_major_locator(NullLocator())
                ax.yaxis.set_major_locator(NullLocator())

            else:
                ax.xaxis.set_major_locator(MaxNLocator(max_n_ticks,
                                                       prune="lower"))
                ax.yaxis.set_major_locator(NullLocator())
            # Label axes.
            sf = ScalarFormatter(useMathText=use_math_text)
            ax.xaxis.set_major_formatter(sf)
            ax.tick_params(axis='both', which='major', labelsize=number_fontsize) 
            if i < ndim - 1:
                if top_ticks:
                    ax.xaxis.set_ticks_position("top")
                    [l.set_rotation(45) for l in ax.get_xticklabels()]
                else:
                    ax.set_xticklabels([])
            else:
                [l.set_rotation(45) for l in ax.get_xticklabels()]
                ax.set_xlabel(labels[i], **label_kwargs)
                ax.xaxis.set_label_coords(0.5, label_offset)
            # Generate distribution.
            sx = smooth[i]
            if isinstance(sx, int_type):
                # If `sx` is an integer, plot a weighted histogram with
                # `sx` bins within the provided bounds.
                n, b, _ = ax.hist(x, bins=sx, weights=weights, color=color,
                                  range=np.sort(span[i]), **hist_kwargs)
            else:
                # If `sx` is a float, oversample the data relative to the
                # smoothing filter by a factor of 10, then use a Gaussian
                # filter to smooth the results.
                bins = int(round(10. / sx))
                n, b = np.histogram(x, bins=bins, weights=weights,
                                    range=np.sort(span[i]))
                n = norm_kde(n, 10.)
                b0 = 0.5 * (b[1:] + b[:-1])
                n, b, _ = ax.hist(b0, bins=b, weights=n,
                                  range=np.sort(span[i]), color=color,
                                  **hist_kwargs)
            ax.set_ylim([0., max(n) * 1.05])
            # Plot quantiles.
            if quantiles is not None and len(quantiles) > 0:
                qs = _quantile(x, quantiles, weights=weights)
                for q in qs:
                    ax.axvline(q, lw=2, ls="dashed", color=color)
                if verbose:
                    print("Quantiles:")
                    print(labels[i], [blob for blob in zip(quantiles, qs)])
            # Add truth value(s).
            if truths is not None and truths[i] is not None:
                try:
                    [ax.axvline(t, color=truth_color, **truth_kwargs)
                     for t in truths[i]]
                except:
                    ax.axvline(truths[i], color=truth_color, **truth_kwargs)
            # Set titles.
            if show_titles:
                title = None
                if title_fmt is not None:
                    ql, qm, qh = _quantile(x, [0.025, 0.5, 0.975], weights=weights)
                    q_minus, q_plus = qm - ql, qh - qm
                    fmt = "{{0:{0}}}".format(title_fmt).format
                    title = r"${{{0}}}_{{-{1}}}^{{+{2}}}$"
                    title = title.format(fmt(qm), fmt(q_minus), fmt(q_plus))
                    title = "{0} = {1}".format(labels[i], title)
                    ax.set_title(title, **title_kwargs)
    
            for j, y in enumerate(samples):
                if np.shape(samples)[0] == 1:
                    ax = axes
                else:
                    ax = axes[i, j]
    
                # Plot the 2-D marginalized posteriors.
    
                # Setup axes.
                if j > i:
                    ax.set_frame_on(False)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    continue
                elif j == i:
                    continue
    
                if max_n_ticks == 0:
                    ax.xaxis.set_major_locator(NullLocator())
                    ax.yaxis.set_major_locator(NullLocator())
                else:
                    ax.xaxis.set_major_locator(MaxNLocator(max_n_ticks,
                                                           prune="lower"))
                    ax.yaxis.set_major_locator(MaxNLocator(max_n_ticks,
                                                           prune="lower"))
                # Label axes.
                sf = ScalarFormatter(useMathText=use_math_text)
                ax.xaxis.set_major_formatter(sf)
                ax.yaxis.set_major_formatter(sf)
                ax.tick_params(axis='both', which='major', labelsize=number_fontsize)
                if i < ndim - 1:
                    ax.set_xticklabels([])
                else:
                    [l.set_rotation(45) for l in ax.get_xticklabels()]
                    ax.set_xlabel(labels[j], **label_kwargs)
                    ax.xaxis.set_label_coords(0.5, label_offset)
                if j > 0:
                    ax.set_yticklabels([])
                else:
                    [l.set_rotation(45) for l in ax.get_yticklabels()]
                    ax.set_ylabel(labels[i], **label_kwargs)
                    ax.yaxis.set_label_coords(label_offset, 0.5)
                # Generate distribution.
                sy = smooth[j]
                check_ix = isinstance(sx, int_type)
                check_iy = isinstance(sy, int_type)
                if check_ix and check_iy:
                    fill_contours = False
                    plot_contours = False
                else:
                    fill_contours = True
                    plot_contours = True
                hist2d_kwargs['fill_contours'] = hist2d_kwargs.get('fill_contours',
                                                                   fill_contours)
                hist2d_kwargs['plot_contours'] = hist2d_kwargs.get('plot_contours',
                                                                   plot_contours)
                hist_kwargs['alpha'] = hist_kwargs.get('alpha', 0.6)
#                hist2d_kwargs['label'] = hist_kwargs.get('label', contour_label)

                contour2d_alpha(y, x, ax=ax, span=[span[j], span[i]],
                                weights=weights, color=color, smooth=[sy, sx],
                                **hist2d_kwargs)
                # dyplot._hist2d(y, x, ax=ax, span=[span[j], span[i]],
                #                weights=weights, color=color, smooth=[sy, sx],
                #                **hist2d_kwargs)
                # Add truth values
                if truths is not None:
                    if truths[j] is not None:
                        try:
                            [ax.axvline(t, color=truth_color, **truth_kwargs)
                             for t in truths[j]]
                        except:
                            ax.axvline(truths[j], color=truth_color,
                                       **truth_kwargs)
                    if truths[i] is not None:
                        try:
                            [ax.axhline(t, color=truth_color, **truth_kwargs)
                             for t in truths[i]]
                        except:
                            ax.axhline(truths[i], color=truth_color,
                                       **truth_kwargs)
    return (fig, axes)

