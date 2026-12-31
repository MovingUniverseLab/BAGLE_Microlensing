"""
JAX ports of the ``log10_piE`` / ``phi_muRel`` parameterizations.

Covers the classes merged from ``jax_pymc_phi_muRel_param``:
``PSPL_PhotParam4``/``5``, ``PSPL_GP_PhotParam5_2``, ``PSPL_PhotAstromParam8``
and ``BSPL_PhotAstromParam8``. Param5 and Param8 define the ``u0_amp`` sign
relative to the trajectory (``u0_perp = True``) instead of Gould 2004.

The shared parity tests in ``test_swap_parity.py`` use ``phi_muRel = 45``,
where ``cos(phi) > 0`` and the two sign conventions give the same ``u0``.
These tests use ``phi_muRel = 200`` so a dropped ``u0_perp`` flag fails.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")

import bagle.model as model_np
import bagle.model_fitter as model_fitter
import bagle.model_jax as model_jax
from bagle.model_fitter_jax import MicrolensSolver, build_explicit_jax_loglik_fn
from test_swap_parity import (
    _FORWARD_ATOL,
    _construct,
    _epochs,
    _init_values,
    _lnl_atol,
    _make_fitter,
    _synthetic_data,
    _t0_of,
)

# Direction of muRel with cos(phi) < 0, where Gould and trajectory signs differ.
_PHI = 200.0

# Classes with the trajectory-relative u0_amp sign.
_PERP_CLASSES = [
    "PSPL_Phot_noPar_Param5",
    "PSPL_Phot_Par_Param5",
    "PSPL_Phot_Par_GP_Param5_2",
    "PSPL_PhotAstrom_noPar_Param8",
    "PSPL_PhotAstrom_Par_Param8",
    "BSPL_PhotAstrom_noPar_Param8",
    "BSPL_PhotAstrom_Par_Param8",
]

# Gould-sign photometry-only classes (no Param7-style astrometry twin).
_GOULD_CLASSES = [
    "PSPL_Phot_noPar_Param4",
    "PSPL_Phot_Par_Param4",
]


def _values_at_phi(class_name, phi=_PHI):
    """
    Canonical constructor values with ``phi_muRel`` replaced.

    Parameters
    ----------
    class_name : str
        Concrete model class name (present in both modules).
    phi : float, optional
        ``phi_muRel`` in degrees East of North.

    Returns
    -------
    values : dict
        Name-keyed constructor values for :func:`_construct`.
    """
    ref_cls = getattr(model_np, class_name)
    values = _init_values(ref_cls, model_np)

    # Only the muRel direction changes; everything else stays canonical.
    values["phi_muRel"] = phi

    return values


def _traced_and_host(jax_cls, data, values, tmp_path):
    """
    Traced JAX lnL and host ``model_jax`` lnL at one parameter point.

    Parameters
    ----------
    jax_cls : type
        ``model_jax`` model class.
    data : dict
        Fitter data dictionary.
    values : dict
        Constructor values (also the fitter parameter point).
    tmp_path : path-like
        Directory for the solver basename.

    Returns
    -------
    traced, host : float
        Log-likelihoods from the traced function and from the host solver.
    """
    fitter = _make_fitter(MicrolensSolver, data, jax_cls, tmp_path)
    fn, _ctx = build_explicit_jax_loglik_fn(fitter)
    vec = fitter.to_param_vector(fitter.to_param_dict(values))

    traced = float(fn(vec))
    host = float(fitter.log_likely(values))

    return traced, host


@pytest.mark.parametrize("class_name", _PERP_CLASSES + _GOULD_CLASSES)
def test_forward_matches_numpy_at_phi_200(class_name):
    """``u0``, ``xL0``, photometry, and astrometry match ``model.py``."""
    values = _values_at_phi(class_name)
    ref = _construct(getattr(model_np, class_name), model_np, values)
    jax = _construct(getattr(model_jax, class_name), model_jax, values)

    # Closest-approach vector carries the sign convention.
    np.testing.assert_allclose(np.asarray(jax.u0, dtype=float),
                               np.asarray(ref.u0, dtype=float),
                               rtol=0.0, atol=1e-12)

    # Lens position at t0 depends on u0 for the astrometric classes.
    if hasattr(ref, "xL0"):
        np.testing.assert_allclose(np.asarray(jax.xL0, dtype=float),
                                   np.asarray(ref.xL0, dtype=float),
                                   rtol=0.0, atol=1e-12)

    t = _epochs(_t0_of(values), 21, 100.0)

    if getattr(ref, "photometryFlag", False):
        np.testing.assert_allclose(
            np.asarray(jax.get_photometry(t), dtype=float),
            np.asarray(ref.get_photometry(t), dtype=float),
            rtol=0.0, atol=_FORWARD_ATOL)

    if getattr(ref, "astrometryFlag", False):
        np.testing.assert_allclose(
            np.asarray(jax.get_astrometry(t), dtype=float),
            np.asarray(ref.get_astrometry(t), dtype=float),
            rtol=0.0, atol=_FORWARD_ATOL)

    return None


@pytest.mark.parametrize("class_name", _PERP_CLASSES)
def test_perp_u0_is_trajectory_relative(class_name):
    """For ``u0_amp > 0`` the source sits along ``(cos phi, -sin phi)``."""
    values = _values_at_phi(class_name)
    values["u0_amp"] = abs(float(values["u0_amp"]))
    jax = _construct(getattr(model_jax, class_name), model_jax, values)

    # Expected direction: thetaE_hat rotated by -90 deg in (E, N).
    phi = np.deg2rad(_PHI)
    expect = np.array([np.cos(phi), -np.sin(phi)])
    np.testing.assert_allclose(np.asarray(jax.u0_hat, dtype=float), expect,
                               rtol=0.0, atol=1e-12)

    return None


@pytest.mark.parametrize("class_name", _PERP_CLASSES + _GOULD_CLASSES)
def test_traced_lnl_matches_host_at_phi_200(class_name, tmp_path):
    """Traced lnL matches the ``model_jax`` host and the NumPy fitter."""
    values = _values_at_phi(class_name)
    ref_cls = getattr(model_np, class_name)
    jax_cls = getattr(model_jax, class_name)

    # Synthetic data from the frozen model.py forward model.
    ref = _construct(ref_cls, model_np, values)
    t = _epochs(_t0_of(values), 40, 100.0)
    rng = np.random.default_rng(20261202)
    data = _synthetic_data(ref, class_name, t, rng)

    atol = _lnl_atol(class_name)
    traced, host = _traced_and_host(jax_cls, data, values, tmp_path)
    assert np.isfinite(traced) and np.isfinite(host)
    assert abs(traced - host) < atol

    # NumPy fitter on the same data and parameters.
    fitter_np = _make_fitter(model_fitter.MicrolensSolver, data, ref_cls,
                             tmp_path / "np")
    numpy_lnl = float(fitter_np.log_likely(values))
    assert abs(traced - numpy_lnl) < atol

    return None


@pytest.mark.parametrize(
    "class_name",
    # Photometry without parallax is symmetric in the u0 side, so the
    # sign convention cannot change the noPar photometry-only lnL.
    [name for name in _PERP_CLASSES if name != "PSPL_Phot_noPar_Param5"],
)
def test_traced_lnl_depends_on_u0_perp(class_name, tmp_path, monkeypatch):
    """Turning ``u0_perp`` off moves the traced lnL away from the host."""
    values = _values_at_phi(class_name)
    ref_cls = getattr(model_np, class_name)
    jax_cls = getattr(model_jax, class_name)

    ref = _construct(ref_cls, model_np, values)
    t = _epochs(_t0_of(values), 40, 100.0)
    rng = np.random.default_rng(20261202)
    data = _synthetic_data(ref, class_name, t, rng)

    # Host lnL with the correct (trajectory-relative) convention.
    _, host = _traced_and_host(jax_cls, data, values, tmp_path)

    # Same point traced with the Gould 2004 sign instead.
    monkeypatch.setattr(jax_cls, "u0_perp", False)
    traced_gould, _ = _traced_and_host(jax_cls, data, values,
                                       tmp_path / "gould")

    # Far above the 1e-6 parity tolerance. noPar PhotAstrom is the smallest
    # (~0.2): only the astrometric lensing shift sees the u0 side.
    assert abs(traced_gould - host) > 1e-2

    return None
