"""
Gaia along-scan (1-D) astrometry on the JAX side.

Mace Huston's ``gaia_fitting`` branch added scan-angle astrometry to the
NumPy models and fitter: with no ``ypos`` data, ``xpos`` is the along-scan
position and the model is rotated into the scan frame. These tests check the
JAX port: the ``jax_physics`` helpers, the ``model_jax`` host likelihood,
and the traced likelihood built by ``build_explicit_jax_loglik_fn``.
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

from bagle import frame_convert
from bagle.kernels import jax_physics
from bagle import model
from bagle import model_jax
from bagle.model_fitter_jax import MicrolensSolver, build_explicit_jax_loglik_fn

from test_swap_parity import (
    _construct,
    _epochs,
    _init_values,
    _lnl_atol,
    _make_fitter,
    _synthetic_data,
    _t0_of,
)

# Point lens, finite source, binary lens and binary source, with and without
# parallax.
CLASSES = [
    "PSPL_PhotAstrom_noPar_Param1",
    "PSPL_PhotAstrom_Par_Param1",
    "FSPL_PhotAstrom_noPar_Param1",
    "PSBL_PhotAstrom_noPar_Param1",
    "BSPL_PhotAstrom_noPar_Param1",
]


def _to_along_scan(data, rng):
    """
    Turn East / North astrometry into Gaia along-scan data.

    Parameters
    ----------
    data : dict
        Fitter data with ``xpos1`` / ``ypos1``.
    rng : numpy.random.Generator
        Draws the scan angles.

    Returns
    -------
    data_1d : dict
        ``xpos1`` along-scan, ``scan_angle1`` in degrees, no ``ypos1``.
    """
    data_1d = dict(data)
    scan = rng.uniform(0.0, 360.0, size=np.size(data["t_ast1"]))
    w, _z = frame_convert.convert_astrometry_to_scan_frame(
        data["xpos1"], data["ypos1"], scan)
    data_1d["xpos1"] = w
    data_1d["scan_angle1"] = scan
    data_1d.pop("ypos1")
    data_1d.pop("ypos_err1")

    return data_1d


def test_scan_frame_helpers_match_numpy():
    """jax_physics 1-D chi^2 and ln L match the NumPy scan-frame rotation."""
    rng = np.random.default_rng(3)
    pos = rng.normal(size=(20, 2)) * 1e-3
    scan = rng.uniform(0.0, 360.0, 20)
    x_obs = rng.normal(size=20) * 1e-3
    x_err = np.full(20, 2e-4)

    # NumPy reference (frame_convert, as in model.PSPL.get_chi2_astrometry).
    w, _z = frame_convert.convert_astrometry_to_scan_frame(pos[:, 0],
                                                           pos[:, 1], scan)
    chi2_ref = ((x_obs - w) / x_err) ** 2

    chi2 = np.asarray(jax_physics.gaussian_chi2_astrometry(
        pos, x_obs, None, x_err, None, scan_angle=scan))
    np.testing.assert_allclose(chi2, chi2_ref, rtol=1e-12)

    # One normalisation constant per point (along-scan only).
    lnL = float(jax_physics.gaussian_astrometry_log_likelihood_sum(
        pos, x_obs, None, x_err, None, scan_angle=scan))
    lnL_ref = np.sum(-0.5 * chi2_ref - 0.5 * np.log(2 * np.pi * x_err ** 2))
    assert np.isclose(lnL, lnL_ref, rtol=1e-12)

    return None


def test_host_model_jax_matches_model_py():
    """model_jax host 1-D astrometry chi^2 equals the NumPy model's."""
    name = "PSPL_PhotAstrom_noPar_Param1"
    values = _init_values(getattr(model, name), model)
    m_np = _construct(getattr(model, name), model, values)
    m_jx = _construct(getattr(model_jax, name), model_jax, values)

    t = _epochs(_t0_of(values), 30, 300.0)
    rng = np.random.default_rng(4)
    scan = rng.uniform(0.0, 360.0, t.size)
    x_obs = rng.normal(size=t.size) * 1e-3
    x_err = np.full(t.size, 1e-4)

    chi2_np = m_np.get_chi2_astrometry(t, x_obs, None, x_err, None,
                                       scan_angle=scan)
    chi2_jx = m_jx.get_chi2_astrometry(t, x_obs, None, x_err, None,
                                       scan_angle=scan)
    np.testing.assert_allclose(chi2_jx, chi2_np, rtol=1e-9)

    lnL_np = m_np.log_likely_astrometry(t, x_obs, None, x_err, None,
                                        scan_angle=scan)
    lnL_jx = m_jx.log_likely_astrometry(t, x_obs, None, x_err, None,
                                        scan_angle=scan)
    assert np.isclose(lnL_jx, lnL_np, rtol=1e-9)

    return None


@pytest.mark.parametrize("class_name", CLASSES)
def test_traced_matches_host_along_scan(class_name, tmp_path):
    """
    Traced JAX likelihood with Gaia along-scan data matches the host
    likelihood, and its gradient is finite.
    """
    cls = getattr(model_jax, class_name)
    values = _init_values(cls, model_jax)
    ref = _construct(cls, model_jax, values)
    t = _epochs(_t0_of(values), 40, 100.0)
    rng = np.random.default_rng(7)
    data = _to_along_scan(_synthetic_data(ref, class_name, t, rng), rng)

    fitter = _make_fitter(MicrolensSolver, data, cls, tmp_path)
    fn, _ctx = build_explicit_jax_loglik_fn(fitter)
    vec = fitter.to_param_vector(fitter.to_param_dict(values))

    traced = float(fn(vec))
    host = float(fitter.log_likely(values))
    assert np.isfinite(traced) and np.isfinite(host)
    assert abs(traced - host) < _lnl_atol(class_name)

    # Gradients through the scan-frame rotation are finite.
    grad = np.asarray(jax.grad(fn)(vec))
    assert np.all(np.isfinite(grad))

    return None


def test_jax_fitter_residuals_along_scan(tmp_path):
    """
    JAX fitter calc_chi2_manual and get_residual use the scan frame: noise-free
    along-scan data made from the model have zero astrometric residuals.
    """
    name = "PSPL_PhotAstrom_noPar_Param1"
    cls = getattr(model_jax, name)
    values = _init_values(cls, model_jax)
    ref = _construct(cls, model_jax, values)
    t = _epochs(_t0_of(values), 30, 100.0)
    rng = np.random.default_rng(11)
    data = _synthetic_data(ref, name, t, rng)

    # Noise-free along-scan positions from the model itself.
    pos = np.asarray(ref.get_astrometry(t))
    data["xpos1"], data["ypos1"] = pos[:, 0], pos[:, 1]
    data = _to_along_scan(data, rng)
    fitter = _make_fitter(MicrolensSolver, data, cls, tmp_path)

    chi_x, chi_y, _chi_m = fitter.get_residual(values)
    np.testing.assert_allclose(chi_x[0], 0.0, atol=1e-8)
    assert chi_y[0] is None

    # Total chi^2 is the photometric part alone.
    mag = np.asarray(ref.get_photometry(t))
    chi2_phot = np.sum(((data["mag1"] - mag) / data["mag_err1"]) ** 2)
    assert np.isclose(fitter.calc_chi2_manual(values), chi2_phot, rtol=1e-8)

    return None


def test_jax_fitter_plots_along_scan():
    """The JAX fitter's astrometry plots accept Gaia along-scan data."""
    from bagle import model_fitter_jax

    name = "PSPL_PhotAstrom_noPar_Param1"
    cls = getattr(model_jax, name)
    values = _init_values(cls, model_jax)
    ref = _construct(cls, model_jax, values)
    t = _epochs(_t0_of(values), 12, 100.0)
    rng = np.random.default_rng(5)
    data = _to_along_scan(_synthetic_data(ref, name, t, rng), rng)

    figs = model_fitter_jax.plot_astrometry(data, ref, dense_time=False,
                                            n_phot_sets=1, N_traces=0)
    assert len(figs) >= 10
    for fig in figs:
        if fig is not None:
            model_fitter_jax.plt.close(fig)

    return None


def test_jax_fitter_calc_chi2_along_scan(tmp_path):
    """calc_chi2 (used by summarize_results) runs with astrometry data."""
    name = "PSPL_PhotAstrom_noPar_Param1"
    cls = getattr(model_jax, name)
    values = _init_values(cls, model_jax)
    ref = _construct(cls, model_jax, values)
    t = _epochs(_t0_of(values), 20, 100.0)
    rng = np.random.default_rng(13)
    data = _synthetic_data(ref, name, t, rng)

    for d in (data, _to_along_scan(data, rng)):
        fitter = _make_fitter(MicrolensSolver, d, cls, tmp_path)
        chi2 = fitter.calc_chi2(values)
        assert np.isfinite(chi2)

    return None
