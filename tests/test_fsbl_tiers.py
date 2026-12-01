"""
Tiered FSBL kernel: hexadecapole tier 1 and top-K contour tier 2.

Phase 4 of ``docs/dev/finite_source_kernels.md``. Tier 1 must be accurate
wherever its error test accepts it; the tiered result must equal the full
contour integral on the epochs it sends to tier 2; the overflow count must
report epochs that needed tier 2 but had no slot.
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

jax.config.update("jax_enable_x64", True)

from bagle import fsbl_contour
from bagle.jax import fsbl_contour as fsbl_jax

RHO = 0.01


def _track(s, q, n=300):
    """Central-caustic track through the primary and the lens geometry."""
    z1, z2, m1, m2 = fsbl_contour.lens_positions_cm(s, q)
    x = np.linspace(-1.5, 1.5, n)
    track = complex(z1) + x * np.exp(0.4j)

    return track, (z1, z2, m1, m2)


@pytest.mark.parametrize("s, q", [(1.0, 1.0), (1.0, 1e-3), (0.7, 0.1)])
def test_hexadecapole_accurate_where_accepted(s, q):
    """Where tier 1 passes its error test, it agrees with VBMicrolensing."""
    VBM = pytest.importorskip("VBMicrolensing")
    track, (z1, z2, m1, m2) = _track(s, q)

    vbm = VBM.VBMicrolensing()
    vbm.Tol, vbm.RelTol, vbm.astrometry = 1e-8, 1e-9, True
    a_ref = np.empty(track.size)
    x_ref = np.empty((track.size, 2))
    for i, w in enumerate(track):
        a_ref[i] = vbm.BinaryMag2(s, q, w.real, w.imag, RHO)
        x_ref[i] = vbm.astrox1, vbm.astrox2

    mag, cen, err_mag, err_cen = (np.asarray(a) for a in fsbl_jax.fsbl_hexadecapole(
        jnp.asarray(track), RHO, z1, z2, m1, m2))
    ok = (err_mag < 1e-4) & (err_cen < 1e-5)
    assert ok.mean() > 0.5

    assert np.max(np.abs(mag[ok] / a_ref[ok] - 1.0)) < 1e-4
    assert np.max(np.linalg.norm(cen[ok] - x_ref[ok], axis=1)) < 1e-4

    return None


def test_tiered_equals_contour_on_selected_epochs():
    """With K = N every epoch goes to tier 2: the result is the full contour."""
    track, (z1, z2, m1, m2) = _track(1.0, 1e-3, n=40)
    zeta = jnp.asarray(track)

    mag_full, cen_full = fsbl_jax.fsbl_magnification_centroid(
        zeta, RHO, z1, z2, m1, m2)
    mag_t, cen_t, overflow = fsbl_jax.fsbl_tiered_magnification_centroid(
        zeta, RHO, z1, z2, m1, m2, 40)

    np.testing.assert_allclose(np.asarray(mag_t), np.asarray(mag_full), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(cen_t), np.asarray(cen_full), atol=1e-14)
    assert int(overflow) == 0

    return None


def test_overflow_count():
    """The overflow count is the number of failing epochs beyond K."""
    track, (z1, z2, m1, m2) = _track(1.0, 1e-3, n=60)
    zeta = jnp.asarray(track)

    # Epochs that fail the tier-1 test.
    _m, _c, err_mag, err_cen = fsbl_jax.fsbl_hexadecapole(zeta, RHO, z1, z2, m1, m2)
    n_fail = int(np.sum((np.asarray(err_mag) > 1e-4) | (np.asarray(err_cen) > 1e-5)))
    assert n_fail > 2

    _m, _c, overflow = fsbl_jax.fsbl_tiered_magnification_centroid(
        zeta, RHO, z1, z2, m1, m2, 2)
    assert int(overflow) == n_fail - 2

    return None


def test_tiered_gradients_finite():
    """Reverse-mode gradients through both tiers are finite."""
    track, (z1, z2, m1, m2) = _track(1.0, 1e-3, n=30)

    def loss(shift, rho):
        zeta = jnp.asarray(track) + shift
        mag, cen, _ov = fsbl_jax.fsbl_tiered_magnification_centroid(
            zeta, rho, z1, z2, m1, m2, 10)
        return jnp.sum(mag) + jnp.sum(cen)

    g_shift, g_rho = jax.grad(loss, (0, 1))(0.0, RHO)
    assert np.isfinite(float(g_shift)) and np.isfinite(float(g_rho))

    return None


# Caustic-crossing equal-mass binary (as in tests/test_fsbl_resolved.py).
CAUSTIC_ARGS = (0.5, 0.5, 57000.0, 1e-4, [0.0], [0.0], 0.02, 0.0, 0.0, 5.0,
                0.0, 4000.0, 8000.0, 0.8, 0.0, [1.0], [18.0], [20.0])


def _stub_fitter(k_contour=None):
    """
    Minimal fitter for the K estimate: only ``t0`` is fitted.

    Parameters
    ----------
    k_contour : int, str or None, optional
        Value for ``data['k_contour']``; None leaves the key out.

    Returns
    -------
    fitter : types.SimpleNamespace
        ``model_class``, ``fitter_param_names``, ``priors``, ``data`` and
        ``get_model``, as used by :func:`estimate_k_contour`.
    """
    import types

    import scipy.stats

    from bagle import model_jax as m_jx

    model_class = m_jx.FSBL_PhotAstrom_noPar_Param1

    def get_model(physical):
        # Replace t0 (third constructor argument) by the drawn value.
        args = list(CAUSTIC_ARGS)
        args[2] = physical[0]
        return model_class(*args, n_outline=64)

    data = {} if k_contour is None else {'k_contour': k_contour}
    fitter = types.SimpleNamespace(
        model_class=model_class, fitter_param_names=['t0'],
        priors={'t0': scipy.stats.uniform(56995.0, 10.0)}, data=data,
        get_model=get_model)

    return fitter


def test_fitter_k_estimate_and_override():
    """Automatic K covers the hard epochs; the data override wins."""
    from bagle.model_fitter_jax import _resolve_k_contour, estimate_k_contour

    # ±1000 d at 5 mas/yr spans ±14 thetaE; rho is ~0.1 thetaE.
    t = np.linspace(56000.0, 58000.0, 400)
    fitter = _stub_fitter()

    # Hard epochs at the prior median, for comparison.
    model = fitter.get_model([57000.0])
    zeta_c, z1, z2, m1, m2, rho, _shift = model._contour_frame(t, 0)
    _m, _c, err_mag, err_cen = fsbl_jax.fsbl_hexadecapole(
        jnp.asarray(zeta_c), rho, complex(z1[0]), complex(z2[0]), m1, m2)
    n_hard = int(np.sum((np.asarray(err_mag) > fsbl_jax.TIER_TOL_MAG)
                        | (np.asarray(err_cen) > fsbl_jax.TIER_TOL_CEN)))
    assert n_hard > 0

    # Estimate: at least 1.5x the median count plus the pad, below N.
    k_auto = estimate_k_contour(fitter, t, 0)
    assert k_auto is not None
    assert int(np.ceil(1.5 * n_hard)) + 16 <= k_auto < t.size
    assert _resolve_k_contour(fitter, t, 0) == k_auto

    # Overrides from the data dictionary.
    assert _resolve_k_contour(_stub_fitter(7), t, 0) == 7
    assert _resolve_k_contour(_stub_fitter('full'), t, 0) is None

    return None


def test_fitter_k_contour_overflow():
    """The post-fit check reports hard epochs beyond each data set's K."""
    from bagle.model_fitter_jax import count_hard_epochs, k_contour_overflow

    t = np.linspace(56000.0, 58000.0, 400)
    fitter = _stub_fitter()
    fitter.data['t_phot1'] = t
    n_hard = count_hard_epochs(fitter.get_model([57000.0]), t, 0)

    # A tier smaller than the hard count overflows by the difference.
    fitter.k_contour_estimates = {'phot1': n_hard - 3}
    assert k_contour_overflow(fitter, [57000.0]) == {'phot1': 3}

    # Enough slots: no overflow. Full contour: not reported.
    fitter.k_contour_estimates = {'phot1': n_hard + 5}
    assert k_contour_overflow(fitter, [57000.0]) == {'phot1': 0}
    fitter.k_contour_estimates = {'phot1': None}
    assert k_contour_overflow(fitter, [57000.0]) == {}

    return None
