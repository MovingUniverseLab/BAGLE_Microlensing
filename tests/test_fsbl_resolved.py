"""
Resolved (per-image) FSBL outputs with the branch (parity) split.

Phase 5 of ``docs/dev/finite_source_kernels.md``: per-image magnifications,
positions and ordered image outlines of finite-source binary lenses, for
plotting. Checks the limits (point source, tiny mass ratio), the sum rules
against the totals, and the model methods.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")

from bagle.kernels import fsbl as fsbl_np
from bagle.kernels import fsbl_resolved
from bagle.kernels import fspl as fspl_np
from bagle.kernels import jax_physics
from bagle import model_jax as m_jx

# Caustic-crossing equal-mass binary (as in tests/test_fsbl_outline.py).
CAUSTIC_ARGS = (0.5, 0.5, 57000.0, 1e-4, [0.0], [0.0], 0.02, 0.0, 0.0, 5.0,
                0.0, 4000.0, 8000.0, 0.8, 0.0, [1.0], [18.0], [20.0])


def _lens(s, q, n):
    """Lens positions repeated for ``n`` epochs and the mass fractions."""
    z1, z2, m1, m2 = fsbl_np.lens_positions_cm(s, q)

    return np.full(n, complex(z1)), np.full(n, complex(z2)), m1, m2


def test_tiny_q_matches_fspl_branch_split():
    """
    As q -> 0 the per-image values approach the FSPL branch split.

    Covers the lens inside the source (ring image, critical loop moved to
    the inner image) and outside it (two separate images).
    """
    s, q, rho = 3.0, 1e-7, 0.05
    z1, z2, m1, m2 = _lens(s, q, 4)
    u = np.array([0.3, 0.8, 1.5, 3.0]) * rho
    zeta_c = z1 + u * np.exp(0.6j)

    amps, _pos, parity, _outl = fsbl_resolved.resolved_limb_images(
        zeta_c, rho, z1, z2, m1, m2, tol=1e-7, max_pts=8192)

    # FSPL of the primary alone (Einstein radius sqrt(m1)).
    _img, amp_ref = fspl_np.green_limb_images_amps(
        u * np.exp(0.6j) / np.sqrt(m1), rho / np.sqrt(m1), 64)

    np.testing.assert_allclose(amps[:, :2], amp_ref, rtol=2e-6)
    np.testing.assert_array_equal(parity[:, :2], [[1, -1]] * 4)

    return None


def test_sum_rules_on_caustic_track():
    """Per-image values sum to the integrator's total magnification and centroid."""
    s, q, rho = 1.0, 1e-3, 0.01
    z1, z2, m1, m2 = _lens(s, q, 15)
    track = z1 + np.linspace(-0.05, 0.05, 15) * np.exp(0.4j)

    amps, pos, _parity, _outl = fsbl_resolved.resolved_limb_images(
        track, rho, z1, z2, m1, m2, tol=1e-7, max_pts=8192)
    cen, amp_tot = fsbl_np.adaptive_limb_images_amps(
        track, rho, s, q, n_init=64, tol=1e-7, max_pts=8192)

    # Totals from the per-image values.
    a_sum = np.nansum(amps, axis=1)
    x_sum = np.nansum(np.nan_to_num(amps) * np.nan_to_num(pos), axis=1) / a_sum

    np.testing.assert_allclose(a_sum, amp_tot, rtol=1e-10)
    np.testing.assert_allclose(x_sum, cen[:, 0] + 1j * cen[:, 1], rtol=0, atol=1e-10)

    # Every image carries non-negative light.
    assert np.nanmin(amps) >= 0.0

    return None


def test_limb_darkened_sum_rule():
    """Limb-darkened per-image values sum to the limb-darkened totals."""
    s, q, rho, gamma = 1.0, 1e-2, 0.02, 0.5
    z1, z2, m1, m2 = _lens(s, q, 3)
    track = z1 + np.array([-0.04, 0.005, 0.03]) * np.exp(0.4j)

    amps, pos, _parity, _outl = fsbl_resolved.resolved_limb_images(
        track, rho, z1, z2, m1, m2, tol=1e-6, max_pts=4096, gamma=gamma)
    cen, amp_tot = fsbl_np.ld_images_amps(
        track, rho, gamma, s, q, tol=1e-6, max_pts=4096)

    a_sum = np.nansum(amps, axis=1)
    x_sum = np.nansum(np.nan_to_num(amps) * np.nan_to_num(pos), axis=1) / a_sum
    np.testing.assert_allclose(a_sum, amp_tot, rtol=1e-9)
    np.testing.assert_allclose(x_sum, cen[:, 0] + 1j * cen[:, 1], rtol=0, atol=1e-9)

    return None


def test_point_source_limit_matches_psbl():
    """For a tiny source the per-image values match PSBL's point-source images."""
    s, q, rho = 1.0, 1e-3, 1e-5
    z1, z2, m1, m2 = _lens(s, q, 5)
    w = z1 + np.linspace(-0.05, 0.05, 5) * np.exp(0.4j)

    amps, _pos, _parity, _outl = fsbl_resolved.resolved_limb_images(
        w, rho, z1, z2, m1, m2, tol=1e-8, max_pts=8192)
    _imgs, amps_ps = jax_physics.psbl_all_arrays(w, z1, z2, m1, m2, 1e-8, True, True)
    amps_ps = np.asarray(amps_ps)

    for k in range(w.size):
        a = np.sort(amps[k][np.isfinite(amps[k])])[::-1]
        b = np.sort(amps_ps[k][amps_ps[k] > 0])[::-1]
        assert a.size == b.size
        # Finite-source corrections ~ (rho / u)^2 remain near the lens.
        np.testing.assert_allclose(a, b, rtol=1e-3)

    return None


@pytest.fixture(scope="module")
def fsbl():
    """Caustic-crossing FSBL_PhotAstrom model."""
    return m_jx.FSBL_PhotAstrom_noPar_Param1(*CAUSTIC_ARGS, n_outline=120)


def test_model_resolved_methods(fsbl):
    """
    Model methods: shapes, and per-image values consistent with the totals.
    """
    t = fsbl.t0 + np.array([-18.43, 8.84, 12.91, 30.0])

    amps = fsbl.get_resolved_amplification(t)
    pos = fsbl.get_resolved_astrometry(t)
    assert amps.shape == (t.size, 1, 5)
    assert pos.shape == (t.size, 1, 5, 2)

    # Totals from get_all_arrays (combined image on the sky).
    images, amp_tot = fsbl.get_all_arrays(t)
    cen_tot = np.stack([images[:, 0, 0].real, images[:, 0, 0].imag], axis=-1)

    a = np.nan_to_num(amps[:, 0])
    np.testing.assert_allclose(a.sum(axis=1), amp_tot[:, 0, 0], rtol=1e-6)
    cen = np.sum(a[:, :, None] * np.nan_to_num(pos[:, 0]), axis=1) / a.sum(axis=1)[:, None]
    np.testing.assert_allclose(cen, cen_tot, rtol=0, atol=1e-9)

    # Sorted by decreasing magnification.
    assert np.all(np.diff(np.nan_to_num(amps[:, 0], nan=-1.0), axis=1) <= 0)

    return None


def test_model_ordered_outlines(fsbl):
    """Ordered outlines: one closed contour per slot, on the lens equation."""
    t = fsbl.t0 + np.array([-18.43, 8.84])
    xs, parity, theta, counts = fsbl.get_resolved_astrometry_outline(
        t, ordered=True, return_all=True)

    assert xs.ndim == 4 and xs.shape[:2] == (t.size, 5) and xs.shape[3] == 2
    assert theta is None
    assert np.all(counts[:, 0] > 0)

    # Consecutive vertices of the largest contour are close (it is ordered).
    for i in range(t.size):
        v = xs[i, 0, :counts[i, 0]]
        step = np.linalg.norm(np.diff(v, axis=0), axis=1)
        assert np.max(step) < 0.25 * np.ptp(v[:, 0]) + 1e-12

    return None
