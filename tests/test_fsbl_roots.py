"""
Binary-lens root finding with the cancellation-free quintic.

Phase 2 of ``docs/dev/finite_source_kernels.md``: the quintic is built in the
frame of Wang, Wang & Dong (2025, Eq. 6), polished on the polynomial, and
classified by the lens-equation residual. These tests check the images on a
grid of mass ratios and separations, host versus traced paths, the PSBL
point-source magnification against VBMicrolensing, and the FSBL light curves
at small mass ratio that used to fail.
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

jax.config.update("jax_enable_x64", True)

from bagle import fsbl_contour
from bagle import jax_physics
from bagle.jax import fsbl_contour as fsbl_jax

Q_GRID = [1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1.0]
S_GRID = [0.1, 0.5, 0.7, 1.0, 1.5, 3.0, 10.0]


def _source_points(s, q):
    """
    Source positions around the central and planetary caustics.

    Parameters
    ----------
    s, q : float
        Separation and mass ratio.

    Returns
    -------
    w : ndarray, complex
        Source positions in the centre-of-mass frame.
    """
    z1, z2, _m1, _m2 = fsbl_contour.lens_positions_cm(s, q)
    phi = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False) + 0.1

    # Rings around the primary (central caustic) at several radii.
    rings = [complex(z1) + r * np.exp(1j * phi)
             for r in (1e-4, 1e-3, 1e-2, 0.1, 0.5)]

    # Rings around the planetary caustic(s), sized by the caustic scale.
    zeta_pc = complex(z1) + (s - 1.0 / s)
    size = 2.0 * np.sqrt(q) / s
    rings += [zeta_pc + r * size * np.exp(1j * phi) for r in (0.3, 1.0, 3.0)]

    return np.concatenate(rings)


@pytest.mark.parametrize("q", Q_GRID)
@pytest.mark.parametrize("s", S_GRID)
def test_image_counts_and_parity(s, q):
    """
    Host and traced roots give 3 or 5 images with parity sum -1, agreeing.

    Also checks that every physical image satisfies the lens equation.
    """
    z1, z2, m1, m2 = fsbl_contour.lens_positions_cm(s, q)
    w = _source_points(s, q)

    # Host solver.
    z_h, par_h, n_h = fsbl_contour.binary_images(w, z1, z2, m1, m2)
    assert np.all((n_h == 3) | (n_h == 5)), np.unique(n_h)
    np.testing.assert_allclose(np.nansum(par_h, axis=1), -1.0)

    # Traced solver from the companion matrix.
    z_j, good_j, par_j, _roots = fsbl_jax._binary_images(
        jnp.asarray(w), z1, z2, m1, m2)
    n_j = np.asarray(good_j).sum(axis=1)
    np.testing.assert_array_equal(n_j, n_h)
    np.testing.assert_allclose(
        (np.asarray(par_j) * np.asarray(good_j)).sum(axis=1), -1.0)

    # Physical images lie on the lens equation: the Newton step onto it (a
    # position error) is tiny. The source-plane residual itself can be large
    # for an image right next to a very low-mass lens, where the map is
    # extremely steep, so it is not used here.
    zeta = fsbl_contour.lens_map(z_h, z1, z2, m1, m2)
    delta = w[:, None] - zeta
    kappa, jac = fsbl_contour.kappa_jac(z_h, z1, z2, m1, m2)
    step = np.abs((delta - np.conj(kappa) * np.conj(delta)) / jac)
    assert np.nanmax(step / np.maximum(1.0, np.abs(z_h))) < 1e-10

    return None


def test_stable_frame_unit_invariance():
    """
    The roots do not depend on the mass unit or the length scale.

    Scaling every mass by M and every length by sqrt(M) leaves the lens
    equation invariant; the roots must scale by sqrt(M).
    """
    s, q = 1.2, 1e-4
    z1, z2, m1, m2 = fsbl_contour.lens_positions_cm(s, q)
    w = _source_points(s, q)[:40]

    roots = np.asarray(jax_physics.stable_quintic_roots(
        jnp.asarray(w), z1, z2, m1, m2))

    # Same configuration with total mass 4 (length unit 2) and a rotation.
    M = 4.0
    rot = np.exp(0.7j)
    roots_scaled = np.asarray(jax_physics.stable_quintic_roots(
        jnp.asarray(w * 2.0 * rot), z1 * 2.0 * rot, z2 * 2.0 * rot,
        m1 * M, m2 * M))

    # Compare as sets (root order may differ).
    for a, b in zip(np.sort_complex(roots * 2.0 * rot), np.sort_complex(roots_scaled)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)

    return None


@pytest.mark.parametrize("s, q, kind", [
    (1.5, 1e-3, 'planet'), (1.5, 1e-5, 'planet'), (1.5, 1e-7, 'planet'),
    (1.0, 1e-5, 'central'), (1.0, 1e-9, 'central'), (0.7, 1e-6, 'planet'),
])
def test_psbl_point_source_vs_vbm(s, q, kind):
    """PSBL point-source magnification matches VBMicrolensing at small q."""
    VBM = pytest.importorskip("VBMicrolensing")
    z1, z2, m1, m2 = fsbl_contour.lens_positions_cm(s, q)

    # Track across the central or planetary caustic (an even number of
    # points keeps the source off the exact lens position, where both codes
    # are singular).
    x = np.linspace(-1.0, 1.0, 800)
    if kind == 'central':
        w = complex(z1) + x * 0.05 * np.exp(0.4j)
    else:
        w = complex(z1) + (s - 1.0 / s) + x * 0.05 * np.exp(1.2j)

    vbm = VBM.VBMicrolensing()
    a_vbm = np.array([vbm.BinaryMag0(s, q, p.real, p.imag) for p in w])

    n = w.size
    _images, amps = jax_physics.psbl_all_arrays(
        w, np.full(n, complex(z1)), np.full(n, complex(z2)), m1, m2,
        1e-8, True, True)
    a_bagle = np.nansum(np.asarray(amps), axis=1)

    np.testing.assert_allclose(a_bagle, a_vbm, rtol=2e-6)

    return None


@pytest.mark.parametrize("s, q, rho, kind", [
    (1.5, 1e-3, 0.01, 'planet'), (1.5, 1e-5, 0.001, 'planet'),
    (1.0, 1e-3, 0.05, 'central'), (1.0, 1e-5, 0.01, 'central'),
])
def test_fsbl_small_q_no_root_failures(s, q, rho, kind):
    """
    FSBL light curves at small q no longer fail (were off by up to 300x).

    The tolerance here is the 192-sample contour accuracy (Phases 3-4
    improve it); a root failure shows up as an O(1) error.
    """
    VBM = pytest.importorskip("VBMicrolensing")
    z1, z2, m1, m2 = fsbl_contour.lens_positions_cm(s, q)
    x = np.linspace(-1.0, 1.0, 200)
    if kind == 'central':
        trk = complex(z1) + x * 0.3 * np.exp(0.4j)
    else:
        trk = complex(z1) + (s - 1.0 / s) + x * 0.1 * np.exp(1.2j)

    vbm = VBM.VBMicrolensing()
    vbm.Tol, vbm.RelTol = 1e-8, 1e-9
    a_vbm = np.array([vbm.BinaryMag2(s, q, p.real, p.imag, rho) for p in trk])

    # Traced kernel and host integrator.
    a_jax = np.asarray(fsbl_jax.fsbl_magnification_centroid(
        jnp.asarray(trk), rho, z1, z2, m1, m2)[0])
    _cen, a_host = fsbl_contour.adaptive_limb_images_amps(
        trk, rho, s, q, n_init=64, tol=1e-4, max_pts=2048)

    assert np.max(np.abs(a_jax / a_vbm - 1.0)) < 1e-2
    assert np.max(np.abs(a_host / a_vbm - 1.0)) < 1e-4

    return None
