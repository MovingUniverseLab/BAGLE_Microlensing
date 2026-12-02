"""
Tests of the FSPL limb-integral kernel (NumPy and JAX).

The kernel is described in ``docs/dev/finite_source_kernels.md``. The
reference used here is independent of it: the one-dimensional integrals of
Lee et al. (2009, 2010) over the lens-centred polar angle, evaluated with
adaptive Gauss-Kronrod quadrature (``scipy.integrate.quad``).
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ellipe, ellipk

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

jax.config.update("jax_enable_x64", True)

from bagle import fspl_contour
from bagle import model
from bagle.jax import fspl as fspl_jax

# Default number of limb nodes used by the models.
N_NODES = fspl_contour.DEFAULT_N_NODES

# Direction of the test separations (avoids alignment with the node grid).
ANGLE = 0.6


# ---------------------------------------------------------------------------
# Independent reference: Lee et al. (2009, 2010) 1D integrals by quadrature.
# ---------------------------------------------------------------------------


def _lee_reference(d, rho):
    """
    Uniform-disk magnification and centroid by adaptive quadrature.

    Integrates the radial antiderivatives of the point-lens magnification
    (``G = r S / 2``) and light-weighted position (``H``) between the limb
    crossings ``r_-(theta)`` and ``r_+(theta)`` of each ray from the lens.

    Parameters
    ----------
    d : float
        Lens-to-disk-centre distance (Einstein radii), ``d > 0``.
    rho : float
        Disk radius (Einstein radii).

    Returns
    -------
    mag : float
        Total magnification.
    cen : float
        Centroid offset from the lens along the lens-to-centre direction
        (Einstein radii).
    """
    # Radial antiderivatives of the magnification and the first moment.
    def G(r):
        return 0.5 * r * np.sqrt(r * r + 4.0)

    def H(r):
        S = np.sqrt(r * r + 4.0)
        return (S - 2.0) * (S + 1.0) ** 2 / 3.0

    opts = dict(epsabs=0.0, epsrel=1e-13, limit=400)

    if d < rho:
        # Lens inside: every ray leaves the disk once, at r_+ (r_- = 0).
        def r_plus(t):
            return d * np.cos(t) + np.sqrt(rho ** 2 - (d * np.sin(t)) ** 2)

        area_int = quad(lambda t: G(r_plus(t)), 0.0, np.pi, **opts)[0]
        mom_int = quad(lambda t: H(r_plus(t)) * np.cos(t), 0.0, np.pi, **opts)[0]
    else:
        # Lens outside: substitute sin(theta) = k sin(t) so the square-root
        # edge at theta_max = arcsin(rho / d) becomes smooth.
        k = rho / d

        def parts(t):
            sin_th = k * np.sin(t)
            cos_th = np.sqrt(1.0 - sin_th * sin_th)
            half_chord = rho * np.cos(t)
            jac = k * np.cos(t) / cos_th
            return d * cos_th + half_chord, d * cos_th - half_chord, cos_th, jac

        def area_integrand(t):
            r_p, r_m, _cos_th, jac = parts(t)
            return (G(r_p) - G(r_m)) * jac

        def mom_integrand(t):
            r_p, r_m, cos_th, jac = parts(t)
            return (H(r_p) - H(r_m)) * cos_th * jac

        area_int = quad(area_integrand, 0.0, 0.5 * np.pi, **opts)[0]
        mom_int = quad(mom_integrand, 0.0, 0.5 * np.pi, **opts)[0]

    # Both halves of the disk (theta and -theta) contribute equally.
    area = np.pi * rho ** 2
    mag = 2.0 * area_int / area
    cen = 2.0 * mom_int / (area * mag)

    return mag, cen


def _separations(rho):
    """
    Lens-to-centre distances that cover the inside, the limb and far out.

    Parameters
    ----------
    rho : float
        Disk radius.

    Returns
    -------
    d : ndarray
        Distances (Einstein radii), all > 0.
    """
    frac = np.array([1e-6, 0.1, 0.5, 0.9, 0.999, 1 - 1e-7, 1 + 1e-7, 1.001,
                     1.1, 1.5, 2.0, 3.0, 5.0, 20.0])

    return frac * rho


def _kernel_totals(d, rho, n_nodes=N_NODES):
    """
    Total magnification and centroid from the NumPy kernel.

    Parameters
    ----------
    d : ndarray
        Lens-to-centre distances (Einstein radii).
    rho : float
        Disk radius.
    n_nodes : int, optional
        Number of limb nodes.

    Returns
    -------
    mag : ndarray
        Total magnification.
    cen : ndarray, shape (N, 2)
        Centroid relative to the lens (Einstein radii).
    zeta_c : ndarray, complex
        Disk centres used.
    """
    zeta_c = d * np.exp(1j * ANGLE)
    images, amps = fspl_contour.green_limb_images_amps(zeta_c, rho, n_nodes)

    # Totals from the two branches.
    mag = amps.sum(axis=1)
    cen = (images * amps[:, :, None]).sum(axis=1) / mag[:, None]

    return mag, cen, zeta_c


# ---------------------------------------------------------------------------
# Building blocks.
# ---------------------------------------------------------------------------


def test_ellip_ke_agm_matches_scipy():
    """
    The 10-step AGM gives K, E and D = E - (1 - k^2) K to double precision.

    D is checked against its series at small k, where forming it from
    SciPy's K and E would cancel.
    """
    k = np.concatenate([[0.0, 1e-8, 1e-3], np.linspace(0.01, 0.99, 50),
                        [0.999, 1 - 1e-6, 1 - 1e-9, fspl_contour.K_MAX]])
    K, E, D = fspl_contour.ellip_ke_agm(k)

    # SciPy takes the parameter m = k^2.
    np.testing.assert_allclose(K, ellipk(k * k), rtol=5e-15, atol=0)
    np.testing.assert_allclose(E, ellipe(k * k), rtol=5e-15, atol=0)

    # D away from k = 0 against SciPy, and at small k against its series
    # D = (pi k^2 / 4)(1 + k^2 / 8 + 3 k^4 / 64).
    big = k > 0.1
    D_scipy = ellipe(k * k) - (1 - k * k) * ellipk(k * k)
    np.testing.assert_allclose(D[big], D_scipy[big], rtol=1e-13, atol=0)
    k_small = np.array([1e-8, 1e-6, 1e-4, 1e-3])
    m = k_small ** 2
    D_series = 0.25 * np.pi * m * (1 + m / 8 + 3 * m * m / 64)
    np.testing.assert_allclose(fspl_contour.ellip_ke_agm(k_small)[2], D_series,
                               rtol=1e-12, atol=0)

    # JAX twin gives the same numbers.
    K_j, E_j, D_j = fspl_jax._ellip_ke_agm(jnp.asarray(k))
    np.testing.assert_allclose(np.asarray(K_j), K, rtol=1e-15, atol=0)
    np.testing.assert_allclose(np.asarray(E_j), E, rtol=1e-15, atol=0)
    np.testing.assert_allclose(np.asarray(D_j), D, rtol=1e-14, atol=0)

    return None


@pytest.mark.parametrize("d_over_rho", [0.3, 0.7, 1.5, 3.0])
def test_closed_forms_I0_J_M(d_over_rho):
    """
    Closed forms of I0, J and M (via the n -> large kernel) match quadrature.

    ``I0`` is the integral of 1/u, ``J`` the integral of u_hat (along the
    lens-to-centre direction) and ``M`` the integral of (u^2 + 1)/u u_hat
    over the disk. Each reduces to a 1D integral over the lens-centred
    angle of the ray length (or its square), done here by quadrature.
    """
    rho = 0.2
    d = d_over_rho * rho
    opts = dict(epsabs=0.0, epsrel=1e-13, limit=400)

    # Ray limb crossings at angle theta from the lens-to-centre direction.
    def r_pm(t):
        root = np.sqrt(max(rho ** 2 - (d * np.sin(t)) ** 2, 0.0))
        r_p = d * np.cos(t) + root
        r_m = 0.0 if d < rho else d * np.cos(t) - root
        return r_p, r_m

    t_max = np.pi if d < rho else np.arcsin(rho / d)

    # I0 = int (r_+ - r_-) dtheta; J = int (r_+^2 - r_-^2)/2 cos(theta) dtheta;
    # radial part of M: int (P(r_+) - P(r_-)) cos(theta), P = r^3 / 3 + r.
    def P(r):
        return r ** 3 / 3.0 + r

    I0_q = 2 * quad(lambda t: r_pm(t)[0] - r_pm(t)[1], 0, t_max, **opts)[0]
    J_q = 2 * quad(lambda t: 0.5 * (r_pm(t)[0] ** 2 - r_pm(t)[1] ** 2) * np.cos(t),
                   0, t_max, **opts)[0]
    M_q = 2 * quad(lambda t: (P(r_pm(t)[0]) - P(r_pm(t)[1])) * np.cos(t),
                   0, t_max, **opts)[0]

    # Closed forms from the kernel's formulas.
    inside = d < rho
    k = d / rho if inside else rho / d
    K, E, D = fspl_contour.ellip_ke_agm(np.array(k))
    B = D + k * k * E
    I0 = 4 * rho * E if inside else 4 * d * D
    J = 4 * rho ** 3 / (3 * d) * B if inside else 4 * d ** 2 / 3 * B

    # M from the kernel (closed form), projected on the centre direction.
    _flux, _mom_sum, mom_diff = fspl_contour.limb_disk_moments(
        np.array([d + 0j]), rho, N_NODES)

    np.testing.assert_allclose(I0, I0_q, rtol=1e-11)
    np.testing.assert_allclose(J, J_q, rtol=1e-11)
    np.testing.assert_allclose(mom_diff[0].real, M_q, rtol=1e-11)

    return None


# ---------------------------------------------------------------------------
# Accuracy against the independent reference.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rho, tol_mag, tol_cen", [
    (1e-4, 1e-9, 5e-12),
    (1e-3, 1e-9, 1e-11),
    (1e-2, 1e-9, 1e-10),
    (1e-1, 1e-8, 1e-9),
    (1.0, 1e-6, 1e-6),
])
def test_kernel_vs_lee_reference(rho, tol_mag, tol_cen):
    """Magnification and centroid match the quadrature reference."""
    d = _separations(rho)
    mag, cen, zeta_c = _kernel_totals(d, rho)

    # Reference along the lens-to-centre direction.
    ref = np.array([_lee_reference(di, rho) for di in d])
    mag_ref = ref[:, 0]
    e_hat = np.stack([zeta_c.real, zeta_c.imag], axis=1) / d[:, None]
    cen_ref = ref[:, 1][:, None] * e_hat

    rel_mag = np.abs(mag / mag_ref - 1.0)
    err_cen = np.linalg.norm(cen - cen_ref, axis=1)
    assert rel_mag.max() < tol_mag, rel_mag.max()
    assert err_cen.max() < tol_cen, err_cen.max()

    return None


def test_tiny_rho_recovers_point_source():
    """
    As rho -> 0 the kernel returns the point-source magnification.

    The smooth-remainder sum cancels to a small fraction of its terms, so
    its rounding error grows like 1/rho (~1e-11 relative at rho = 1e-8,
    below 1e-13 for physical sources with rho >~ 1e-5).
    """
    u = np.array([0.05, 0.2, 0.5, 1.0, 2.0, 5.0])
    zeta_c = u * np.exp(1j * ANGLE)
    images, amps = fspl_contour.green_limb_images_amps(zeta_c, 1e-6, N_NODES)

    # Point-lens magnification and image positions.
    S = np.sqrt(u * u + 4.0)
    A_ps = (u * u + 2.0) / (u * S)
    x_plus = 0.5 * (u + S)
    x_minus = 0.5 * (u - S)

    np.testing.assert_allclose(amps.sum(axis=1), A_ps, rtol=1e-10)
    np.testing.assert_allclose(amps[:, 0], 0.5 * (A_ps + 1), rtol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(images[:, 0], axis=1), x_plus,
                               rtol=1e-10)
    # The minus-image moment (N - M) / 2 is a difference of nearly equal
    # moments far from the lens, which amplifies the ~1/rho rounding above.
    np.testing.assert_allclose(-np.linalg.norm(images[:, 1], axis=1), x_minus,
                               rtol=1e-6)

    return None


# ---------------------------------------------------------------------------
# Branch split.
# ---------------------------------------------------------------------------


def test_branch_split_identities():
    """
    Branch values are non-negative, differ by 1, and sum to the totals.

    Also checks continuity across the limb (no +-1/rho^2 jump, unlike the
    old hole split).
    """
    rho = 0.05
    d = np.concatenate([np.linspace(1e-6, 4, 401) * rho,
                        rho * (1 + np.array([-1e-9, 0.0, 1e-9])),
                        [200.0]])
    zeta_c = d * np.exp(1j * ANGLE)
    images, amps = fspl_contour.green_limb_images_amps(zeta_c, rho, N_NODES)

    # A_+ - A_- = 1 exactly and both are non-negative.
    np.testing.assert_allclose(amps[:, 0] - amps[:, 1], 1.0, atol=1e-12)
    assert np.all(amps >= 0.0)
    assert np.all(np.isfinite(images))

    # Continuity at the limb: values just inside, on and just outside agree
    # (to ~1e-7; the true slope there is logarithmically singular).
    a_limb = amps[401:404]
    x_limb = images[401:404]
    assert np.ptp(a_limb[:, 0]) < 1e-6 * a_limb[0, 0]
    assert np.max(np.ptp(x_limb, axis=0)) < 1e-7

    # Far from the lens the minus image approaches the point-source image.
    u = 200.0
    x_minus_ps = 0.5 * (u - np.sqrt(u * u + 4.0))
    np.testing.assert_allclose(-np.linalg.norm(images[-1, 1]), x_minus_ps,
                               rtol=1e-6)

    return None


# ---------------------------------------------------------------------------
# NumPy / JAX parity and limb darkening.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", [None, 0.5])
def test_numpy_jax_parity(gamma):
    """The NumPy and JAX kernels agree to rounding (uniform and LD)."""
    rho = 0.03
    d = np.concatenate([np.linspace(0.0, 5.0, 201) * rho,
                        rho * (1 + np.array([-1e-9, 0.0, 1e-9]))])
    zeta_c = d * np.exp(1j * ANGLE)
    u = np.stack([zeta_c.real, zeta_c.imag], axis=1)

    # JAX kernel.
    img_j, amp_j = fspl_jax.fspl_images_amps(jnp.asarray(u), rho, N_NODES,
                                             gamma=gamma)

    # NumPy kernel (with the same nested-disk rule for limb darkening).
    if gamma is None:
        img_n, amp_n = fspl_contour.green_limb_images_amps(zeta_c, rho, N_NODES)
    else:
        img_n, amp_n = fspl_contour.green_ld_images_amps(zeta_c, rho, gamma,
                                                         N_NODES)

    np.testing.assert_allclose(np.asarray(amp_j), amp_n, rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.asarray(img_j), img_n, rtol=0, atol=1e-11)

    return None


@pytest.mark.parametrize("rho, tol_mag, tol_cen", [
    (0.001, 3e-7, 2e-7), (0.01, 3e-7, 2e-7), (0.1, 1.5e-6, 2e-7),
    (0.3, 5e-6, 1e-6), (0.5, 1e-5, 2e-6)])
def test_limb_darkening_split_rule(rho, tol_mag, tol_cen):
    """
    The split radial rule (Phase 6) matches a dense nested-disk reference.

    Reference: :func:`ld_images_amps` with 64 graded Gauss-Legendre nodes
    per side of the kink (129 disks). The default rule uses 9 limb sums per
    epoch. Gamma = 1 is the worst case (the error is linear in Gamma).
    """
    gamma = 1.0
    x = np.concatenate([[0.0], np.geomspace(1e-4, 20.0, 120),
                        1 + np.geomspace(1e-7, 1e-1, 8),
                        1 - np.geomspace(1e-7, 1e-1, 8)])
    zeta_c = x * rho * np.exp(1j * ANGLE)

    def disk(z, r):
        return fspl_contour.green_limb_images_amps(z, r, N_NODES)

    img_r, amp_r = fspl_contour.ld_images_amps(zeta_c, rho, gamma, disk,
                                               n_ld=64)
    img, amp = fspl_contour.green_ld_images_amps(zeta_c, rho, gamma, N_NODES)

    # Totals: magnification and centroid.
    mag, mag_r = amp.sum(1), amp_r.sum(1)
    cen = (img * amp[:, :, None]).sum(1) / mag[:, None]
    cen_r = (img_r * amp_r[:, :, None]).sum(1) / mag_r[:, None]
    assert np.max(np.abs(mag / mag_r - 1)) < tol_mag
    assert np.max(np.linalg.norm(cen - cen_r, axis=1)) < tol_cen * rho

    # Limb darkening keeps the branch identity A_+ - A_- = 1.
    np.testing.assert_allclose(amp[:, 0] - amp[:, 1], 1.0, atol=1e-12)

    return None


def test_limb_darkening_closed_remainder_split():
    """The closed-form plus remainder parts reproduce limb_disk_moments."""
    rho = 0.05
    zeta_c = np.linspace(0.0, 3.0, 61) * rho * np.exp(1j * ANGLE)
    radii = np.full(zeta_c.size, rho)

    flux, mom_sum, mom_diff = fspl_contour.limb_disk_moments(zeta_c, radii,
                                                             N_NODES)
    flux_c, mom_c, mom_d = fspl_contour.disk_closed_moments(zeta_c, radii)
    flux_r, mom_r = fspl_contour.disk_remainder_moments(zeta_c, radii, N_NODES)

    np.testing.assert_allclose(flux_c + flux_r, flux, rtol=1e-15)
    np.testing.assert_allclose(mom_c + mom_r, mom_sum, rtol=1e-15)
    np.testing.assert_array_equal(mom_d, mom_diff)

    return None


def test_gamma0_matches_uniform_model():
    """``gamma = 0`` limb darkening matches the uniform FSPL model."""
    t0 = 57000.0
    kw = dict(
        t0=t0, u0_amp=0.01, tE=25.0, piE_E=0.05, piE_N=0.02,
        radiusS=0.03, b_sff=[1.0], mag_src=[18.0], n_outline=50,
    )
    t = np.linspace(t0 - 40.0, t0 + 40.0, 61)

    uni = model.FSPL_Phot_noPar_Param1(**kw)
    limb = model.FSPL_Limb_Phot_noPar_Param1(gamma=[0.0], **kw)

    mag_u = uni.get_photometry(t)
    mag_l = limb.get_photometry(t)
    np.testing.assert_allclose(mag_l, mag_u, rtol=1e-12)

    return None


# ---------------------------------------------------------------------------
# Gradients.
# ---------------------------------------------------------------------------


def test_gradients_vs_finite_differences():
    """
    JAX gradients of magnification and centroid match finite differences.

    Covers the lens inside, near and outside the limb. Finite differences
    use the reference quadrature (independent of the kernel).
    """
    rho = 0.05
    for d in [0.3 * rho, 0.8 * rho, 1.2 * rho, 2.5 * rho]:
        # JAX derivatives along the lens-to-centre direction and in rho.
        def totals(dd, rr):
            u = jnp.stack([dd * np.cos(ANGLE), dd * np.sin(ANGLE)])[None, :]
            mag, cen = fspl_jax.fspl_magnification_centroid(u, rr, N_NODES)
            cen_par = cen[0, 0] * np.cos(ANGLE) + cen[0, 1] * np.sin(ANGLE)
            return mag[0], cen_par

        g_mag = jax.grad(lambda dd, rr: totals(dd, rr)[0], (0, 1))(d, rho)
        g_cen = jax.grad(lambda dd, rr: totals(dd, rr)[1], (0, 1))(d, rho)

        # Central differences of the reference (step 1e-5 rho).
        h = 1e-5 * rho
        fd_d = (np.array(_lee_reference(d + h, rho))
                - np.array(_lee_reference(d - h, rho))) / (2 * h)
        fd_r = (np.array(_lee_reference(d, rho + h))
                - np.array(_lee_reference(d, rho - h))) / (2 * h)

        np.testing.assert_allclose(float(g_mag[0]), fd_d[0], rtol=1e-6)
        np.testing.assert_allclose(float(g_mag[1]), fd_r[0], rtol=1e-6)
        np.testing.assert_allclose(float(g_cen[0]), fd_d[1], rtol=1e-5)
        np.testing.assert_allclose(float(g_cen[1]), fd_r[1], rtol=1e-5)

    return None


@pytest.mark.parametrize("d_over_rho", [0.0, 1.0])
def test_gradients_finite_at_centre_and_limb(d_over_rho):
    """Gradients stay finite with the lens at the disk centre or on the limb."""
    rho = 0.05

    def loss(u, rr):
        images, amps = fspl_jax.fspl_images_amps(u, rr, N_NODES)
        return jnp.sum(amps) + jnp.sum(images)

    u = jnp.array([[d_over_rho * rho * np.cos(ANGLE),
                    d_over_rho * rho * np.sin(ANGLE)]])
    g_u, g_rho = jax.grad(loss, (0, 1))(u, rho)

    assert np.all(np.isfinite(np.asarray(g_u)))
    assert np.isfinite(float(g_rho))

    return None


# ---------------------------------------------------------------------------
# Models: host (NumPy) and JAX paths agree.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module_name", ["model", "model_jax"])
def test_model_host_vs_jax_kernel(module_name):
    """The model's host path and the JAX kernel give the same values."""
    import importlib

    mod = importlib.import_module(f"bagle.{module_name}")
    t0 = 57000.0
    fspl = mod.FSPL_PhotAstrom_noPar_Param1(
        10.0, t0, 0.2, 4000.0, 0.5,
        0.0, 0.0, 0.0, 0.0, 3.0, 0.0,
        2e-4, 1.0, 18.0, N_NODES, raL=259.0, decL=-29.0,
    )
    rho = fspl.source_radius_thetaE_units()
    t = np.linspace(t0 - 1.5 * fspl.tE, t0 + 1.5 * fspl.tE, 41)

    # Host NumPy kernel, on the sky (arcsec).
    img_h, amp_h = fspl.get_all_arrays_CI(t)

    # JAX kernel in Einstein radii, converted to the sky.
    u = fspl.get_u(t)
    img_j, amp_j = fspl_jax.fspl_images_amps(jnp.asarray(u), rho, N_NODES)
    xL = fspl.get_lens_astrometry(t)
    img_j = xL[:, None, :] + np.asarray(img_j) * fspl.thetaE_amp * 1e-3

    np.testing.assert_allclose(amp_h, np.asarray(amp_j), rtol=1e-12)
    np.testing.assert_allclose(img_h, img_j, rtol=0, atol=1e-13)

    return None
