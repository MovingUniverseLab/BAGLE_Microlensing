"""
Traced finite-source binary lens (FSBL): contour kernel and likelihoods.

The first part is the contour kernel. The second part turns its magnification
and centroid (:func:`fsbl_mag_centroid`) into photometry, astrometry and
log-likelihoods, for static and orbiting lenses. The kernel is derived in
``docs/dev/finite_source_kernels.md``.

JAX port of :mod:`bagle.kernels.fsbl`: sample the source limb, solve
the quintic for the images, match images between consecutive limb samples,
and accumulate parity-signed image areas and first moments with trapezoid
plus parabolic corrections (Bozza 2010; Bozza et al. 2021). Image pair
creation and annihilation are closed with Gould & Gaucherel (1997) chords.

Differences from the host integrator, all needed for fixed shapes:

* Images are matched within parity groups. A binary lens always has one
  more negative- than positive-parity image (1 + 2 or 2 + 3), so each
  sample is laid out as ``[+, +, -, -, -]`` slots and only 2 x 6
  permutations are scored instead of 120.
* The limb is refined with a fixed schedule: ``n_init`` uniform angles,
  then ``n_pass`` passes that bisect the ``n_add`` segments with the
  largest error estimate (Bozza 2010 estimator, as on the host). The
  passes are unrolled, so every array shape is static.
* Roots on the starting limb come from the companion matrix; samples added
  by refinement are warm-started from their neighbour's quintic roots with
  a few Ehrlich-Aberth iterations (no per-pass LAPACK call). Root finding
  runs under ``stop_gradient`` and is followed by one differentiable
  Newton step on the lens equation, which gives the implicit-function
  derivative of each image.
* Limb darkening splits the radial integral at a fixed number (``n_brk``)
  of caustic-tangency radii, the largest ones inside the source; unused
  split points bisect the longest interval.

Lens positions and masses follow the VBMicrolensing convention used by the
host module (origin at the centre of mass). Coordinates are complex
``East + i North`` in Einstein radii.
"""
from __future__ import annotations

from functools import partial
from itertools import permutations

from bagle._optional import require_packages
require_packages(('jax', 'jaxlib'), 'bagle.kernels.fsbl_jax')

import jax
import jax.numpy as jnp
import numpy as np

from bagle.kernels.jax_physics import (
    _DAYS_PER_YEAR,
    gaussian_astrometry_log_likelihood_sum,
    gaussian_log_likelihood_sum,
    mag2flux_jax,
    physical_root_mask,
    poly_newton,
    psbl_source_position,
    pspl_photometry_from_amp,
    stable_frame,
    stable_quintic_coeffs,
)


# Floor on |J| and lens distances so derivatives stay finite.
_EPS = 1e-15
_ROOT_TOL = 1e-10
_N_IMG = 5

# Parabolic corrections grow like 1/J^3 near the critical curve. They are
# tapered smoothly by J^4 / (J^4 + J_P^4) at each segment end, with
# J_P = _J_PARABOLIC (same as the host). A hard cut at |J| = 1e-3 dropped
# the correction for every highly magnified image (A >~ 1000) and cost
# percent-level errors there; a cut is also invisible to autodiff.
_J_PARABOLIC = 1e-6


# Stand-in position for empty image slots (far from both lenses, J ~ 1).
_Z_FAR = 1.0e3 + 0.0j

# Default limb schedule (initial samples, passes, samples added per pass).
_N_INIT = 64
_N_PASS = 16
_N_ADD = 8

# Limb seeding before refinement (docs/dev/finite_source_kernels.md,
# "limb crossings and singular points"). Up to _N_CROSS limb-caustic
# crossings per disk are located (caustic polyline, refined with _N_NEWTON
# Newton steps on a cubic Hermite caustic segment) and get _N_GRADE nodes
# per side at geometric offsets
# h r^k (h the uniform step, r = _GRADE_RATIO): a created image pair
# separates like sqrt(theta - theta_c), so the chord across the crossing
# needs samples very close to theta_c. Each of the two singular source-plane
# points zeta_k* (where an image sits on lens k) gets _N_SING samples
# uniform in the angle seen from it, which resolves the image swing when the
# limb passes near it (the lens-inside-source regime).
_N_CROSS = 6
_N_GRADE = 6
_GRADE_RATIO = 1.0 / 6.0
_N_NEWTON = 4
_N_SING = 12

# Parity of each canonical slot: two positive, then three negative.
# NumPy (not jnp) so importing this module inside a trace leaks nothing.
_SLOT_SIGN = np.array([1.0, 1.0, -1.0, -1.0, -1.0])

# Permutations within the positive (slots 0-1) and negative (2-4) groups.
_PERM_POS = np.array([[0, 1], [1, 0]])
_PERM_NEG = np.array([[2, 3, 4], [2, 4, 3], [3, 2, 4],
                      [3, 4, 2], [4, 2, 3], [4, 3, 2]])

# Tier-1 (hexadecapole) acceptance: relative magnification error and
# centroid error (Einstein radii). The fitter's K estimate uses the same.
TIER_TOL_MAG = 1e-4
TIER_TOL_CEN = 1e-5

# Limb darkening: Gauss-Legendre nodes per radial interval, caustic-tangency
# split points per epoch, and critical-curve phase samples (as on the host).
_N_LD = 8
_N_BRK = 2
_N_PHI = 512

# All orderings of the four critical-curve roots.
_PERM4 = np.array(list(permutations(range(4))))


def _safe_dist(d):
    """
    Floor complex lens distances away from zero.

    Parameters
    ----------
    d : jnp.ndarray, complex
        Image minus lens position.

    Returns
    -------
    d : jnp.ndarray, complex
        Same shape; entries with ``|d| < _EPS`` replaced by ``_EPS``.
    """
    return jnp.where(jnp.abs(d) < _EPS, _EPS + 0j, d)


def _kappa_terms(z, z1, z2, m1, m2):
    """
    Deflection, its derivatives and the Jacobian at image positions.

    Parameters
    ----------
    z : jnp.ndarray, complex
        Image positions.
    z1, z2 : complex
        Lens positions (centre-of-mass frame).
    m1, m2 : float
        Lens mass fractions.

    Returns
    -------
    alpha : jnp.ndarray, complex
        ``sum_i m_i / (z - z_i)`` (lens map is ``z - conj(alpha)``).
    kappa : jnp.ndarray, complex
        ``sum_i m_i / (z - z_i)^2``.
    kappa_p : jnp.ndarray, complex
        ``d kappa / dz = sum_i -2 m_i / (z - z_i)^3``.
    jac : jnp.ndarray, float
        Jacobian determinant ``1 - |kappa|^2``.
    """
    d1 = _safe_dist(z - z1)
    d2 = _safe_dist(z - z2)

    alpha = m1 / d1 + m2 / d2
    kappa = m1 / d1 ** 2 + m2 / d2 ** 2
    kappa_p = -2.0 * m1 / d1 ** 3 - 2.0 * m2 / d2 ** 3
    jac = 1.0 - (kappa.real ** 2 + kappa.imag ** 2)

    return alpha, kappa, kappa_p, jac


def _newton_step(z, w, z1, z2, m1, m2):
    """
    One Newton step on the binary lens equation.

    Solves the linearised map ``dzeta = dz + conj(kappa) conj(dz)`` for the
    image shift that moves ``zeta(z)`` onto ``w``. Applied to a converged,
    gradient-stopped root this step carries the implicit-function
    derivative of the image with respect to the source and lens.

    Parameters
    ----------
    z : jnp.ndarray, complex, shape (N, 5)
        Candidate image positions.
    w : jnp.ndarray, complex, shape (N,)
        Source positions.
    z1, z2 : complex
        Lens positions.
    m1, m2 : float
        Lens mass fractions.

    Returns
    -------
    z : jnp.ndarray, complex, shape (N, 5)
        Updated image positions.
    """
    alpha, kappa, _, jac = _kappa_terms(z, z1, z2, m1, m2)
    jac = jnp.where(jnp.abs(jac) < _EPS, _EPS, jac)

    # Residual of the lens equation zeta(z) = z - conj(alpha).
    delta = w[:, None] - (z - jnp.conj(alpha))

    # Invert the 2x2 real linearisation of the map.
    dz = (delta - jnp.conj(kappa) * jnp.conj(delta)) / jac

    return z + dz


def _aberth_roots(coeffs, z, n_iter):
    """
    Ehrlich-Aberth refinement of all quintic roots (warm start).

    Parameters
    ----------
    coeffs : jnp.ndarray, complex, shape (N, 6)
        ``[a5, a4, ..., a0]`` per polynomial (high degree first).
    z : jnp.ndarray, complex, shape (N, 5)
        Starting roots, e.g. the roots at a neighbouring limb sample.
    n_iter : int
        Number of simultaneous iterations (static).

    Returns
    -------
    z : jnp.ndarray, complex, shape (N, 5)
        Refined roots.
    """
    # Polynomial and derivative coefficients, broadcast over the roots.
    c = coeffs[:, None, :]
    dc = c[:, :, :-1] * jnp.arange(_N_IMG, 0, -1)

    # Mask for the off-diagonal pairs in the Aberth sum.
    off = ~jnp.eye(_N_IMG, dtype=bool)

    for _ in range(int(n_iter)):
        # Horner evaluation of p(z) and p'(z); shape (N, 5).
        p = jnp.zeros_like(z)
        for k in range(_N_IMG + 1):
            p = p * z + c[:, :, k]
        dp = jnp.zeros_like(z)
        for k in range(_N_IMG):
            dp = dp * z + dc[:, :, k]

        # Newton ratio corrected by the repulsion of the other roots.
        ratio = p / jnp.where(dp == 0, _EPS + 0j, dp)
        diff = z[:, :, None] - z[:, None, :]
        diff = jnp.where(off, diff, 1.0)
        repulse = jnp.sum(jnp.where(off, 1.0 / diff, 0.0), axis=2)
        denom = 1.0 - ratio * repulse
        z = z - ratio / jnp.where(denom == 0, _EPS + 0j, denom)

    return z


def _binary_images(w, z1, z2, m1, m2, root_tol=_ROOT_TOL, n_polish=2,
                   z_init=None, n_aberth=24):
    """
    Physical binary-lens images of source points (Witt quintic).

    JAX port of :func:`bagle.kernels.psbl.binary_images`.

    Parameters
    ----------
    w : jnp.ndarray, complex, shape (N,)
        Source positions (Einstein radii).
    z1, z2 : complex
        Lens positions.
    m1, m2 : float
        Lens mass fractions.
    root_tol : float, optional
        Maximum lens-equation residual for a physical image (relative to
        ``max(1, |w|)``, floored at ``1e-8``).
    n_polish : int, optional
        Gradient-free Newton steps on the polynomial after the root solve
        (the roots are found in the cancellation-free frame of
        :func:`bagle.kernels.jax_physics.stable_frame`).
    z_init : jnp.ndarray, complex, shape (N, 5), optional
        Quintic roots at nearby source points. When given, the roots are
        refined from them with ``n_aberth`` Ehrlich-Aberth iterations;
        otherwise they come from companion-matrix eigenvalues (one LAPACK
        call, which carries a large fixed cost on CPU).
    n_aberth : int, optional
        Aberth iterations for the warm start (static).

    Returns
    -------
    z : jnp.ndarray, complex, shape (N, 5)
        Image positions (all slots finite; check ``good``).
    good : jnp.ndarray, bool, shape (N, 5)
        True for physical, non-duplicate images.
    parity : jnp.ndarray, float, shape (N, 5)
        ``sign(J)`` of each image.
    roots : jnp.ndarray, complex, shape (N, 5)
        All five polished quintic roots in the input frame (no gradient),
        for warm-starting nearby solves.
    """
    n = w.shape[0]

    # Root finding carries no gradient; the last Newton step does.
    w_sg = jax.lax.stop_gradient(w)
    z1_sg, z2_sg = jax.lax.stop_gradient(z1), jax.lax.stop_gradient(z2)
    m1_sg, m2_sg = jax.lax.stop_gradient(m1), jax.lax.stop_gradient(m2)

    # Quintic in the cancellation-free frame (Wang, Wang & Dong 2025): the
    # lighter lens sits at the polynomial origin, eta = z - s f_a.
    # (Mass fractions here, so the frame's length unit L is 1.)
    cm, e_hat, sep, f_a, f_b, _L = stable_frame(z1_sg, z2_sg, m1_sg, m2_sg)
    zeta_frame = jnp.conj(e_hat) * (w_sg - cm)
    coeffs = stable_quintic_coeffs(zeta_frame, sep, f_a, f_b)

    # Monic normalisation (shape (N, 6), high degree first).
    c5 = coeffs[:, 0]
    c5 = jnp.where(jnp.abs(c5) < _EPS, _EPS + 0j, c5)
    coeffs = coeffs / c5[:, None]

    if z_init is None:
        # Companion matrix of the monic quintic; eigenvalues are the roots.
        comp = jnp.zeros((n, _N_IMG, _N_IMG), dtype=jnp.complex128)
        comp = comp.at[:, 0, :].set(-coeffs[:, 1:])
        comp = comp.at[:, jnp.arange(1, _N_IMG),
                       jnp.arange(_N_IMG - 1)].set(1.0)
        eta = jnp.linalg.eigvals(comp)
    else:
        # Warm start from neighbouring roots, moved into the stable frame.
        eta_init = (jnp.conj(e_hat) * (jax.lax.stop_gradient(z_init) - cm)
                    - sep * f_a)
        eta = _aberth_roots(coeffs, eta_init, n_aberth)

    # Polish on the polynomial, then back to the input frame.
    eta = poly_newton(coeffs, eta, n_polish)
    roots = jax.lax.stop_gradient(cm + e_hat * (eta + sep * f_a))

    # Physical images, ranked by the Newton step onto the lens equation on
    # the gradient-free roots (always 3 or 5; see physical_root_mask).
    good = physical_root_mask(roots, w_sg, z1_sg, z2_sg, m1_sg, m2_sg,
                              jnp.maximum(root_tol, 1e-8))

    # One differentiable Newton step on the lens equation: from a converged
    # root it carries the implicit-function derivative of the image.
    z = _newton_step(roots, w, z1, z2, m1, m2)
    _, _, _, jac = _kappa_terms(z, z1, z2, m1, m2)

    # Drop near-duplicate roots (eigvals can repeat), lower slot wins.
    for i in range(_N_IMG):
        for j in range(i + 1, _N_IMG):
            close = good[:, i] & good[:, j] & (
                jnp.abs(z[:, i] - z[:, j]) < 1e-8)
            good = good.at[:, j].set(good[:, j] & ~close)

    parity = jax.lax.stop_gradient(jnp.sign(jac))

    return z, good, parity, roots


def _limb_samples(zeta_c, rho, theta, z1, z2, m1, m2, root_tol, z_init=None):
    """
    Canonical image layout, derivatives and wedges on limb samples.

    Each sample's images are placed in slots ``[+, +, -, -, -]``; empty
    slots hold :data:`_Z_FAR` and are flagged invalid.

    Parameters
    ----------
    zeta_c : complex
        Source centre (centre-of-mass frame, Einstein radii).
    rho : float
        Source radius (Einstein radii).
    theta : jnp.ndarray, float, shape (N,)
        Limb angles (no gradient).
    z1, z2 : complex
        Lens positions.
    m1, m2 : float
        Lens mass fractions.
    root_tol : float
        Lens-equation tolerance.
    z_init : jnp.ndarray, complex, shape (N, 5), optional
        Quintic roots at neighbouring samples for a warm start (see
        :func:`_binary_images`).

    Returns
    -------
    sample : tuple of jnp.ndarray, each shape (N, 5)
        ``(z, valid, dz, wedge, jac)``: image positions in canonical slots,
        True where a slot holds a physical image of the slot's parity,
        ``dz / dtheta`` along the limb, the wedge ``x' ^ x''`` (Bozza et al.
        2021 Eq. 14) and the Jacobian determinant.
    roots : jnp.ndarray, complex, shape (N, 5)
        Raw quintic roots (no gradient).
    """
    # Source limb points and their limb-angle derivative.
    e_it = jnp.exp(1j * theta)
    w = zeta_c + rho * e_it
    dzeta = 1j * rho * e_it

    z, good, parity, roots = _binary_images(w, z1, z2, m1, m2,
                                            root_tol=root_tol, z_init=z_init)

    # Physical positive images first, then physical negative images.
    # Stable argsort keeps the root order within each group.
    is_pos = good & (parity > 0)
    is_neg = good & (parity < 0)
    idx_pos = jnp.argsort(jnp.where(is_pos, 0, 1), axis=1, stable=True)[:, :2]
    idx_neg = jnp.argsort(jnp.where(is_neg, 0, 1), axis=1, stable=True)[:, :3]
    idx = jnp.concatenate([idx_pos, idx_neg], axis=1)

    # Gather into the canonical layout; a slot is valid if its parity fits.
    z = jnp.take_along_axis(z, idx, axis=1)
    valid = jnp.concatenate(
        [jnp.take_along_axis(is_pos, idx_pos, axis=1),
         jnp.take_along_axis(is_neg, idx_neg, axis=1)], axis=1)
    z = jnp.where(valid, z, _Z_FAR)

    # z' = (zeta' - conj(kappa) conj(zeta')) / J.
    _, kappa, kappa_p, jac = _kappa_terms(z, z1, z2, m1, m2)
    jac_safe = jnp.where(jnp.abs(jac) < _EPS, _EPS, jac)
    dzeta = dzeta[:, None]
    dz = (dzeta - jnp.conj(kappa) * jnp.conj(dzeta)) / jac_safe

    # Wedge from kappa' without forming z''.
    wedge = (rho * rho + (dz * dz * dzeta * kappa_p).imag) / jac_safe

    return (z, valid, dz, wedge, jac), roots


def _segment_terms(z0, z1, dz0, dz1, wp0, wp1, step, parabolic):
    """
    Trapezoid plus parabolic area and moments of contour segments.

    JAX port of :func:`bagle.kernels.fsbl._segment_area_moments`.

    Parameters
    ----------
    z0, z1 : jnp.ndarray, complex
        Segment end-points.
    dz0, dz1 : jnp.ndarray, complex
        ``dz / dtheta`` at the ends.
    wp0, wp1 : jnp.ndarray, float
        Curvature wedge at the ends.
    step : jnp.ndarray, float
        Limb-angle step, broadcastable to ``z0``.
    parabolic : jnp.ndarray, float or bool
        Weight of the parabolic corrections (0 to 1).

    Returns
    -------
    area, mom_x, mom_y : jnp.ndarray, float
        ``oint x dy``, ``1/2 oint x^2 dy`` and ``-1/2 oint y^2 dx`` of each
        segment.
    """
    x0, y0 = z0.real, z0.imag
    x1, y1 = z1.real, z1.imag
    xd0, yd0 = dz0.real, dz0.imag
    xd1, yd1 = dz1.real, dz1.imag

    # Trapezoid (Bozza et al. 2021 Eqs. 9 and 19).
    dx, dy = x1 - x0, y1 - y0
    sx, sy = x0 + x1, y0 + y1
    area = 0.5 * sx * dy
    mom_x = sx * sx * dy / 8.0
    mom_y = -sy * sy * dx / 8.0

    # Parabolic corrections; factor 1/2 on x'^2 y' for the moments.
    h3 = parabolic * step ** 3 / 24.0
    f_x0 = 0.5 * xd0 * xd0 * yd0 + x0 * wp0
    f_x1 = 0.5 * xd1 * xd1 * yd1 + x1 * wp1
    f_y0 = 0.5 * yd0 * yd0 * xd0 - y0 * wp0
    f_y1 = 0.5 * yd1 * yd1 * xd1 - y1 * wp1
    area = area + h3 * (wp0 + wp1)
    mom_x = mom_x + h3 * (f_x0 + f_x1)
    mom_y = mom_y - h3 * (f_y0 + f_y1)

    return area, mom_x, mom_y


def _match_next(z_a, va, z_b, vb):
    """
    Match each sample's images onto the next sample's (parity groups).

    Parameters
    ----------
    z_a, z_b : jnp.ndarray, complex, shape (N, 5)
        Canonical images at the segment start and end.
    va, vb : jnp.ndarray, bool, shape (N, 5)
        Slot validity at the start and end.

    Returns
    -------
    order : jnp.ndarray, int, shape (N, 5)
        Slot of ``z_b`` matched to each slot of ``z_a``.
    """
    z_a = jax.lax.stop_gradient(z_a)
    z_b = jax.lax.stop_gradient(z_b)

    def group_cost(perms):
        # Shape of zb_p, vb_p: (N, n_perm, n_group).
        slots = perms[0]
        zb_p = z_b[:, perms]
        vb_p = vb[:, perms]
        za_g = z_a[:, None, slots]
        va_g = va[:, None, slots]
        both = va_g & vb_p
        d2 = jnp.where(both, jnp.abs(za_g - zb_p) ** 2, 0.0)

        # Match as many physical pairs as possible, then minimise the
        # summed d^2 among those permutations (lexicographic, so no
        # penalty constant swamps the distances).
        n_match = jnp.sum(both, axis=2)
        most = n_match == jnp.max(n_match, axis=1, keepdims=True)
        cost = jnp.where(most, jnp.sum(d2, axis=2), jnp.inf)
        best = jnp.argmin(cost, axis=1)

        return jnp.asarray(perms)[best]

    return jnp.concatenate([group_cost(_PERM_POS), group_cost(_PERM_NEG)],
                           axis=1)


def _limb_steps(theta):
    """
    Angle step from each sorted limb sample to the next (closed limb).

    Parameters
    ----------
    theta : jnp.ndarray, float, shape (N_pts,)
        Sorted limb angles in ``[0, 2 pi)``.

    Returns
    -------
    step : jnp.ndarray, float, shape (N_pts,)
        ``theta[i + 1] - theta[i]``; the last step wraps by ``2 pi``.
    """
    step = jnp.roll(theta, -1) - theta

    return step.at[-1].add(2.0 * jnp.pi)


def _segment_sums(step, sample_a, sample_b):
    """
    Area, moments and error estimate of limb segments ``a -> b``.

    Parameters
    ----------
    step : jnp.ndarray, float, shape (N_seg,)
        Limb-angle step of each segment.
    sample_a, sample_b : tuple of jnp.ndarray, each shape (N_seg, 5)
        ``(z, valid, dz, wedge, jac)`` from :func:`_limb_samples` at the
        segment start and end.

    Returns
    -------
    area, mom_x, mom_y : jnp.ndarray, float, shape (N_seg,)
        Parity-signed contributions of each segment, including any image
        creation or annihilation chord.
    seg_err : jnp.ndarray, float, shape (N_seg,)
        Error estimate of each segment (no gradient).
    """
    z, valid, dz, wedge, jac = sample_a
    step_c = step[:, None]

    # Align the end sample's slots with the start sample's images.
    order = _match_next(z, valid, sample_b[0], sample_b[1])
    take = lambda a: jnp.take_along_axis(a, order, axis=1)
    z_b, vb, dz_b, wp_b, jac_b = [take(a) for a in sample_b]

    # Matched continuum segments, signed by slot parity. The parabolic
    # terms grow like 1/J^3, so they are tapered smoothly to zero at the
    # critical curve (the value and its gradient otherwise spike when a
    # fixed-budget sample lands near J = 0).
    both = valid & vb
    j4, j4_b = jac ** 4, jac_b ** 4
    parabolic = jnp.where(both, j4 / (j4 + _J_PARABOLIC ** 4)
                          * j4_b / (j4_b + _J_PARABOLIC ** 4), 0.0)
    a, mx, my = _segment_terms(z, z_b, dz, dz_b, wedge, wp_b, step_c,
                               parabolic)
    sign = jnp.where(both, _SLOT_SIGN[None, :], 0.0)
    area = jnp.sum(sign * a, axis=1)
    mom_x = jnp.sum(sign * mx, axis=1)
    mom_y = jnp.sum(sign * my, axis=1)

    # Bozza 2010 segment error (curvature change plus chord mismatch).
    z_sg, zb_sg = jax.lax.stop_gradient(z), jax.lax.stop_gradient(z_b)
    chord = zb_sg - z_sg
    e_curv = step_c ** 3 / 24.0 * jnp.abs(
        jax.lax.stop_gradient(wp_b - wedge))
    e_chord = jnp.abs(chord - 0.5 * step_c * jax.lax.stop_gradient(
        dz + dz_b)) * jnp.abs(chord)
    lever = jnp.maximum(1.0, jnp.abs(0.5 * (z_sg + zb_sg)))
    seg_err = jnp.sum(jnp.where(both, (e_curv + e_chord) * lever, 0.0),
                      axis=1)

    def chord_pair(new, z_src, dz_src, wp_src):
        # One new (or lost) image in each parity group closes a chord. Also
        # return each image's limb derivative and curvature wedge for the
        # parabolic correction of the chord.
        n_pos = jnp.sum(new[:, :2], axis=1)
        n_neg = jnp.sum(new[:, 2:], axis=1)
        ok = (n_pos == 1) & (n_neg == 1)

        def pick(arr, lo, hi):
            return jnp.sum(jnp.where(new[:, lo:hi], arr[:, lo:hi], 0.0), axis=1)

        z_pos, z_neg = pick(z_src, 0, 2), pick(z_src, 2, 5)
        dz_pos, dz_neg = pick(dz_src, 0, 2), pick(dz_src, 2, 5)
        wp_pos, wp_neg = pick(wp_src, 0, 2), pick(wp_src, 2, 5)

        return ok, (z_pos, dz_pos, wp_pos), (z_neg, dz_neg, wp_neg)

    def chord_terms(start, end, sign):
        # Trapezoid along the chord from image `start` to image `end`, plus
        # the critical-point parabolic correction (Bozza 2010 Eqs. 27-29;
        # Bozza et al. 2021 Eqs. 23-29): the limb distance to the creation
        # point is estimated from the pair, dth = |dz_sep| / sqrt(|x'_+ . x'_-|),
        # and the correction is (dth^3 / 24) [f(+) - f(-)] with the same
        # per-image terms f as the regular parabolic correction.
        (z0, dz0, wp0), (z1, dz1, wp1) = start, end
        a, mx, my = _segment_terms(z0, z1, 0j * z0, 0j * z0, 0.0 * step,
                                   0.0 * step, 0.0 * step, parab_off)
        dot = jnp.abs((jnp.conj(dz0) * dz1).real)
        dth = jnp.sqrt(jnp.abs(z1 - z0) ** 2 / jnp.where(dot > 0, dot, 1.0))
        dth = jnp.where(dot > 0, jnp.minimum(dth, step), 0.0)
        h3 = sign * dth ** 3 / 24.0

        def f_terms(z, dz, wp):
            x, y, xd, yd = z.real, z.imag, dz.real, dz.imag
            return (wp, 0.5 * xd * xd * yd + x * wp,
                    0.5 * yd * yd * xd - y * wp)

        fa0, fx0, fy0 = f_terms(z0, dz0, wp0)
        fa1, fx1, fy1 = f_terms(z1, dz1, wp1)
        a = a + h3 * (fa1 - fa0)
        mx = mx + h3 * (fx1 - fx0)
        my = my - h3 * (fy1 - fy0)

        return a, mx, my, dth

    zero = jnp.zeros_like(step)
    parab_off = jnp.zeros(step.shape)

    # Creation (3 -> 5): chord from the new negative to the new positive.
    ok_c, pos_c, neg_c = chord_pair(vb & ~valid, z_b, dz_b, wp_b)
    a_c, mx_c, my_c, _dth_c = chord_terms(neg_c, pos_c, 1.0)

    # Annihilation (5 -> 3): chord from the lost positive to the negative.
    ok_a, pos_a, neg_a = chord_pair(valid & ~vb, z, dz, wedge)
    a_a, mx_a, my_a, _dth_a = chord_terms(pos_a, neg_a, -1.0)
    zp_c, zn_c = pos_c[0], neg_c[0]
    zp_a, zn_a = pos_a[0], neg_a[0]

    area = area + jnp.where(ok_c, a_c, 0.0) + jnp.where(ok_a, a_a, 0.0)
    mom_x = mom_x + jnp.where(ok_c, mx_c, 0.0) + jnp.where(ok_a, mx_a, 0.0)
    mom_y = mom_y + jnp.where(ok_c, my_c, 0.0) + jnp.where(ok_a, my_a, 0.0)

    # Chords get a large error (~ |gap|^3) until the limb is refined.
    gap_c = jnp.abs(jax.lax.stop_gradient(zp_c - zn_c))
    gap_a = jnp.abs(jax.lax.stop_gradient(zp_a - zn_a))
    seg_err = seg_err + jnp.where(ok_c, gap_c ** 3, 0.0)
    seg_err = seg_err + jnp.where(ok_a, gap_a ** 3, 0.0)

    # A segment whose image counts do not close needs refinement too.
    n_a = jnp.sum(valid, axis=1)
    n_b = jnp.sum(vb, axis=1)
    unclosed = (n_a != n_b) & ~(ok_c | ok_a)
    seg_err = jnp.where(unclosed, 1.0, seg_err)
    seg_err = jnp.nan_to_num(seg_err, nan=1.0, posinf=1.0)

    return area, mom_x, mom_y, seg_err


def _contour_sums(theta, z, valid, dz, wedge, jac):
    """
    Closed-contour area, moments and segment errors for one disk.

    Parameters
    ----------
    theta : jnp.ndarray, float, shape (N_pts,)
        Sorted limb angles in ``[0, 2 pi)``.
    z, valid, dz, wedge, jac : jnp.ndarray, shape (N_pts, 5)
        Canonical per-sample image data from :func:`_limb_samples`.

    Returns
    -------
    area : float
        Total parity-signed image area (magnification times ``pi rho^2``).
    mom_x, mom_y : float
        First moments of the signed image area.
    seg_err : jnp.ndarray, float, shape (N_pts,)
        Error estimate of each segment (sample ``i`` to ``i + 1``), without
        gradient.
    """
    sample_a = (z, valid, dz, wedge, jac)
    sample_b = tuple(jnp.roll(a, -1, axis=0) for a in sample_a)
    area, mom_x, mom_y, seg_err = _segment_sums(_limb_steps(theta), sample_a,
                                                sample_b)

    return jnp.sum(area), jnp.sum(mom_x), jnp.sum(mom_y), seg_err


def _singular_points(z1, z2, m1, m2):
    """
    Source-plane points at which an image sits on a lens.

    Near lens ``k`` the lens equation is ``zeta ~ zeta_k* - m_k / conj(z -
    z_k)`` with ``zeta_k* = z_k - sum_{j != k} m_j / conj(z_k - z_j)``. When
    the source limb passes near ``zeta_k*`` the image close to lens ``k``
    swings around it quickly (for a point lens, ``zeta*`` is the lens
    itself and the image sweeps the Einstein ring).

    Parameters
    ----------
    z1, z2 : complex
        Lens positions.
    m1, m2 : float
        Lens mass fractions.

    Returns
    -------
    zeta_star : jnp.ndarray, complex, shape (2,)
        ``[zeta_1*, zeta_2*]``.
    """
    return jnp.stack([z1 - m2 / jnp.conj(z1 - z2), z2 - m1 / jnp.conj(z2 - z1)])


def _lens_angle_theta(zeta_c, rho, zeta_s, n):
    """
    Limb angles uniform in the direction seen from a source-plane point.

    Inside the limb, ``n`` rays at uniform angles from ``zeta_s`` each meet
    the limb once. Outside, ``n / 2`` rays uniform within the tangent cone
    each meet it twice. These are the lens-centred limb angles of Lee et
    al. (2009), on which the image near a lens moves at a uniform rate.

    Parameters
    ----------
    zeta_c : complex
        Source centre.
    rho : float
        Source radius.
    zeta_s : complex
        Point the angles are measured from.
    n : int
        Number of limb angles (even, static).

    Returns
    -------
    theta : jnp.ndarray, float, shape (n,)
        Limb angles about ``zeta_c`` in ``[0, 2 pi)``.
    """
    w = zeta_s - zeta_c
    w_abs = jnp.abs(w)

    # Inside: one limb point per ray, r = -Re(w e^-i phi) + sqrt(rho^2 -
    # Im(w e^-i phi)^2).
    phi = 2.0 * jnp.pi * (jnp.arange(n) + 0.5) / n
    e = jnp.exp(1j * phi)
    b = jnp.real(w * jnp.conj(e))
    disc = jnp.maximum(rho ** 2 - jnp.imag(w * jnp.conj(e)) ** 2, 0.0)
    theta_in = jnp.angle(w + (-b + jnp.sqrt(disc)) * e)

    # Outside: rays within the tangent cone about the direction to zeta_c,
    # both intersections of each ray.
    half = jnp.arcsin(jnp.clip(rho / jnp.maximum(w_abs, _EPS), 0.0, 1.0))
    frac = 2.0 * (jnp.arange(n // 2) + 0.5) / (n // 2) - 1.0
    phi = jnp.angle(-w) + half * frac
    e = jnp.exp(1j * phi)
    b = jnp.real(w * jnp.conj(e))
    disc = jnp.maximum(rho ** 2 - jnp.imag(w * jnp.conj(e)) ** 2, 0.0)
    near = w + (-b - jnp.sqrt(disc)) * e
    far = w + (-b + jnp.sqrt(disc)) * e
    theta_out = jnp.angle(jnp.concatenate([near, far]))

    theta = jnp.where(w_abs < rho, theta_in, theta_out)

    return jnp.mod(theta, 2.0 * jnp.pi)


def _caustic_crossings(zeta_c, rho, caustic, n_cross, n_newton):
    """
    Limb angles where the source limb crosses a caustic (no gradient).

    The limb circle is intersected with the sampled caustic polyline. Each
    crossing is refined on the cubic Hermite segment built from the caustic
    points and tangents at the two phase samples, with Newton steps on
    ``|H(t) - zeta_c|^2 = rho^2``. No lens-equation solves are needed.

    Parameters
    ----------
    zeta_c : complex
        Source centre.
    rho : float
        Source radius.
    caustic : tuple of jnp.ndarray, complex, each shape (n_phi, 4)
        ``(cz, cz_next, cd, cd_next)``: caustic points, the matched points at
        the next phase sample, and the tangents ``d zeta / d phi`` times the
        phase step at both ends (see :func:`_caustic_polyline`).
    n_cross, n_newton : int
        Crossing slots and Newton steps (static).

    Returns
    -------
    theta_c : jnp.ndarray, float, shape (n_cross,)
        Crossing angles in ``[0, 2 pi)``.
    valid : jnp.ndarray, bool, shape (n_cross,)
        True for real crossings (unused slots are False).
    """
    cz, cz_next, cd, cd_next = (a.ravel() for a in caustic)

    # Signed distance of each caustic vertex from the limb circle.
    f0 = jnp.abs(cz - zeta_c) - rho
    f1 = jnp.abs(cz_next - zeta_c) - rho
    hit = f0 * f1 < 0.0

    # Up to n_cross crossing segments (hits first).
    _, idx = jax.lax.top_k(hit.astype(jnp.float64), n_cross)
    valid = hit[idx]
    p0, p1, d0, d1 = cz[idx], cz_next[idx], cd[idx], cd_next[idx]

    # Start from linear interpolation along the polyline segment.
    t = jnp.clip(f0[idx] / jnp.where(valid, f0[idx] - f1[idx], 1.0), 0.0, 1.0)

    # Newton on g(t) = |H(t) - zeta_c|^2 - rho^2 with the cubic Hermite
    # segment H (tangents already scaled by the phase step).
    for _ in range(n_newton):
        t2, t3 = t * t, t * t * t
        h = ((2 * t3 - 3 * t2 + 1) * p0 + (t3 - 2 * t2 + t) * d0
             + (-2 * t3 + 3 * t2) * p1 + (t3 - t2) * d1)
        dh = ((6 * t2 - 6 * t) * p0 + (3 * t2 - 4 * t + 1) * d0
              + (-6 * t2 + 6 * t) * p1 + (3 * t2 - 2 * t) * d1)
        r = h - zeta_c
        g = jnp.abs(r) ** 2 - rho ** 2
        dg = 2.0 * jnp.real(jnp.conj(r) * dh)
        t = jnp.clip(t - g / jnp.where(jnp.abs(dg) > 0, dg, 1.0), 0.0, 1.0)

    # Crossing point on the segment, as a limb angle.
    t2, t3 = t * t, t * t * t
    h = ((2 * t3 - 3 * t2 + 1) * p0 + (t3 - 2 * t2 + t) * d0
         + (-2 * t3 + 3 * t2) * p1 + (t3 - t2) * d1)
    theta_c = jnp.angle(h - zeta_c)

    return jnp.mod(theta_c, 2.0 * jnp.pi), valid


def _seed_angles(zeta_c, rho, z1, z2, m1, m2, caustic, n_init):
    """
    Starting limb angles: uniform, crossing-graded and lens-centred.

    Parameters
    ----------
    zeta_c : complex
        Source centre.
    rho : float
        Source radius.
    z1, z2 : complex
        Lens positions.
    m1, m2 : float
        Lens mass fractions.
    caustic : tuple of jnp.ndarray, complex, each shape (n_phi, 4)
        Caustic polyline and tangents (see :func:`_caustic_crossings`).
    n_init : int
        Uniform samples (static).

    Returns
    -------
    theta : jnp.ndarray, float, shape (n_seed,)
        Sorted limb angles, ``n_seed = n_init + 2 _N_CROSS _N_GRADE + 2
        _N_SING`` (no gradient).
    """
    sg = jax.lax.stop_gradient
    zeta_c, rho = sg(zeta_c), sg(rho)
    z1, z2, m1, m2 = sg(z1), sg(z2), sg(m1), sg(m2)
    h = 2.0 * jnp.pi / n_init

    # Uniform base.
    base = h * jnp.arange(n_init)

    # Geometric nodes on both sides of each crossing. Unused slots spread
    # their nodes around evenly spaced centres off the uniform grid.
    theta_c, valid = _caustic_crossings(zeta_c, rho, caustic, _N_CROSS,
                                        _N_NEWTON)
    spare = 2.0 * jnp.pi * (jnp.arange(_N_CROSS) + 0.5) / _N_CROSS + 0.5 * h
    centre = jnp.where(valid, theta_c, spare)
    offs = h * _GRADE_RATIO ** jnp.arange(1, _N_GRADE + 1)
    graded = jnp.concatenate([centre[:, None] + offs[None, :],
                              centre[:, None] - offs[None, :]], axis=1)

    # Lens-centred angles about both singular points.
    zs = _singular_points(z1, z2, m1, m2)
    sing = jnp.concatenate([_lens_angle_theta(zeta_c, rho, zs[k], _N_SING)
                            for k in range(2)])

    theta = jnp.concatenate([base, graded.ravel(), sing])

    return sg(jnp.sort(jnp.mod(theta, 2.0 * jnp.pi)))


def _caustic_polyline(z1, z2, m1, m2, n_phi):
    """
    Caustic points and their matched neighbours, for crossing detection.

    Parameters
    ----------
    z1, z2 : jnp.ndarray, complex, shape (N_geom,)
        Lens positions.
    m1, m2 : jnp.ndarray, float, shape (N_geom,)
        Lens mass fractions.
    n_phi : int
        Critical-curve phase samples (static).

    Returns
    -------
    caustic : tuple of jnp.ndarray, complex, each shape (N_geom, n_phi, 4)
        ``(cz, cz_next, cd, cd_next)``: caustic points, the matched points
        at the next phase sample, and the tangents ``d zeta / d phi`` at both
        ends multiplied by the phase step ``2 pi / n_phi``.
    """
    sg = jax.lax.stop_gradient
    cz, zdot, nxt = _caustic_samples(sg(z1), sg(z2), sg(m1), sg(m2), n_phi)

    # Matched values at the next phase sample.
    nxt_of = lambda a: jnp.take_along_axis(jnp.roll(a, -1, axis=1), nxt, axis=2)
    dphi = 2.0 * jnp.pi / n_phi

    return tuple(sg(a) for a in (cz, nxt_of(cz), zdot * dphi,
                                 nxt_of(zdot) * dphi))


def _disk_moments_one(zeta_c, rho, z1, z2, m1, m2, caustic, n_init, n_pass,
                      n_add, root_tol):
    """
    Signed image area and moments of one uniform disk (refined limb).

    Parameters
    ----------
    zeta_c : complex
        Disk centre (centre-of-mass frame, Einstein radii).
    rho : float
        Disk radius (Einstein radii).
    z1, z2 : complex
        Lens positions.
    m1, m2 : float
        Lens mass fractions.
    caustic : tuple of jnp.ndarray, complex, each shape (n_phi, 4)
        Caustic polyline of this lens geometry (crossing detection; see
        :func:`_caustic_polyline`).
    n_init : int
        Initial uniform limb samples (static); the seed adds crossing-graded
        and lens-centred samples (:func:`_seed_angles`).
    n_pass : int
        Refinement passes (static).
    n_add : int
        Segments bisected per pass (static).
    root_tol : float
        Lens-equation tolerance.

    Returns
    -------
    moments : jnp.ndarray, float, shape (3,)
        ``[area, mom_x, mom_y]``; the magnification is
        ``area / (pi rho^2)`` and the centroid ``mom / area``.
    """
    sample = partial(_limb_samples, zeta_c, rho, z1=z1, z2=z2, m1=m1, m2=m2,
                     root_tol=root_tol)

    # Seeded starting limb (uniform + crossing-graded + lens-centred); the
    # pool stays sorted in theta, and seg_err[i] is the error of the segment
    # from sample i to sample i + 1.
    theta = _seed_angles(zeta_c, rho, z1, z2, m1, m2, caustic, n_init)
    pool, roots = sample(theta)
    _, _, _, seg_err = _contour_sums(theta, *pool)

    # The passes are unrolled, so the pool grows by n_add (static) each time.
    for _ in range(n_pass):
        # Bisect the n_add segments with the largest error.
        _, worst = jax.lax.top_k(seg_err, n_add)
        n_pts = theta.shape[0]
        half = 0.5 * _limb_steps(theta)[worst]
        th_new = jax.lax.stop_gradient(
            jnp.mod(theta[worst] + half, 2.0 * jnp.pi))

        # Warm-start the new roots from the left neighbour's quintic roots.
        new, roots_new = sample(th_new, z_init=roots[worst])

        # Only the two halves of each bisected segment need new errors.
        left = tuple(a[worst] for a in pool)
        right = tuple(a[(worst + 1) % n_pts] for a in pool)
        err_left = _segment_sums(half, left, new)[3]
        err_right = _segment_sums(half, new, right)[3]
        seg_err = seg_err.at[worst].set(err_left)

        # Merge the new samples (and their segment errors) in angle order.
        order = jnp.argsort(jnp.concatenate([theta, th_new]))
        theta = jnp.concatenate([theta, th_new])[order]
        seg_err = jnp.concatenate([seg_err, err_right])[order]
        roots = jnp.concatenate([roots, roots_new], axis=0)[order]
        pool = [jnp.concatenate([a, b], axis=0)[order]
                for a, b in zip(pool, new)]

    # Final contour integral on the refined limb.
    area, mom_x, mom_y, _ = _contour_sums(theta, *pool)

    return jnp.stack([area, mom_x, mom_y])


@partial(jax.jit, static_argnames=("n_init", "n_pass", "n_add",
                                   "batch_size", "n_phi"))
def fsbl_disk_moments(zeta_c, rho, z1, z2, m1, m2, n_init=_N_INIT,
                      n_pass=_N_PASS, n_add=_N_ADD, root_tol=_ROOT_TOL,
                      batch_size=1024, caustic=None, n_phi=_N_PHI):
    """
    Signed image area and first moments of uniform disks (binary lens).

    Parameters
    ----------
    zeta_c : array_like, complex, shape (N_rows,)
        Disk centres relative to the binary centre of mass (Einstein radii).
    rho : array_like, float, shape (N_rows,) or ()
        Disk radii (Einstein radii).
    z1, z2 : array_like, complex, shape (N_rows,) or ()
        Lens positions (centre-of-mass frame).
    m1, m2 : array_like, float, shape (N_rows,) or ()
        Lens mass fractions.
    n_init : int, optional
        Initial uniform limb samples per disk (JIT static).
    n_pass : int, optional
        Refinement passes (JIT static).
    n_add : int, optional
        Segments bisected per pass (JIT static). Each disk uses
        ``n_init + n_pass * n_add`` limb samples.
    root_tol : float, optional
        Lens-equation tolerance for physical images.
    batch_size : int, optional
        Disks evaluated together per ``lax.map`` step (bounds memory;
        JIT static).
    caustic : tuple or None, optional
        ``(polyline, geom_idx)``: the caustic polylines of
        :func:`_caustic_polyline` (four arrays of shape
        ``(N_geom, n_phi, 4)``) and the index of each row's lens geometry,
        shape ``(N_rows,)``. ``None`` computes one
        caustic per row (correct but costly; callers with a static lens
        should pass one shared caustic).
    n_phi : int, optional
        Critical-curve phase samples when ``caustic`` is None (JIT static).

    Returns
    -------
    moments : jnp.ndarray, float, shape (N_rows, 3)
        ``[area, mom_x, mom_y]`` per disk.
    """
    if int(n_add) > int(n_init):
        raise ValueError("n_add must not exceed n_init.")

    zeta_c = jnp.atleast_1d(jnp.asarray(zeta_c, dtype=jnp.complex128))
    n_rows = zeta_c.shape[0]

    # One value per disk for every geometric input.
    bc = lambda a, dt: jnp.broadcast_to(jnp.asarray(a, dtype=dt), (n_rows,))
    rows = (zeta_c, bc(rho, jnp.float64), bc(z1, jnp.complex128),
            bc(z2, jnp.complex128), bc(m1, jnp.float64), bc(m2, jnp.float64))

    # Caustic polylines for crossing detection, indexed by row.
    if caustic is None:
        polyline = _caustic_polyline(rows[2], rows[3], rows[4], rows[5],
                                     int(n_phi))
        geom_idx = jnp.arange(n_rows)
    else:
        polyline, geom_idx = caustic
        geom_idx = jnp.broadcast_to(jnp.asarray(geom_idx), (n_rows,))

    one = partial(_disk_moments_one, n_init=int(n_init), n_pass=int(n_pass),
                  n_add=int(n_add), root_tol=root_tol)

    # Batched map over disks (vmap within a batch); each row gathers its
    # lens geometry's caustic.
    def one_row(r):
        *geom, g = r
        return one(*geom, tuple(a[g] for a in polyline))

    return jax.lax.map(one_row, rows + (geom_idx,),
                       batch_size=min(int(batch_size), n_rows))


def _caustic_samples(z1, z2, m1, m2, n_phi):
    """
    Caustic points, tangents and neighbour matching (traced port).

    JAX counterpart of :func:`bagle.kernels.fsbl.caustic_samples`.

    Parameters
    ----------
    z1, z2 : jnp.ndarray, complex, shape (N_geom,)
        Lens positions.
    m1, m2 : jnp.ndarray, float, shape (N_geom,)
        Lens mass fractions.
    n_phi : int
        Critical-curve phase samples (static).

    Returns
    -------
    zeta, zeta_dot : jnp.ndarray, complex, shape (N_geom, n_phi, 4)
        Caustic points and tangents ``d zeta / d phi``.
    nxt : jnp.ndarray, int, shape (N_geom, n_phi, 4)
        Matching root index at the next phase sample.
    """
    n_geom = z1.shape[0]

    # Shapes below: geometry [N_geom, 1], phase [1, n_phi].
    phi = 2.0 * jnp.pi * jnp.arange(n_phi) / n_phi
    e = jnp.exp(-1j * phi)[None, :]
    z1c, z2c = z1[:, None], z2[:, None]
    m1c, m2c = m1[:, None], m2[:, None]

    # Monic quartic (z-z1)^2 (z-z2)^2 - [m1 (z-z2)^2 + m2 (z-z1)^2] / e.
    a1, a0 = -2.0 * z1c, z1c ** 2
    b1, b0 = -2.0 * z2c, z2c ** 2
    p3 = jnp.broadcast_to(a1 + b1, (n_geom, n_phi))
    p2 = a0 + b0 + a1 * b1 - (m1c + m2c) / e
    p1 = a1 * b0 + a0 * b1 - (m1c * b1 + m2c * a1) / e
    p0 = a0 * b0 - (m1c * b0 + m2c * a0) / e

    # Companion-matrix roots, shape [N_geom, n_phi, 4].
    comp = jnp.zeros((n_geom, n_phi, 4, 4), dtype=jnp.complex128)
    comp = comp.at[..., 0, :].set(-jnp.stack([p3, p2, p1, p0], axis=-1))
    comp = comp.at[..., 1, 0].set(1.0).at[..., 2, 1].set(1.0)
    comp = comp.at[..., 3, 2].set(1.0)
    z = jnp.linalg.eigvals(comp)

    # Caustic points and tangents.
    lens = (z1c[..., None], z2c[..., None], m1c[..., None], m2c[..., None])
    alpha, _, kappa_p, _ = _kappa_terms(z, *lens)
    zdot = -1j * e[..., None] / kappa_p
    zeta = z - jnp.conj(alpha)
    zeta_dot = zdot + jnp.conj(e)[..., None] * jnp.conj(zdot)

    # Pairwise matching to the next phase sample (24 permutations).
    z_next = jnp.roll(z, -1, axis=1)
    cost = jnp.sum(jnp.abs(z_next[..., _PERM4] - z[..., None, :]) ** 2,
                   axis=-1)
    nxt = jnp.asarray(_PERM4)[jnp.argmin(cost, axis=-1)]

    return zeta, zeta_dot, nxt


def _tangency_radii(zeta_c, zeta, zeta_dot, nxt):
    """
    Caustic-tangency radii around each source centre (traced port).

    JAX counterpart of :func:`bagle.kernels.fsbl.caustic_tangency_radii`.

    Parameters
    ----------
    zeta_c : jnp.ndarray, complex, shape (N_times,)
        Source centres.
    zeta, zeta_dot, nxt : jnp.ndarray, shape (N_geom, n_phi, 4)
        Output of :func:`_caustic_samples`; ``N_geom`` is 1 or ``N_times``.

    Returns
    -------
    r : jnp.ndarray, float, shape (N_times, n_phi * 4)
        Tangency radii, ``-inf`` where a phase interval has no sign change.
    """
    c = zeta_c[:, None, None]

    # Distance and its phase derivative (times distance) at every sample.
    h = jnp.real(jnp.conj(zeta - c) * zeta_dot)
    dist = jnp.abs(zeta - c)

    # Same quantities at the matched root of the next phase sample.
    nxt = jnp.broadcast_to(nxt, h.shape)
    h_next = jnp.take_along_axis(jnp.roll(h, -1, axis=1), nxt, axis=-1)
    d_next = jnp.take_along_axis(jnp.roll(dist, -1, axis=1), nxt, axis=-1)

    # Linear interpolation of the zero of h inside each flipped interval.
    flip = jnp.sign(h) * jnp.sign(h_next) < 0
    f = h / jnp.where(flip, h - h_next, 1.0)
    r = jnp.where(flip, dist + f * (d_next - dist), -jnp.inf)

    return r.reshape(zeta_c.shape[0], -1)


def _ld_break_nodes(r_tan, rho, n_ld, n_brk):
    """
    Radial limb-darkening nodes split at caustic-tangency radii (traced).

    JAX counterpart of :func:`bagle.kernels.fsbl.ld_break_nodes`.

    Parameters
    ----------
    r_tan : jnp.ndarray, float, shape (N_times, N_cand)
        Candidate tangency radii (``-inf`` = none).
    rho : jnp.ndarray, float, shape (N_times,)
        Source radii.
    n_ld, n_brk : int
        Nodes per interval and split points per epoch (static).

    Returns
    -------
    s, w : jnp.ndarray, float, shape (N_times, (n_brk + 1) * n_ld)
        Nodes in ``s = sqrt(1 - r^2/rho^2)`` and weights (sum to 1).
    """
    n_times = r_tan.shape[0]

    # The n_brk largest radii strictly inside the source.
    inside = (r_tan > 0) & (r_tan < rho[:, None])
    r_top, _ = jax.lax.top_k(jnp.where(inside, r_tan, -jnp.inf), n_brk)
    valid = jnp.isfinite(r_top)
    s_top = jnp.sqrt(jnp.clip(1.0 - (r_top / rho[:, None]) ** 2, 0.0, 1.0))

    # Interval edges in s; unfilled slots sit at 1 (zero-length).
    edges = jnp.concatenate([jnp.zeros((n_times, 1)),
                             jnp.where(valid, s_top, 1.0),
                             jnp.ones((n_times, 1))], axis=1)
    edges = jnp.sort(edges, axis=1)

    # Spend unused slots bisecting the longest interval (static loop).
    n_valid = jnp.sum(valid, axis=1)
    rows = jnp.arange(n_times)
    for j in range(n_brk):
        k = jnp.argmax(jnp.diff(edges, axis=1), axis=1)
        mid = 0.5 * (edges[rows, k] + edges[rows, k + 1])
        edges = edges.at[:, -1].set(jnp.where(n_valid <= j, mid, 1.0))
        edges = jnp.sort(edges, axis=1).at[:, -1].set(1.0)

    # Graded Gauss-Legendre nodes on each interval.
    x, w = np.polynomial.legendre.leggauss(int(n_ld))
    tau = 0.5 * (x + 1.0)
    w_tau = 0.5 * w
    g = 3.0 * tau ** 2 - 2.0 * tau ** 3
    dg = 6.0 * tau * (1.0 - tau)
    a, b = edges[:, :-1, None], edges[:, 1:, None]
    s = a + (b - a) * g
    ws = (b - a) * dg * w_tau

    return s.reshape(n_times, -1), ws.reshape(n_times, -1)


def ld_radius_nodes(zeta_c, rho, z1, z2, m1, m2, n_ld=_N_LD, n_brk=_N_BRK,
                    n_phi=_N_PHI):
    """
    Caustic-aware radial limb-darkening nodes for a binary lens (traced).

    Parameters
    ----------
    zeta_c : jnp.ndarray, complex, shape (N_times,)
        Source centres.
    rho : float or jnp.ndarray, float, shape () or (N_times,)
        Source radii.
    z1, z2 : complex or jnp.ndarray, shape () or (N_times,)
        Lens positions; scalars (static lens) compute the caustic once.
    m1, m2 : float or jnp.ndarray, shape () or (N_times,)
        Lens mass fractions.
    n_ld, n_brk, n_phi : int, optional
        Nodes per interval, split points per epoch and critical-curve
        phase samples (static).

    Returns
    -------
    s, w : jnp.ndarray, float, shape (N_times, (n_brk + 1) * n_ld)
        Nodes in ``s`` and weights, held constant under differentiation.

    Notes
    -----
    The integrand is continuous at each split, so moving a split point
    changes the integral only at second order; the nodes are therefore
    built under ``stop_gradient``.
    """
    sg = jax.lax.stop_gradient
    geom = [jnp.atleast_1d(sg(jnp.asarray(a))) for a in (z1, z2, m1, m2)]
    z1g = geom[0].astype(jnp.complex128)
    z2g = geom[1].astype(jnp.complex128)
    m1g = geom[2].astype(jnp.float64)
    m2g = geom[3].astype(jnp.float64)
    n_geom = max(a.shape[0] for a in geom)
    bc = lambda a: jnp.broadcast_to(a, (n_geom,))

    # One caustic for a static lens, else one per epoch.
    caus = _caustic_samples(bc(z1g), bc(z2g), bc(m1g), bc(m2g), int(n_phi))
    zeta_c = jnp.atleast_1d(sg(jnp.asarray(zeta_c)))
    r_tan = _tangency_radii(zeta_c, *caus)

    # Source radius per epoch.
    rho = jnp.broadcast_to(sg(jnp.asarray(rho, dtype=jnp.float64)),
                           zeta_c.shape)
    s, w = _ld_break_nodes(r_tan, rho, int(n_ld), int(n_brk))

    return sg(s), sg(w)


def _point_source_mag_moment(w, z1, z2, m1, m2, root_tol=_ROOT_TOL,
                             z_init=None):
    """
    Point-source magnification and light-weighted moment of source points.

    Parameters
    ----------
    w : jnp.ndarray, complex, shape (N,)
        Source positions.
    z1, z2 : complex
        Lens positions (scalars).
    m1, m2 : float
        Lens mass fractions (scalars).
    root_tol : float, optional
        Image tolerance (see :func:`_binary_images`).
    z_init : jnp.ndarray, complex, shape (N, 5), optional
        Roots at nearby source points for an Aberth warm start (avoids one
        companion-matrix eigensolve per point).

    Returns
    -------
    A : jnp.ndarray, float, shape (N,)
        Total point-source magnification ``sum_k 1 / |J_k|``.
    F : jnp.ndarray, complex, shape (N,)
        Light-weighted moment ``sum_k z_k / |J_k|`` (centroid times A).
    n_img : jnp.ndarray, int, shape (N,)
        Number of physical images (3 or 5).
    roots : jnp.ndarray, complex, shape (N, 5)
        All quintic roots (for warm-starting nearby points).
    """
    # Physical images (differentiable through the implicit-function step).
    z, good, _parity, roots = _binary_images(w, z1, z2, m1, m2,
                                             root_tol=root_tol, z_init=z_init)
    _, _, _, jac = _kappa_terms(z, z1, z2, m1, m2)

    # Per-image magnification 1 / |J| for physical images only.
    abs_jac = jnp.where(good, jnp.abs(jac), 1.0)
    amp = jnp.where(good, 1.0 / abs_jac, 0.0)

    return (jnp.sum(amp, axis=1), jnp.sum(amp * z, axis=1),
            jnp.sum(good, axis=1), roots)


def _hexadecapole_one(zeta_c, rho, z1, z2, m1, m2, gamma):
    """
    Hexadecapole magnification and centroid of one epoch (Gould 2008).

    Ring averages of the point-source map at radii rho and rho/2 give the
    second- and fourth-order coefficients of its disk average; linear limb
    darkening enters only through the factors (1 - Gamma/5) and
    (1 - 11 Gamma/35). The same stencil applied to the light-weighted moment
    F = sum_k A_k z_k gives the centroid.

    Parameters
    ----------
    zeta_c : complex
        Source centre.
    rho : float
        Source radius.
    z1, z2 : complex
        Lens positions.
    m1, m2 : float
        Lens mass fractions.
    gamma : float
        Linear limb-darkening coefficient (0 for a uniform source).

    Returns
    -------
    mag : float
        Hexadecapole magnification.
    cen : complex
        Hexadecapole centroid.
    err_mag : float
        Relative size of the fourth-order magnification term (an
        estimate of the error of the expansion).
    err_cen : float
        Size of the fourth-order centroid term (Einstein radii).
    """
    # 13 stencil points: centre, 4 at rho/2 (+), 4 at rho (+), 4 at rho (x).
    quarter = jnp.exp(0.5j * jnp.pi * jnp.arange(4))
    diag = jnp.exp(0.25j * jnp.pi) * quarter
    w = jnp.concatenate([jnp.array([zeta_c]), zeta_c + 0.5 * rho * quarter,
                         zeta_c + rho * quarter, zeta_c + rho * diag])
    # Centre from the companion matrix; the other 12 points warm-start from
    # the centre's roots (they are within rho of it).
    A0, F0, n0, roots0 = _point_source_mag_moment(w[:1], z1, z2, m1, m2)
    A1, F1, n1, _roots = _point_source_mag_moment(
        w[1:], z1, z2, m1, m2, z_init=jnp.broadcast_to(roots0, (12, _N_IMG)))
    A = jnp.concatenate([A0, A1])
    F = jnp.concatenate([F0, F1])
    n_img = jnp.concatenate([n0, n1])

    def coeffs(f):
        # Ring averages minus the centre value, then the even-order terms.
        f0 = f[0]
        half = jnp.mean(f[1:5]) - f0
        plus = jnp.mean(f[5:9]) - f0
        cross = jnp.mean(f[9:13]) - f0
        c2 = (16.0 * half - plus) / 3.0
        c4 = 0.5 * (plus + cross) - c2
        return f0, c2, c4

    a0, a2, a4 = coeffs(A)
    f0, f2, f4 = coeffs(F)

    # Disk averages with linear limb darkening.
    ld2 = 1.0 - gamma / 5.0
    ld4 = 1.0 - 11.0 * gamma / 35.0
    term4_a = a4 * ld4 / 3.0
    term4_f = f4 * ld4 / 3.0
    mag = a0 + 0.5 * a2 * ld2 + term4_a
    mom = f0 + 0.5 * f2 * ld2 + term4_f
    cen = mom / mag

    # Error proxies: the fourth-order terms (conservative).
    err_mag = jnp.abs(term4_a) / jnp.abs(mag)
    err_cen = jnp.abs(term4_f - cen * term4_a) / jnp.abs(mag)

    # A change in the image count across the stencil means the disk overlaps
    # a caustic, where the expansion does not hold: flag as infinitely bad.
    crosses = jnp.any(n_img != n_img[0])
    err_mag = jnp.where(crosses, jnp.inf, err_mag)
    err_cen = jnp.where(crosses, jnp.inf, err_cen)

    return mag, cen, err_mag, err_cen


def fsbl_hexadecapole(zeta_c, rho, z1, z2, m1, m2, gamma=None, r_safe=3.0,
                      n_phi=_N_PHI):
    """
    Hexadecapole FSBL magnification, centroid and error proxies (traced).

    Tier 1 of the tiered FSBL kernel (``docs/dev/finite_source_kernels.md``,
    section 5.4): 13 point-source solves per epoch, exactly differentiable,
    accurate wherever the point-source map is smooth across the source.

    Parameters
    ----------
    zeta_c : jnp.ndarray, complex, shape (N_times,)
        Source centres (centre-of-mass frame).
    rho : float or jnp.ndarray, shape (N_times,)
        Source radius.
    z1, z2 : complex or jnp.ndarray, shape (N_times,)
        Lens positions.
    m1, m2 : float or jnp.ndarray, shape (N_times,)
        Lens mass fractions.
    gamma : float or None, optional
        Linear limb-darkening coefficient; None for a uniform source.
    r_safe : float, optional
        Epochs whose source centre is closer than ``r_safe * rho`` to a
        caustic get infinite error proxies (the expansion needs the
        point-source map to be smooth across the source).
    n_phi : int, optional
        Critical-curve phase samples for the caustic distance (static).

    Returns
    -------
    mag : jnp.ndarray, shape (N_times,)
        Magnification.
    centroid : jnp.ndarray, shape (N_times, 2)
        Unresolved centroid ``[E, N]`` (Einstein radii).
    err_mag : jnp.ndarray, shape (N_times,)
        Relative magnification error proxy.
    err_cen : jnp.ndarray, shape (N_times,)
        Centroid error proxy (Einstein radii).
    """
    n_times = zeta_c.shape[0]

    # A static lens (scalar inputs) needs only one caustic.
    static = all(jnp.ndim(a) == 0 for a in (z1, z2, m1, m2))
    lens_caustic = tuple(jnp.atleast_1d(jnp.asarray(a)) for a in (z1, z2, m1, m2))

    # One value per epoch for every input (vmap over epochs).
    def per_epoch(a, dtype):
        return jnp.broadcast_to(jnp.asarray(a, dtype=dtype), (n_times,))

    rho = per_epoch(rho, jnp.float64)
    z1, z2 = per_epoch(z1, jnp.complex128), per_epoch(z2, jnp.complex128)
    m1, m2 = per_epoch(m1, jnp.float64), per_epoch(m2, jnp.float64)
    gamma = per_epoch(0.0 if gamma is None else gamma, jnp.float64)
    if not static:
        lens_caustic = (z1, z2, m1, m2)

    mag, cen, err_mag, err_cen = jax.vmap(_hexadecapole_one)(
        zeta_c, rho, z1, z2, m1, m2, gamma)

    # Distance from each source centre to the sampled caustic (no gradient;
    # it only selects the tier). Shape of zeta_cau: [N_times, n_phi, 4].
    # (One geometry for a static lens, else one per epoch.)
    zeta_cau, _zdot, _nxt = _caustic_samples(
        lens_caustic[0].astype(jnp.complex128), lens_caustic[1].astype(jnp.complex128),
        lens_caustic[2].astype(jnp.float64), lens_caustic[3].astype(jnp.float64), n_phi)
    dist = jnp.min(jnp.abs(zeta_cau - zeta_c[:, None, None]), axis=(1, 2))
    near = jax.lax.stop_gradient(dist < r_safe * rho)
    err_mag = jnp.where(near, jnp.inf, err_mag)
    err_cen = jnp.where(near, jnp.inf, err_cen)

    return mag, jnp.stack([cen.real, cen.imag], axis=1), err_mag, err_cen


@partial(jax.jit, static_argnames=("n_init", "n_pass", "n_add", "n_ld",
                                   "n_brk", "n_phi", "batch_size"))
def fsbl_magnification_centroid(zeta_c, rho, z1, z2, m1, m2, gamma=None,
                                n_ld=_N_LD, n_init=_N_INIT, n_pass=_N_PASS,
                                n_add=_N_ADD, root_tol=_ROOT_TOL,
                                batch_size=1024, n_brk=_N_BRK, n_phi=_N_PHI):
    """
    FSBL magnification and unresolved image centroid (traced).

    JAX counterpart of :func:`bagle.kernels.fsbl.adaptive_limb_images_amps`
    (``gamma=None``) and :func:`bagle.kernels.fsbl.ld_images_amps`.

    Parameters
    ----------
    zeta_c : array_like, complex, shape (N_times,)
        Source centres relative to the binary centre of mass (Einstein
        radii).
    rho : float or array_like, shape (N_times,)
        Source radius (Einstein radii).
    z1, z2 : complex or array_like, shape (N_times,)
        Lens positions (centre-of-mass frame); per-epoch values allow
        orbital motion.
    m1, m2 : float or array_like, shape (N_times,)
        Lens mass fractions.
    gamma : float, array_like or None, optional
        Linear limb-darkening coefficient (Gamma convention). ``None`` is a
        uniform source; otherwise ``(n_brk + 1) n_ld + 1`` nested uniform
        disks per epoch are combined as in
        :func:`bagle.kernels.fspl.ld_images_amps`, with radial nodes split
        at the caustic-tangency radii (:func:`ld_radius_nodes`).
    n_ld : int, optional
        Gauss-Legendre nodes per radial interval (JIT static).
    n_init, n_pass, n_add : int, optional
        Limb schedule per disk (see :func:`fsbl_disk_moments`).
    root_tol : float, optional
        Lens-equation tolerance for physical images.
    batch_size : int, optional
        Disks per ``lax.map`` step (JIT static).
    n_brk, n_phi : int, optional
        Caustic-tangency split points per epoch and critical-curve phase
        samples (JIT static). Scalar lens inputs compute one caustic;
        per-epoch inputs compute one per epoch.

    Returns
    -------
    mag : jnp.ndarray, float, shape (N_times,)
        Total finite-source magnification.
    centroid : jnp.ndarray, float, shape (N_times, 2)
        Brightness-weighted unresolved image centroid ``[E, N]`` relative to
        the centre of mass (Einstein radii).
    """
    zeta_c = jnp.atleast_1d(jnp.asarray(zeta_c, dtype=jnp.complex128))
    n_times = zeta_c.shape[0]
    rho = jnp.broadcast_to(jnp.asarray(rho, dtype=jnp.float64), (n_times,))

    # Lens inputs as given (scalar = static caustic), then one per epoch.
    lens_in = (z1, z2, m1, m2)
    geom = [jnp.atleast_1d(jnp.asarray(a)) for a in lens_in]
    n_geom = max(a.shape[0] for a in geom)
    bc = lambda a, dt: jnp.broadcast_to(jnp.asarray(a, dtype=dt), (n_times,))
    z1, z2 = bc(z1, jnp.complex128), bc(z2, jnp.complex128)
    m1, m2 = bc(m1, jnp.float64), bc(m2, jnp.float64)

    # One caustic polyline per lens geometry (one for a static lens), used
    # to seed the limb at caustic crossings.
    bg = lambda a, dt: jnp.broadcast_to(a.astype(dt), (n_geom,))
    polyline = _caustic_polyline(
        bg(geom[0], jnp.complex128), bg(geom[1], jnp.complex128),
        bg(geom[2], jnp.float64), bg(geom[3], jnp.float64), int(n_phi))
    epoch_geom = (jnp.zeros(n_times, dtype=jnp.int32) if n_geom == 1
                  else jnp.arange(n_times, dtype=jnp.int32))
    kw = dict(n_init=n_init, n_pass=n_pass, n_add=n_add, root_tol=root_tol,
              batch_size=batch_size)

    # Uniform source: one disk per epoch.
    if gamma is None:
        mom = fsbl_disk_moments(zeta_c, rho, z1, z2, m1, m2,
                                caustic=(polyline, epoch_geom), **kw)
        mag = mom[:, 0] / (jnp.pi * rho ** 2)
        return mag, mom[:, 1:] / mom[:, :1]

    # Disk radii and brightness weights per epoch (full disk first).
    gamma = bc(gamma, jnp.float64)[:, None]
    s, w_s = ld_radius_nodes(zeta_c, rho, *lens_in, n_ld=n_ld, n_brk=n_brk,
                             n_phi=n_phi)
    radii = jnp.concatenate([rho[:, None],
                             rho[:, None] * jnp.sqrt(1.0 - s ** 2)], axis=1)
    weights = jnp.concatenate([1.0 - gamma, 1.5 * gamma * w_s], axis=1)
    n_disk = radii.shape[1]

    # All (epoch, radius) disks in one call, epoch-major.
    rep = lambda a: jnp.repeat(a, n_disk)
    mom = fsbl_disk_moments(rep(zeta_c), radii.reshape(-1), rep(z1), rep(z2),
                            rep(m1), rep(m2),
                            caustic=(polyline, rep(epoch_geom)), **kw)
    mom = mom.reshape(n_times, n_disk, 3)

    # Brightness-weighted sums of the signed areas and moments.
    mom_ld = jnp.sum(weights[:, :, None] * mom, axis=1)
    mag = mom_ld[:, 0] / (jnp.pi * rho ** 2)

    return mag, mom_ld[:, 1:] / mom_ld[:, :1]


@partial(jax.jit, static_argnames=("k_contour", "n_init", "n_pass", "n_add",
                                   "n_ld", "n_brk", "n_phi", "batch_size"))
def fsbl_tiered_magnification_centroid(zeta_c, rho, z1, z2, m1, m2, k_contour,
                                       gamma=None, tol_mag=TIER_TOL_MAG,
                                       tol_cen=TIER_TOL_CEN,
                                       r_safe=3.0, n_ld=_N_LD, n_init=_N_INIT,
                                       n_pass=_N_PASS, n_add=_N_ADD,
                                       root_tol=_ROOT_TOL, batch_size=1024,
                                       n_brk=_N_BRK, n_phi=_N_PHI):
    """
    Tiered FSBL magnification and centroid with static shapes (traced).

    Tier 1 (every epoch): the hexadecapole expansion of
    :func:`fsbl_hexadecapole`, 13 point-source solves per epoch. Tier 2: the
    contour integral of :func:`fsbl_magnification_centroid` for the
    ``k_contour`` epochs whose tier-1 error proxies are worst (selected
    without gradient with ``jax.lax.top_k``), scattered back into the
    result. ``docs/dev/finite_source_kernels.md``, section 5.4.

    Parameters
    ----------
    zeta_c : jnp.ndarray, complex, shape (N_times,)
        Source centres (centre-of-mass frame).
    rho : float or jnp.ndarray, shape (N_times,)
        Source radius.
    z1, z2 : complex or jnp.ndarray, shape (N_times,)
        Lens positions.
    m1, m2 : float or jnp.ndarray, shape (N_times,)
        Lens mass fractions.
    k_contour : int
        Number of epochs integrated with the contour tier (static). Use at
        least the number of epochs expected near caustics; ``overflow``
        reports how many more would have been needed.
    gamma : float or None, optional
        Linear limb-darkening coefficient; None for a uniform source.
    tol_mag : float, optional
        Accept tier 1 when its relative magnification error proxy is below
        this.
    tol_cen : float, optional
        ... and its centroid error proxy is below this (Einstein radii).
    r_safe : float, optional
        Epochs within ``r_safe * rho`` of a caustic always need tier 2.
    n_ld, n_init, n_pass, n_add, root_tol, batch_size, n_brk, n_phi :
        Passed to :func:`fsbl_magnification_centroid` (tier 2).

    Returns
    -------
    mag : jnp.ndarray, shape (N_times,)
        Magnification.
    centroid : jnp.ndarray, shape (N_times, 2)
        Unresolved centroid ``[E, N]`` (Einstein radii).
    overflow : jnp.ndarray, int
        Epochs that failed the tier-1 test but did not fit in the
        ``k_contour`` contour slots (0 when ``k_contour`` was enough).
    """
    zeta_c = jnp.atleast_1d(jnp.asarray(zeta_c, dtype=jnp.complex128))
    n_times = zeta_c.shape[0]

    # One value per epoch for every lens input.
    def per_epoch(a, dtype):
        return jnp.broadcast_to(jnp.asarray(a, dtype=dtype), (n_times,))

    # Tier 1 for every epoch (scalar lens inputs keep a single caustic).
    mag, cen, err_mag, err_cen = fsbl_hexadecapole(
        zeta_c, rho, z1, z2, m1, m2, gamma=gamma, r_safe=r_safe, n_phi=n_phi)

    rho = per_epoch(rho, jnp.float64)
    z1, z2 = per_epoch(z1, jnp.complex128), per_epoch(z2, jnp.complex128)
    m1, m2 = per_epoch(m1, jnp.float64), per_epoch(m2, jnp.float64)

    # Score > 1 means tier 1 is not accurate enough (no gradient).
    score = jax.lax.stop_gradient(jnp.maximum(err_mag / tol_mag,
                                              err_cen / tol_cen))
    k = min(int(k_contour), n_times)
    if k == 0:
        return mag, cen, jnp.sum(score > 1.0)

    # Tier 2 for the k worst epochs, scattered back.
    _top, idx = jax.lax.top_k(score, k)
    gamma_k = None if gamma is None else per_epoch(gamma, jnp.float64)[idx]
    mag_k, cen_k = fsbl_magnification_centroid(
        zeta_c[idx], rho[idx], z1[idx], z2[idx], m1[idx], m2[idx],
        gamma=gamma_k, n_ld=n_ld, n_init=n_init, n_pass=n_pass, n_add=n_add,
        root_tol=root_tol, batch_size=batch_size, n_brk=n_brk, n_phi=n_phi)
    mag = mag.at[idx].set(mag_k)
    cen = cen.at[idx].set(cen_k)

    # Epochs that needed tier 2 but did not get a slot.
    overflow = jnp.maximum(jnp.sum(score > 1.0) - k, 0)

    return mag, cen, overflow


def fsbl_mag_centroid(zeta_c, rho, z1, z2, m1, m2, gamma=None,
                      root_tol=_ROOT_TOL, n_outline=None, k_contour=None):
    """
    FSBL magnification and centroid for the traced likelihoods.

    Single entry point used by :mod:`bagle.kernels.fsbl_jax` and the binary-source
    and orbiting-lens modules. With ``k_contour=None`` every epoch gets the
    contour integral (:func:`fsbl_magnification_centroid`); with an integer
    the tiered kernel (:func:`fsbl_tiered_magnification_centroid`) sends only
    the ``k_contour`` epochs with the worst hexadecapole error estimates to
    the contour integral. The model fitter chooses ``k_contour``
    (``docs/dev/finite_source_kernels.md``, section 5.4).

    Parameters
    ----------
    zeta_c : jnp.ndarray, complex, shape (N_times,)
        Source centres (centre-of-mass frame).
    rho : float or jnp.ndarray
        Source radius.
    z1, z2 : complex or jnp.ndarray, shape (N_times,)
        Lens positions.
    m1, m2 : float or jnp.ndarray
        Lens mass fractions.
    gamma : float or None, optional
        Linear limb-darkening coefficient; None for a uniform source.
    root_tol : float, optional
        Lens-equation tolerance for physical images.
    n_outline : int or None, optional
        Initial uniform limb samples per disk (static); None keeps the
        kernel default.
    k_contour : int or None, optional
        Contour-tier epochs (static); None integrates every epoch.

    Returns
    -------
    mag : jnp.ndarray, shape (N_times,)
        Magnification.
    centroid : jnp.ndarray, shape (N_times, 2)
        Unresolved centroid ``[E, N]`` (Einstein radii).
    """
    # Limb schedule: the kernel default unless the model sets n_outline.
    kw = {} if n_outline is None else {'n_init': int(n_outline)}

    # Every epoch through the contour integral.
    if k_contour is None:
        return fsbl_magnification_centroid(zeta_c, rho, z1, z2, m1, m2,
                                           gamma=gamma, root_tol=root_tol, **kw)

    # Tier 1 everywhere, contour integral for the k_contour worst epochs.
    mag, cen, _overflow = fsbl_tiered_magnification_centroid(
        zeta_c, rho, z1, z2, m1, m2, int(k_contour), gamma=gamma,
        root_tol=root_tol, **kw)

    return mag, cen


# ---------------------------------------------------------------------------
# Photometry, astrometry and log-likelihoods (static and orbiting lenses)
# ---------------------------------------------------------------------------
def fsbl_log_likely_photometry(t, t0, tE, u0, thetaE_hat, z1, z2, m1, m2,
                               rho, n_outline, mag_src, b_sff, mag_obs,
                               mag_err, parallax_vectors=None, piE_E=0.0,
                               piE_N=0.0, gp_params=None, fixed_jitter=True,
                               root_tol=1e-10, gamma=None, k_contour=None):
    """
    Traced photometric log-likelihood with contour FSBL magnification.

    Uses :func:`bagle.kernels.fsbl_jax.fsbl_magnification_centroid`, the
    traced port of the host :mod:`bagle.kernels.fsbl` integrator (refined
    limb, image creation and annihilation chords, nested disks for limb
    darkening). ``rho`` and ``gamma`` may be traced.

    Parameters
    ----------
    t : array_like, float, shape = (N_times,)
        Observation times (MJD).
    t0 : float, shape = ()
        Time of closest approach.
    tE : float, shape = ()
        Einstein crossing time.
    u0 : array_like, float, shape = (2,)
        Closest-approach vector (East, North) in Einstein radii.
    thetaE_hat : array_like, float, shape = (2,)
        Unit lens proper-motion direction (East, North).
    z1, z2 : complex or array_like, shape = () or (N_times,)
        Lens positions in Einstein radii (COM frame).
    m1, m2 : float, shape = ()
        Mass fractions (sum to 1).
    rho : float, shape = ()
        Source radius in Einstein radii.
    n_outline : int or None
        Initial uniform limb samples per disk (static); ``None`` uses the
        kernel default. Refinement then adds a fixed number of samples
        (see :func:`bagle.kernels.fsbl_jax.fsbl_disk_moments`).
    mag_src : float or array_like, shape = () or (N_times,)
        Source magnitude (unlensed).
    b_sff : float or array_like, shape = () or (N_times,)
        Source flux fraction.
    mag_obs : array_like, float, shape = (N_times,)
        Observed magnitudes.
    mag_err : array_like, float, shape = (N_times,)
        Magnitude uncertainties.
    parallax_vectors : array_like, float, shape = (N_times, 2), optional
        Precomputed parallax vectors (East, North); ``None`` skips parallax.
    piE_E, piE_N : float, optional, shape = ()
        Parallax components when ``parallax_vectors`` is used.
    gp_params : optional
        GP hyperparameters; ``None`` uses a plain Gaussian likelihood.
    fixed_jitter : bool, optional
        Passed to the GP path when ``gp_params`` is not ``None``.
    root_tol : float, optional, shape = ()
        Root mask tolerance for the Witt solver.
    gamma : float or None, optional
        Linear limb-darkening coefficient (Gamma convention) for this
        filter; ``None`` is a uniform source.
    k_contour : int or None, optional
        Epochs integrated with the contour tier (static); ``None`` uses the
        contour integral for every epoch. See
        :func:`bagle.kernels.fsbl_jax.fsbl_mag_centroid`.

    Returns
    -------
    lnL : float, shape = ()
        Summed Gaussian photometric log-likelihood.
    """
    # Complex source track in Einstein radii (East + i North).
    # Shape of w0: (N_times,).
    w0 = psbl_source_position(
        t, t0, tE, u0, thetaE_hat,
        parallax_vectors=parallax_vectors, piE_E=piE_E, piE_N=piE_N,
    )

    # FSBL magnification (limb-darkened when gamma is given; tiered when
    # k_contour is set).
    amp, _ = fsbl_mag_centroid(
        w0, rho, z1, z2, m1, m2, gamma=gamma, root_tol=root_tol,
        n_outline=n_outline, k_contour=k_contour,
    )

    # Blended model magnitudes.
    mag_model = pspl_photometry_from_amp(amp, mag_src, b_sff)

    # Plain Gaussian or GP residual likelihood.
    if gp_params is None:
        return gaussian_log_likelihood_sum(mag_model, mag_obs, mag_err)

    from bagle.kernels.gp import gp_log_likely_photometry

    return gp_log_likely_photometry(
        t, mag_obs, mag_err, mag_model, gp_params, fixed_jitter=fixed_jitter
    )


def fsbl_sky_images(xS, xL1, xL2, thetaE_amp, m1, m2, rho, gamma=None,
                    n_outline=None, root_tol=1e-10, static_lens=False,
                    k_contour=None):
    """
    FSBL magnification and sky centroid of the lensed source from sky tracks.

    The lens frame is rebuilt at each epoch from the two lens positions, so
    the same call serves static and orbiting binaries.

    Parameters
    ----------
    xS : array_like, float, shape = (N_times, 2)
        Unlensed source-centre sky positions (East, North; arcsec).
    xL1, xL2 : array_like, float, shape = (N_times, 2)
        Primary and secondary lens sky positions (arcsec).
    thetaE_amp : float, shape = ()
        Einstein radius of the total lens mass (mas).
    m1, m2 : float, shape = ()
        Lens mass fractions (sum to 1).
    rho : float, shape = ()
        Source radius in Einstein radii.
    gamma : float or None, optional
        Linear limb-darkening coefficient (Gamma convention); ``None`` is a
        uniform source.
    n_outline : int or None, optional
        Initial uniform limb samples per disk (static); ``None`` uses the
        kernel default.
    root_tol : float, optional
        Lens-equation tolerance for physical images.
    static_lens : bool, optional
        The lens offsets from their midpoint are the same at every epoch,
        so the limb-darkening caustic is computed once (static Python flag).
    k_contour : int or None, optional
        Contour-tier epochs (static); ``None`` integrates every epoch.

    Returns
    -------
    amp : jnp.ndarray, float, shape = (N_times,)
        Total finite-source magnification.
    x_img : jnp.ndarray, float, shape = (N_times, 2)
        Brightness-weighted sky centroid of the lensed source (arcsec).
    """
    thetaE_as = thetaE_amp * 1e-3

    # Per-epoch lens frame: geometric centre of the two lenses.
    origin = 0.5 * (xL1 + xL2)

    # Positions relative to the frame, in Einstein radii, as complex numbers.
    to_c = lambda x: (x[:, 0] + 1j * x[:, 1]) / thetaE_as
    zeta = to_c(xS - origin)
    z1 = to_c(xL1 - origin)
    z2 = to_c(xL2 - origin)
    if static_lens:
        z1, z2 = z1[0], z2[0]

    # Traced FSBL integral (limb-darkened when gamma is given; tiered when
    # k_contour is set).
    amp, cent = fsbl_mag_centroid(
        zeta, rho, z1, z2, m1, m2, gamma=gamma, root_tol=root_tol,
        n_outline=n_outline, k_contour=k_contour,
    )

    # Back to sky coordinates (arcsec).
    x_img = origin + cent * thetaE_as

    return amp, x_img


def resolved_lens_fluxes_jax(flux_src, b_sff, dmag_Lp_Ls):
    """
    Split the clipped non-source flux between the two lenses (traced).

    Parameters
    ----------
    flux_src : float, shape = ()
        Total unlensed source flux.
    b_sff : float, shape = ()
        Source flux fraction.
    dmag_Lp_Ls : float, shape = ()
        Primary-minus-secondary lens magnitude difference.

    Returns
    -------
    fL1, fL2 : jnp.ndarray, float, shape = ()
        Primary and secondary lens fluxes.

    Notes
    -----
    Matches ``resolved_lens_fluxes_for_astrometry`` in
    :mod:`bagle.model_jax`: the non-source flux is clipped at zero
    (``b_sff > 1`` is a dark lens) before it is split between the lenses.
    """
    # Clipped non-source flux.
    flux_non = flux_src * (1.0 - b_sff) / jnp.maximum(b_sff, 1e-12)
    flux_non = jnp.maximum(flux_non, 0.0)

    # Split by the lens flux ratio fL1 / fL2.
    fr = jnp.nan_to_num(10.0 ** (dmag_Lp_Ls / -2.5), nan=0.0)
    fL1 = flux_non * fr / (1.0 + fr)
    fL2 = flux_non / (1.0 + fr)

    return fL1, fL2


def fsbl_blended_centroid(amp, x_img, xL1, xL2, mag_src, b_sff,
                          dmag_Lp_Ls=20.0):
    """
    Unresolved source + lens centroid with luminous lenses.

    Parameters
    ----------
    amp : array_like, float, shape = (N_times,)
        Total source magnification.
    x_img : array_like, float, shape = (N_times, 2)
        Sky centroid of the lensed source (arcsec).
    xL1, xL2 : array_like, float, shape = (N_times, 2)
        Primary and secondary lens sky positions (arcsec).
    mag_src : float, shape = ()
        Unlensed source magnitude.
    b_sff : float, shape = ()
        Source flux fraction.
    dmag_Lp_Ls : float, optional
        Primary-minus-secondary lens magnitude difference.

    Returns
    -------
    pos : jnp.ndarray, float, shape = (N_times, 2)
        East / North centroid (arcsec).

    Notes
    -----
    Lens fluxes follow :func:`resolved_lens_fluxes_jax`.
    """
    # Source flux and the clipped non-source flux on the lenses.
    fS = mag2flux_jax(mag_src)
    fL1, fL2 = resolved_lens_fluxes_jax(fS, b_sff, dmag_Lp_Ls)

    # Flux-weighted centroid.
    f_img = (fS * amp)[:, None]
    numer = x_img * f_img + xL1 * fL1 + xL2 * fL2
    denom = f_img + fL1 + fL2

    return numer / denom


def fsbl_sky_tracks(t, t0, xS0, xL0, muS, muL, thetaE_amp, xL1_over_theta,
                    xL2_over_theta, parallax_vectors=None, piS=None,
                    piL=None):
    """
    Unlensed source and lens sky tracks for a binary lens.

    Parameters
    ----------
    t : array_like, float, shape = (N_times,)
        Observation times (MJD).
    t0 : float, shape = ()
        Reference time (MJD).
    xS0, xL0 : array_like, float, shape = (2,)
        Source and lens-origin sky positions at ``t0`` (arcsec).
    muS, muL : array_like, float, shape = (2,)
        Source and lens-origin proper motions (mas/yr).
    thetaE_amp : float, shape = ()
        Einstein radius (mas).
    xL1_over_theta, xL2_over_theta : array_like, float, shape = (2,) or
        (N_times, 2)
        Lens offsets from the lens origin in Einstein radii; per-epoch
        offsets describe orbital motion.
    parallax_vectors : array_like, float, shape = (N_times, 2), optional
        Parallax table; ``None`` skips parallax.
    piS, piL : float, optional
        Source and lens parallax (mas).

    Returns
    -------
    xS, xL1, xL2 : jnp.ndarray, float, shape = (N_times, 2)
        Source, primary and secondary sky positions (arcsec).
    """
    t = jnp.asarray(t, dtype=jnp.float64).reshape(-1)
    dt = ((t - t0) / _DAYS_PER_YEAR).reshape(-1, 1)

    # Linear source and lens-origin motion (arcsec).
    xS = xS0.reshape(1, 2) + dt * muS.reshape(1, 2) * 1e-3
    xL = xL0.reshape(1, 2) + dt * muL.reshape(1, 2) * 1e-3

    # Annual parallax on both tracks.
    if parallax_vectors is not None:
        pvec = jnp.asarray(parallax_vectors, dtype=jnp.float64)
        xS = xS + piS * pvec * 1e-3
        xL = xL + piL * pvec * 1e-3

    # Individual lenses (offsets broadcast over epochs when static).
    thetaE_as = thetaE_amp * 1e-3
    off1 = jnp.atleast_2d(jnp.asarray(xL1_over_theta, dtype=jnp.float64))
    off2 = jnp.atleast_2d(jnp.asarray(xL2_over_theta, dtype=jnp.float64))
    xL1 = xL + off1 * thetaE_as
    xL2 = xL + off2 * thetaE_as

    return xS, xL1, xL2


def fsbl_astrometry(t, t0, xS0, xL0, muS, muL, thetaE_amp, xL1_over_theta,
                    xL2_over_theta, m1, m2, rho, mag_src, b_sff,
                    dmag_Lp_Ls=20.0, parallax_vectors=None, piS=None,
                    piL=None, gamma=None, n_outline=None, root_tol=1e-10,
                    k_contour=None):
    """
    Traced FSBL unresolved centroid astrometry (arcsec).

    JAX counterpart of :meth:`bagle.model_jax.FSBL_PhotAstrom.get_astrometry`.

    Parameters
    ----------
    t : array_like, float, shape = (N_times,)
        Observation times (MJD).
    t0 : float, shape = ()
        Reference time (MJD).
    xS0, xL0 : array_like, float, shape = (2,)
        Source and lens-origin sky positions at ``t0`` (arcsec).
    muS, muL : array_like, float, shape = (2,)
        Proper motions (mas/yr).
    thetaE_amp : float, shape = ()
        Einstein radius (mas).
    xL1_over_theta, xL2_over_theta : array_like, float, shape = (2,) or
        (N_times, 2)
        Lens offsets from the origin in Einstein radii.
    m1, m2 : float, shape = ()
        Lens mass fractions.
    rho : float, shape = ()
        Source radius in Einstein radii.
    mag_src, b_sff : float, shape = ()
        Unlensed source magnitude and source flux fraction.
    dmag_Lp_Ls : float, optional
        Primary-minus-secondary lens magnitude difference.
    parallax_vectors : array_like, float, shape = (N_times, 2), optional
        Parallax table; ``None`` skips parallax.
    piS, piL : float, optional
        Source and lens parallax (mas).
    gamma : float or None, optional
        Linear limb-darkening coefficient; ``None`` is a uniform source.
    n_outline : int or None, optional
        Initial uniform limb samples per disk (static).
    root_tol : float, optional
        Lens-equation tolerance.
    k_contour : int or None, optional
        Contour-tier epochs (static); ``None`` integrates every epoch.

    Returns
    -------
    pos : jnp.ndarray, float, shape = (N_times, 2)
        East / North centroid (arcsec).
    """
    # Unlensed sky tracks.
    xS, xL1, xL2 = fsbl_sky_tracks(
        t, t0, xS0, xL0, muS, muL, thetaE_amp, xL1_over_theta,
        xL2_over_theta, parallax_vectors=parallax_vectors, piS=piS, piL=piL)

    # Lensed source centroid, then blending with the lenses.
    static = jnp.ndim(xL1_over_theta) == 1 and jnp.ndim(xL2_over_theta) == 1
    amp, x_img = fsbl_sky_images(xS, xL1, xL2, thetaE_amp, m1, m2, rho,
                                 gamma=gamma, n_outline=n_outline,
                                 root_tol=root_tol, static_lens=static,
                                 k_contour=k_contour)

    return fsbl_blended_centroid(amp, x_img, xL1, xL2, mag_src, b_sff,
                                 dmag_Lp_Ls=dmag_Lp_Ls)


def fsbl_log_likely_astrometry(t, t0, xS0, xL0, muS, muL, thetaE_amp,
                               xL1_over_theta, xL2_over_theta, m1, m2, rho,
                               mag_src, b_sff, x_obs, y_obs, x_err, y_err,
                               dmag_Lp_Ls=20.0, parallax_vectors=None,
                               piS=None, piL=None, gamma=None, n_outline=None,
                               root_tol=1e-10, k_contour=None, scan_angle=None):
    """
    Traced FSBL absolute-astrometry Gaussian log-likelihood.

    Parameters
    ----------
    t, t0, xS0, xL0, muS, muL, thetaE_amp : see :func:`fsbl_astrometry`
        Time grid and unlensed motion.
    xL1_over_theta, xL2_over_theta, m1, m2, rho : see :func:`fsbl_astrometry`
        Lens geometry and source radius.
    mag_src, b_sff : float, shape = ()
        Unlensed source magnitude and source flux fraction.
    x_obs, y_obs, x_err, y_err : array_like, float, shape = (N_times,)
        Observed East/North positions and uncertainties (arcsec).
    dmag_Lp_Ls, parallax_vectors, piS, piL : optional
        See :func:`fsbl_astrometry`.
    gamma, n_outline, root_tol, k_contour : optional
        See :func:`fsbl_astrometry`.
    scan_angle : array_like or None, optional
        Gaia scan angle per epoch (degrees) for along-scan-only data
        (``y_obs`` and ``y_err`` None); see
        :func:`bagle.kernels.jax_physics.astrometry_in_data_frame`.

    Returns
    -------
    lnL : float, shape = ()
        Summed Gaussian astrometric log-likelihood.
    """
    pos = fsbl_astrometry(
        t, t0, xS0, xL0, muS, muL, thetaE_amp, xL1_over_theta,
        xL2_over_theta, m1, m2, rho, mag_src, b_sff, dmag_Lp_Ls=dmag_Lp_Ls,
        parallax_vectors=parallax_vectors, piS=piS, piL=piL, gamma=gamma,
        n_outline=n_outline, root_tol=root_tol, k_contour=k_contour)

    return gaussian_astrometry_log_likelihood_sum(pos, x_obs, y_obs, x_err,
                                                  y_err, scan_angle=scan_angle)


def fsbl_photometry_tracks(t, t0, xS0, xL0, muS, muL, thetaE_amp,
                           xL1_over_theta, xL2_over_theta, m1, m2, rho,
                           mag_src, b_sff, parallax_vectors=None, piS=None,
                           piL=None, gamma=None, n_outline=None,
                           root_tol=1e-10, k_contour=None):
    """
    Traced FSBL photometry from sky tracks (static or orbiting lenses).

    Parameters
    ----------
    t, t0, xS0, xL0, muS, muL, thetaE_amp : see :func:`fsbl_astrometry`
        Time grid and unlensed motion.
    xL1_over_theta, xL2_over_theta : array_like, float, shape = (2,) or
        (N_times, 2)
        Lens offsets from the lens origin in Einstein radii.
    m1, m2, rho : float, shape = ()
        Lens mass fractions and source radius (Einstein radii).
    mag_src, b_sff : float, shape = ()
        Unlensed source magnitude and source flux fraction.
    parallax_vectors, piS, piL, gamma, n_outline, root_tol, k_contour : optional
        See :func:`fsbl_astrometry`.

    Returns
    -------
    mag : jnp.ndarray, float, shape = (N_times,)
        Blended model magnitudes.
    """
    # Unlensed sky tracks.
    xS, xL1, xL2 = fsbl_sky_tracks(
        t, t0, xS0, xL0, muS, muL, thetaE_amp, xL1_over_theta,
        xL2_over_theta, parallax_vectors=parallax_vectors, piS=piS, piL=piL)

    # Finite-source magnification in the per-epoch lens frame.
    static = jnp.ndim(xL1_over_theta) == 1 and jnp.ndim(xL2_over_theta) == 1
    amp, _ = fsbl_sky_images(xS, xL1, xL2, thetaE_amp, m1, m2, rho,
                             gamma=gamma, n_outline=n_outline,
                             root_tol=root_tol, static_lens=static,
                             k_contour=k_contour)

    return pspl_photometry_from_amp(amp, mag_src, b_sff)


def fsbl_log_likely_photometry_tracks(t, t0, xS0, xL0, muS, muL, thetaE_amp,
                                      xL1_over_theta, xL2_over_theta, m1, m2,
                                      rho, mag_src, b_sff, mag_obs, mag_err,
                                      parallax_vectors=None, piS=None,
                                      piL=None, gamma=None, n_outline=None,
                                      gp_params=None, fixed_jitter=True,
                                      root_tol=1e-10, k_contour=None):
    """
    Traced FSBL photometric log-likelihood from sky tracks.

    Parameters
    ----------
    t, t0, xS0, xL0, muS, muL, thetaE_amp : see :func:`fsbl_photometry_tracks`
        Time grid and unlensed motion.
    xL1_over_theta, xL2_over_theta, m1, m2, rho : see
        :func:`fsbl_photometry_tracks`
        Lens geometry and source radius.
    mag_src, b_sff : float, shape = ()
        Unlensed source magnitude and source flux fraction.
    mag_obs, mag_err : array_like, float, shape = (N_times,)
        Observed magnitudes and uncertainties.
    parallax_vectors, piS, piL, gamma, n_outline, root_tol, k_contour : optional
        See :func:`fsbl_photometry_tracks`.
    gp_params : dict or None, optional
        GP hyperparameters; ``None`` uses a plain Gaussian likelihood.
    fixed_jitter : bool, optional
        Passed to the GP path.

    Returns
    -------
    lnL : jnp.ndarray, float, shape = ()
        Summed photometric log-likelihood.
    """
    mag_model = fsbl_photometry_tracks(
        t, t0, xS0, xL0, muS, muL, thetaE_amp, xL1_over_theta,
        xL2_over_theta, m1, m2, rho, mag_src, b_sff,
        parallax_vectors=parallax_vectors, piS=piS, piL=piL, gamma=gamma,
        n_outline=n_outline, root_tol=root_tol, k_contour=k_contour)

    # Plain Gaussian or GP residual likelihood.
    if gp_params is None:
        return gaussian_log_likelihood_sum(mag_model, mag_obs, mag_err)

    from bagle.kernels.gp import gp_log_likely_photometry

    return gp_log_likely_photometry(t, mag_obs, mag_err, mag_model, gp_params,
                                    fixed_jitter=fixed_jitter)
