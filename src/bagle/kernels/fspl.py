"""
Point-lens finite-source (FSPL) images and magnifications.

Two methods live here.

1. :func:`green_limb_images_amps` (production). Source-plane limb integral
   with the non-smooth part removed in closed form (complete elliptic
   integrals by a fixed arithmetic-geometric mean) and the smooth remainder
   summed on fixed limb nodes. Gives the total magnification and centroid
   and the per-image values of the *branch split*: light outside (+) and
   inside (-) the Einstein ring, both non-negative. The JAX twin is
   :func:`bagle.kernels.fspl_jax.fspl_images_amps`. The derivation, accuracy and
   timing are in ``docs/dev/finite_source_kernels.md``.

2. :func:`adaptive_limb_images_amps`, :func:`uniform_limb_images_amps` and
   :func:`limb_images_amps` (reference). Image-plane contour integrals
   (Bozza et al. 2021, Eqs. 9-10 and 19-22) with parabolic corrections.
   They report per-image values as one value per image contour (the "hole"
   split: while the lens is inside the source, the minus entry is minus
   the ring's hole). Kept for tests and cross-checks only.

All positions are relative to the lens, in Einstein radii, as complex
numbers ``East + i North``.
"""
import numpy as np

# Floor on |zeta| (limb point on the lens) and |J| (image on the critical
# curve) so the lens map and its derivatives stay finite.
_EPS = 1e-15

# ---------------------------------------------------------------------------
# Constants of the production (limb-integral) kernel. The JAX twin in
# bagle.kernels.fspl_jax uses the same values.
# ---------------------------------------------------------------------------

# Limb nodes used when a model does not set n_outline.
DEFAULT_N_NODES = 50

# Largest elliptic modulus used. At k = 1 (lens exactly on the source limb)
# K(k) diverges logarithmically; the clamp keeps values and gradients finite
# at a relative value error of order 1e-11.
K_MAX = 1.0 - 1e-12

# Below this modulus (lens very close to the disk centre) J / d uses its
# Taylor series instead of dividing by k^2 -> 0.
K_SERIES = 1e-4

# Below this value of A - 1 (source far from the lens, u >~ 40) the minus
# image moment (N - M) / 2 loses precision to cancellation. There the minus
# image falls back to the point-source image of the disk centre, whose
# finite-source correction is O(rho^2 / u^2).
AM1_FLOOR = 1e-6

# Floor on |z|^2 for a limb node that lands exactly on the lens.
R2_FLOOR = 1e-30

# Linear limb darkening (docs/dev/finite_source_kernels.md, Phase 6): nodes
# per side of the limb-crossing kink for the expensive limb-sum remainder
# (2 * LD_N_REM disks per epoch), and graded nodes per side for the cheap
# closed-form (elliptic-integral) parts.
LD_N_REM = 4
LD_N_DENSE = 12


def point_lens_images(zeta):
    """
    Plus and minus images of source points for a point lens at the origin.

    Parameters
    ----------
    zeta : array_like, complex
        Source positions relative to the lens (Einstein radii).

    Returns
    -------
    z_plus, z_minus : ndarray, complex
        Image positions, same shape as ``zeta``.
    """
    zeta = np.asarray(zeta, dtype=complex)
    zeta = np.where(np.abs(zeta) < _EPS, _EPS + 0j, zeta)

    # Lens equation zeta = z - 1 / conj(z).
    z_plus = zeta * (1.0 + np.sqrt(1.0 + 4.0 / np.abs(zeta) ** 2)) / 2.0
    z_minus = -1.0 / np.conjugate(z_plus)

    return z_plus, z_minus


def point_lens_image_derivatives(z, dzeta, rho):
    """
    Image derivative and curvature wedge along a circular source limb.

    Differentiates the lens equation ``zeta = z - 1/conj(z)`` with respect to
    the limb angle and solves for ``z'``. The wedge ``x' ^ x''`` follows from
    Bozza et al. (2021) Eq. 14 with ``d^2 conj(zeta) / dz^2 = -2 / z^3``,
    which avoids computing ``z''``.

    Parameters
    ----------
    z : array_like, complex
        Image positions relative to the lens.
    dzeta : array_like, complex
        Limb derivative ``i rho e^{i theta}`` of the source point.
    rho : float
        Source radius (``zeta' ^ zeta'' = rho^2`` on a circle).

    Returns
    -------
    dz : ndarray, complex
        ``dz/dtheta``, same shape as ``z``.
    wedge : ndarray, float
        ``x' ^ x'' = Re(z') Im(z'') - Im(z') Re(z'')``.
    """
    zb = np.conjugate(z)

    # Products instead of complex ** (which goes through exp/log).
    inv_zb = 1.0 / zb
    abs2 = z.real * z.real + z.imag * z.imag

    # Jacobian determinant of the lens map at the image.
    jac = 1.0 - 1.0 / (abs2 * abs2)
    jac = np.where(np.abs(jac) < _EPS, _EPS, jac)

    # zeta' = z' + conj(z')/zb^2 and its conjugate, solved for z'.
    dz = (dzeta - np.conjugate(dzeta) * inv_zb * inv_zb) / jac

    # Eq. 14: x' ^ x'' = [rho^2 + Im(z'^2 zeta' d2)] / J with d2 = -2/z^3.
    wedge = (rho * rho + (dz * dz * dzeta * (-2.0 / (z * z * z))).imag) / jac

    return dz, wedge


def contour_area_moments(z, dz, wp, step, counts, parabolic=None):
    """
    Area and centroid moments of closed sampled contours (parabolic order).

    Parameters
    ----------
    z, dz : ndarray, complex, shape (N_times, N_pts)
        Contour samples and their first derivatives with respect to the limb
        angle. Slots at and beyond ``counts`` are padding.
    wp : ndarray, shape (N_times, N_pts)
        Curvature wedge ``x' ^ x''`` at each sample.
    step : ndarray, shape (N_times, N_pts)
        Limb-angle step from each sample to the next (closing segment
        included).
    counts : ndarray of int, shape (N_times,)
        Number of valid samples per epoch.
    parabolic : ndarray of bool, shape (N_times,), optional
        Epochs that get the parabolic corrections (default: all). Epochs set
        to False use the trapezoid sums only.

    Returns
    -------
    area, mom_x, mom_y : ndarray, shape (N_times,)
        ``oint x dy``, ``1/2 oint x^2 dy`` and ``-1/2 oint y^2 dx`` (positive
        area for counter-clockwise contours). The centroid is
        ``(mom_x, mom_y) / area`` for either traversal direction, and shifts
        exactly with a translation of the contour.

    Notes
    -----
    Trapezoid sums over each segment plus the parabolic corrections
    ``(1/24) [f_i + f_{i+1}] dtheta^3`` with ``f = x' ^ x''`` for the area
    (Bozza et al. 2021 Eq. 10) and ``f = x'^2 y'/2 + x (x' ^ x'')`` and
    ``-(y'^2 x'/2 - y (x' ^ x''))`` for the moments. The factor 1/2 on the
    ``x'^2 y'`` terms makes the moments converge at the same O(dtheta^4) rate
    as the area; with coefficient 1 (Eqs. 21-22 as implemented previously)
    they are only O(dtheta^2) and not rotation invariant.
    """
    n_times, n_pts = z.shape
    k = np.arange(n_pts)[None, :]
    rows = np.arange(n_times)
    last = counts - 1

    # Padding is masked; the last valid sample closes onto the first.
    valid = k < counts[:, None]

    def take_next(arr):
        out = np.roll(arr, -1, axis=1)
        out[rows, last] = arr[:, 0]
        return out

    # Real components of the samples and their first derivatives.
    x, y = z.real, z.imag
    xd, yd = dz.real, dz.imag

    # Per-sample parabolic integrands (area, x-moment, y-moment). Each
    # segment uses them at both ends.
    f_a = wp
    f_x = 0.5 * xd * xd * yd + x * wp
    f_y = 0.5 * yd * yd * xd - y * wp

    # Next sample along the contour.
    xn, yn = take_next(x), take_next(y)

    # Parabolic weights dtheta^3 / 24 and trapezoid weights; zero on padding.
    use_parab = valid if parabolic is None else valid & parabolic[:, None]
    h3 = np.where(use_parab, step ** 3 / 24.0, 0.0)
    w = valid.astype(float)

    # Trapezoid terms (Eqs. 9 and 19).
    sx = x + xn
    sy = y + yn
    dy_seg = w * (yn - y)
    dx_seg = w * (xn - x)
    area = 0.5 * np.sum(sx * dy_seg, axis=1)
    mom_x = np.sum(sx * sx * dy_seg, axis=1) / 8.0
    mom_y = -np.sum(sy * sy * dx_seg, axis=1) / 8.0

    # Parabolic corrections at both ends of each segment.
    area += np.sum(h3 * (f_a + take_next(f_a)), axis=1)
    mom_x += np.sum(h3 * (f_x + take_next(f_x)), axis=1)
    mom_y -= np.sum(h3 * (f_y + take_next(f_y)), axis=1)

    return area, mom_x, mom_y


def _take_next(arr, rows, last):
    """
    Next sample along each closed, padded contour.

    Parameters
    ----------
    arr : ndarray, shape (N_times, N_pts)
    rows : ndarray of int, shape (N_times,)
        ``arange(N_times)``.
    last : ndarray of int, shape (N_times,)
        Index of the last valid sample per epoch.

    Returns
    -------
    out : ndarray, shape (N_times, N_pts)
        ``arr`` shifted by one sample, with the last valid sample wrapping to
        the first.
    """
    out = np.roll(arr, -1, axis=1)
    out[rows, last] = arr[:, 0]

    return out


def _limb_terms(zeta_c, rho, theta, counts, errors=False):
    """
    Images, signed magnifications and (optionally) per-segment errors.

    Parameters
    ----------
    zeta_c : ndarray, complex, shape (N_times,)
        Source centre relative to the lens (Einstein radii).
    rho : float or ndarray, shape (N_times,)
        Source radius in Einstein radii (one value or one per row).
    theta : ndarray, shape (N_times, N_pts)
        Increasing limb angles; slots at and beyond ``counts`` are padding.
    counts : ndarray of int, shape (N_times,)
        Number of valid limb samples per epoch.
    errors : bool, optional
        Also return the per-segment error estimates used for refinement.

    Returns
    -------
    images : ndarray, shape (N_times, 2, 2)
        Plus / minus image centroids relative to the lens.
    amps : ndarray, shape (N_times, 2)
        Signed magnifications ``[+, -]``.
    seg_err : ndarray, shape (N_times, N_pts)
        Only if ``errors``: estimated area error of each segment (summed
        over both images, weighted by the lever arm ``max(1, |z|)`` so it
        also bounds the moment error). ``inf`` where a sample lies within
        one of its own steps of the lens.
    abs_area : ndarray, shape (N_times,)
        Only if ``errors``: ``|A_+| + |A_-|`` (raw image areas).
    step : ndarray, shape (N_times, N_pts)
        Only if ``errors``: limb-angle step from each sample to the next.
    """
    n_times, n_pts = theta.shape
    k = np.arange(n_pts)[None, :]
    rows = np.arange(n_times)
    last = counts - 1
    valid = k < counts[:, None]

    # One radius per row (column vector for broadcasting over samples).
    rho = np.broadcast_to(np.asarray(rho, dtype=float), (n_times,))
    rho_c = rho[:, None]

    # Padding repeats the first angle so every slot maps to a finite image.
    theta = np.where(valid, theta, theta[:, :1])

    # Angle step to the next sample; the last valid one closes the contour.
    theta_next = np.where(k < counts[:, None] - 1,
                          np.roll(theta, -1, axis=1),
                          theta[:, :1] + 2.0 * np.pi)
    step = theta_next - theta

    # Source limb and its derivative with respect to theta.
    e_it = np.exp(1j * theta)
    zeta = zeta_c[:, None] + rho_c * e_it
    dzeta = 1j * rho_c * e_it

    # The parabolic expansion fails when a limb sample lies within one of
    # its own steps of the lens (|J| -> 0 there); such epochs use the
    # trapezoid sums (and are refined first by the adaptive sampler).
    close = valid & (np.abs(zeta) < rho_c * step)
    parabolic = ~np.any(close, axis=1)

    images = np.zeros((n_times, 2, 2), dtype=float)
    amps = np.zeros((n_times, 2), dtype=float)
    src_area = np.pi * rho ** 2
    if errors:
        seg_err = np.zeros((n_times, n_pts), dtype=float)
        abs_area = np.zeros(n_times, dtype=float)

    # Plus image has parity +1, minus image parity -1.
    for i_img, (z, parity) in enumerate(zip(point_lens_images(zeta), (1, -1))):
        dz, wp = point_lens_image_derivatives(z, dzeta, rho_c)
        area, mom_x, mom_y = contour_area_moments(z, dz, wp, step, counts,
                                                  parabolic=parabolic)

        images[:, i_img, 0] = mom_x / area
        images[:, i_img, 1] = mom_y / area
        amps[:, i_img] = parity * area / src_area

        if errors:
            # Segment error estimates (cf. Bozza 2010): change of x' ^ x''
            # across the segment (parabolic truncation) and mismatch between
            # the chord and the mean end tangent (non-parabolic arcs).
            zn = _take_next(z, rows, last)
            dzn = _take_next(dz, rows, last)
            wpn = _take_next(wp, rows, last)
            chord = zn - z
            e_curv = step ** 3 / 24.0 * np.abs(wpn - wp)
            e_chord = np.abs(chord - 0.5 * step * (dz + dzn)) * np.abs(chord)
            lever = np.maximum(1.0, np.abs(0.5 * (z + zn)))
            seg_err += np.where(valid, (e_curv + e_chord) * lever, 0.0)
            abs_area += np.abs(area)

    if not errors:
        return images, amps

    # Force refinement where a sample sits within its own step of the lens.
    seg_err = np.where(close, np.inf, seg_err)

    return images, amps, seg_err, abs_area, step


def adaptive_limb_images_amps(zeta_c, rho, n_init=64, tol=1e-4, max_pts=2048,
                              max_iter=40):
    """
    FSPL images and magnifications with error-controlled limb sampling.

    Starts from ``n_init`` equally spaced limb points and repeatedly bisects
    every segment whose error estimate exceeds its share of the budget
    ``tol * (|A_+| + |A_-|)``, until each epoch meets the budget, reaches
    ``max_pts`` samples, or ``max_iter`` passes. Only unconverged epochs are
    recomputed. Refinement concentrates where the limb passes close to the
    lens, so the lens crossing the limb is resolved without oversampling the
    rest of the contour.

    Parameters
    ----------
    zeta_c : array_like, complex, shape (N_times,)
        Source centre relative to the lens (Einstein radii).
    rho : float or array_like, shape (N_times,)
        Source radius in Einstein radii (one value or one per row).
    n_init : int, optional
        Initial number of uniform limb samples.
    tol : float, optional
        Relative error budget on the image areas. The estimate is
        conservative: the achieved magnification and centroid errors are
        typically 10-100 times smaller.
    max_pts : int, optional
        Maximum number of limb samples per epoch.
    max_iter : int, optional
        Maximum number of refinement passes.

    Returns
    -------
    images : ndarray, shape (N_times, 2, 2)
        Plus / minus image centroids relative to the lens (Einstein radii).
    amps : ndarray, shape (N_times, 2)
        Signed magnifications ``[+, -]``.
    """
    zeta_c = np.atleast_1d(np.asarray(zeta_c, dtype=complex)).reshape(-1)
    n_times = zeta_c.size
    rho = np.broadcast_to(np.asarray(rho, dtype=float), (n_times,))
    images = np.zeros((n_times, 2, 2), dtype=float)
    amps = np.zeros((n_times, 2), dtype=float)
    if n_times == 0:
        return images, amps

    # A limb point exactly on the lens maps to the whole Einstein ring and
    # no finite sampling resolves it. Move |zeta_c| off rho by a relative
    # 1e-9 (the magnification and centroid are continuous in |u|).
    nudge = 1e-9 * rho
    abs_c = np.abs(zeta_c)
    on_limb = np.abs(abs_c - rho) < nudge
    if np.any(on_limb):
        dir_c = np.where(abs_c > 0, zeta_c / np.where(abs_c > 0, abs_c, 1.0),
                         1.0 + 0j)
        zeta_c = np.where(on_limb, (rho + nudge) * dir_c, zeta_c)

    # Sorted limb angles per epoch; +inf marks unused slots.
    theta = np.full((n_times, max_pts), np.inf)
    theta[:, :n_init] = 2.0 * np.pi * np.arange(n_init) / n_init
    counts = np.full(n_times, n_init)
    active = np.arange(n_times)

    for n_iter in range(max_iter + 1):
        # Only unconverged epochs, trimmed to their current sample count.
        width = int(counts[active].max())
        th_a = theta[active, :width]
        c_a = counts[active]
        img, amp, err, abs_area, step = _limb_terms(
            zeta_c[active], rho[active], th_a, c_a, errors=True)
        images[active] = img
        amps[active] = amp

        # Epochs still over budget and with room to refine.
        need = ((np.sum(err, axis=1) > tol * abs_area) & (c_a < max_pts)
                & (n_iter < max_iter))
        if not np.any(need):
            break

        # Bisect every segment above an equal share of the budget.
        k = np.arange(width)[None, :]
        share = tol * abs_area / c_a
        flag = need[:, None] & (k < c_a[:, None]) & (err > share[:, None])

        # Respect capacity by keeping the largest-error segments.
        rows = np.arange(active.size)
        room = max_pts - c_a
        order = np.argsort(-np.where(flag, err, -1.0), axis=1)
        ranks = np.empty_like(order)
        ranks[rows[:, None], order] = np.arange(width)[None, :]
        flag &= ranks < room[:, None]

        # Insert segment midpoints (the closing segment wraps past 2 pi).
        th_valid = np.where(np.isfinite(th_a), th_a, 0.0)
        new = np.where(flag, np.mod(th_valid + 0.5 * step, 2.0 * np.pi),
                       np.inf)
        merged = np.sort(np.concatenate([th_a, new], axis=1), axis=1)
        n_new = flag.sum(axis=1)
        new_width = min(max_pts, width + int(n_new.max()))
        theta[active, :new_width] = merged[:, :new_width]
        counts[active] = c_a + n_new
        active = active[need]

    return images, amps


# ---------------------------------------------------------------------------
# Production kernel: source-plane limb integral with exact subtraction.
# ---------------------------------------------------------------------------


def limb_node_count(*values):
    """
    Number of limb nodes for the FSPL kernel from model ``n_outline`` values.

    ``None`` and ``False`` (unset, or the point-source flag) are skipped.
    When every value is skipped, :data:`DEFAULT_N_NODES` is used. When
    several counts are given (primary and secondary source of a binary
    source), the largest is used so both disks share one node count.

    Parameters
    ----------
    values : int, bool or None
        Candidate node counts.

    Returns
    -------
    n_nodes : int
        Number of limb nodes.
    """
    counts = []
    for value in values:
        # Point-source flag or an unset outline: not a node count.
        if value is None or value is False:
            continue
        counts.append(int(value))

    if not counts:
        return DEFAULT_N_NODES

    return max(counts)


def ellip_ke_agm(k, n_iter=10):
    """
    Complete elliptic integrals K(k), E(k) and E - (1 - k^2) K by the AGM.

    Uses the modulus ``k`` (not the parameter ``m = k^2`` of
    ``scipy.special.ellipk``). A fixed iteration count gives static shapes
    and makes the JAX twin exactly differentiable. Ten iterations reach
    double precision for all ``k <= 1 - 1e-12`` (DLMF 19.8.1-19.8.6).

    The difference ``D = E - (1 - k^2) K`` is needed when the lens is
    outside the disk. Formed directly it loses all precision as ``k -> 0``
    (both terms are ~ pi/2, the difference ~ pi k^2 / 4). Here it comes out
    of the AGM sums without cancellation:
    ``D = K (k^2 / 2 - sum_{n>=1} 2^(n-1) c_n^2)``.

    Parameters
    ----------
    k : ndarray, float
        Elliptic modulus, ``0 <= k < 1``.
    n_iter : int, optional
        Number of AGM iterations.

    Returns
    -------
    K, E : ndarray, float
        Complete elliptic integrals of the first and second kind.
    D : ndarray, float
        ``E - (1 - k^2) K``, accurate to full relative precision.
    """
    # AGM starting values a_0 = 1, b_0 = sqrt(1 - k^2), c_0 = k.
    a = np.ones_like(k)
    b = np.sqrt(1.0 - k * k)

    # Sum of 2^(n-1) c_n^2 over n >= 1 (the n = 0 term, k^2 / 2, is kept
    # separate so D can be formed without cancellation).
    c_sum = np.zeros_like(k)

    # Each step averages a and b (arithmetic and geometric means). The
    # right-hand side uses the old a and b; c_n -> 0 quadratically.
    for n in range(1, n_iter + 1):
        a, b, c = 0.5 * (a + b), np.sqrt(a * b), 0.5 * (a - b)
        c_sum = c_sum + 2.0 ** (n - 1) * c * c

    # K = pi / (2 a_inf), E = K [1 - k^2/2 - c_sum], D = K [k^2/2 - c_sum].
    K = np.pi / (2.0 * a)
    E = K * (1.0 - 0.5 * k * k - c_sum)
    D = K * (0.5 * k * k - c_sum)

    return K, E, D


def disk_closed_moments(zeta_c, rho):
    """
    Closed-form (elliptic-integral) parts of the uniform-disk moments.

    The radial antiderivatives of the point-lens magnification and first
    moment start with ``r`` and ``(3/4) r^2``. Their limb integrals are
    done exactly with complete elliptic integrals (``I0`` and ``J``), and
    ``M`` is closed form (Gauss's law in two dimensions). These parts carry
    the logarithmic kink of the disk integrals where the limb crosses the
    lens; the rest (:func:`disk_remainder_moments`) is smooth.

    Parameters
    ----------
    zeta_c : ndarray, complex, shape (N_rows,)
        Disk centres relative to the lens (Einstein radii).
    rho : float or ndarray, shape (N_rows,)
        Disk radii (Einstein radii).

    Returns
    -------
    flux_c : ndarray, float, shape (N_rows,)
        ``I0``, the integral of ``1 / u`` over the disk.
    mom_c : ndarray, complex, shape (N_rows,)
        ``(3/2) J e_hat``, the closed-form part of ``N``.
    mom_diff : ndarray, complex, shape (N_rows,)
        ``M``, the difference of the image moments (exact).
    """
    # Lens-to-centre distance d. At d = 0 the direction is undefined; d_safe
    # is only used where d > 0.
    d = np.abs(zeta_c)
    d_safe = np.where(d > 0.0, d, 1.0)

    # Elliptic modulus: k = d / rho with the lens inside the disk, k = rho / d
    # outside. Clamped below 1 for the lens exactly on the limb.
    inside = d < rho
    k = np.where(inside, d / rho, rho / d_safe)
    k = np.minimum(k, K_MAX)
    k2 = k * k
    K, E, D = ellip_ke_agm(k)

    # I0 = integral of 1/u over the disk (the Gould / Yoo high-magnification
    # term): 4 rho E(k) inside, 4 d [E(k) - (1 - k^2) K(k)] = 4 d D outside.
    I0 = np.where(inside, 4.0 * rho * E, 4.0 * d * D)

    # B = (1 + k^2) E - (1 - k^2) K = D + k^2 E enters J (a sum of two
    # positive terms, so no cancellation). Near k = 0, B / k^2 uses the
    # series (3 pi / 4)(1 - k^2 / 8) to avoid dividing by k^2 -> 0.
    B = D + k2 * E
    small_k = k < K_SERIES
    B_over_k2 = np.where(small_k, 0.75 * np.pi * (1.0 - k2 / 8.0),
                         B / np.where(small_k, 1.0, k2))

    # J / d, with J = e_hat . (integral of u_hat over the disk). Inside,
    # J = 4 rho^3 B / (3 d) so J / d = 4 rho B / (3 k^2); outside,
    # J = 4 d^2 B / 3 so J / d = 4 d B / 3. Using J / d avoids e_hat at d = 0.
    J_over_d = np.where(inside, 4.0 * rho * B_over_k2 / 3.0, 4.0 * d * B / 3.0)

    # M = integral of (z + 1 / conj(z)): area x centre, plus the 2D Gauss's
    # law field pi min(d, rho)^2 / d^2 x centre.
    gauss = np.where(inside, np.pi, np.pi * rho ** 2 / d_safe ** 2)
    mom_diff = (np.pi * rho ** 2 + gauss) * zeta_c

    return I0, 1.5 * J_over_d * zeta_c, mom_diff


def disk_remainder_moments(zeta_c, rho, n_nodes):
    """
    Smooth limb-sum parts of the uniform-disk flux and first moment.

    After the closed-form parts (:func:`disk_closed_moments`) are removed,
    the radial antiderivatives ``G - r`` and ``H - (3/4) r^2`` are smooth
    and periodic around the limb, so the trapezoid rule on ``n_nodes``
    fixed nodes converges exponentially.

    Parameters
    ----------
    zeta_c : ndarray, complex, shape (N_rows,)
        Disk centres relative to the lens (Einstein radii).
    rho : float or ndarray, shape (N_rows,)
        Disk radii (Einstein radii).
    n_nodes : int
        Number of limb nodes.

    Returns
    -------
    flux_r : ndarray, float, shape (N_rows,)
        Remainder of the magnified flux ``pi rho^2 A - I0``.
    mom_r : ndarray, complex, shape (N_rows,)
        Remainder of the total first moment ``N - (3/2) J e_hat``.
    """
    # Fixed limb nodes phi_j = 2 pi (j + 1/2) / n about the disk centre.
    phi = 2.0 * np.pi * (np.arange(n_nodes) + 0.5) / n_nodes
    e_iphi = np.exp(1j * phi)[None, :]

    # Limb points relative to the lens, z_j = zeta_c + rho e^{i phi_j}.
    # Shape of z, r2, r, S: [N_rows, n_nodes].
    rho_col = np.reshape(rho, (-1, 1))
    z = zeta_c[:, None] + rho_col * e_iphi
    r2 = np.maximum(z.real ** 2 + z.imag ** 2, R2_FLOOR)
    r = np.sqrt(r2)
    S = np.sqrt(r2 + 4.0)

    # Rate of the polar angle seen from the lens along the limb:
    # d theta / d phi = Re(rho e^{i phi} / z) = rho Re(e^{i phi} conj(z)) / |z|^2.
    dtheta = rho_col * np.real(e_iphi * np.conj(z)) / r2

    # Smooth remainders of the radial antiderivatives G = r S / 2 and
    # H = (S - 2)(S + 1)^2 / 3 after removing r and (3/4) r^2, written
    # without cancellation: G - r = r^3 / (2 (S + 2)) and
    # H - (3/4) r^2 = r^4 (4 S + 7) / (12 (S + 2)^2).
    G_rem = r2 * r / (2.0 * (S + 2.0))
    H_rem = r2 * r2 * (4.0 * S + 7.0) / (12.0 * (S + 2.0) ** 2)

    # Trapezoid sums (exponentially accurate for smooth periodic integrands).
    h = 2.0 * np.pi / n_nodes
    flux_r = h * np.sum(G_rem * dtheta, axis=1)
    mom_r = h * np.sum(H_rem * (z / r) * dtheta, axis=1)

    return flux_r, mom_r


def limb_disk_moments(zeta_c, rho, n_nodes):
    """
    Magnified flux and image moments of uniform disks by a limb integral.

    For a uniform disk ``D`` of radius ``rho`` centred at ``zeta_c`` (lens at
    the origin), returns

    * ``flux = pi rho^2 A``, the integral of the point-lens magnification;
    * ``mom_sum = N``, the integral of ``(A_+ x_+ + A_- x_-)``;
    * ``mom_diff = M``, the integral of ``(A_+ x_+ - A_- x_-)``.

    The radial part of each integral is done analytically (Lee et al. 2009,
    2010), leaving a periodic integral around the limb. Its leading small-r
    terms are integrated exactly with complete elliptic integrals
    (:func:`disk_closed_moments`); the smooth remainder is summed with the
    trapezoid rule on ``n_nodes`` fixed nodes
    (:func:`disk_remainder_moments`). ``M`` is closed form (Gauss's law in
    two dimensions). See ``docs/dev/finite_source_kernels.md`` (section 2).

    Parameters
    ----------
    zeta_c : ndarray, complex, shape (N_rows,)
        Disk centres relative to the lens (Einstein radii).
    rho : float or ndarray, shape (N_rows,)
        Disk radii (Einstein radii).
    n_nodes : int
        Number of limb nodes.

    Returns
    -------
    flux : ndarray, float, shape (N_rows,)
        Magnified flux in area units, ``pi rho^2 A``.
    mom_sum : ndarray, complex, shape (N_rows,)
        Total first moment ``N`` (East + i North).
    mom_diff : ndarray, complex, shape (N_rows,)
        Difference of the image moments ``M`` (East + i North).
    """
    # Closed-form parts, then the smooth limb sums.
    flux_c, mom_c, mom_diff = disk_closed_moments(zeta_c, rho)
    flux_r, mom_r = disk_remainder_moments(zeta_c, rho, n_nodes)

    return flux_c + flux_r, mom_c + mom_r, mom_diff


def branch_images_amps(flux, mom_sum, mom_diff, zeta_c, rho):
    """
    Branch-split image positions and magnifications from disk moments.

    The plus (minus) branch is the light outside (inside) the Einstein
    ring, i.e. positive (negative) parity. Exactly
    ``A_+- = (A +- 1) / 2`` and ``X_+- = (N +- M) / (pi rho^2 (A +- 1))``.

    Parameters
    ----------
    flux : ndarray, float, shape (N_rows,)
        Magnified flux ``pi rho^2 A`` from :func:`limb_disk_moments`.
    mom_sum, mom_diff : ndarray, complex, shape (N_rows,)
        Moments ``N`` and ``M`` from :func:`limb_disk_moments`.
    zeta_c : ndarray, complex, shape (N_rows,)
        Disk centres relative to the lens (Einstein radii).
    rho : float or ndarray, shape (N_rows,)
        Disk radii (Einstein radii).

    Returns
    -------
    images : ndarray, shape (N_rows, 2, 2)
        Image positions ``[+, -]`` x ``[E, N]`` relative to the lens.
    amps : ndarray, shape (N_rows, 2)
        Image magnifications ``[+, -]``, both non-negative; their sum is the
        total magnification.
    """
    area = np.pi * rho ** 2
    A = flux / area

    # Branch magnifications: they always differ by exactly 1.
    amp_plus = 0.5 * (A + 1.0)
    amp_minus = 0.5 * (A - 1.0)

    # Plus image position from the branch moment (N + M) / 2.
    x_plus = 0.5 * (mom_sum + mom_diff) / (area * amp_plus)

    # Minus image position from (N - M) / 2. Far from the lens (A - 1 tiny)
    # N - M cancels, so use the point-source minus image of the disk centre:
    # x_- = (1 - sqrt(1 + 4 / d^2)) zeta_c / 2.
    far = (A - 1.0) < AM1_FLOOR
    x_minus_disk = 0.5 * (mom_sum - mom_diff) / (area * np.where(far, 1.0, amp_minus))
    d2_safe = np.where(far, np.abs(zeta_c) ** 2, 1.0)
    x_minus_point = 0.5 * (1.0 - np.sqrt(1.0 + 4.0 / d2_safe)) * zeta_c
    x_minus = np.where(far, x_minus_point, x_minus_disk)

    # Real layout [N_rows, [+, -], [E, N]].
    images = np.stack([np.stack([x_plus.real, x_plus.imag], axis=-1),
                       np.stack([x_minus.real, x_minus.imag], axis=-1)], axis=1)
    amps = np.stack([amp_plus, amp_minus], axis=1)

    return images, amps


def green_limb_images_amps(zeta_c, rho, n_nodes=DEFAULT_N_NODES):
    """
    FSPL branch-split images and magnifications of uniform disks.

    Production kernel of the NumPy model paths; the JAX twin is
    :func:`bagle.kernels.fspl_jax.fspl_images_amps`. Its call signature matches the
    ``disk_images_amps`` callables used by :func:`ld_images_amps`, which
    sums nested disks for limb darkening.

    Parameters
    ----------
    zeta_c : ndarray, complex, shape (N_rows,)
        Disk centres relative to the lens (Einstein radii).
    rho : float or ndarray, shape (N_rows,)
        Disk radii (Einstein radii).
    n_nodes : int, optional
        Number of limb nodes.

    Returns
    -------
    images : ndarray, shape (N_rows, 2, 2)
        Image positions ``[+, -]`` x ``[E, N]`` relative to the lens.
    amps : ndarray, shape (N_rows, 2)
        Image magnifications ``[+, -]`` (branch split, both non-negative).
    """
    # Disk integrals: pi rho^2 A, N and M.
    flux, mom_sum, mom_diff = limb_disk_moments(zeta_c, rho, n_nodes)

    # Per-image values of the branch split.
    return branch_images_amps(flux, mom_sum, mom_diff, zeta_c, rho)


def limb_images_amps(zeta_c, rho, theta, counts):
    """
    FSPL plus/minus image centroids and signed magnifications.

    Parameters
    ----------
    zeta_c : array_like, complex, shape (N_times,)
        Source centre relative to the lens (Einstein radii).
    rho : float or array_like, shape (N_times,)
        Source radius in Einstein radii (one value or one per row).
    theta : array_like, shape (N_times, N_pts)
        Increasing limb angles in ``[0, 2 pi)`` for each epoch. Slots at and
        beyond ``counts`` are padding (any value).
    counts : array_like of int, shape (N_times,)
        Number of valid limb samples per epoch.

    Returns
    -------
    images : ndarray, shape (N_times, 2, 2)
        Plus / minus image centroids ``[+, -] x [E, N]`` relative to the
        lens (Einstein radii).
    amps : ndarray, shape (N_times, 2)
        Signed magnifications ``[+, -]``. The minus entry is negative when the
        lens is inside the source (the hole of the ring image); the total
        magnification is their sum.
    """
    zeta_c = np.asarray(zeta_c, dtype=complex).reshape(-1)
    theta = np.asarray(theta, dtype=float)
    counts = np.asarray(counts, dtype=int).reshape(-1)

    return _limb_terms(zeta_c, rho, theta, counts)


def uniform_limb_images_amps(zeta_c, rho, n_outline):
    """
    FSPL images and magnifications on ``n_outline`` equally spaced limb points.

    Parameters
    ----------
    zeta_c : array_like, complex, shape (N_times,)
        Source centre relative to the lens (Einstein radii).
    rho : float or array_like, shape (N_times,)
        Source radius in Einstein radii (one value or one per row).
    n_outline : int
        Number of limb samples.

    Returns
    -------
    images : ndarray, shape (N_times, 2, 2)
        Plus / minus image centroids relative to the lens (Einstein radii).
    amps : ndarray, shape (N_times, 2)
        Signed magnifications ``[+, -]``.
    """
    zeta_c = np.atleast_1d(np.asarray(zeta_c, dtype=complex)).reshape(-1)
    n_pts = int(n_outline)

    # Same uniform limb angles for every epoch.
    theta = np.broadcast_to(2.0 * np.pi * np.arange(n_pts) / n_pts,
                            (zeta_c.size, n_pts))
    counts = np.full(zeta_c.size, n_pts)

    return limb_images_amps(zeta_c, rho, theta, counts)


def gamma_to_u(gamma):
    """
    Linear limb-darkening coefficient: Gamma convention to u convention.

    ``I(mu) / I(1) = 1 - u (1 - mu)`` with ``u = 3 Gamma / (2 + Gamma)``
    (An et al. 2002). VBMicrolensing's ``a1`` is ``u``.

    Parameters
    ----------
    gamma : float or array_like
        Flux-conserving coefficient Gamma.

    Returns
    -------
    u : float or ndarray
        Central-intensity coefficient u.
    """
    gamma = np.asarray(gamma, dtype=float)

    return 3.0 * gamma / (2.0 + gamma)


def ld_radius_nodes(u_amp, rho, n_ld=8):
    """
    Quadrature nodes in ``s = sqrt(1 - r^2/rho^2)`` for linear limb darkening.

    The Gamma-law magnified flux is
    ``(1 - Gamma) F(rho) + (3/2) Gamma * int_0^1 F(rho sqrt(1 - s^2)) ds``
    with ``F(r) = pi r^2 A(u, r)`` the magnified flux of a uniform disk of
    radius ``r``. The integrand has a weak (logarithmic) singularity where
    the disk edge crosses the lens, ``s* = sqrt(1 - u^2/rho^2)`` for
    ``u < rho``. Each epoch uses two sub-intervals ``[0, s*]`` and
    ``[s*, 1]`` with Gauss-Legendre nodes graded quadratically toward ``s*``
    (``s* = 1/2`` when the lens is outside the source, where the integrand
    is smooth), so the node count is the same for every epoch.

    Parameters
    ----------
    u_amp : array_like, shape (N_times,)
        Source-lens separation (Einstein radii).
    rho : float or array_like, shape (N_times,)
        Source radius (Einstein radii).
    n_ld : int, optional
        Gauss-Legendre nodes per sub-interval.

    Returns
    -------
    s : ndarray, shape (N_times, 2 * n_ld)
        Nodes in ``s``.
    w : ndarray, shape (N_times, 2 * n_ld)
        Quadrature weights (sum to 1 per epoch).
    """
    u_amp = np.atleast_1d(np.asarray(u_amp, dtype=float))
    rho = np.broadcast_to(np.asarray(rho, dtype=float), u_amp.shape)

    # Gauss-Legendre on tau in [0, 1].
    x, w = np.polynomial.legendre.leggauss(int(n_ld))
    tau = 0.5 * (x + 1.0)
    w_tau = 0.5 * w

    # Kink location; s* = 1/2 (no kink) when the lens is outside the disk.
    inside = u_amp < rho
    q2 = np.where(inside, (u_amp / rho) ** 2, 0.75)
    s_star = np.sqrt(1.0 - q2)[:, None]

    # s = s* -/+ (interval length) * tau^2, graded toward s*.
    s_lo = s_star * (1.0 - tau ** 2)
    w_lo = s_star * 2.0 * tau * w_tau
    s_up = s_star + (1.0 - s_star) * tau ** 2
    w_up = (1.0 - s_star) * 2.0 * tau * w_tau

    return (np.concatenate([s_lo, s_up], axis=1),
            np.concatenate([w_lo, w_up], axis=1))


def ld_remainder_nodes(u_amp, rho, n_rem=LD_N_REM):
    """
    Limb-darkening nodes in ``s`` for the smooth remainder of the disk sums.

    Integrates ``int_0^1 g(s) ds`` for a function ``g(s)`` of ``s^2`` (a
    disk of radius ``rho sqrt(1 - s^2)``) whose only non-smooth point is the
    weak kink where the disk edge crosses the lens,
    ``s* = sqrt(1 - u^2 / rho^2)`` (lens inside the source):

    * lens inside: Gauss-Legendre with ``n_rem`` nodes on each of
      ``[0, s*]`` and ``[s*, 1]``;
    * lens outside: ``g`` is smooth and even in ``s``, so Gauss-Jacobi in
      ``t = s^2`` (weight ``t^(-1/2)``) with ``2 n_rem`` nodes, which is
      exact for polynomials in ``t`` of degree ``4 n_rem - 1``.

    Parameters
    ----------
    u_amp : ndarray, shape (N_times,)
        Source-lens separation (Einstein radii).
    rho : float or ndarray, shape (N_times,)
        Source radius (Einstein radii).
    n_rem : int, optional
        Nodes per side of the kink.

    Returns
    -------
    s : ndarray, shape (N_times, 2 * n_rem)
        Nodes in ``s``.
    w : ndarray, shape (N_times, 2 * n_rem)
        Weights (sum to 1 per epoch).
    """
    from scipy.special import roots_jacobi

    u_amp = np.atleast_1d(np.asarray(u_amp, dtype=float))
    rho = np.broadcast_to(np.asarray(rho, dtype=float), u_amp.shape)

    # Gauss-Legendre on [0, 1].
    x, w = np.polynomial.legendre.leggauss(int(n_rem))
    tau = 0.5 * (x + 1.0)
    w_tau = 0.5 * w

    # Lens inside: split at the kink s* (no grading; the kink is weak).
    inside = u_amp < rho
    s_star = np.sqrt(1.0 - np.where(inside, (u_amp / rho) ** 2, 0.0))[:, None]
    s_in = np.concatenate([s_star * tau, s_star + (1.0 - s_star) * tau], axis=1)
    w_in = np.concatenate([s_star * w_tau, (1.0 - s_star) * w_tau], axis=1)

    # Lens outside: int_0^1 g(s) ds = (1/2) int_0^1 g(sqrt t) t^(-1/2) dt.
    # roots_jacobi gives weight (1 - x)^0 (1 + x)^(-1/2) on [-1, 1]; with
    # t = (1 + x) / 2 the weights scale by 2^(-1/2).
    xj, wj = roots_jacobi(2 * int(n_rem), 0.0, -0.5)
    s_out = np.sqrt(0.5 * (xj + 1.0))[None, :]
    w_out = (0.5 * wj / np.sqrt(2.0))[None, :]

    s_nodes = np.where(inside[:, None], s_in, s_out)
    w_nodes = np.where(inside[:, None], w_in, w_out)

    return s_nodes, w_nodes


def green_ld_images_amps(zeta_c, rho, gamma, n_nodes=DEFAULT_N_NODES,
                         n_rem=LD_N_REM, n_dense=LD_N_DENSE):
    """
    Linear (Gamma-law) limb-darkened FSPL images by split radial quadrature.

    The limb-darkened flux and moments are the uniform-disk values
    integrated over nested disks (Wang 2026, Eq. 7),
    ``(1 - Gamma) F(rho) + (3/2) Gamma int_0^1 F(rho sqrt(1 - s^2)) ds``.
    Each disk value is split as in :func:`limb_disk_moments`:

    * the closed-form parts (:func:`disk_closed_moments`), which carry the
      logarithmic kink where the disk edge crosses the lens, cost one
      arithmetic-geometric mean each, so they use ``n_dense`` graded nodes
      per side of the kink (:func:`ld_radius_nodes`);
    * the smooth limb-sum remainders (:func:`disk_remainder_moments`) cost
      ``n_nodes`` limb nodes each, so they use only ``2 n_rem`` disks
      (:func:`ld_remainder_nodes`).

    With the defaults this is ``2 n_rem + 1 = 9`` limb sums per epoch
    (against 17 for :func:`ld_images_amps` with ``n_ld = 8``). For
    ``Gamma = 1`` the magnification is accurate to ~2e-7 for
    ``rho <= 0.1``, 2e-6 at ``rho = 0.3`` and 6e-6 at ``rho = 0.5`` (linear
    in Gamma; ``docs/dev/finite_source_kernels.md``, Phase 6). Raise
    ``n_rem`` for larger sources.

    Parameters
    ----------
    zeta_c : ndarray, complex, shape (N_times,)
        Source centre relative to the lens (Einstein radii).
    rho : float
        Source radius in Einstein radii.
    gamma : float
        Linear limb-darkening coefficient (Gamma convention).
    n_nodes : int, optional
        Limb nodes of each disk's remainder sum.
    n_rem : int, optional
        Remainder disks per side of the kink.
    n_dense : int, optional
        Closed-form nodes per side of the kink.

    Returns
    -------
    images : ndarray, shape (N_times, 2, 2)
        Brightness-weighted plus / minus image centroids relative to the
        lens (Einstein radii).
    amps : ndarray, shape (N_times, 2)
        Branch-split image magnifications ``[+, -]``; their sum is the total
        magnification.
    """
    n_times = zeta_c.size
    u_amp = np.abs(zeta_c)

    # Full disk (weight 1 - Gamma).
    flux_c, mom_c, mom_d = disk_closed_moments(zeta_c, rho)
    flux_r, mom_r = disk_remainder_moments(zeta_c, np.full(n_times, rho),
                                           n_nodes)
    flux = (1.0 - gamma) * (flux_c + flux_r)
    mom_sum = (1.0 - gamma) * (mom_c + mom_r)
    mom_diff = (1.0 - gamma) * mom_d

    # Closed-form parts on the dense graded nodes. Radii rho sqrt(1 - s^2)
    # floored at 1e-12 rho (zero-weight nodes at s = 1 when u = 0).
    s_c, w_c = ld_radius_nodes(u_amp, rho, n_dense)
    r_c = rho * np.sqrt(np.maximum(1.0 - s_c ** 2, 1e-24))
    zeta_rows = np.repeat(zeta_c, s_c.shape[1])
    fc_k, mc_k, md_k = (a.reshape(n_times, -1)
                        for a in disk_closed_moments(zeta_rows, r_c.ravel()))
    flux = flux + 1.5 * gamma * np.sum(w_c * fc_k, axis=1)
    mom_sum = mom_sum + 1.5 * gamma * np.sum(w_c * mc_k, axis=1)
    mom_diff = mom_diff + 1.5 * gamma * np.sum(w_c * md_k, axis=1)

    # Smooth remainders on the few remainder nodes.
    s_r, w_r = ld_remainder_nodes(u_amp, rho, n_rem)
    r_r = rho * np.sqrt(np.maximum(1.0 - s_r ** 2, 1e-24))
    zeta_rows = np.repeat(zeta_c, s_r.shape[1])
    fr_k, mr_k = (a.reshape(n_times, -1) for a in
                  disk_remainder_moments(zeta_rows, r_r.ravel(), n_nodes))
    flux = flux + 1.5 * gamma * np.sum(w_r * fr_k, axis=1)
    mom_sum = mom_sum + 1.5 * gamma * np.sum(w_r * mr_k, axis=1)

    # Branch split of the brightness-weighted moments (A_+ - A_- = 1 still
    # holds for a normalised surface brightness).
    return branch_images_amps(flux, mom_sum, mom_diff, zeta_c, rho)


def ld_images_amps(zeta_c, rho, gamma, disk_images_amps, n_ld=8,
                   radius_nodes=None):
    """
    Linear (Gamma-law) limb-darkened FSPL images and magnifications.

    The source surface brightness is
    ``I(r) proportional to 1 - Gamma (1 - (3/2) sqrt(1 - r^2/rho^2))``
    (Yoo et al. 2004), normalised to the uniform-source flux. The magnified
    flux and first moments of each image are integrated over concentric
    uniform disks (see :func:`ld_radius_nodes`), each computed by
    ``disk_images_amps``.

    Parameters
    ----------
    zeta_c : array_like, complex, shape (N_times,)
        Source centre relative to the lens (Einstein radii).
    rho : float
        Source radius in Einstein radii.
    gamma : float
        Linear limb-darkening coefficient (Gamma convention).
    disk_images_amps : callable
        ``(zeta_rows, rho_rows) -> (images, amps)`` for uniform disks, e.g.
        :func:`adaptive_limb_images_amps` or :func:`uniform_limb_images_amps`
        with their sampling arguments bound.
    n_ld : int, optional
        Gauss-Legendre nodes per sub-interval (``2 * n_ld + 1`` disks per
        epoch).
    radius_nodes : tuple of ndarray, optional
        ``(s, w)`` nodes and weights in ``s = sqrt(1 - r^2/rho^2)``, each of
        shape ``(N_times, n_nodes)`` with weights summing to 1 per epoch.
        Overrides the point-lens nodes from :func:`ld_radius_nodes` (the
        binary lens supplies its own caustic-aware nodes).

    Returns
    -------
    images : ndarray, shape (N_times, 2, 2)
        Brightness-weighted plus / minus image centroids relative to the
        lens (Einstein radii).
    amps : ndarray, shape (N_times, 2)
        Image magnifications ``[+, -]`` in the per-image convention of
        ``disk_images_amps`` (the branch split for
        :func:`green_limb_images_amps`); the total magnification is their
        sum.
    """
    zeta_c = np.atleast_1d(np.asarray(zeta_c, dtype=complex)).reshape(-1)
    n_times = zeta_c.size

    # Disk radii per epoch: the full disk, then the quadrature nodes.
    if radius_nodes is None:
        s, w_s = ld_radius_nodes(np.abs(zeta_c), rho, n_ld)
    else:
        s, w_s = (np.asarray(a, dtype=float) for a in radius_nodes)
    # Inner radii rho sqrt(1 - s^2). With the lens at the disk centre the
    # upper nodes sit at s = 1 (zero radius, zero weight); a 1e-12 rho floor
    # keeps those disks finite instead of 0/0.
    inner = rho * np.sqrt(np.maximum(1.0 - s ** 2, 1e-24))
    radii = np.concatenate([np.full((n_times, 1), rho), inner], axis=1)
    weights = np.concatenate([np.full((n_times, 1), 1.0 - gamma),
                              1.5 * gamma * w_s], axis=1)
    n_disk = radii.shape[1]

    # All (epoch, radius) uniform disks in one call.
    img, amp = disk_images_amps(np.repeat(zeta_c, n_disk), radii.ravel())
    img = img.reshape(n_times, n_disk, 2, 2)
    amp = amp.reshape(n_times, n_disk, 2)

    # Magnified flux (area units) and first moment of each image and disk.
    flux = np.pi * radii[:, :, None] ** 2 * amp
    mom = flux[:, :, :, None] * img

    # Brightness-weighted sums over the disks.
    flux_ld = np.sum(weights[:, :, None] * flux, axis=1)
    mom_ld = np.sum(weights[:, :, None, None] * mom, axis=1)

    return mom_ld / flux_ld[:, :, None], flux_ld / (np.pi * rho ** 2)
