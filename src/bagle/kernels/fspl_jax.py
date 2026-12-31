"""FSPL finite-source point-lens kernel (JAX) and host wrappers.

The kernel integrates each uniform source disk with a source-plane limb
integral: the radial part is done analytically, the part that is not smooth
when the lens is near the limb is removed in closed form with complete
elliptic integrals (fixed arithmetic-geometric mean), and the smooth
remainder is summed on fixed limb nodes. Every step is fixed arithmetic at
fixed nodes, so JAX autodiff gives exact derivatives. Per-image values use
the branch split (light outside / inside the Einstein ring). The NumPy twin
is :func:`bagle.kernels.fspl.green_limb_images_amps`; the derivation and
measurements are in ``docs/dev/finite_source_kernels.md``.

Traced ``fspl_log_likely_*`` helpers support the parameter-class wiring;
host NumPy wrappers remain for parity and notebooks.
"""
from __future__ import annotations

from functools import partial

from bagle._optional import require_packages
require_packages(('jax', 'jaxlib'), 'bagle.kernels.fspl_jax')

import jax
import jax.numpy as jnp
import numpy as np

from bagle.kernels.fspl import (
    AM1_FLOOR,
    K_MAX,
    K_SERIES,
    LD_N_DENSE,
    LD_N_REM,
    R2_FLOOR,
    limb_node_count,
)
from bagle.kernels.jax_physics import (
    gaussian_astrometry_log_likelihood_sum,
    gaussian_log_likelihood_sum,
    lens_flux_for_astrometry_jax,
    mag2flux_jax,
    pspl_amplification_from_u,
    pspl_photometry_from_amp,
    pspl_u,
)

def _ellip_ke_agm(k, n_iter=10):
    """
    Complete elliptic integrals K(k), E(k) and E - (1 - k^2) K by the AGM.

    JAX twin of :func:`bagle.kernels.fspl.ellip_ke_agm` (modulus ``k``, not
    ``m = k^2``); see there for the cancellation-free ``D``. The fixed
    iteration count keeps shapes static and makes the result exactly
    differentiable.

    Parameters
    ----------
    k : jnp.ndarray, float
        Elliptic modulus, ``0 <= k < 1``.
    n_iter : int, optional
        Number of AGM iterations (static).

    Returns
    -------
    K, E : jnp.ndarray, float
        Complete elliptic integrals of the first and second kind.
    D : jnp.ndarray, float
        ``E - (1 - k^2) K``, accurate to full relative precision.
    """
    # AGM starting values a_0 = 1, b_0 = sqrt(1 - k^2), c_0 = k.
    a = jnp.ones_like(k)
    b = jnp.sqrt(1.0 - k * k)

    # Sum of 2^(n-1) c_n^2 over n >= 1 (n = 0 term k^2 / 2 kept separate).
    c_sum = jnp.zeros_like(k)

    # Each step averages a and b; the right-hand side uses the old values.
    for n in range(1, n_iter + 1):
        a, b, c = 0.5 * (a + b), jnp.sqrt(a * b), 0.5 * (a - b)
        c_sum = c_sum + 2.0 ** (n - 1) * c * c

    # K = pi / (2 a_inf), E = K [1 - k^2/2 - c_sum], D = K [k^2/2 - c_sum].
    K = jnp.pi / (2.0 * a)
    E = K * (1.0 - 0.5 * k * k - c_sum)
    D = K * (0.5 * k * k - c_sum)

    return K, E, D


def _disk_closed_moments(zeta_c, rho):
    """
    Closed-form (elliptic-integral) parts of the uniform-disk moments.

    JAX twin of :func:`bagle.kernels.fspl.disk_closed_moments`.

    Parameters
    ----------
    zeta_c : jnp.ndarray, complex, shape (N_rows,)
        Disk centres relative to the lens (Einstein radii).
    rho : jnp.ndarray, float, shape (N_rows,)
        Disk radii (Einstein radii).

    Returns
    -------
    flux_c : jnp.ndarray, float, shape (N_rows,)
        ``I0``, the integral of ``1 / u`` over the disk.
    mom_c : jnp.ndarray, complex, shape (N_rows,)
        ``(3/2) J e_hat``, the closed-form part of ``N``.
    mom_diff : jnp.ndarray, complex, shape (N_rows,)
        ``M``, the difference of the image moments (exact).
    """
    # Lens-to-centre distance d with a gradient-safe value at d = 0: the
    # double where keeps sqrt away from 0 in both branches.
    d2 = zeta_c.real ** 2 + zeta_c.imag ** 2
    nonzero = d2 > 0.0
    d = jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, d2, 1.0)), 0.0)
    d_safe = jnp.where(nonzero, d, 1.0)

    # Elliptic modulus: k = d / rho with the lens inside the disk, k = rho / d
    # outside. Clamped below 1 for the lens exactly on the limb.
    inside = d < rho
    k = jnp.where(inside, d / rho, rho / d_safe)
    k = jnp.minimum(k, K_MAX)
    k2 = k * k
    K, E, D = _ellip_ke_agm(k)

    # I0 = integral of 1/u over the disk (Gould / Yoo high-magnification
    # term): 4 rho E inside, 4 d [E - (1 - k^2) K] = 4 d D outside.
    I0 = jnp.where(inside, 4.0 * rho * E, 4.0 * d * D)

    # B = (1 + k^2) E - (1 - k^2) K = D + k^2 E enters J (no cancellation);
    # near k = 0 use the series B / k^2 = (3 pi / 4)(1 - k^2 / 8).
    B = D + k2 * E
    small_k = k < K_SERIES
    B_over_k2 = jnp.where(small_k, 0.75 * jnp.pi * (1.0 - k2 / 8.0),
                          B / jnp.where(small_k, 1.0, k2))

    # J / d (avoids e_hat at d = 0): 4 rho B / (3 k^2) inside, 4 d B / 3 outside.
    J_over_d = jnp.where(inside, 4.0 * rho * B_over_k2 / 3.0, 4.0 * d * B / 3.0)

    # M = area x centre + 2D Gauss's law field pi min(d, rho)^2 / d^2 x centre.
    gauss = jnp.where(inside, jnp.pi, jnp.pi * rho ** 2 / d_safe ** 2)
    mom_diff = (jnp.pi * rho ** 2 + gauss) * zeta_c

    return I0, 1.5 * J_over_d * zeta_c, mom_diff


def _disk_remainder_moments(zeta_c, rho, n_nodes):
    """
    Smooth limb-sum parts of the uniform-disk flux and first moment.

    JAX twin of :func:`bagle.kernels.fspl.disk_remainder_moments`.

    Parameters
    ----------
    zeta_c : jnp.ndarray, complex, shape (N_rows,)
        Disk centres relative to the lens (Einstein radii).
    rho : jnp.ndarray, float, shape (N_rows,)
        Disk radii (Einstein radii).
    n_nodes : int
        Number of limb nodes (static).

    Returns
    -------
    flux_r : jnp.ndarray, float, shape (N_rows,)
        Remainder of the magnified flux ``pi rho^2 A - I0``.
    mom_r : jnp.ndarray, complex, shape (N_rows,)
        Remainder of the total first moment ``N - (3/2) J e_hat``.
    """
    # Fixed limb nodes phi_j = 2 pi (j + 1/2) / n about the disk centre.
    phi = 2.0 * jnp.pi * (jnp.arange(n_nodes) + 0.5) / n_nodes
    e_iphi = jnp.exp(1j * phi)[None, :]

    # Limb points relative to the lens. Shape of z, r2, r, S: [N_rows, n_nodes].
    rho_col = rho[:, None]
    z = zeta_c[:, None] + rho_col * e_iphi
    r2 = jnp.maximum(z.real ** 2 + z.imag ** 2, R2_FLOOR)
    r = jnp.sqrt(r2)
    S = jnp.sqrt(r2 + 4.0)

    # d theta / d phi = rho Re(e^{i phi} conj(z)) / |z|^2 (polar angle rate).
    dtheta = rho_col * jnp.real(e_iphi * jnp.conj(z)) / r2

    # Smooth remainders G - r and H - (3/4) r^2, cancellation-free forms.
    G_rem = r2 * r / (2.0 * (S + 2.0))
    H_rem = r2 * r2 * (4.0 * S + 7.0) / (12.0 * (S + 2.0) ** 2)

    # Trapezoid sums.
    h = 2.0 * jnp.pi / n_nodes
    flux_r = h * jnp.sum(G_rem * dtheta, axis=1)
    mom_r = h * jnp.sum(H_rem * (z / r) * dtheta, axis=1)

    return flux_r, mom_r


def _disk_moments(zeta_c, rho, n_nodes):
    """
    Magnified flux and image moments of uniform disks by a limb integral.

    JAX twin of :func:`bagle.kernels.fspl.limb_disk_moments`; see there and
    ``docs/dev/finite_source_kernels.md`` (section 2) for the method.

    Parameters
    ----------
    zeta_c : jnp.ndarray, complex, shape (N_rows,)
        Disk centres relative to the lens (Einstein radii).
    rho : jnp.ndarray, float, shape (N_rows,)
        Disk radii (Einstein radii).
    n_nodes : int
        Number of limb nodes (static).

    Returns
    -------
    flux : jnp.ndarray, float, shape (N_rows,)
        Magnified flux in area units, ``pi rho^2 A``.
    mom_sum : jnp.ndarray, complex, shape (N_rows,)
        Total first moment ``N``.
    mom_diff : jnp.ndarray, complex, shape (N_rows,)
        Difference of the image moments ``M``.
    """
    # Closed-form parts, then the smooth limb sums.
    flux_c, mom_c, mom_diff = _disk_closed_moments(zeta_c, rho)
    flux_r, mom_r = _disk_remainder_moments(zeta_c, rho, n_nodes)

    return flux_c + flux_r, mom_c + mom_r, mom_diff


def _disk_images_amps(zeta_c, rho, n_nodes):
    """
    Uniform-disk branch-split images and magnifications.

    JAX twin of :func:`bagle.kernels.fspl.green_limb_images_amps`. The plus
    (minus) branch is the light outside (inside) the Einstein ring:
    ``A_+- = (A +- 1) / 2`` and ``X_+- = (N +- M) / (pi rho^2 (A +- 1))``.

    Parameters
    ----------
    zeta_c : jnp.ndarray, complex, shape (N_rows,)
        Disk centres relative to the lens (Einstein radii).
    rho : jnp.ndarray, float, shape (N_rows,)
        Disk radii (Einstein radii).
    n_nodes : int
        Number of limb nodes (static).

    Returns
    -------
    images : jnp.ndarray, shape (N_rows, 2, 2)
        Image positions ``[+, -]`` x ``[E, N]`` relative to the lens.
    amps : jnp.ndarray, shape (N_rows, 2)
        Image magnifications ``[+, -]``, both non-negative.
    """
    # Disk integrals pi rho^2 A, N and M, then the branch split.
    flux, mom_sum, mom_diff = _disk_moments(zeta_c, rho, n_nodes)

    return _branch_images_amps(flux, mom_sum, mom_diff, zeta_c, rho)


def _branch_images_amps(flux, mom_sum, mom_diff, zeta_c, rho):
    """
    Branch-split image positions and magnifications from disk moments.

    JAX twin of :func:`bagle.kernels.fspl.branch_images_amps`.

    Parameters
    ----------
    flux : jnp.ndarray, float, shape (N_rows,)
        Magnified flux ``pi rho^2 A`` (uniform or brightness-weighted).
    mom_sum, mom_diff : jnp.ndarray, complex, shape (N_rows,)
        Moments ``N`` and ``M``.
    zeta_c : jnp.ndarray, complex, shape (N_rows,)
        Disk centres relative to the lens (Einstein radii).
    rho : jnp.ndarray, float, shape (N_rows,) or scalar
        Disk radii (Einstein radii).

    Returns
    -------
    images : jnp.ndarray, shape (N_rows, 2, 2)
        Image positions ``[+, -]`` x ``[E, N]`` relative to the lens.
    amps : jnp.ndarray, shape (N_rows, 2)
        Image magnifications ``[+, -]``, both non-negative.
    """
    area = jnp.pi * rho ** 2
    A = flux / area

    # Branch magnifications: they always differ by exactly 1.
    amp_plus = 0.5 * (A + 1.0)
    amp_minus = 0.5 * (A - 1.0)

    # Plus image position from the branch moment (N + M) / 2.
    x_plus = 0.5 * (mom_sum + mom_diff) / (area * amp_plus)

    # Minus image from (N - M) / 2. Far from the lens (A - 1 tiny) N - M
    # cancels, so use the point-source minus image of the disk centre,
    # x_- = (1 - sqrt(1 + 4 / d^2)) zeta_c / 2. The where-guarded
    # denominators keep both branches finite for autodiff.
    far = (A - 1.0) < AM1_FLOOR
    x_minus_disk = 0.5 * (mom_sum - mom_diff) / (area * jnp.where(far, 1.0, amp_minus))
    d2_safe = jnp.where(far, zeta_c.real ** 2 + zeta_c.imag ** 2, 1.0)
    x_minus_point = 0.5 * (1.0 - jnp.sqrt(1.0 + 4.0 / d2_safe)) * zeta_c
    x_minus = jnp.where(far, x_minus_point, x_minus_disk)

    # Real layout [N_rows, [+, -], [E, N]].
    images = jnp.stack([jnp.stack([x_plus.real, x_plus.imag], axis=-1),
                        jnp.stack([x_minus.real, x_minus.imag], axis=-1)], axis=1)
    amps = jnp.stack([amp_plus, amp_minus], axis=1)

    return images, amps


def _ld_radius_nodes(u_amp, rho, n_ld):
    """
    Graded Gauss-Legendre nodes in ``s`` for linear limb darkening.

    JAX port of :func:`bagle.kernels.fspl.ld_radius_nodes` (same nodes).

    Parameters
    ----------
    u_amp : jnp.ndarray, shape (N_times,)
        Source-lens separation (Einstein radii).
    rho : jnp.ndarray, scalar
        Source radius (Einstein radii).
    n_ld : int
        Gauss-Legendre nodes per sub-interval (static).

    Returns
    -------
    s, w : jnp.ndarray, shape (N_times, 2 * n_ld)
        Nodes in ``s = sqrt(1 - r^2/rho^2)`` and weights (sum to 1).
    """
    # Gauss-Legendre on tau in [0, 1] (trace-time constants).
    x, w = np.polynomial.legendre.leggauss(int(n_ld))
    tau = jnp.asarray(0.5 * (x + 1.0))
    w_tau = jnp.asarray(0.5 * w)

    # Kink where the disk edge crosses the lens; 1/2 when outside.
    inside = u_amp < rho
    q2 = jnp.where(inside, (u_amp / rho) ** 2, 0.75)
    s_star = jnp.sqrt(1.0 - q2)[:, None]

    # s = s* -/+ (interval length) * tau^2, graded toward s*.
    s_lo = s_star * (1.0 - tau ** 2)
    w_lo = s_star * 2.0 * tau * w_tau
    s_up = s_star + (1.0 - s_star) * tau ** 2
    w_up = (1.0 - s_star) * 2.0 * tau * w_tau

    return (jnp.concatenate([s_lo, s_up], axis=1),
            jnp.concatenate([w_lo, w_up], axis=1))


def _ld_remainder_nodes(u_amp, rho, n_rem):
    """
    Limb-darkening nodes in ``s`` for the smooth remainder of the disk sums.

    JAX port of :func:`bagle.kernels.fspl.ld_remainder_nodes` (same nodes):
    Gauss-Legendre on each side of the kink with the lens inside the source,
    Gauss-Jacobi in ``t = s^2`` with it outside.

    Parameters
    ----------
    u_amp : jnp.ndarray, shape (N_times,)
        Source-lens separation (Einstein radii).
    rho : jnp.ndarray, scalar
        Source radius (Einstein radii).
    n_rem : int
        Nodes per side of the kink (static).

    Returns
    -------
    s, w : jnp.ndarray, shape (N_times, 2 * n_rem)
        Nodes in ``s`` and weights (sum to 1).
    """
    from scipy.special import roots_jacobi

    # Gauss-Legendre on [0, 1] (trace-time constants).
    x, w = np.polynomial.legendre.leggauss(int(n_rem))
    tau = jnp.asarray(0.5 * (x + 1.0))
    w_tau = jnp.asarray(0.5 * w)

    # Lens inside: split at the kink s* (no grading; the kink is weak).
    inside = u_amp < rho
    s_star = jnp.sqrt(1.0 - jnp.where(inside, (u_amp / rho) ** 2, 0.0))[:, None]
    s_in = jnp.concatenate([s_star * tau, s_star + (1.0 - s_star) * tau], axis=1)
    w_in = jnp.concatenate([s_star * w_tau, (1.0 - s_star) * w_tau], axis=1)

    # Lens outside: Gauss-Jacobi in t = s^2 with weight t^(-1/2).
    xj, wj = roots_jacobi(2 * int(n_rem), 0.0, -0.5)
    s_out = jnp.asarray(np.sqrt(0.5 * (xj + 1.0)))[None, :]
    w_out = jnp.asarray(0.5 * wj / np.sqrt(2.0))[None, :]

    s_nodes = jnp.where(inside[:, None], s_in, s_out)
    w_nodes = jnp.where(inside[:, None], w_in, w_out)

    return s_nodes, w_nodes


def _ld_disk_moments(zeta_c, rho, gamma, n_nodes, n_rem):
    """
    Brightness-weighted (linear limb darkening) disk moments.

    JAX twin of the sums in :func:`bagle.kernels.fspl.green_ld_images_amps`:
    the closed-form parts on ``LD_N_DENSE`` graded nodes per side of the
    kink, the smooth limb-sum remainders on ``2 n_rem`` disks.

    Parameters
    ----------
    zeta_c : jnp.ndarray, complex, shape (N_times,)
        Source centres relative to the lens (Einstein radii).
    rho : jnp.ndarray, scalar
        Source radius (Einstein radii).
    gamma : jnp.ndarray, shape (N_times, 1)
        Linear limb-darkening coefficient per epoch (traced).
    n_nodes : int
        Limb nodes of each remainder sum (static).
    n_rem : int
        Remainder disks per side of the kink (static).

    Returns
    -------
    flux, mom_sum, mom_diff : jnp.ndarray, shape (N_times,)
        Brightness-weighted ``pi rho^2 A``, ``N`` and ``M``.
    """
    n_times = zeta_c.shape[0]
    rho_t = jnp.broadcast_to(rho, (n_times,))
    g = gamma[:, 0]

    # Gradient-safe |zeta_c| (sqrt kept away from 0 in both branches).
    d2 = zeta_c.real ** 2 + zeta_c.imag ** 2
    nonzero = d2 > 0.0
    u_amp = jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, d2, 1.0)), 0.0)

    # Full disk (weight 1 - Gamma).
    flux_c, mom_c, mom_d = _disk_closed_moments(zeta_c, rho_t)
    flux_r, mom_r = _disk_remainder_moments(zeta_c, rho_t, n_nodes)
    flux = (1.0 - g) * (flux_c + flux_r)
    mom_sum = (1.0 - g) * (mom_c + mom_r)
    mom_diff = (1.0 - g) * mom_d

    # Closed-form parts on dense graded nodes; radii floored at 1e-12 rho.
    s_c, w_c = _ld_radius_nodes(u_amp, rho, LD_N_DENSE)
    r_c = rho * jnp.sqrt(jnp.maximum(1.0 - s_c ** 2, 1e-24))
    fc_k, mc_k, md_k = (a.reshape(n_times, -1) for a in _disk_closed_moments(
        jnp.repeat(zeta_c, s_c.shape[1]), r_c.reshape(-1)))
    flux = flux + 1.5 * g * jnp.sum(w_c * fc_k, axis=1)
    mom_sum = mom_sum + 1.5 * g * jnp.sum(w_c * mc_k, axis=1)
    mom_diff = mom_diff + 1.5 * g * jnp.sum(w_c * md_k, axis=1)

    # Smooth remainders on the few remainder disks.
    s_r, w_r = _ld_remainder_nodes(u_amp, rho, n_rem)
    r_r = rho * jnp.sqrt(jnp.maximum(1.0 - s_r ** 2, 1e-24))
    fr_k, mr_k = (a.reshape(n_times, -1) for a in _disk_remainder_moments(
        jnp.repeat(zeta_c, s_r.shape[1]), r_r.reshape(-1), n_nodes))
    flux = flux + 1.5 * g * jnp.sum(w_r * fr_k, axis=1)
    mom_sum = mom_sum + 1.5 * g * jnp.sum(w_r * mr_k, axis=1)

    return flux, mom_sum, mom_diff


@partial(jax.jit, static_argnames=("n_outline", "n_ld"))
def fspl_images_amps(u, rho, n_outline, gamma=None, n_ld=LD_N_REM):
    """
    FSPL branch-split image positions and magnifications (JAX kernel).

    Parameters
    ----------
    u : array_like
        Source-center separations in Einstein radii, shape ``(N_times, 2)``
        or ``(2,)``.
    rho : float
        Source radius in Einstein radii.
    n_outline : int
        Number of fixed limb nodes of the disk integral (JIT static).
    gamma : float or None, optional
        Linear limb-darkening coefficient (Gamma convention). ``None`` is a
        uniform source (one disk per epoch); otherwise the images and
        amplifications are brightness-weighted sums over nested disks, as
        in :func:`bagle.kernels.fspl.green_ld_images_amps` (``2 n_ld + 1``
        limb sums per epoch).
    n_ld : int, optional
        Remainder disks per side of the limb-crossing kink (JIT static).

    Returns
    -------
    images : jnp.ndarray, shape (N_times, 2, 2)
        Light-weighted image positions ``[+, -]`` x ``[E, N]`` relative to
        the lens.
    amps : jnp.ndarray, shape (N_times, 2)
        Image magnifications ``[+, -]`` of the branch split (light outside
        and inside the Einstein ring). Both are non-negative and their sum
        is the total magnification.
    """
    u = jnp.atleast_2d(jnp.asarray(u, dtype=jnp.float64))
    rho = jnp.asarray(rho, dtype=jnp.float64)
    zeta_c = u[:, 0] + 1j * u[:, 1]
    n_times = u.shape[0]

    # Uniform source: one disk per epoch.
    if gamma is None:
        return _disk_images_amps(zeta_c, jnp.broadcast_to(rho, (n_times,)),
                                 n_outline)

    # Linear limb darkening: brightness-weighted moments over nested disks
    # (closed-form parts dense, limb-sum remainders on 2 n_ld disks), then
    # the branch split.
    gamma = jnp.broadcast_to(jnp.asarray(gamma, dtype=jnp.float64),
                             (n_times,))[:, None]
    flux, mom_sum, mom_diff = _ld_disk_moments(zeta_c, rho, gamma, n_outline,
                                               n_ld)

    return _branch_images_amps(flux, mom_sum, mom_diff, zeta_c, rho)


@partial(jax.jit, static_argnames=("n_outline", "n_ld"))
def fspl_magnification_centroid(u, rho, n_outline, gamma=None, n_ld=LD_N_REM):
    """
    FSPL total magnification and flux-weighted centroid (Einstein radii).

    Parameters
    ----------
    u : array_like
        Source-center separations in Einstein radii, shape ``(N_times, 2)``
        or ``(2,)``.
    rho : float
        Source radius in Einstein radii.
    n_outline : int
        Number of fixed limb nodes (JIT static).
    gamma : float or None, optional
        Linear limb-darkening coefficient; ``None`` for a uniform source.
    n_ld : int, optional
        Limb-darkening remainder disks per side of the kink (JIT static).

    Returns
    -------
    mag : jnp.ndarray, shape (N_times,)
        Total finite-source magnification.
    centroid : jnp.ndarray, shape (N_times, 2)
        Light-weighted centroid of both images relative to the lens
        (Einstein radii).
    """
    images, amps = fspl_images_amps(u, rho, n_outline, gamma=gamma, n_ld=n_ld)

    # Total magnification is the sum over the two branches.
    mag = jnp.sum(amps, axis=1)

    # Unresolved centroid: light-weighted mean of the two image positions.
    centroid = jnp.sum(images * amps[:, :, None], axis=1) / mag[:, None]

    return mag, centroid


def fspl_magnification(u, rho, n_outline, gamma=None, n_ld=LD_N_REM):
    """
    FSPL total magnification from separation vectors.

    Parameters
    ----------
    u : array_like
        Source-center separations in Einstein radii, shape ``(N_times, 2)``
        or ``(2,)``.
    rho : float
        Source radius in Einstein radii.
    n_outline : int
        Number of fixed limb nodes.
    gamma : float or None, optional
        Linear limb-darkening coefficient; ``None`` for a uniform source.
    n_ld : int, optional
        Limb-darkening remainder disks per side of the kink.

    Returns
    -------
    mag : jnp.ndarray, shape (N_times,)
        Total finite-source magnification.
    """
    mag, _centroid = fspl_magnification_centroid(u, rho, n_outline,
                                                 gamma=gamma, n_ld=n_ld)

    return mag


def fspl_magnification_from_trajectory(
    t, t0, tE, u0, thetaE_hat, rho, n_outline,
    parallax_vectors=None, piE_E=None, piE_N=None, gamma=None, n_ld=LD_N_REM,
):
    """
    FSPL magnification along a PSPL trajectory (uses ``pspl_u``).

    Parameters
    ----------
    t : array_like
        Observation times in MJD.
    t0 : float
        Time of closest approach (MJD).
    tE : float
        Einstein crossing time (days).
    u0 : array_like
        Closest-approach separation, shape ``(2,)``.
    thetaE_hat : array_like
        Unit vector along relative proper motion, shape ``(2,)``.
    rho : float
        Source radius in Einstein radii.
    n_outline : int
        Static limb sample count.
    parallax_vectors, piE_E, piE_N : optional
        Passed through to :func:`bagle.kernels.jax_physics.pspl_u`.
    gamma : float or None, optional
        Linear limb-darkening coefficient; ``None`` for a uniform source.
    n_ld : int, optional
        Limb-darkening remainder disks per side of the kink.

    Returns
    -------
    mag : jnp.ndarray, shape (N_times,)
        Total finite-source magnification.
    centroid : jnp.ndarray, shape (N_times, 2)
        Flux-weighted centroid relative to the lens (Einstein radii).
    """
    # Reuse the PSPL Einstein-frame trajectory helper.
    u = pspl_u(
        t, t0, tE, u0, thetaE_hat,
        parallax_vectors=parallax_vectors,
        piE_E=piE_E,
        piE_N=piE_N,
    )

    return fspl_magnification_centroid(u, rho, n_outline, gamma=gamma,
                                       n_ld=n_ld)


def fspl_point_source_limit_mag(u):
    """
    Analytic PSPL magnification for tiny-``rho`` regression tests.

    Parameters
    ----------
    u : array_like
        Source-lens separations, shape ``(N_times, 2)``.

    Returns
    -------
    mag : jnp.ndarray, shape (N_times,)
        Point-source magnification.
    """
    return pspl_amplification_from_u(u)


def static_n_outline(*values):
    """
    Number of limb nodes used by the traced FSPL and BFSPL likelihoods.

    Same rule as the host paths, :func:`bagle.kernels.fspl.limb_node_count`:
    ``None`` and ``False`` are skipped, the default is
    :data:`bagle.kernels.fspl.DEFAULT_N_NODES`, and the largest of several
    counts is used (BFSPL primary and secondary share one static compile).

    Parameters
    ----------
    values : int, bool, or None
        Candidate node counts (model ``n_outline`` values).

    Returns
    -------
    n_outline : int
        Number of limb nodes.
    """
    return limb_node_count(*values)


# ---------------------------------------------------------------------------
# Host-model wrappers (pre-traced likelihood path)
# ---------------------------------------------------------------------------


def fspl_photometry_from_model(model, t, filt_idx, pvec):
    """
    Host numpy photometry (finite-source).

    Parameters
    ----------
    model : object
        BAGLE FSPL model instance.
    t : array_like
        Times in MJD.
    filt_idx : int
        Filter index.
    pvec : array_like
        Unused parameter vector (API compatibility).

    Returns
    -------
    mag : ndarray
        Model photometry.
    """
    return np.asarray(model.get_photometry(t, filt_idx=filt_idx), dtype=np.float64)


def fspl_amplification_from_model(model, t, filt_idx, pvec):
    """
    Host numpy amplification (finite-source AMG / CI dispatch).

    Parameters
    ----------
    model : object
        BAGLE FSPL model instance.
    t : array_like
        Times in MJD.
    filt_idx : int
        Filter index.
    pvec : array_like
        Unused parameter vector (API compatibility).

    Returns
    -------
    amp : ndarray
        Total amplification.
    """
    return np.asarray(
        model.get_amplification(t, filt_idx=filt_idx), dtype=np.float64
    )


def fspl_astrometry_from_model(model, t, filt_idx, pvec):
    """
    Host numpy astrometry when the model provides it.

    Parameters
    ----------
    model : object
        BAGLE FSPL model instance.
    t : array_like
        Times in MJD.
    filt_idx : int
        Filter index.
    pvec : array_like
        Unused parameter vector (API compatibility).

    Returns
    -------
    ast : ndarray or None
        Astrometry in arcsec, or ``None`` if unsupported.
    """
    if not getattr(model, "astrometryFlag", False):
        return None

    return np.asarray(model.get_astrometry(t, filt_idx=filt_idx), dtype=np.float64)


def finite_source_image_positions(image_arr) -> np.ndarray:
    """
    Convert AMG complex image positions to ``(N_t, N_img, 2)`` float.

    Parameters
    ----------
    image_arr : array_like
        Host image array (complex or real).

    Returns
    -------
    img : ndarray
        Real East/North image positions.
    """
    img = np.asarray(image_arr)
    if np.iscomplexobj(img):
        return np.stack(
            [np.real(img), np.imag(img)], axis=-1
        ).astype(np.float64, copy=False)
    if getattr(img.dtype, "names", None) is not None:
        return img.view("(2,)float")

    return np.asarray(img, dtype=np.float64)


def fspl_resolved_astrometry_from_model(model, t, filt_idx, pvec):
    """
    Finite-source resolved image positions via the host model.

    Parameters
    ----------
    model : object
        BAGLE FSPL model instance.
    t : array_like
        Times in MJD.
    filt_idx : int
        Filter index.
    pvec : array_like
        Unused parameter vector (API compatibility).

    Returns
    -------
    img : ndarray, shape (N_t, N_sources, N_images, 2)
        Image positions, as :meth:`get_resolved_astrometry`.
    """
    img = model.get_resolved_astrometry(t, filt_idx=filt_idx)

    return np.asarray(img, dtype=np.float64)


def fspl_resolved_amplification_from_model(model, t, filt_idx, pvec):
    """
    Finite-source resolved amplifications via the host model.

    Parameters
    ----------
    model : object
        BAGLE FSPL or BFSPL model instance.
    t : array_like
        Times in MJD.
    filt_idx : int
        Filter index.
    pvec : array_like
        Unused parameter vector (API compatibility).

    Returns
    -------
    amp : ndarray, shape (N_t, N_sources, N_images)
        Resolved amplifications, as :meth:`get_resolved_amplification`.
    """
    amp = model.get_resolved_amplification(t, filt_idx=filt_idx)

    return np.asarray(amp, dtype=np.float64)


def fspl_centroid_shift_from_model(model, t, filt_idx, pvec):
    """
    Finite-source centroid shift (mas) from AMG astrometry minus unlensed.

    Parameters
    ----------
    model : object
        BAGLE FSPL model instance.
    t : array_like
        Times in MJD.
    filt_idx : int
        Filter index.
    pvec : array_like
        Unused parameter vector (API compatibility).

    Returns
    -------
    shift : ndarray or None
        Centroid shift in mas, or ``None`` if astrometry is unsupported.
    """
    if not getattr(model, "astrometryFlag", False):
        return None

    ast = fspl_astrometry_from_model(model, t, filt_idx, pvec)
    unl = np.asarray(
        model.get_astrometry_unlensed(t, filt_idx=filt_idx), dtype=np.float64
    )

    return (ast - unl) * 1e3


# ---------------------------------------------------------------------------
# Traced photometry / astrometry (milestone c)
# ---------------------------------------------------------------------------


def fspl_photometry(
    t, t0, tE, u0, thetaE_hat, rho, n_outline, mag_src, b_sff=None,
    parallax_vectors=None, piE_E=None, piE_N=None, gamma=None, n_ld=LD_N_REM,
):
    """
    Unresolved FSPL magnitudes along a PSPL trajectory.

    Parameters
    ----------
    t : array_like
        Observation times in MJD.
    t0 : float
        Time of closest approach (MJD).
    tE : float
        Einstein crossing time (days).
    u0 : array_like
        Closest-approach separation, shape ``(2,)``.
    thetaE_hat : array_like
        Unit vector along relative proper motion, shape ``(2,)``.
    rho : float
        Source radius in Einstein radii.
    n_outline : int
        Static limb sample count (JIT-static).
    mag_src : float
        Unlensed source magnitude.
    b_sff : float or None, optional
        Source flux fraction.
    parallax_vectors, piE_E, piE_N : optional
        Passed through to :func:`fspl_magnification_from_trajectory`.
    gamma : float or None, optional
        Linear limb-darkening coefficient; ``None`` for a uniform source.
    n_ld : int, optional
        Limb-darkening remainder disks per side of the kink.

    Returns
    -------
    mag : jnp.ndarray, shape (N_times,)
        Unresolved model magnitudes.
    """
    # Finite-source magnification along the Einstein-frame trajectory.
    amp, _centroid = fspl_magnification_from_trajectory(
        t, t0, tE, u0, thetaE_hat, rho, n_outline,
        parallax_vectors=parallax_vectors,
        piE_E=piE_E,
        piE_N=piE_N,
        gamma=gamma,
        n_ld=n_ld,
    )

    return pspl_photometry_from_amp(amp, mag_src, b_sff=b_sff)


def fspl_log_likely_photometry(
    t, t0, tE, u0, thetaE_hat, rho, n_outline, mag_src, b_sff,
    mag_obs, mag_err, parallax_vectors=None, piE_E=None, piE_N=None,
    gp_params=None, fixed_jitter=True, gamma=None, n_ld=LD_N_REM,
):
    """
    FSPL photometric Gaussian log-likelihood (traced).

    Parameters
    ----------
    t, t0, tE, u0, thetaE_hat, rho, n_outline, mag_src, b_sff
        Forward-model arguments for :func:`fspl_photometry`.
    mag_obs, mag_err : array_like
        Observed magnitudes and uncertainties.
    parallax_vectors, piE_E, piE_N : optional
        Parallax inputs for the trajectory.
    gp_params : optional
        If set, use the GP photometric likelihood instead of i.i.d. Gaussian.
    fixed_jitter : bool, optional
        Passed to the GP path when ``gp_params`` is not None.
    gamma : float or None, optional
        Linear limb-darkening coefficient; ``None`` for a uniform source.
    n_ld : int, optional
        Limb-darkening remainder disks per side of the kink.

    Returns
    -------
    lnL : float
        Summed log-likelihood.
    """
    mag_model = fspl_photometry(
        t, t0, tE, u0, thetaE_hat, rho, n_outline, mag_src, b_sff=b_sff,
        parallax_vectors=parallax_vectors, piE_E=piE_E, piE_N=piE_N,
        gamma=gamma, n_ld=n_ld,
    )

    if gp_params is None:
        lnL = gaussian_log_likelihood_sum(mag_model, mag_obs, mag_err)
    else:
        from bagle.kernels.gp import gp_log_likely_photometry

        lnL = gp_log_likely_photometry(
            t, mag_obs, mag_err, mag_model, gp_params,
            fixed_jitter=fixed_jitter,
        )

    return lnL


def fspl_astrometry(
    t, t0, xS0, xL0, muS, muL, thetaE_amp, rho, n_outline, mag_src, b_sff,
    parallax_vectors=None, piS=None, piL=None, pi_ref=None, gamma=None,
    n_ld=LD_N_REM,
):
    """
    FSPL flux-weighted unresolved sky centroid (arcsec).

    Parameters
    ----------
    t : array_like
        Observation times in MJD.
    t0 : float
        Reference time (MJD).
    xS0, xL0 : array_like
        Source and lens sky positions at ``t0`` (arcsec), shape ``(2,)``.
    muS, muL : array_like
        Proper motions (mas/yr), shape ``(2,)``.
    thetaE_amp : float
        Einstein radius (mas).
    rho : float
        Source radius in Einstein radii.
    n_outline : int
        Static limb sample count.
    mag_src : float
        Unlensed source magnitude (sets the source flux scale).
    b_sff : float
        Source flux fraction; lens flux is clipped at zero for astrometry.
    parallax_vectors, piS, piL, pi_ref : optional
        Parallax table and amplitudes (mas), matching PSPL astrometry.
    gamma : float or None, optional
        Linear limb-darkening coefficient; ``None`` for a uniform source.
    n_ld : int, optional
        Limb-darkening remainder disks per side of the kink.

    Returns
    -------
    pos : jnp.ndarray, shape (N_times, 2)
        Unresolved East/North centroid (arcsec).
    """
    t = jnp.asarray(t, dtype=jnp.float64).reshape(-1)
    dt = ((t - t0) / 365.25).reshape(-1, 1)

    # Unlensed source and lens tracks (arcsec); mu in mas/yr.
    xS = xS0.reshape(1, 2) + dt * muS.reshape(1, 2) * 1e-3
    xL = xL0.reshape(1, 2) + dt * muL.reshape(1, 2) * 1e-3

    if parallax_vectors is not None:
        pvec = jnp.asarray(parallax_vectors, dtype=jnp.float64)
        xS = xS + piS * pvec * 1e-3
        xL = xL + piL * pvec * 1e-3
        if pi_ref is not None:
            shift = jnp.asarray(pi_ref, dtype=jnp.float64) * pvec * 1e-3
            xS = xS + shift
            xL = xL + shift

    # Einstein-frame separation and finite-source images / amps.
    thetaE_as = thetaE_amp * 1e-3
    u_vec = (xS - xL) / thetaE_as
    images, amps = fspl_images_amps(u_vec, rho, n_outline, gamma=gamma,
                                    n_ld=n_ld)

    # Absolute image positions on the sky (arcsec).
    img_sky = xL[:, None, :] + images * thetaE_as

    # Lens flux clipped at zero; photometry keeps the unclipped blend.
    fS = mag2flux_jax(mag_src)
    fL = lens_flux_for_astrometry_jax(fS, b_sff)
    # Signed image weights (the ring's hole is subtracted when the lens is
    # inside the source).
    ftot = fL + jnp.sum(fS * amps, axis=1)

    # Flux-weighted centroid of lensed images plus luminous lens.
    pos = jnp.sum(img_sky * (fS * amps)[:, :, None], axis=1)
    pos = pos + fL * xL
    pos = pos / ftot[:, None]

    return pos


def fspl_log_likely_astrometry(
    t, t0, xS0, xL0, muS, muL, thetaE_amp, rho, n_outline, mag_src, b_sff,
    x_obs, y_obs, x_err, y_err, parallax_vectors=None, piS=None, piL=None,
    pi_ref=None, gamma=None, n_ld=LD_N_REM, scan_angle=None,
):
    """
    FSPL absolute-astrometry Gaussian log-likelihood (traced).

    Parameters
    ----------
    t, t0, xS0, xL0, muS, muL, thetaE_amp, rho, n_outline, mag_src, b_sff
        Forward-model arguments for :func:`fspl_astrometry`.
    x_obs, y_obs, x_err, y_err : array_like
        Observed East/North positions and uncertainties (arcsec).
    parallax_vectors, piS, piL, pi_ref : optional
        Parallax inputs for the sky tracks.
    gamma : float or None, optional
        Linear limb-darkening coefficient; ``None`` for a uniform source.
    n_ld : int, optional
        Limb-darkening remainder disks per side of the kink.
    scan_angle : array_like or None, optional
        Gaia scan angle per epoch (degrees) for along-scan-only data
        (``y_obs`` and ``y_err`` None); see
        :func:`bagle.kernels.jax_physics.astrometry_in_data_frame`.

    Returns
    -------
    lnL : float
        Summed Gaussian log-likelihood.
    """
    pos_model = fspl_astrometry(
        t, t0, xS0, xL0, muS, muL, thetaE_amp, rho, n_outline, mag_src, b_sff,
        parallax_vectors=parallax_vectors, piS=piS, piL=piL, pi_ref=pi_ref,
        gamma=gamma, n_ld=n_ld,
    )

    return gaussian_astrometry_log_likelihood_sum(
        pos_model, x_obs, y_obs, x_err, y_err, scan_angle=scan_angle
    )
