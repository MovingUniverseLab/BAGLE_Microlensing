"""
Point-source binary-lens (PSBL) images: NumPy root solver.

Solves the binary-lens equation for the image positions of point sources.
The quintic is built in the cancellation-free frame of Wang, Wang & Dong
(2025, ApJS 276, 40), solved for all epochs at once through companion-matrix
eigenvalues, and polished on the polynomial. Each epoch keeps 3 or 5 images.

Used by the PSBL and BSBL classes of ``bagle.model`` and ``bagle.model_jax``,
and by the finite-source (FSBL) contour integrals, which solve for the images
of points on the source limb. The JAX versions are in ``bagle.kernels.jax_physics``.

All coordinates are complex ``East + i North``. Lengths and masses may be in
any units where a lens of mass ``m`` has Einstein radius ``sqrt(m)``.
"""
from __future__ import annotations

import numpy as np

# Floor on |J| and lens-equation residuals so derivatives stay finite.
_EPS = 1e-15
_ROOT_TOL = 1e-10
_N_IMG = 5


def kappa_jac(z, z1, z2, m1, m2):
    """
    Complex deflection derivative ``kappa`` and Jacobian determinant.

    ``kappa = sum_i m_i / (z - z_i)^2`` and ``J = 1 - |kappa|^2``.

    Parameters
    ----------
    z : array_like, complex
        Image position(s).
    z1, z2 : complex or array_like, complex
        Lens positions.
    m1, m2 : float or array_like
        Lens masses.

    Returns
    -------
    kappa : ndarray, complex
        Same shape as ``z``.
    jac : ndarray, float
        Jacobian determinant, same shape as ``z``.
    """
    z = np.asarray(z, dtype=complex)
    # Avoid 0/0 at the lens positions (unused / nan slots).
    d1 = z - z1
    d2 = z - z2
    d1 = np.where(np.isfinite(z) & (np.abs(d1) >= _EPS), d1, _EPS + 0j)
    d2 = np.where(np.isfinite(z) & (np.abs(d2) >= _EPS), d2, _EPS + 0j)
    with np.errstate(invalid="ignore", divide="ignore"):
        kappa = m1 / d1 ** 2 + m2 / d2 ** 2
    kappa = np.where(np.isfinite(z), kappa, 0.0 + 0j)
    jac = 1.0 - np.abs(kappa) ** 2

    return kappa, jac


def lens_map(z, z1, z2, m1, m2):
    """
    Binary lens map ``zeta(z) = z - conj(sum m_i / (z - z_i))``.

    Parameters
    ----------
    z : array_like, complex
        Image position(s).
    z1, z2 : complex or array_like, complex
        Lens positions.
    m1, m2 : float or array_like
        Lens masses.

    Returns
    -------
    zeta : ndarray, complex
        Source position(s) corresponding to ``z``.
    """
    z = np.asarray(z, dtype=complex)
    alpha = m1 / (z - z1) + m2 / (z - z2)

    return z - np.conjugate(alpha)


def stable_frame(z1, z2, m1, m2):
    """
    Frame of the cancellation-free binary-lens quintic.

    NumPy twin of :func:`bagle.kernels.jax_physics.stable_frame` (Wang, Wang & Dong
    2025, Eq. 6): origin at the centre of mass, lens axis along the real
    axis, lengths in the Einstein radius of the total mass, heavier lens
    ``a`` at ``-s f_b`` and lighter lens ``b`` at ``+s f_a``.

    Parameters
    ----------
    z1, z2 : complex or ndarray, complex
        Lens positions.
    m1, m2 : float or ndarray
        Lens masses (fractions or any common unit).

    Returns
    -------
    cm : complex or ndarray
        Centre of mass in the input frame.
    e_hat : complex or ndarray
        Unit vector from the heavier to the lighter lens.
    s : float or ndarray
        Lens separation in units of ``L``.
    f_a, f_b : float or ndarray
        Heavier and lighter mass fractions.
    L : float or ndarray
        Length unit, ``sqrt(m1 + m2)`` (1 for mass fractions).
    """
    # Label the lighter lens 'b' (it sits at the polynomial origin).
    light2 = m2 <= m1
    z_a = np.where(light2, z1, z2)
    z_b = np.where(light2, z2, z1)
    m_a = np.where(light2, m1, m2)
    m_b = np.where(light2, m2, m1)

    # Mass fractions and the Einstein radius of the total mass.
    m_tot = m_a + m_b
    f_a = m_a / m_tot
    f_b = m_b / m_tot
    L = np.sqrt(m_tot)

    # Separation (units of L), axis direction and centre of mass.
    sep = z_b - z_a
    s = np.abs(sep) / L
    e_hat = sep / np.abs(sep)
    cm = f_a * z_a + f_b * z_b

    return cm, e_hat, s, f_a, f_b, L


def stable_quintic_coeffs(zeta, s, f_a, f_b):
    """
    Cancellation-free binary-lens quintic coefficients.

    NumPy twin of :func:`bagle.kernels.jax_physics.stable_quintic_coeffs`: Wang,
    Wang & Dong (2025, ApJS 276, 40), Eq. 6, as implemented in Twinkle
    (``yield_lens_coef``). The polynomial is in ``eta = z - s f_a``, the
    image position relative to the lighter lens, in the frame of
    :func:`stable_frame`.

    Parameters
    ----------
    zeta : ndarray, complex, shape (N,)
        Source positions in the stable frame.
    s : float
        Lens separation (frame units).
    f_a, f_b : float
        Heavier and lighter mass fractions.

    Returns
    -------
    coeffs : ndarray, complex, shape (N, 6)
        ``[c5, c4, c3, c2, c1, c0]`` (high degree first).
    """
    # Source relative to the lighter lens and the paper's helper terms:
    # v_c = conj(y) + s and v_p = 1 + s conj(y).
    y = zeta - s * f_a
    y_bar = np.conj(y)
    y_re = y.real
    y_im = y.imag
    y_abs2 = y_re * y_re + y_im * y_im
    t0 = f_b * s
    v_c = np.conj(zeta) + t0
    v_p = (1.0 - s * s) + s * v_c

    # Coefficients high degree first; every term in c2 is O(q).
    c5 = -y_bar * v_c
    c4 = (y_abs2 - 1.0 - 2.0 * s * y_bar) * v_c + t0
    c3 = ((2.0 * y - s) * (v_p * v_c + 2j * y_im - t0)
          + (t0 - y) * 4j * y_im)
    c2 = (v_p.real * (v_p.real * v_c.real + 1j * y_im * (1.0 - s * y_re))
          + s * y_im * y_im * (2.0 + s * v_c)
          + t0 * (2.0 * y_abs2 + s * (-y_re + 3j * y_im) - 1.0))
    c1 = t0 * ((s + 2.0 * y) * v_p + s * (2j * s * y_im - f_b))
    c0 = t0 * t0 * y

    return np.stack([c5, c4, c3, c2, c1, c0], axis=-1)


def _poly_newton(coeffs, roots, n_iter=2):
    """
    Newton polish of quintic roots on the polynomial itself.

    Polishing on the polynomial keeps each root's identity. (A Newton step
    on the lens equation can pull a ghost root onto a nearby real image and
    count that image twice.)

    Parameters
    ----------
    coeffs : ndarray, complex, shape (N, 6)
        Coefficients, high degree first.
    roots : ndarray, complex, shape (N, 5)
        Roots to polish.
    n_iter : int, optional
        Number of Newton steps.

    Returns
    -------
    roots : ndarray, complex, shape (N, 5)
        Polished roots.
    """
    # Derivative coefficients 5 c5, 4 c4, ..., c1.
    d_coeffs = coeffs[:, :-1] * np.arange(_N_IMG, 0, -1)

    for _ in range(int(n_iter)):
        # Horner evaluation of p and p' at every root; shape (N, 5).
        p = np.zeros_like(roots)
        for k in range(_N_IMG + 1):
            p = p * roots + coeffs[:, k:k + 1]
        dp = np.zeros_like(roots)
        for k in range(_N_IMG):
            dp = dp * roots + d_coeffs[:, k:k + 1]

        # Newton step, skipped where p' vanishes.
        step = np.where(dp != 0, p / np.where(dp != 0, dp, 1.0), 0.0)
        roots = roots - step

    return roots


def _companion_roots(coeffs):
    """
    Roots of monic quintics via companion-matrix eigenvalues.

    Parameters
    ----------
    coeffs : ndarray, complex, shape (N, 6)
        ``[a5, a4, ..., a0]`` per polynomial.

    Returns
    -------
    roots : ndarray, complex, shape (N, 5)
        Roots per polynomial; NaN rows where the coefficients are not finite
        (e.g. NaN lens geometry), so bad inputs propagate instead of raising.
    """
    a5 = coeffs[:, 0]
    # Avoid divide-by-zero for degenerate polynomials.
    a5_safe = np.where(np.abs(a5) < _EPS, _EPS + 0j, a5)
    with np.errstate(invalid='ignore', divide='ignore'):
        c = -coeffs[:, 1:] / a5_safe[:, None]

    n = coeffs.shape[0]
    C = np.zeros((n, 5, 5), dtype=complex)
    C[:, 0, :] = c
    C[:, 1, 0] = 1.0
    C[:, 2, 1] = 1.0
    C[:, 3, 2] = 1.0
    C[:, 4, 3] = 1.0

    # eigvals raises on NaN / inf; solve only the finite rows.
    good = np.all(np.isfinite(c), axis=1)
    if np.all(good):
        return np.linalg.eigvals(C)
    roots = np.full((n, 5), np.nan + 1j * np.nan)
    if np.any(good):
        roots[good] = np.linalg.eigvals(C[good])

    return roots


def _newton_polish(z, w, z1, z2, m1, m2, n_iter=2):
    """
    Newton polish of image roots using the linearized lens map.

    Parameters
    ----------
    z : ndarray, complex, shape (N, 5)
        Candidate image positions.
    w : ndarray, complex, shape (N,)
        True source positions.
    z1, z2 : complex
        Lens positions.
    m1, m2 : float
        Lens masses.
    n_iter : int, optional
        Number of Newton steps.

    Returns
    -------
    z : ndarray, complex, shape (N, 5)
        Polished roots.
    """
    for _ in range(int(n_iter)):
        zeta = lens_map(z, z1, z2, m1, m2)
        delta = w[:, None] - zeta
        kappa, jac = kappa_jac(z, z1, z2, m1, m2)
        jac_safe = np.where(np.abs(jac) < _EPS, _EPS, jac)
        dz = (delta - np.conjugate(kappa) * np.conjugate(delta)) / jac_safe
        z = z + dz

    return z


def physical_root_mask(z, w, z1, z2, m1, m2, tol):
    """
    Which of the five quintic roots are physical binary-lens images.

    NumPy twin of :func:`bagle.kernels.jax_physics.physical_root_mask`: roots are
    ranked by the length of the Newton step onto the lens equation; the
    three best are physical and the last two only together, when both pass
    ``tol``. The count is always 3 or 5.

    Parameters
    ----------
    z : ndarray, complex, shape (N, 5)
        Candidate roots.
    w : ndarray, complex, shape (N,)
        Source positions.
    z1, z2 : complex
        Lens positions.
    m1, m2 : float
        Lens masses.
    tol : float or ndarray, shape (N,)
        Tolerance on the Newton step length (relative to ``max(1, |z|)``).

    Returns
    -------
    good : ndarray, bool, shape (N, 5)
        True for physical images.
    """
    # Source-plane residual delta and the lens-map derivative kappa.
    d1 = z - z1
    d2 = z - z2
    with np.errstate(invalid='ignore', divide='ignore'):
        delta = w[:, None] - (z - m1 / np.conj(d1) - m2 / np.conj(d2))
        kappa = m1 / (d1 * d1) + m2 / (d2 * d2)
        jac = 1.0 - (kappa.real ** 2 + kappa.imag ** 2)
        jac = np.where(np.abs(jac) < 1e-300, 1e-300, jac)

        # Newton step length onto the lens equation, relative to max(1, |z|).
        step = np.abs((delta - np.conj(kappa) * np.conj(delta)) / jac)
        step = step / np.maximum(1.0, np.abs(z))
    step = np.where(np.isfinite(step), step, np.inf)

    # Rank the roots: three best always physical, the last two as a pair.
    order = np.argsort(step, axis=1)
    rank = np.argsort(order, axis=1)
    worst = np.take_along_axis(step, order[:, 4:5], axis=1)
    pair_ok = worst <= np.reshape(tol, (-1, 1))

    return (rank < 3) | pair_ok


def binary_images(w, z1, z2, m1, m2, root_tol=_ROOT_TOL, n_polish=2,
                  check_sols=True):
    """
    Physical binary-lens images of source points (Witt quintic).

    Parameters
    ----------
    w : array_like, complex, shape (N,)
        Source positions (Einstein radii).
    z1, z2 : complex or ndarray, complex, shape (N,)
        Lens positions; arrays give one position per epoch.
    m1, m2 : float or ndarray, shape (N,)
        Lens masses.
    root_tol : float or ndarray, shape (N,), optional
        Tolerance on the Newton step onto the lens equation, for the
        fourth and fifth images (see :func:`physical_root_mask`).
    n_polish : int, optional
        Newton polish iterations on the polynomial after the
        companion-matrix solve.
    check_sols : bool, optional
        If False, return all five roots without dropping unphysical ones.

    Returns
    -------
    z_img : ndarray, complex, shape (N, 5)
        Image positions; unused slots are ``nan``.
    parity : ndarray, float, shape (N, 5)
        ``sign(J)`` for physical images (0 in unused slots).
    n_phys : ndarray of int, shape (N,)
        Number of physical images (3 or 5 when the solve succeeds).
    """
    w = np.atleast_1d(np.asarray(w, dtype=complex)).reshape(-1)
    n = w.size
    if n == 0:
        return (np.zeros((0, _N_IMG), dtype=complex),
                np.zeros((0, _N_IMG), dtype=float),
                np.zeros(0, dtype=int))

    # Quintic in the cancellation-free frame (Wang, Wang & Dong 2025):
    # rotate and shift so the lighter lens sits at the polynomial origin.
    cm, e_hat, s, f_a, f_b, L = stable_frame(z1, z2, m1, m2)
    zeta_frame = np.conj(e_hat) * (w - cm) / L
    coeffs = stable_quintic_coeffs(zeta_frame, s, f_a, f_b)

    # Roots eta = z - s f_a; polish on the polynomial, then back to the
    # input frame and units.
    eta = _companion_roots(coeffs)
    eta = _poly_newton(coeffs, eta, n_iter=n_polish)
    cm, e_hat, s, f_a, L = [np.reshape(val, (-1, 1))
                            for val in (cm, e_hat, s, f_a, L)]
    z_img = cm + e_hat * L * (eta + s * f_a)

    # Lens parameters as columns, to broadcast over the five roots.
    z1, z2, m1, m2 = [np.reshape(val, (-1, 1)) for val in (z1, z2, m1, m2)]

    # Physical images: ranked by the Newton step onto the lens equation
    # (always 3 or 5 images; see physical_root_mask).
    good = physical_root_mask(z_img, w, z1, z2, m1, m2,
                              np.maximum(root_tol, 1e-8))

    # One Newton step on the lens equation for the physical images only
    # (matches the traced kernel's differentiable step).
    z_img = np.where(good, _newton_polish(z_img, w, z1, z2, m1, m2, n_iter=1),
                     z_img)

    # Drop near-duplicate roots (eigvals can repeat).
    for i in range(_N_IMG):
        for j in range(i + 1, _N_IMG):
            close = good[:, i] & good[:, j] & (
                np.abs(z_img[:, i] - z_img[:, j]) < 1e-8)
            good[close, j] = False

    _, jac = kappa_jac(z_img, z1, z2, m1, m2)
    parity = np.where(good, np.sign(jac.real), 0.0)
    z_out = np.where(good, z_img, np.nan + 0j) if check_sols else z_img
    n_phys = good.sum(axis=1).astype(int)

    return z_out, parity, n_phys
