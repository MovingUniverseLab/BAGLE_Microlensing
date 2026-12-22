"""
Phase 7 of ``docs/dev/finite_source_kernels.md``: BAGLE against other codes.

Compares BAGLE's finite-source kernels with VBMicrolensing, microlux,
microJAX, MulensModel and pyLIMA. "BAGLE NumPy" is the kernel behind the
``model.py`` FSPL classes and the ``model_jax`` FSBL host methods
(``model.py`` has no FSBL classes). "BAGLE JAX" is the traced kernel behind
the ``model_jax`` likelihoods and the ``model_jax`` FSPL host methods;
"BAGLE JAX tiered" adds the hexadecapole tier with the fitter's choice of
K. The script makes:

1. FSPL magnification and centroid against the Lee et al. quadrature
   reference (``f7_fspl_external.png``).
2. FSBL magnification and centroid on four caustic tracks against
   VBMicrolensing at tight tolerance (``f8_fsbl_external.png``).
3. FSBL gradients along one track against finite differences of
   VBMicrolensing (``f9_fsbl_gradients.png``).
4. Cost per epoch of the value and of value plus gradient
   (``f10_timing.png``).
5. Resolved image outlines and per-image magnifications against
   VBMicrolensing ``ImageContours`` (``f11_fsbl_resolved.png``).
6. FSPL per-image (branch split) magnifications and positions against the
   quadrature reference; BAGLE only, since no external code returns them
   (``f12_fspl_resolved.png``).

The numbers behind each figure are written to ``compare_external.json``
next to the figures. External packages are optional: a missing package is
skipped. Run from the repository root:

    PYTHONPATH=src python docs/dev/finite_source_kernels/scripts/compare_external.py

All positions are in Einstein radii. The FSBL frame is the binary centre of
mass with the primary on the negative real axis (VBMicrolensing,
microlux and microJAX use the same frame; checked numerically).
"""
from __future__ import annotations

import importlib
import json
import time
from pathlib import Path

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad

from bagle import fsbl_contour
from bagle import fspl_contour
from bagle.jax import fsbl_contour as fsbl_jax
from bagle.jax import fspl as fspl_jax

OUT_DIR = Path(__file__).resolve().parents[1]

# FSPL limb nodes used by the models (``n_outline`` default).
N_FSPL = 50

# FSBL epochs per track, and epochs for the timing runs.
N_TRACK = 300
N_TIMING = (100, 1000)

# Colours: one per code, fixed across figures.
COLORS = {
    'BAGLE NumPy': '#1f77b4',
    'BAGLE JAX': '#d62728',
    'BAGLE JAX tiered': '#ff7f0e',
    'VBMicrolensing': '#2ca02c',
    'microlux': '#9467bd',
    'microJAX': '#8c564b',
    'MulensModel': '#e377c2',
    'pyLIMA': '#7f7f7f',
}


def optional_import(name):
    """
    Import a module, or return None when it is not installed.

    Parameters
    ----------
    name : str
        Module name.

    Returns
    -------
    module : module or None
    """
    try:
        return importlib.import_module(name)
    except ImportError:
        print(f'  {name} not installed; skipped')
        return None


def package_versions():
    """
    Versions of every code in the comparison.

    Returns
    -------
    versions : dict
        Package name to version string (``'missing'`` if not installed).
    """
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for dist in ('VBMicrolensing', 'microlux', 'microjaxx', 'MulensModel',
                 'pyLIMA', 'jax'):
        try:
            versions[dist] = version(dist)
        except PackageNotFoundError:
            versions[dist] = 'missing'

    return versions


# ---------------------------------------------------------------------------
# FSPL
# ---------------------------------------------------------------------------


def lee_reference(d, rho):
    """
    Uniform-disk FSPL magnification and centroid by adaptive quadrature.

    Same reference as ``tests/test_fspl_kernel.py``: radial antiderivatives
    of the point-lens magnification and first moment integrated between
    the limb crossings of each ray from the lens (Lee et al. 2009, 2010).

    Parameters
    ----------
    d : float
        Lens-to-disk-centre distance, ``d > 0``.
    rho : float
        Disk radius.

    Returns
    -------
    mag : float
        Total magnification.
    cen : float
        Centroid distance from the lens along the lens-to-centre direction.
    """
    # Radial antiderivatives of the magnification and the first moment.
    def G(r):
        return 0.5 * r * np.sqrt(r * r + 4.0)

    def H(r):
        S = np.sqrt(r * r + 4.0)
        return (S - 2.0) * (S + 1.0) ** 2 / 3.0

    opts = dict(epsabs=0.0, epsrel=1e-13, limit=400)

    if d < rho:
        # Lens inside: each ray leaves the disk once.
        def r_plus(t):
            return d * np.cos(t) + np.sqrt(rho ** 2 - (d * np.sin(t)) ** 2)

        area_int = quad(lambda t: G(r_plus(t)), 0.0, np.pi, **opts)[0]
        mom_int = quad(lambda t: H(r_plus(t)) * np.cos(t), 0.0, np.pi, **opts)[0]
    else:
        # Lens outside: sin(theta) = k sin(t) removes the edge singularity.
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

    # Both halves of the disk contribute equally.
    area = np.pi * rho ** 2
    mag = 2.0 * area_int / area
    cen = 2.0 * mom_int / (area * mag)

    return mag, cen


def fspl_codes(u, rho):
    """
    FSPL magnification and centroid from every available code.

    Parameters
    ----------
    u : ndarray, float, shape (N,)
        Lens-to-source-centre distances (> 0).
    rho : float
        Source radius.

    Returns
    -------
    mags : dict
        Code name to magnification, shape (N,).
    cens : dict
        Code name to centroid distance from the lens, shape (N,); only
        codes with astrometry.
    """
    mags, cens = {}, {}

    # BAGLE NumPy: branch-split kernel (sum of the two images).
    images, amps = fspl_contour.green_limb_images_amps(u + 0j, rho, N_FSPL)
    mags['BAGLE NumPy'] = amps.sum(axis=1)
    cens['BAGLE NumPy'] = ((images[:, :, 0] * amps).sum(axis=1)
                              / mags['BAGLE NumPy'])

    # BAGLE JAX: traced kernel, centroid as [E, N].
    u_vec = jnp.stack([jnp.asarray(u), jnp.zeros(u.size)], axis=-1)
    mag_j, cen_j = fspl_jax.fspl_magnification_centroid(u_vec, rho, N_FSPL)
    mags['BAGLE JAX'] = np.asarray(mag_j)
    cens['BAGLE JAX'] = np.asarray(cen_j)[:, 0]

    # VBMicrolensing ESPLMag2 with astrometry (astrox1 from the lens).
    VBM = optional_import('VBMicrolensing')
    if VBM is not None:
        vbm = VBM.VBMicrolensing()
        vbm.Tol, vbm.RelTol, vbm.astrometry = 1e-8, 1e-9, True
        a, x = np.empty(u.size), np.empty(u.size)
        for i, ui in enumerate(u):
            a[i] = vbm.ESPLMag2(ui, rho)
            x[i] = vbm.astrox1
        mags['VBMicrolensing'], cens['VBMicrolensing'] = a, x

    # MulensModel: Lee et al. (2009) uniform source, u0 = 0 so u = |t|.
    mm = optional_import('MulensModel')
    if mm is not None:
        model = mm.Model({'t_0': 0.0, 'u_0': 0.0, 't_E': 1.0, 'rho': rho})
        model.set_magnification_methods(
            [-1e3, 'finite_source_uniform_Lee09', 1e3])
        mags['MulensModel'] = np.asarray(model.get_magnification(u))

    # pyLIMA: Yoo et al. (2004) approximation, uniform source.
    pyl = optional_import('pyLIMA.magnification.magnification_FSPL')
    if pyl is not None:
        mags['pyLIMA'] = np.asarray(pyl.magnification_FSPL_Yoo(
            u, np.zeros(u.size), rho, 0.0))

    # microJAX: FFT (fastlens) uniform disk.
    mjf = optional_import('microjax.fastlens.mag_fft')
    if mjf is not None:
        mags['microJAX'] = np.asarray(mjf.magnification_disk().A(u, rho))

    return mags, cens


def run_fspl():
    """
    FSPL figure and error summary for two source radii.

    Returns
    -------
    summary : dict
        Maximum errors per code and source radius.
    """
    summary = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)

    for col, rho in enumerate((0.01, 0.1)):
        # Distances from inside the disk to well outside, dense at the limb.
        x = np.sort(np.concatenate([np.linspace(0.02, 5.0, 200),
                                    1 + np.geomspace(1e-5, 1e-1, 10),
                                    1 - np.geomspace(1e-5, 1e-1, 10)]))
        u = x * rho

        # Reference values.
        ref = np.array([lee_reference(ui, rho) for ui in u])
        mags, cens = fspl_codes(u, rho)

        summary[f'rho={rho}'] = {}
        for name, mag in mags.items():
            err_mag = np.abs(mag / ref[:, 0] - 1)
            axes[0, col].semilogy(x, np.maximum(err_mag, 1e-17), '.-', ms=3,
                                  lw=0.8, color=COLORS[name], label=name)
            entry = {'max_rel_mag_err': float(err_mag.max())}
            if name in cens:
                err_cen = np.abs(cens[name] - ref[:, 1])
                axes[1, col].semilogy(x, np.maximum(err_cen, 1e-17), '.-',
                                      ms=3, lw=0.8, color=COLORS[name])
                entry['max_cen_err'] = float(err_cen.max())
            summary[f'rho={rho}'][name] = entry

        axes[0, col].set_title(rf'FSPL, $\rho={rho}$')
        axes[1, col].set_xlabel(r'$u/\rho$')

    axes[0, 0].set_ylabel(r'$|A/A_{\rm ref}-1|$')
    axes[1, 0].set_ylabel(r'$|X-X_{\rm ref}|$ ($\theta_E$)')
    axes[0, 1].legend(fontsize=7, ncol=2)
    for ax in axes.flat:
        ax.axvline(1.0, color='0.8', lw=0.8, zorder=0)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'f7_fspl_external.png', dpi=130)
    plt.close(fig)

    return summary


def fspl_branch_reference(u, rho):
    """
    Branch-split FSPL per-image values from the quadrature reference.

    The light-weighted first moment N comes from ``lee_reference``; the
    parity-weighted moment M is closed form (note section 2). Then
    ``A_+- = (A +- 1) / 2`` and ``X_+- = (N +- M) / (2 pi rho^2 A_+-)``.

    Parameters
    ----------
    u : ndarray, float, shape (N,)
        Lens-to-source-centre distances (> 0), source on the +x axis.
    rho : float
        Source radius.

    Returns
    -------
    amps : ndarray, shape (N, 2)
        Image magnifications ``[+, -]``.
    pos : ndarray, shape (N, 2)
        Image x positions ``[+, -]`` relative to the lens (the images lie
        on the lens-source axis).
    """
    # Totals from the quadrature.
    ref = np.array([lee_reference(ui, rho) for ui in u])
    mag, cen = ref[:, 0], ref[:, 1]

    # First moment N and closed-form M (both along x).
    area = np.pi * rho ** 2
    mom_n = cen * area * mag
    mom_m = area * u + np.where(u < rho, np.pi * u, area / u)

    # Branch split.
    amps = np.stack([0.5 * (mag + 1), 0.5 * (mag - 1)], axis=1)
    pos = np.stack([0.5 * (mom_n + mom_m) / (area * amps[:, 0]),
                    0.5 * (mom_n - mom_m) / (area * amps[:, 1])], axis=1)

    return amps, pos


def run_fspl_resolved():
    """
    FSPL per-image (branch split) values against the quadrature reference.

    No external code returns FSPL per-image values, so only BAGLE's NumPy
    and JAX kernels are compared, on the same distances as ``run_fspl``.

    Returns
    -------
    summary : dict
        Maximum per-image errors per kernel and source radius.
    """
    summary = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)

    for col, rho in enumerate((0.01, 0.1)):
        # Same distances as run_fspl: inside the disk to well outside.
        x = np.sort(np.concatenate([np.linspace(0.02, 5.0, 200),
                                    1 + np.geomspace(1e-5, 1e-1, 10),
                                    1 - np.geomspace(1e-5, 1e-1, 10)]))
        u = x * rho
        amps_ref, pos_ref = fspl_branch_reference(u, rho)

        # BAGLE per-image values; image x positions are column 0.
        images_n, amps_n = fspl_contour.green_limb_images_amps(u + 0j, rho,
                                                               N_FSPL)
        u_vec = jnp.stack([jnp.asarray(u), jnp.zeros(u.size)], axis=-1)
        images_j, amps_j = fspl_jax.fspl_images_amps(u_vec, rho, N_FSPL)
        kernels = {'BAGLE NumPy': (np.asarray(amps_n), np.asarray(images_n)),
                   'BAGLE JAX': (np.asarray(amps_j), np.asarray(images_j))}

        summary[f'rho={rho}'] = {}
        for name, (amps, images) in kernels.items():
            # Worse of the two images at each distance.
            err_amp = np.max(np.abs(amps / amps_ref - 1), axis=1)
            err_pos = np.max(np.abs(images[:, :, 0] - pos_ref), axis=1)
            axes[0, col].semilogy(x, np.maximum(err_amp, 1e-17), '.-', ms=3,
                                  lw=0.8, color=COLORS[name], label=name)
            axes[1, col].semilogy(x, np.maximum(err_pos, 1e-17), '.-', ms=3,
                                  lw=0.8, color=COLORS[name])
            summary[f'rho={rho}'][name] = {
                'max_rel_image_mag_err': float(err_amp.max()),
                'max_image_pos_err': float(err_pos.max())}

        axes[0, col].set_title(rf'$\rho={rho}$')
        axes[1, col].set_xlabel(r'$u/\rho$')

    # Errors shown are the worse of the + and - images.
    axes[0, 0].set_ylabel(r'$|\Delta A_\pm|/A_\pm$')
    axes[1, 0].set_ylabel(r'$|\Delta X_\pm|$ ($\theta_E$)')
    axes[0, 1].legend(fontsize=7)
    for ax in axes.flat:
        ax.axvline(1.0, color='0.8', lw=0.8, zorder=0)
    fig.suptitle('FSPL per image (branch split), worse of the two images',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'f12_fspl_resolved.png', dpi=130)
    plt.close(fig)

    return summary


# ---------------------------------------------------------------------------
# FSBL
# ---------------------------------------------------------------------------

# Tracks: name, s, q, rho, track centre offset from the primary, angle,
# half-length (Einstein radii).
TRACKS = [
    ('central q=1e-3', 1.0, 1e-3, 0.005, 0.002j, 0.4, 0.06),
    ('planetary q=1e-3', 1.3, 1e-3, 0.005, 1.3 - 1 / 1.3 + 0.01j, 1.2, 0.08),
    ('resonant q=0.3', 0.9, 0.3, 0.01, 0.15 + 0.0j, 0.6, 0.6),
    ('central q=1e-6', 1.0, 1e-6, 0.001, 0.0002j, 0.3, 0.01),
]


def fsbl_track(s, q, offset, angle, half, n=None):
    """
    Source centres along a straight track near one caustic.

    Parameters
    ----------
    s, q : float
        Separation and mass ratio.
    offset : complex
        Track centre relative to the primary lens.
    angle : float
        Track direction (radians from the binary axis).
    half : float
        Half-length of the track.
    n : int or None, optional
        Number of epochs; None uses ``N_TRACK``.

    Returns
    -------
    zeta : ndarray, complex, shape (n,)
        Source centres in the centre-of-mass frame.
    lens : tuple
        ``(z1, z2, m1, m2)`` from :func:`bagle.fsbl_contour.lens_positions_cm`.
    """
    n = N_TRACK if n is None else n
    z1, z2, m1, m2 = fsbl_contour.lens_positions_cm(s, q)
    x = np.linspace(-half, half, n)
    zeta = complex(z1) + offset + x * np.exp(1j * angle)

    return zeta, (z1, z2, m1, m2)


def vbm_fsbl(zeta, s, q, rho, tol=1e-8):
    """
    VBMicrolensing BinaryMag2 magnification and centroid.

    Parameters
    ----------
    zeta : ndarray, complex, shape (N,)
        Source centres (centre-of-mass frame).
    s, q, rho : float
        Lens and source parameters.
    tol : float, optional
        Absolute tolerance (``RelTol = tol / 10``).

    Returns
    -------
    mag : ndarray, shape (N,)
    cen : ndarray, shape (N, 2)
    """
    import VBMicrolensing

    vbm = VBMicrolensing.VBMicrolensing()
    vbm.Tol, vbm.RelTol, vbm.astrometry = tol, tol / 10, True

    mag, cen = np.empty(zeta.size), np.empty((zeta.size, 2))
    for i, w in enumerate(zeta):
        mag[i] = vbm.BinaryMag2(s, q, w.real, w.imag, rho)
        cen[i] = vbm.astrox1, vbm.astrox2

    return mag, cen


def tier_k(zeta, rho, lens):
    """
    Contour-tier size the fitter would choose for one track.

    Parameters
    ----------
    zeta : ndarray, complex
        Source centres.
    rho : float
        Source radius.
    lens : tuple
        ``(z1, z2, m1, m2)``.

    Returns
    -------
    k : int
        ``ceil(1.5 * n_fail) + 16``, capped at the number of epochs.
    """
    z1, z2, m1, m2 = lens
    _m, _c, err_mag, err_cen = fsbl_jax.fsbl_hexadecapole(
        jnp.asarray(zeta), rho, z1, z2, m1, m2)
    n_fail = int(np.sum((np.asarray(err_mag) > fsbl_jax.TIER_TOL_MAG)
                        | (np.asarray(err_cen) > fsbl_jax.TIER_TOL_CEN)))

    return min(zeta.size, int(np.ceil(1.5 * n_fail)) + 16)


def fsbl_codes(zeta, s, q, rho, lens):
    """
    FSBL magnification (and centroid where available) from every code.

    Parameters
    ----------
    zeta : ndarray, complex, shape (N,)
        Source centres (centre-of-mass frame).
    s, q, rho : float
        Lens and source parameters.
    lens : tuple
        ``(z1, z2, m1, m2)``.

    Returns
    -------
    mags : dict
        Code name to magnification.
    cens : dict
        Code name to centroid, shape (N, 2).
    """
    z1, z2, m1, m2 = lens
    mags, cens = {}, {}

    # BAGLE NumPy: host adaptive contour (centroid columns [E, N]).
    cen_h, mag_h = fsbl_contour.adaptive_limb_images_amps(
        zeta, rho, s, q, n_init=64, tol=1e-4, max_pts=1024)
    mags['BAGLE NumPy'], cens['BAGLE NumPy'] = mag_h, cen_h

    # BAGLE JAX: traced contour at every epoch, and the tiered kernel.
    mag_j, cen_j = fsbl_jax.fsbl_magnification_centroid(
        jnp.asarray(zeta), rho, z1, z2, m1, m2)
    mags['BAGLE JAX'] = np.asarray(mag_j)
    cens['BAGLE JAX'] = np.asarray(cen_j)

    k = tier_k(zeta, rho, lens)
    mag_t, cen_t, _ov = fsbl_jax.fsbl_tiered_magnification_centroid(
        jnp.asarray(zeta), rho, z1, z2, m1, m2, k)
    mags['BAGLE JAX tiered'] = np.asarray(mag_t)
    cens['BAGLE JAX tiered'] = np.asarray(cen_t)

    # microlux: adaptive contour, photometry only.
    mlx = optional_import('microlux.model')
    if mlx is not None:
        mags['microlux'] = np.asarray(mlx.extended_light_curve(
            jnp.asarray(zeta), s, q, rho, tol=1e-4, retol=1e-4))

    # microJAX: hexadecapole plus inverse-ray refinement, photometry only.
    mjx = optional_import('microjax.inverse_ray.lightcurve')
    if mjx is not None:
        mags['microJAX'] = np.asarray(mjx.mag_binary(
            jnp.asarray(zeta), rho, s=s, q=q))

    return mags, cens


def run_fsbl():
    """
    FSBL figure: light curves and errors against VBMicrolensing.

    Returns
    -------
    summary : dict
        Per-track maximum and median errors per code.
    """
    summary = {}
    fig, axes = plt.subplots(3, len(TRACKS), figsize=(4 * len(TRACKS), 8.5),
                             sharex='col')

    for col, (name, s, q, rho, offset, angle, half) in enumerate(TRACKS):
        print(f'  FSBL track: {name}')
        zeta, lens = fsbl_track(s, q, offset, angle, half)
        x = np.linspace(-half, half, zeta.size)

        # Reference: VBMicrolensing at tight tolerance. Its centroid
        # occasionally fails (|X| ~ 1e9 thetaE, or exactly 0 at Tol <~ 1e-10);
        # such epochs are masked.
        mag_ref, cen_ref = vbm_fsbl(zeta, s, q, rho)
        bad = ((np.linalg.norm(cen_ref - np.c_[zeta.real, zeta.imag], axis=1)
                > 2.0) | np.all(cen_ref == 0.0, axis=1))
        cen_ref[bad] = np.nan
        mags, cens = fsbl_codes(zeta, s, q, rho, lens)

        axes[0, col].semilogy(x, mag_ref, 'k-', lw=1)
        axes[0, col].set_title(rf'{name}, $s={s}$, $\rho={rho}$', fontsize=9)

        summary[name] = {'vbm_centroid_failures': int(bad.sum())}
        for code, mag in mags.items():
            err_mag = np.abs(mag / mag_ref - 1)
            axes[1, col].semilogy(x, np.maximum(err_mag, 1e-17), '.', ms=2,
                                  color=COLORS[code], label=code)
            entry = {'max_rel_mag_err': float(err_mag.max()),
                     'median_rel_mag_err': float(np.median(err_mag))}
            if code in cens:
                err_cen = np.linalg.norm(cens[code] - cen_ref, axis=1)
                axes[2, col].semilogy(x, np.maximum(err_cen, 1e-17), '.',
                                      ms=2, color=COLORS[code])
                entry['max_cen_err'] = float(np.nanmax(err_cen))
                entry['median_cen_err'] = float(np.nanmedian(err_cen))
            summary[name][code] = entry

        axes[2, col].set_xlabel(r'position along track ($\theta_E$)')

    axes[0, 0].set_ylabel(r'$A$ (VBMicrolensing)')
    axes[1, 0].set_ylabel(r'$|A/A_{\rm VBM}-1|$')
    axes[2, 0].set_ylabel(r'$|X-X_{\rm VBM}|$ ($\theta_E$)')
    axes[1, -1].legend(fontsize=7, markerscale=4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'f8_fsbl_external.png', dpi=130)
    plt.close(fig)

    return summary


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------


def run_gradients():
    """
    dA/dy along the central q=1e-3 track: AD against VBM finite differences.

    ``y`` is a shift of the source perpendicular to the binary axis (like
    a change of u0). Each JAX code is differentiated in forward mode.

    Returns
    -------
    summary : dict
        Median and 90th-percentile relative gradient error per code, at
        all epochs and at epochs within 3 rho of a caustic crossing.
    """
    name, s, q, rho, offset, angle, half = TRACKS[0]
    zeta, lens = fsbl_track(s, q, offset, angle, half, n=150)
    z1, z2, m1, m2 = lens
    x = np.linspace(-half, half, zeta.size)
    zeta_j = jnp.asarray(zeta)

    # Reference: central differences of VBMicrolensing at Tol 1e-10.
    h = 1e-6
    mag_p, _ = vbm_fsbl(zeta + 1j * h, s, q, rho, tol=1e-10)
    mag_m, _ = vbm_fsbl(zeta - 1j * h, s, q, rho, tol=1e-10)
    grad_ref = (mag_p - mag_m) / (2 * h)

    # Forward-mode derivative of each epoch's magnification w.r.t. y.
    def jvp_y(fun):
        _val, tangent = jax.jvp(lambda dy: fun(zeta_j + 1j * dy), (0.0,),
                                (1.0,))
        return np.asarray(tangent)

    grads = {}
    grads['BAGLE JAX'] = jvp_y(
        lambda w: fsbl_jax.fsbl_magnification_centroid(w, rho, z1, z2, m1,
                                                       m2)[0])
    k = tier_k(zeta, rho, lens)
    grads['BAGLE JAX tiered'] = jvp_y(
        lambda w: fsbl_jax.fsbl_tiered_magnification_centroid(
            w, rho, z1, z2, m1, m2, k)[0])

    mlx = optional_import('microlux.model')
    if mlx is not None:
        grads['microlux'] = jvp_y(
            lambda w: mlx.extended_light_curve(w, s, q, rho, tol=1e-4,
                                               retol=1e-4))
    mjx = optional_import('microjax.inverse_ray.lightcurve')
    if mjx is not None:
        grads['microJAX'] = jvp_y(lambda w: mjx.mag_binary(w, rho, s=s, q=q))

    # Epochs near a caustic crossing: tier-1 test fails there.
    _m, _c, err_mag, _e = fsbl_jax.fsbl_hexadecapole(zeta_j, rho, z1, z2, m1,
                                                     m2)
    near = np.asarray(err_mag) > fsbl_jax.TIER_TOL_MAG

    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    axes[0].plot(x, grad_ref, 'k-', lw=1, label='VBMicrolensing FD')
    summary = {}
    scale = np.maximum(np.abs(grad_ref), 1e-3 * np.abs(grad_ref).max())
    for code, g in grads.items():
        err = np.abs(g - grad_ref) / scale
        axes[1].semilogy(x, np.maximum(err, 1e-17), '.', ms=3,
                         color=COLORS[code], label=code)
        summary[code] = {
            'median_rel_err': float(np.median(err)),
            'p90_rel_err': float(np.percentile(err, 90)),
            'median_rel_err_near_caustic': float(np.median(err[near])),
        }

    axes[0].set_ylabel(r'$\partial A/\partial y$')
    axes[0].set_title(rf'Gradients, {name}, $\rho={rho}$')
    axes[1].set_ylabel('relative error')
    axes[1].set_xlabel(r'position along track ($\theta_E$)')
    axes[1].legend(fontsize=7, markerscale=3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'f9_fsbl_gradients.png', dpi=130)
    plt.close(fig)

    return summary


# ---------------------------------------------------------------------------
# Resolved images
# ---------------------------------------------------------------------------


def vbm_contour_amps(s, q, w, rho, tol=1e-6):
    """
    Per-contour magnifications and outlines from VBMicrolensing.

    Parameters
    ----------
    s, q : float
        Separation and mass ratio.
    w : complex
        Source centre (centre-of-mass frame).
    rho : float
        Source radius.
    tol : float, optional
        VBMicrolensing ``Tol`` (sets the contour sampling).

    Returns
    -------
    amps : ndarray
        |area| / (pi rho^2) of each image contour, sorted descending.
    outlines : list of ndarray, complex
        Contour vertices.
    """
    import VBMicrolensing

    vbm = VBMicrolensing.VBMicrolensing()
    vbm.Tol, vbm.RelTol = tol, tol / 10
    contours = vbm.ImageContours(s, q, w.real, w.imag, rho)

    amps, outlines = [], []
    for x, y in contours:
        x, y = np.asarray(x), np.asarray(y)
        # Shoelace area of the closed polygon.
        area = 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        amps.append(area / (np.pi * rho ** 2))
        outlines.append(x + 1j * y)

    order = np.argsort(amps)[::-1]

    return np.asarray(amps)[order], [outlines[i] for i in order]


def run_resolved():
    """
    Resolved FSBL images: BAGLE branch split against VBMicrolensing contours.

    Uses the resonant q=0.3 track. Per-image magnifications agree only at
    epochs where no image contour touches a critical curve (then each
    contour is one image); those epochs are compared.

    Returns
    -------
    summary : dict
        Epochs compared and maximum relative per-image difference.
    """
    from bagle import fsbl_resolved

    name, s, q, rho, offset, angle, half = TRACKS[2]
    zeta, (z1, z2, m1, m2) = fsbl_track(s, q, offset, angle, half, n=60)
    n = zeta.size

    # BAGLE per-image values (host, branch split).
    amps, _pos, _par, outl = fsbl_resolved.resolved_limb_images(
        zeta, rho, np.full(n, complex(z1)), np.full(n, complex(z2)), m1, m2,
        tol=1e-7, max_pts=8192)

    # Epochs with a clean image decomposition: hexadecapole error finite
    # (no caustic within 3 rho, same image count over the disk).
    _m, _c, err_mag, _e = fsbl_jax.fsbl_hexadecapole(
        jnp.asarray(zeta), rho, z1, z2, m1, m2)
    clean = np.isfinite(np.asarray(err_mag))

    rel = []
    for i in np.flatnonzero(clean):
        a_vbm, _o = vbm_contour_amps(s, q, zeta[i], rho)
        a_bgl = np.sort(amps[i][np.isfinite(amps[i])])[::-1]
        if a_vbm.size == a_bgl.size:
            rel.append(np.max(np.abs(a_bgl / a_vbm - 1)))

    # Outlines at three epochs: before, inside and on a caustic.
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, i in zip(axes, (5, n // 2, int(np.argmin(np.where(clean, np.inf,
                                                              np.arange(n)))))):
        _a, vbm_outl = vbm_contour_amps(s, q, zeta[i], rho)
        for k, o in enumerate(vbm_outl):
            ax.plot(o.real, o.imag, '-', color=COLORS['VBMicrolensing'], lw=2.5,
                    alpha=0.5, label='VBMicrolensing' if k == 0 else None)
        for k, o in enumerate(outl[i]):
            z = np.asarray(o['z'])
            ax.plot(z.real, z.imag, '-', color=COLORS['BAGLE NumPy'], lw=0.8,
                    label='BAGLE NumPy' if k == 0 else None)
        ax.plot([z1.real, z2.real], [z1.imag, z2.imag], 'k+')
        ax.set_aspect('equal')
        ax.set_title(f'epoch {i}', fontsize=9)
    axes[0].legend(fontsize=7)
    fig.suptitle(rf'Image outlines, {name}, $s={s}$, $\rho={rho}$', fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'f11_fsbl_resolved.png', dpi=130)
    plt.close(fig)

    summary = {'n_epochs_compared': len(rel),
               'max_rel_image_mag_diff': float(np.max(rel)) if rel else None,
               'median_rel_image_mag_diff': float(np.median(rel)) if rel else None}

    return summary


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def best_time(fun, n_repeat=3):
    """
    Best wall time of ``fun()`` over repeats, after one warm-up call.

    Parameters
    ----------
    fun : callable
        Function of no arguments; JAX results are blocked on.
    n_repeat : int, optional
        Timed repeats.

    Returns
    -------
    seconds : float
    """
    jax.block_until_ready(fun())
    best = np.inf
    for _ in range(n_repeat):
        t_start = time.perf_counter()
        jax.block_until_ready(fun())
        best = min(best, time.perf_counter() - t_start)

    return best


def run_timing():
    """
    Cost per epoch on CPU along the central q=1e-3 track.

    Returns
    -------
    summary : dict
        Code to ``{n_epochs: {'value': us, 'value+grad': us}}``.
    """
    name, s, q, rho, offset, angle, _half = TRACKS[0]
    summary = {}

    for n in N_TIMING:
        # Track over +-1 thetaE: most epochs are far from the caustic.
        zeta, lens = fsbl_track(s, q, offset, angle, 1.0, n=n)
        z1, z2, m1, m2 = lens
        zeta_j = jnp.asarray(zeta)
        k = tier_k(zeta, rho, lens)
        summary.setdefault('K', {})[n] = k

        # Value and value + forward-mode y derivative for each JAX code.
        jax_codes = {
            'BAGLE JAX': lambda w: fsbl_jax.fsbl_magnification_centroid(
                w, rho, z1, z2, m1, m2)[0],
            'BAGLE JAX tiered':
                lambda w: fsbl_jax.fsbl_tiered_magnification_centroid(
                    w, rho, z1, z2, m1, m2, k)[0],
        }
        mlx = optional_import('microlux.model')
        if mlx is not None:
            jax_codes['microlux'] = lambda w: mlx.extended_light_curve(
                w, s, q, rho, tol=1e-4, retol=1e-4)
        mjx = optional_import('microjax.inverse_ray.lightcurve')
        if mjx is not None:
            jax_codes['microJAX'] = lambda w: mjx.mag_binary(w, rho, s=s, q=q)

        for code, fun in jax_codes.items():
            val = jax.jit(fun)
            jvp = jax.jit(lambda w, fun=fun: jax.jvp(
                lambda dy: fun(w + 1j * dy), (0.0,), (1.0,)))
            entry = summary.setdefault(code, {})
            entry[n] = {'value': 1e6 * best_time(lambda: val(zeta_j)) / n,
                        'value+grad': 1e6 * best_time(lambda: jvp(zeta_j)) / n}
            print(f'  timing {code} N={n}: {entry[n]}')

        # Host codes: value only.
        t_host = best_time(lambda: fsbl_contour.adaptive_limb_images_amps(
            zeta, rho, s, q, n_init=64, tol=1e-4, max_pts=1024), n_repeat=1)
        summary.setdefault('BAGLE NumPy', {})[n] = {'value': 1e6 * t_host / n}
        t_vbm = best_time(lambda: vbm_fsbl(zeta, s, q, rho, tol=1e-4),
                          n_repeat=1)
        summary.setdefault('VBMicrolensing', {})[n] = {'value': 1e6 * t_vbm / n}

    # Bar chart at the largest N.
    n = N_TIMING[-1]
    codes = [c for c in summary if c != 'K']
    fig, ax = plt.subplots(figsize=(8, 4))
    pos = np.arange(len(codes))
    val = [summary[c][n]['value'] for c in codes]
    grd = [summary[c][n].get('value+grad', np.nan) for c in codes]
    ax.bar(pos - 0.2, val, 0.4, label='value',
           color=[COLORS[c] for c in codes])
    ax.bar(pos + 0.2, grd, 0.4, label='value + gradient (JVP)',
           color=[COLORS[c] for c in codes], alpha=0.5, hatch='//')
    ax.set_xticks(pos, codes, rotation=20, ha='right', fontsize=8)
    ax.set_yscale('log')
    ax.set_ylabel(r'$\mu$s per epoch (CPU)')
    ax.set_title(rf'FSBL cost, {name}, $\rho={rho}$' '\n'
                 rf'N={n} over $\pm1\theta_E$, K={summary["K"][n]}', fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'f10_timing.png', dpi=130)
    plt.close(fig)

    return summary


def main():
    """
    Run every comparison and write the figures and the JSON summary.

    Returns
    -------
    None
    """
    results = {'versions': package_versions()}
    print('FSPL ...')
    results['fspl'] = run_fspl()
    print('FSPL per image ...')
    results['fspl_resolved'] = run_fspl_resolved()
    print('FSBL ...')
    results['fsbl'] = run_fsbl()
    print('Gradients ...')
    results['gradients'] = run_gradients()
    print('Resolved images ...')
    results['resolved'] = run_resolved()
    print('Timing ...')
    results['timing'] = run_timing()

    with open(OUT_DIR / 'compare_external.json', 'w') as f:
        json.dump(results, f, indent=1, default=str)

    return None


if __name__ == '__main__':
    main()
