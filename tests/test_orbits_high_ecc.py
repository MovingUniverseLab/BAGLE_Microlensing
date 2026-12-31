"""
Near-parabolic binary orbits (e -> 1).

Regression tests for a PopSyCLE ``refine_binary_events`` failure: a PSBL
event with e = 0.9999984 gave NaN image positions. The NaNs come from the
Newton loop in ``orbits.Orbit.eccen_anomaly``. Near E = 0 the derivative
1 - e cos(E) is ~1e-6, so one Newton step overflows to inf, sin(inf) is NaN,
and ``abs(nan) > thresh`` is False, so the loop exits with a NaN instead of
raising ``EccAnomalyError``. The NaN lens positions then reach
``get_image_pos_arr`` and ``np.roots``.

The traced JAX solver (``bagle.kernels.orbits.eccen_anomaly``) had a related
problem: 30 plain Newton steps from E = M gave E off by ~pi at some epochs
for e >= 0.99, with garbage gradients. Both solvers are now bracketed
Newton with a bisection fallback; the JAX one uses implicit derivatives.
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bagle import model, model_jax
from bagle import orbits
from bagle.kernels import orbits as jax_orbits

# PSBL_PhotAstrom_Par_EllOrbs_Param7 inputs from PopSyCLE
# (lightcurves.get_psbl_lightcurve_parameters), as reported by Mace.
POPSYCLE_PSBL_PARAMS = {
    'raL': 268.93306331024365, 'decL': -28.595922762797674,
    'mLp': 0.5340080401089752, 'mLs': 0.32397974419231473,
    't0_p': -875.1912712618482, 'xS0_p_E': 0, 'xS0_p_N': 0,
    'beta_p': -4.318132904107584,
    'muL_E': -7.823678015398951, 'muL_N': -8.711518686006668,
    'muS_E': -0.9081657715196828, 'muS_N': -3.3236349910493725,
    'dL': 8283.16825655155, 'dS': 8530.27389574222,
    'mag_src': [26.966970400152405], 'b_sff': [0.0008429134865123241],
    'omega_pri': 260.27719943996857, 'big_omega_sec': 107.22580691155198,
    'i': 82.6374719701137, 'e': 0.9999984048845622,
    'tp': -875.0674369836042, 'a': 0.5929737773978885,
    'dmag_Lp_Ls': [-4.272897249448661],
}


ECCS = [0.0, 0.3, 0.9, 0.99, 0.999, 0.99999, 0.9999984048845622]


def _kepler_resid(E, M, ecc):
    """
    Kepler's-equation residual wrapped to [-pi, pi).

    Parameters
    ----------
    E, M : numpy array
        Eccentric and mean anomalies in radians.
    ecc : float
        Eccentricity.

    Returns
    -------
    resid : numpy array, same shape as E
        (E - e sin E - M), reduced modulo 2 pi.
    """

    resid = np.asarray(E) - ecc * np.sin(np.asarray(E)) - np.asarray(M)
    resid = (resid + np.pi) % (2 * np.pi) - np.pi

    return resid


@pytest.mark.parametrize('ecc', ECCS)
def test_eccen_anomaly_near_parabolic(ecc):
    """
    The Kepler solver returns finite, accurate E for e close to 1.

    Parameters
    ----------
    ecc : float
        Orbital eccentricity.

    Returns
    -------
    None
    """

    # Dense grid of mean anomalies over one full orbit.
    M = np.linspace(-np.pi, np.pi, 20001)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        E = orbits.Orbit().eccen_anomaly(M.copy(), ecc)

    assert np.all(np.isfinite(E)), \
        '{0} NaN/inf eccentric anomalies for e = {1}'.format(
            (~np.isfinite(E)).sum(), ecc)

    # Kepler's equation residual.
    assert np.max(np.abs(_kepler_resid(E, M, ecc))) < 1e-9

    # Output is range-reduced and keeps the input shape.
    assert np.all((E >= -np.pi) & (E <= np.pi))
    E_2d = orbits.Orbit().eccen_anomaly(M[:20].reshape(4, 5), ecc)
    np.testing.assert_allclose(E_2d.ravel(), E[:20], rtol=0, atol=1e-12)

    return None


@pytest.mark.parametrize('ecc', ECCS)
def test_jax_eccen_anomaly_near_parabolic(ecc):
    """
    The traced JAX Kepler solver is finite, accurate, and matches NumPy.

    Parameters
    ----------
    ecc : float
        Orbital eccentricity.

    Returns
    -------
    None
    """

    # Mean anomalies over many orbits, as for a multi-year time series.
    M = np.random.default_rng(3).uniform(-50.0, 50.0, 5000)

    E_jax = np.asarray(jax.jit(jax_orbits.eccen_anomaly)(jnp.asarray(M), ecc))
    assert np.all(np.isfinite(E_jax))
    assert np.max(np.abs(_kepler_resid(E_jax, M, ecc))) < 1e-12

    # JAX keeps M's winding: E - M = e sin(E) is in [-e, e].
    assert np.all(np.abs(E_jax - M) <= ecc + 1e-12)

    # Same root as the NumPy solver, modulo 2 pi.
    E_np = orbits.Orbit().eccen_anomaly(M.copy(), ecc)
    dE = (E_jax - E_np + np.pi) % (2 * np.pi) - np.pi
    assert np.max(np.abs(dE)) < 1e-8

    return None


@pytest.mark.parametrize('ecc', [0.3, 0.9, 0.99, 0.9999984048845622])
def test_jax_eccen_anomaly_gradient(ecc):
    """
    JAX gradients of E (implicit derivative) match finite differences.

    Parameters
    ----------
    ecc : float
        Orbital eccentricity.

    Returns
    -------
    None
    """

    # Avoid periapse, where dE/dM ~ 1 / (1 - e) makes finite differences
    # ill-conditioned for e -> 1.
    M = jnp.linspace(0.5, 3.0, 11)

    # Scalar test function of (M, e) through E.
    def loss(M, e):
        return jnp.sum(jnp.sin(jax_orbits.eccen_anomaly(M, e)))

    g_M, g_e = jax.jit(jax.grad(loss, argnums=(0, 1)))(M, ecc)

    # Central finite differences of the forward solve.
    h = 1e-6
    fd_e = (loss(M, ecc + h) - loss(M, ecc - h)) / (2 * h)
    fd_M = np.array([(loss(M.at[k].add(h), ecc) - loss(M.at[k].add(-h), ecc))
                     / (2 * h) for k in range(M.size)])

    np.testing.assert_allclose(float(g_e), float(fd_e), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(g_M), fd_M, rtol=1e-6)

    # Forward mode agrees with reverse mode.
    j_e = jax.jacfwd(loss, argnums=1)(M, ecc)
    np.testing.assert_allclose(float(j_e), float(g_e), rtol=1e-12)

    return None


@pytest.mark.parametrize('mod_module', [model, model_jax],
                         ids=['model', 'model_jax'])
def test_popsycle_psbl_near_parabolic_images_finite(mod_module):
    """
    PopSyCLE's high-eccentricity PSBL event gives finite images and amps.

    Uses the same time grid as PopSyCLE ``lightcurve_parameter_gen``:
    5000 steps over t0 +/- 500 days.

    Parameters
    ----------
    mod_module : module
        ``bagle.model`` or ``bagle.model_jax``.

    Returns
    -------
    None
    """

    mod = mod_module.PSBL_PhotAstrom_Par_EllOrbs_Param7(**POPSYCLE_PSBL_PARAMS)
    t = np.linspace(mod.t0 - 500.0, mod.t0 + 500.0, 5000)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)

        # Lens positions, shape [N_times, 2 lenses, 2]: the orbit alone.
        xL = np.asarray(mod.get_resolved_lens_astrometry(t))
        bad_t = t[~np.isfinite(xL).all(axis=(1, 2))]
        assert bad_t.size == 0, \
            'NaN lens positions at {0} epochs, e.g. t = {1}'.format(
                bad_t.size, bad_t[:3])

        # Image positions and amplifications, as PopSyCLE calls them.
        img, amp = mod.get_all_arrays(t)
        phot = np.asarray(mod.get_photometry(t))

    # Shapes [N_times, 1, 5]. Slots for rejected (unphysical) roots are
    # NaN by design, so check every epoch keeps at least one image and that
    # image positions and amplifications are NaN together.
    img = np.asarray(img)
    amp = np.asarray(amp)
    n_img = np.isfinite(amp).sum(axis=-1).ravel()
    assert np.all(n_img >= 1)
    np.testing.assert_array_equal(np.isfinite(img), np.isfinite(amp))

    # Total magnification and photometry are finite, and A >= 1.
    A_tot = np.nansum(amp, axis=-1).ravel()
    assert np.all(np.isfinite(A_tot)) and np.all(A_tot >= 1.0 - 1e-9)
    assert np.all(np.isfinite(phot))

    return None
