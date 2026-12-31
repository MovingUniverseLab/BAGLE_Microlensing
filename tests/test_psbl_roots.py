"""Numerical regression tests for PSBL quintic root solvers."""
import numpy as np
import pytest

from bagle import model
from bagle.kernels import psbl as psbl_solver
import bagle.model_jax as model_jax


def _sort_roots(z_row):
    """Sort one row of complex roots for order-independent comparison."""
    z = np.asarray(z_row, dtype=np.complex128)
    order = np.lexsort((z.imag, z.real))
    return z[order]


def _assert_roots_allclose(z_ref, z_test, rtol=1e-9, atol=1e-11):
    """Compare root arrays allowing permutation within each row."""
    z_ref = np.asarray(z_ref, dtype=np.complex128)
    z_test = np.asarray(z_test, dtype=np.complex128)
    assert z_ref.shape == z_test.shape

    for row in range(z_ref.shape[0]):
        ref = _sort_roots(z_ref[row])
        tst = _sort_roots(z_test[row])
        ref_nan = np.isnan(ref.real)
        tst_nan = np.isnan(tst.real)
        np.testing.assert_array_equal(ref_nan, tst_nan, err_msg=f"row {row}: NaN mask mismatch")
        valid = ~ref_nan
        if not np.any(valid):
            continue
        np.testing.assert_allclose(
            ref[valid].real, tst[valid].real, rtol=rtol, atol=atol,
            err_msg=f"row {row}: real part mismatch",
        )
        np.testing.assert_allclose(
            ref[valid].imag, tst[valid].imag, rtol=rtol, atol=atol,
            err_msg=f"row {row}: imag part mismatch",
        )


@pytest.fixture
def psbl():
    inst = model.PSBL()
    inst.root_tol = 1e-8
    inst.m1 = 0.3
    inst.m2 = 0.7
    return inst


@pytest.fixture
def psbl_jax():
    inst = model_jax.PSBL()
    inst.root_tol = 1e-8
    inst.m1 = 0.3
    inst.m2 = 0.7
    return inst


@pytest.fixture
def reference_grid():
    """Source positions spanning weak-field, caustic-adjacent, and limb-like paths."""
    z1 = -0.6 + 0.0j
    z2 = 0.6 + 0.0j
    m1 = 0.3
    m2 = 0.7

    w_far = np.array([0.0 + 3.0j, 2.5 + 0.5j, -1.5 - 2.0j], dtype=np.complex128)
    w_near = np.array([0.05 + 0.02j, -0.08 + 0.03j, 0.12 - 0.04j], dtype=np.complex128)
    theta = np.linspace(-np.pi, np.pi, 17, endpoint=False)
    w_limb = 0.1 + 0.05j + 0.02 * np.exp(1j * theta)

    w = np.concatenate([w_far, w_near, w_limb])
    z1_arr = np.full_like(w, z1)
    z2_arr = np.full_like(w, z2)
    return w, z1_arr, z2_arr, m1, m2


def test_get_image_pos_arr_matches_mpsolve(psbl, psbl_jax, reference_grid):
    """Default production path should agree with numpy.roots reference."""
    w, z1, z2, m1, m2 = reference_grid
    z_default = psbl.get_image_pos_arr(w, z1, z2, m1, m2, check_sols=False)
    z_mpsolve = psbl_jax.get_image_pos_arr_mpsolve(
        w, z1, z2, m1, m2, check_sols=False
    )
    _assert_roots_allclose(z_mpsolve, z_default)


def test_get_image_pos_arr_fast_matches_mpsolve(psbl_jax, reference_grid):
    """Jitted fast solver should agree with numpy.roots reference."""
    w, z1, z2, m1, m2 = reference_grid
    z_fast = np.asarray(
        psbl_jax.get_image_pos_arr_fast(w, z1, z2, m1, m2, check_sols=False)
    )
    z_mpsolve = psbl_jax.get_image_pos_arr_mpsolve(
        w, z1, z2, m1, m2, check_sols=False
    )
    _assert_roots_allclose(z_mpsolve, z_fast)


def test_get_image_pos_arr_jax_matches_mpsolve(psbl_jax, reference_grid):
    """Non-jitted JAX vmap solver should agree with numpy.roots reference."""
    w, z1, z2, m1, m2 = reference_grid
    z_jax = np.asarray(
        psbl_jax.get_image_pos_arr_jax(w, z1, z2, m1, m2, check_sols=False)
    )
    z_mpsolve = psbl_jax.get_image_pos_arr_mpsolve(
        w, z1, z2, m1, m2, check_sols=False
    )
    _assert_roots_allclose(z_mpsolve, z_jax)


def test_get_image_pos_arr_solution_checking(psbl, psbl_jax, reference_grid):
    """Solution masking with check_sols=True should be consistent across solvers."""
    w, z1, z2, m1, m2 = reference_grid
    z_default = psbl.get_image_pos_arr(w, z1, z2, m1, m2, check_sols=True)
    z_mpsolve = psbl_jax.get_image_pos_arr_mpsolve(
        w, z1, z2, m1, m2, check_sols=True
    )
    _assert_roots_allclose(z_mpsolve, z_default)


@pytest.mark.skipif(
    not hasattr(model, "vb_sg_roots_quintic_coeffs_high_to_low"),
    reason="VBM Skowron-Gould solver not available",
)
def test_get_image_pos_arr_fast_matches_vbm(psbl_jax, reference_grid):
    """Fast solver should agree with VBM reference when available."""
    w, z1, z2, m1, m2 = reference_grid
    z_fast = np.asarray(
        psbl_jax.get_image_pos_arr_fast(w, z1, z2, m1, m2, check_sols=False)
    )
    z_vbm = psbl_jax.get_image_pos_arr_vbm(w, z1, z2, m1, m2, check_sols=False)
    _assert_roots_allclose(z_vbm, z_fast)


# Wide and planetary binaries where np.roots on the plain Witt quintic loses
# images. Columns: s, q, source position (centre-of-mass frame), exact
# magnification (60-digit arithmetic), exact number of images. VBMicrolensing
# itself is off by up to order unity near the heavier lens for s >= 100, so
# it is not the reference here.
EXACT_CASES = [
    (1000.0, 0.5, -333.7933333333 - 0.18j, 1.87077341966, 3),
    (300.0, 0.3, -69.4907692308 - 0.1j, 3.25854194636, 3),
    (100.0, 0.01, 98.9999009901 + 0.003j, 33.1576421902, 3),
    (10.0, 0.0001, 9.8990001 + 0.0003j, 57.0603923203, 3),
    (1.5, 1e-06, 0.8332985 - 0.0004j, 3.72440239024, 5),
    (1.2, 1e-05, 0.3674880001 + 0.0021j, 8.24015601048, 5),
    (1.0, 1e-09, 9.999e-06 + 2e-05j, 44722.7673616, 5),
    (1.0, 0.5, -0.0333333333 + 0.05j, 5.46403844113, 5),
]


def _lens_arrays(s, q):
    """
    Lens positions and masses in the centre-of-mass frame.

    Parameters
    ----------
    s, q : ndarray, shape (N,)
        Separation and mass ratio at each epoch.

    Returns
    -------
    z1, z2 : ndarray, complex, shape (N,)
        Lens positions.
    m1, m2 : ndarray, shape (N,)
        Mass fractions.
    """
    z1 = -s * q / (1.0 + q) + 0j
    z2 = s / (1.0 + q) + 0j

    return z1, z2, 1.0 / (1.0 + q), q / (1.0 + q)


def _magnification(z, z1, z2, m1, m2):
    """
    Total point-source magnification from the image positions.

    Parameters
    ----------
    z : ndarray, complex, shape (N, 5)
        Image positions; NaN in unused slots.
    z1, z2 : ndarray, complex, shape (N,)
        Lens positions.
    m1, m2 : ndarray, shape (N,)
        Mass fractions.

    Returns
    -------
    amp : ndarray, shape (N,)
        Total magnification.
    """
    # Lens parameters as columns, to broadcast over the five images.
    lens = [np.reshape(val, (-1, 1)) for val in (z1, z2, m1, m2)]
    _, jac = psbl_solver.kappa_jac(z, *lens)

    # Sum 1/|J| over the physical images only.
    amp = np.where(np.isfinite(z), 1.0 / np.abs(jac), 0.0).sum(axis=1)

    return amp


@pytest.mark.parametrize("module", [model, model_jax])
@pytest.mark.parametrize("root_tol", [1e-4, 1e-8, 1e-14])
def test_no_lost_images(module, root_tol):
    """
    Wide and planetary binaries keep every image, whatever ``root_tol`` is.

    All cases go through one call, so this also checks lens positions and
    masses that differ between epochs.

    Parameters
    ----------
    module : module
        ``bagle.model`` or ``bagle.model_jax``.
    root_tol : float
        Tolerance set on the model; it must not change the images.
    """
    s, q, w, amp_exact, n_exact = [np.array(col) for col in zip(*EXACT_CASES)]
    z1, z2, m1, m2 = _lens_arrays(s, q)

    inst = module.PSBL()
    inst.root_tol = root_tol
    z = inst.get_image_pos_arr(w, z1, z2, m1, m2, check_sols=True)

    # Right number of images and right magnification.
    np.testing.assert_array_equal(np.isfinite(z).sum(axis=1), n_exact)
    np.testing.assert_allclose(_magnification(z, z1, z2, m1, m2), amp_exact,
                               rtol=1e-9)

    return None


@pytest.mark.parametrize("module", [model, model_jax])
@pytest.mark.parametrize("s, q", [(10.0, 1e-4), (3.0, 1e-3), (1.5, 1e-6),
                                  (1.2, 1e-5), (0.7, 1e-4), (1.0, 0.5)])
def test_track_vs_vbm(module, s, q):
    """
    Magnification along a track by the lighter lens matches VBMicrolensing.

    Parameters
    ----------
    module : module
        ``bagle.model`` or ``bagle.model_jax``.
    s, q : float
        Separation and mass ratio.
    """
    VBM = pytest.importorskip("VBMicrolensing")
    vbm = VBM.VBMicrolensing()

    # Track across the planetary caustic, about four caustic sizes long.
    x = np.linspace(-1.0, 1.0, 200)
    w = s / (1.0 + q) - 1.0 / s + 2.0 * np.sqrt(q) * x * np.exp(1.2j)
    z1, z2, m1, m2 = _lens_arrays(np.full(200, s), np.full(200, q))

    inst = module.PSBL()
    inst.root_tol = 1e-8
    z = inst.get_image_pos_arr(w, z1, z2, m1, m2, check_sols=True)

    # Always 3 or 5 images.
    assert np.all(np.isin(np.isfinite(z).sum(axis=1), (3, 5)))

    amp_vbm = [vbm.BinaryMag0(s, q, p.real, p.imag) for p in w]
    np.testing.assert_allclose(_magnification(z, z1, z2, m1, m2), amp_vbm,
                               rtol=1e-6)

    return None
