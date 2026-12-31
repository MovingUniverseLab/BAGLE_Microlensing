"""Cube expansion, mixed filters, observers, and the legacy loader."""

import os
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from sampler_agreement import FIT_SEED
from astropy.table import Table

from bagle import model
from bagle import model_fitter
from bagle.model_fitter import MicrolensSolver


def adapt_legacy_filter_columns(table, n_filters):
    """Run the solver's legacy-column adapter for ``n_filters`` filters."""
    stub = SimpleNamespace(n_filters=n_filters)
    return MicrolensSolver.adapt_legacy_filter_columns(stub, table)


def expand_fitter_names(fitter_param_names, filt_param_names, n_filters):
    """Run the solver's name expansion on an arbitrary class layout."""
    stub = SimpleNamespace(
        model_class=SimpleNamespace(
            fitter_param_names=fitter_param_names,
            filt_param_names=filt_param_names,
        ),
        n_filters=n_filters,
    )
    return MicrolensSolver.expand_fitter_names(stub)


def _peaked_mag(t, t0=57000.0):
    """A bright peak so the t0 prior window is not empty."""
    return 19.0 - np.exp(-0.5 * ((t - t0) / 4.0) ** 2)


def make_data(phot_names, ast_names, obs=None):
    """Minimal photometry and astrometry for a fitter.

    Parameters
    ----------
    phot_names, ast_names : sequence of str
        Dataset names. Astrometry-only names are not repeated in phot.
    obs : dict or None
        Observer keyed by filter name.

    Returns
    -------
    data : dict
        Fitter data dictionary.
    """
    data = {
        'raL': 270.0,
        'decL': -29.0,
        'target': 'unit',
        'phot_data': list(phot_names),
        'ast_data': list(ast_names),
    }
    for i in range(len(phot_names)):
        t = 57000.0 + np.linspace(-30.0, 30.0, 15)
        data[f't_phot{i + 1}'] = t
        data[f'mag{i + 1}'] = _peaked_mag(t)
        data[f'mag_err{i + 1}'] = np.full(t.size, 0.02)
    for i in range(len(ast_names)):
        t = 56800.0 + np.linspace(0.0, 400.0, 8)
        data[f't_ast{i + 1}'] = t
        data[f'xpos{i + 1}'] = np.linspace(0.0, 0.01, t.size)
        data[f'ypos{i + 1}'] = np.linspace(0.0, -0.01, t.size)
        data[f'xpos_err{i + 1}'] = np.full(t.size, 1.0e-3)
        data[f'ypos_err{i + 1}'] = np.full(t.size, 1.0e-3)
    if obs is not None:
        data['obsLocation'] = obs
    return data


def _solver(data, cls):
    """Build a NumPy fitter without sampling."""
    out = '/tmp/bagle_multi_loc_unit_'
    os.makedirs('/tmp', exist_ok=True)
    return model_fitter.MicrolensSolver(
        data,
        cls,
        outputfiles_basename=out,
        verbose=False,
        seed=FIT_SEED,
    )


def test_extended_plot_times_clip_limited_observers(monkeypatch):
    monkeypatch.setitem(model_fitter.t_lim_obsLocation, 'Gaia', (56648.0, 57000.0))
    t_mod = np.arange(56700.0, 56710.0)

    gaia_times = model_fitter._observer_limited_plot_times(
        t_mod, 1000, 'Gaia')
    assert gaia_times[0] == 56651.0
    assert gaia_times[-1] == 56996.0

    earth_times = model_fitter._observer_limited_plot_times(
        t_mod, 1000, 'earth')
    assert earth_times[0] == 55700.0
    assert earth_times[-1] == 57708.0

    phot_times = model_fitter._observer_limited_plot_times(
        t_mod, 1000, 'Gaia', step=0.1)
    assert phot_times[0] == 56651.0
    assert phot_times[-1] < 56997.0
    assert np.isclose(np.diff(phot_times).mean(), 0.1)


def test_photometry_plot_clips_dense_model_times(monkeypatch):
    monkeypatch.setitem(model_fitter.t_lim_obsLocation, 'Gaia', (56648.0, 56700.0))
    requested_times = []

    def get_photometry(times, filt_index):
        times = np.asarray(times, dtype=float)
        requested_times.append(times.copy())
        return np.full(times.shape, 18.0)

    fake_model = SimpleNamespace(
        obsLocation=['Gaia'],
        get_photometry=get_photometry,
    )
    data = {
        't_phot1': np.array([56655.0, 56660.0, 56665.0]),
        'mag1': np.array([18.1, 18.0, 17.9]),
        'mag_err1': np.full(3, 0.01),
    }

    fig = model_fitter.plot_photometry(data, fake_model)
    assert requested_times[0][0] == 56651.0
    assert requested_times[0][-1] < 56697.0
    assert np.isclose(np.diff(requested_times[0]).mean(), 0.1)
    model_fitter.plt.close(fig)


@pytest.mark.parametrize('ac_data', [None, [0.002, np.nan, 0.004]],
             ids=['missing-ac', 'partial-ac'])
def test_gaia_on_sky_plot_uses_model_ac_only_without_measurements(
    monkeypatch, ac_data):
    monkeypatch.setitem(model_fitter.t_lim_obsLocation, 'Gaia', (56648.0, 57000.0))

    class _Model:
        obsLocation = ['Gaia']

        @staticmethod
        def get_astrometry(times, filt_idx=0):
            times = np.atleast_1d(np.asarray(times, dtype=float))
            offset = times - 56700.0
            return np.column_stack((0.001 + offset * 1e-5,
                                    0.002 + offset * 2e-5))

        @staticmethod
        def get_astrometry_unlensed(times, filt_idx=0):
            times = np.atleast_1d(np.asarray(times, dtype=float))
            offset = times - 56700.0
            return np.column_stack((0.0005 + offset * 1e-5,
                                    0.001 + offset * 2e-5))

        get_astrometry_unlensed_noparallax = get_astrometry_unlensed
        get_astrometry_pm_removed = get_astrometry_unlensed

    times = np.array([56700.0, 56710.0, 56720.0])
    data = {
        't_ast1': times,
        'xpos1': np.array([0.001, 0.0011, 0.0012]),
        'xpos_err1': np.full(times.size, 0.0001),
        'ypos1': None if ac_data is None else np.asarray(ac_data),
        'ypos_err1': None if ac_data is None else np.full(times.size, 0.0001),
        'scan_angle1': np.array([10.0, 45.0, 80.0]),
    }

    fig_list = model_fitter.plot_astrometry(
        data, _Model(), dense_time=False, n_phot_sets=0, N_traces=0)
    sky_points = np.column_stack((
        fig_list[0].axes[0].lines[0].get_xdata(),
        fig_list[0].axes[0].lines[0].get_ydata(),
    ))
    pm_removed_points = np.ma.filled(
        fig_list[5].axes[0].collections[0].get_offsets(), np.nan)

    n_finite_sky_points = np.isfinite(sky_points).all(axis=1).sum()
    n_finite_pm_removed_points = np.isfinite(pm_removed_points).all(axis=1).sum()
    if ac_data is None:
        assert n_finite_sky_points == times.size
        assert n_finite_pm_removed_points == times.size
        assert fig_list[0].axes[0].lines[0].get_label() == 'Data (model AC)'
    else:
        assert n_finite_sky_points == 2
        assert n_finite_pm_removed_points == 2
        assert fig_list[0].axes[0].lines[0].get_label() == 'Data'
    for fig in fig_list:
        if fig is not None:
            model_fitter.plt.close(fig)


def test_n1_cube_matches_old_order_after_xs0_rename():
    """One joint filter is the historical cube with xS0 renamed."""
    data = make_data(['ogle'], ['ogle'])
    fitter = _solver(data, model.PSPL_PhotAstrom_noPar_Param1)
    base = list(model.PSPL_PhotAstromParam1.fitter_param_names)
    # xS0 and pi_ref_frame were not filter-indexed in old cubes.
    old_filt = [
        name for name in model.PSPL_PhotAstromParam1.filt_param_names
        if name not in ('xS0_E', 'xS0_N', 'pi_ref_frame')
    ]
    old = expand_fitter_names(base, old_filt, 1)
    renamed = []
    for name in fitter.fitter_param_names:
        if name in ('xS0_E1', 'xS0_N1', 'pi_ref_frame1'):
            renamed.append(name[:-1])
        else:
            renamed.append(name)
    assert renamed == old
    assert 'xS0_E' not in fitter.fitter_param_names
    assert 'xS0_E1' in fitter.fitter_param_names
    return None


def test_ast_on_second_phot_filter_keeps_suffix_2():
    """A hole does not renumber the astrometric filter."""
    data = make_data(['ogle', 'spitzer'], ['spitzer'])
    fitter = _solver(data, model.PSPL_PhotAstrom_noPar_Param1)
    names = fitter.fitter_param_names
    assert 'xS0_E2' in names
    assert 'xS0_N2' in names
    assert 'xS0_E1' not in names
    assert 'mag_src1' in names
    assert 'mag_src2' in names
    assert fitter.fixed_dataset_params['xS0_E1'] == 0.0
    assert fitter.fixed_dataset_params['xS0_N1'] == 0.0
    return None


def test_mixed_four_filter_cube():
    """Phot-only, joint, and ast-only slots keep their indices."""
    data = make_data(
        ['ogle', 'spitzer', 'keck'],
        ['keck', 'gaia'],
        obs={
            'ogle': 'earth',
            'spitzer': 'mars',
            'keck': 'earth',
            'gaia': 'jupiter',
        },
    )
    fitter = _solver(data, model.PSPL_PhotAstrom_Par_Param1)
    names = list(fitter.fitter_param_names)
    assert names.count('xS0_E3') == 1
    assert 'xS0_E4' in names and 'xS0_N4' in names
    assert 'xS0_E1' not in names and 'xS0_E2' not in names
    assert 'mag_src4' not in names
    assert 'b_sff4' in names
    assert 'mag_src1' in names and 'mag_src3' in names
    assert fitter.fixed_dataset_params['mag_src4'] == 0.0
    assert fitter.map_phot_idx_to_ast_idx == [2, 3]
    assert list(fitter.obs_locations) == [
        'earth', 'mars', 'earth', 'jupiter',
    ]
    # Suffix 3 stays 3. Nothing is renumbered into the hole.
    assert 'b_sff3' in names
    return None


def test_unused_suffix_prior_warns():
    """A prior on xS0_E1 does not replace the default on xS0_E3."""
    data = make_data(['earth', 'spitzer', 'keck'], ['keck'])
    fitter = _solver(data, model.PSPL_PhotAstrom_Par_Param1)
    assert fitter.map_phot_idx_to_ast_idx == [2]
    assert 'xS0_E3' in fitter.fitter_param_names
    assert 'xS0_E1' not in fitter.fitter_param_names

    fitter.priors['xS0_E1'] = model_fitter.make_gen(-1e-4, 1e-4)
    with pytest.warns(UserWarning, match=r'xS0_E1.*xS0_E3'):
        fitter._check_b_sff_upper_bound()

    # The fitted suffix is silent.
    del fitter.priors['xS0_E1']
    fitter.priors['xS0_E3'] = model_fitter.make_gen(-1e-4, 1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        fitter._check_b_sff_upper_bound()

    from bagle import model_fitter_jax
    jax_fit = model_fitter_jax.MicrolensSolver(
        data,
        model_fitter_jax.mmodel.PSPL_PhotAstrom_Par_Param1,
        outputfiles_basename='/tmp/bagle_unused_prior_',
        verbose=False,
        seed=FIT_SEED,
    )
    assert jax_fit.map_phot_idx_to_ast_idx == [2]
    jax_fit.priors['xS0_E1'] = model_fitter.make_gen(-1e-4, 1e-4)
    with pytest.warns(UserWarning, match='xS0_E1'):
        jax_fit._check_b_sff_upper_bound()
    return None


def test_fix_sampled_param_holds_second_origin():
    """A second astrometric origin can be held at one number."""
    data = make_data(['ogle', 'spitzer', 'keck'], ['ogle', 'keck'])
    fitter = _solver(data, model.PSPL_PhotAstrom_noPar_Param1)
    assert fitter.map_phot_idx_to_ast_idx == [0, 2]
    assert 'xS0_E3' in fitter.fitter_param_names
    n_before = fitter.n_dims
    fitter.fix_fit_param('xS0_E3', np.array([0.012]))
    fitter.fix_fit_param('xS0_N3', -0.034)
    assert 'xS0_E3' not in fitter.fitter_param_names
    assert 'xS0_N3' not in fitter.fitter_param_names
    assert 'xS0_E1' in fitter.fitter_param_names
    assert fitter.n_dims == n_before - 2
    assert fitter.fixed_dataset_params['xS0_E3'] == pytest.approx(0.012)
    assert 'xS0_E3' not in fitter.priors

    params = {}
    for name in fitter.fitter_param_names:
        if name.startswith('xS0_E'):
            params[name] = 0.001
        elif name.startswith('xS0_N'):
            params[name] = -0.002
        else:
            median = fitter.priors[name].ppf(0.5)
            params[name] = 0.0 if not np.isfinite(median) else float(median)
    mod = fitter.get_model(params)
    np.testing.assert_allclose(mod.xS0[0], [0.001, -0.002])
    np.testing.assert_allclose(mod.xS0[2], [0.012, -0.034])

    from bagle import model_fitter_jax
    jax_fit = model_fitter_jax.MicrolensSolver(
        data,
        model_fitter_jax.mmodel.PSPL_PhotAstrom_noPar_Param1,
        outputfiles_basename='/tmp/bagle_fix_origin_',
        verbose=False,
        seed=FIT_SEED,
    )
    jax_fit.fix_fit_param('xS0_E3', 0.012)
    jax_fit.fix_fit_param('xS0_N3', -0.034)
    assert 'xS0_E3' not in jax_fit.fitter_param_names
    assert jax_fit.fixed_dataset_params['xS0_N3'] == pytest.approx(-0.034)
    return None


def test_fix_sampled_param_holds_shared_param():
    """A fixed shared parameter (t0) still reaches the model constructor."""
    from bagle import model_fitter_jax

    data = make_data(['ogle'], ['ogle'])
    fitters = [
        _solver(data, model.PSPL_PhotAstrom_noPar_Param1),
        model_fitter_jax.MicrolensSolver(
            data,
            model_fitter_jax.mmodel.PSPL_PhotAstrom_noPar_Param1,
            outputfiles_basename='/tmp/bagle_fix_shared_',
            verbose=False,
            seed=FIT_SEED,
        ),
    ]
    for fitter in fitters:
        fitter.fix_fit_param('t0', 57003.5)
        assert 't0' not in fitter.fitter_param_names

        # Median of each remaining prior, with 0 where the median is not finite.
        params = {}
        for name in fitter.fitter_param_names:
            median = fitter.priors[name].ppf(0.5)
            params[name] = 0.0 if not np.isfinite(median) else float(median)

        mod = fitter.get_model(params)
        assert mod.t0 == pytest.approx(57003.5)
    return None


def test_tie_sampled_param_copies_filter1_origin():
    """Suffix 3 takes whatever value suffix 1 has."""
    data = make_data(['ogle', 'spitzer', 'keck'], ['ogle', 'keck'])
    fitter = _solver(data, model.PSPL_PhotAstrom_noPar_Param1)
    n_before = fitter.n_dims
    fitter.tie_fit_param('xS0_E3', 'xS0_E1')
    fitter.tie_fit_param('xS0_N3', 'xS0_N1')
    assert fitter.n_dims == n_before - 2
    assert 'xS0_E3' not in fitter.fitter_param_names
    assert fitter.tied_params['xS0_E3'] == 'xS0_E1'

    params = {}
    for name in fitter.fitter_param_names:
        if name.startswith('xS0_E'):
            params[name] = 0.021
        elif name.startswith('xS0_N'):
            params[name] = -0.013
        else:
            median = fitter.priors[name].ppf(0.5)
            params[name] = 0.0 if not np.isfinite(median) else float(median)
    mod = fitter.get_model(params)
    np.testing.assert_allclose(mod.xS0[0], [0.021, -0.013])
    np.testing.assert_allclose(mod.xS0[2], [0.021, -0.013])
    np.testing.assert_allclose(mod.xS0[1], 0.0)

    from bagle import model_fitter_jax
    jax_fit = model_fitter_jax.MicrolensSolver(
        data,
        model_fitter_jax.mmodel.PSPL_PhotAstrom_noPar_Param1,
        outputfiles_basename='/tmp/bagle_tie_origin_',
        verbose=False,
        seed=FIT_SEED,
    )
    jax_fit.tie_fit_param('xS0_E3', 'xS0_E1')
    jax_fit.tie_fit_param('xS0_N3', 'xS0_N1')
    assert 'xS0_E3' not in jax_fit.fitter_param_names
    assert jax_fit.tied_params['xS0_N3'] == 'xS0_N1'
    return None


def test_tied_origin_numpy_and_jax_likelihood_agree():
    """A tied origin uses the source value inside the JAX likelihood.

    Filter 3 is tied to filter 1, the 4p2a ``tie_fit_param`` setup on
    a smaller cube. NumPy and JAX log-likelihoods must agree, and the
    gradient with respect to each tied-to parameter must be finite and
    nonzero.
    """
    from bagle import model_fitter_jax

    data = make_data(['ogle', 'spitzer', 'keck'], ['ogle', 'keck'])
    numpy_fit = _solver(data, model.PSPL_PhotAstrom_noPar_Param1)
    numpy_fit.tie_fit_param('xS0_E3', 'xS0_E1')
    numpy_fit.tie_fit_param('xS0_N3', 'xS0_N1')

    jax_fit = model_fitter_jax.MicrolensSolver(
        data,
        model_fitter_jax.mmodel.PSPL_PhotAstrom_noPar_Param1,
        outputfiles_basename='/tmp/bagle_tie_lnl_',
        verbose=False,
        seed=FIT_SEED,
    )
    jax_fit.tie_fit_param('xS0_E3', 'xS0_E1')
    jax_fit.tie_fit_param('xS0_N3', 'xS0_N1')
    names = list(jax_fit.fitter_param_names)
    assert names == list(numpy_fit.fitter_param_names)
    assert 'xS0_E3' not in names and 'xS0_N3' not in names

    # An origin away from the astrometric track, so both tied filters
    # contribute a residual that depends on the source slot.
    cube = np.asarray(_physical_cube(jax_fit), dtype=float)
    cube[names.index('xS0_E1')] = 0.021
    cube[names.index('xS0_N1')] = -0.013

    ln_numpy = float(numpy_fit.log_likely(cube))
    ln_jax = float(jax_fit.evaluate_loglik_jax(cube))
    assert np.isfinite(ln_numpy) and np.isfinite(ln_jax)
    np.testing.assert_allclose(ln_jax, ln_numpy, rtol=1e-8, atol=1e-8)

    grad = np.asarray(jax_fit.grad_loglik_jax(cube), dtype=float)
    for name in ('xS0_E1', 'xS0_N1'):
        component = float(grad[names.index(name)])
        assert np.isfinite(component)
        assert component != 0.0
    return None


def test_numpy_and_jax_likelihood_see_second_observer(monkeypatch):
    """Both fitters send each filter's observer into the parallax table."""
    seen = []

    def _fake(ra, dec, mjd, obsLocation='earth'):
        seen.append(str(obsLocation))
        times = np.atleast_1d(np.asarray(mjd, dtype=float))
        if str(obsLocation) == 'spitzer':
            east, north = 0.4, -0.2
        else:
            east, north = 0.05, 0.01
        return np.column_stack([
            np.full(times.size, east),
            np.full(times.size, north),
        ])

    monkeypatch.setattr(
        'bagle.parallax.parallax_in_direction', _fake
    )
    data = make_data(
        ['ogle', 'spitzer'],
        ['ogle'],
        obs={'ogle': 'earth', 'spitzer': 'spitzer'},
    )
    numpy_fit = _solver(data, model.PSPL_PhotAstrom_Par_Param1)
    cube = []
    for name in numpy_fit.fitter_param_names:
        raw = numpy_fit.priors[name].ppf(0.5)
        value = float(np.asarray(raw).ravel()[0])
        # The t0 window can be empty for a flat light curve. Use the
        # epoch the fake photometry was built around.
        if not np.isfinite(value):
            value = 57000.0 if name == 't0' else 0.1
        cube.append(value)
    cube = np.asarray(cube, dtype=float)
    seen.clear()
    ln_numpy = float(numpy_fit.log_likely(cube))
    assert 'spitzer' in seen
    assert 'earth' in seen

    from bagle import model_fitter_jax
    jax_fit = model_fitter_jax.MicrolensSolver(
        data,
        model_fitter_jax.mmodel.PSPL_PhotAstrom_Par_Param1,
        outputfiles_basename='/tmp/bagle_multi_loc_jax_',
        verbose=False,
        seed=FIT_SEED,
    )
    assert list(jax_fit.fitter_param_names) == list(
        numpy_fit.fitter_param_names
    )
    seen.clear()
    ln_jax = float(jax_fit.evaluate_loglik_jax(cube))
    assert 'spitzer' in seen
    assert np.isfinite(ln_numpy) and np.isfinite(ln_jax)
    np.testing.assert_allclose(ln_jax, ln_numpy, rtol=1e-5, atol=1e-4)
    return None


def test_joint_context_reads_each_filter_origin():
    """Each filter's class vector reads that filter's xS0 suffix.

    OGLE and Keck are joint. Spitzer is photometry only, so its
    origin is the fixed value. The context likelihood matches
    the NumPy likelihood.
    """
    from bagle.kernels import jax_physics
    from bagle import model_fitter_jax

    data = make_data(
        ['ogle', 'keck', 'spitzer'],
        ['ogle', 'keck'],
    )
    numpy_fit = _solver(data, model.PSPL_PhotAstrom_Par_Param1)
    jax_fit = model_fitter_jax.MicrolensSolver(
        data,
        model_fitter_jax.mmodel.PSPL_PhotAstrom_Par_Param1,
        outputfiles_basename='/tmp/bagle_multi_loc_joint_',
        verbose=False,
        seed=FIT_SEED,
    )
    ctx = jax_physics.build_jax_joint_likelihood_context(jax_fit)
    assert ctx is not None
    names = list(jax_fit.fitter_param_names)
    base = list(jax_fit.model_class.fitter_param_names)
    i_e = base.index('xS0_E')
    i_n = base.index('xS0_N')
    assert ctx.filters[0].class_slots[i_e] == (
        'i', names.index('xS0_E1')
    )
    assert ctx.filters[1].class_slots[i_e] == (
        'i', names.index('xS0_E2')
    )
    assert ctx.filters[0].class_slots[i_n] == (
        'i', names.index('xS0_N1')
    )
    assert ctx.filters[1].class_slots[i_n] == (
        'i', names.index('xS0_N2')
    )
    # Spitzer has no astrometry, so the origin is held fixed.
    assert ctx.filters[2].class_slots[i_e][0] == 'v'
    assert ctx.filters[2].class_slots[i_n][0] == 'v'
    assert 'xS0_E3' not in names

    cube = []
    for name in numpy_fit.fitter_param_names:
        raw = numpy_fit.priors[name].ppf(0.5)
        value = float(np.asarray(raw).ravel()[0])
        if not np.isfinite(value):
            value = 57000.0 if name == 't0' else 0.1
        cube.append(value)
    cube = np.asarray(cube, dtype=float)
    cube[names.index('xS0_E1')] = 0.001
    cube[names.index('xS0_N1')] = -0.002
    cube[names.index('xS0_E2')] = 0.012
    cube[names.index('xS0_N2')] = 0.004
    ln_numpy = float(numpy_fit.log_likely(cube))
    ln_jax = float(jax_physics.log_likelihood_from_joint_context(
        cube, ctx, jax_fit.model_class
    ))
    np.testing.assert_allclose(ln_jax, ln_numpy, rtol=1e-5, atol=1e-4)
    return None


def test_legacy_fits_copies_unsuffixed_origin():
    """An old chain's single xS0 fills every filter.

    ``pi_ref_frame`` is copied only for a RefPar destination. The
    helper stub has no model class, so that column stays unsuffixed.
    Copying it there was the old assertion, and it was wrong.
    """
    table = Table()
    table['xS0_E'] = np.array([0.01, 0.02])
    table['xS0_N'] = np.array([-0.03, -0.04])
    table['pi_ref_frame'] = np.array([0.2, 0.3])
    table['t0'] = np.array([57000.0, 57001.0])
    # Copy before the first adapt. That call adds the suffixed columns.
    ref_table = table.copy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = adapt_legacy_filter_columns(table, 3)
    assert any('xS0_E' in str(item.message) for item in caught)
    for suffix in (1, 2, 3):
        np.testing.assert_array_equal(out[f'xS0_E{suffix}'], table['xS0_E'])
        np.testing.assert_array_equal(out[f'xS0_N{suffix}'], table['xS0_N'])
        assert f'pi_ref_frame{suffix}' not in out.colnames
    # The legacy column is kept, not overwritten with zero.
    np.testing.assert_array_equal(out['xS0_E'], np.array([0.01, 0.02]))
    np.testing.assert_array_equal(out['pi_ref_frame'], np.array([0.2, 0.3]))

    class _Ref:
        filt_param_names = ('pi_ref_frame', 'b_sff', 'mag_src')

    stub = SimpleNamespace(n_filters=3, model_class=_Ref)
    out_ref = MicrolensSolver.adapt_legacy_filter_columns(stub, ref_table)
    for suffix in (1, 2, 3):
        np.testing.assert_array_equal(
            out_ref[f'pi_ref_frame{suffix}'], table['pi_ref_frame']
        )
    return None


def test_legacy_phot_suffix_must_match_n_filters():
    """A chain whose largest photometric suffix is not n_filters raises."""
    table = Table()
    table['b_sff1'] = np.array([0.5])
    table['b_sff2'] = np.array([0.6])
    table['xS0_E'] = np.array([0.01])
    with pytest.raises(ValueError, match='n_filters'):
        adapt_legacy_filter_columns(table, 3)
    return None


def test_split_param_filter_index_keeps_trailing_zero():
    """Filter 10 is a suffix. A trailing 0 stays in the name."""
    split = model_fitter.split_param_filter_index1
    assert split('b_sff10') == ('b_sff', 10)
    assert split('xS0_E20') == ('xS0_E', 20)
    assert split('t0') == ('t0', None)
    assert split('u0') == ('u0', None)
    assert split('piE_N2') == ('piE_N', 2)
    assert split('mag_base10') == ('mag_base', 10)
    # gp_log_S0 ends in 0. Filter 1 is gp_log_S01, not gp_log_S + 1.
    assert split('gp_log_S0') == ('gp_log_S0', None)
    assert split('gp_log_S01') == ('gp_log_S0', 1)
    return None


def test_legacy_loader_on_fitter(tmp_path):
    """load_mnest_results copies unsuffixed columns for this model."""
    data = make_data(['ogle', 'keck'], ['ogle', 'keck'])
    outroot = str(tmp_path / 'chain')
    fitter = model_fitter.MicrolensSolver(
        data,
        model.PSPL_PhotAstrom_noPar_Param1,
        outputfiles_basename=outroot,
        verbose=False,
        seed=FIT_SEED,
    )
    # A pre-written FITS file, so the loader does not rebuild from txt.
    table = Table()
    table['weights'] = np.array([1.0])
    table['logLike'] = np.array([0.0])
    table['xS0_E'] = np.array([0.11])
    table['xS0_N'] = np.array([-0.22])
    table.write(outroot + '.fits', overwrite=True)
    loaded = fitter.load_mnest_results(remake_fits=False)
    assert loaded['xS0_E1'][0] == pytest.approx(0.11)
    assert loaded['xS0_E2'][0] == pytest.approx(0.11)
    assert loaded['xS0_N1'][0] == pytest.approx(-0.22)
    assert loaded['xS0_N2'][0] == pytest.approx(-0.22)
    return None


def test_both_plain_and_suffixed_origin_raises():
    """A holed cube cannot also carry the unsuffixed legacy name."""
    table = Table()
    table['xS0_E'] = np.array([0.1])
    table['xS0_E1'] = np.array([0.2])
    with pytest.raises(ValueError):
        adapt_legacy_filter_columns(table, 2)
    return None


def test_get_model_accepts_unsuffixed_origin():
    """A fake-data dict keyed by ``xS0_E`` fills every filter slot."""
    data = make_data(['ogle', 'keck'], ['ogle', 'keck'])
    fitter = _solver(data, model.PSPL_PhotAstrom_noPar_Param1)
    params = {}
    for name in fitter.fitter_param_names:
        if name.startswith('xS0_'):
            continue
        median = fitter.priors[name].ppf(0.5)
        params[name] = 0.0 if not np.isfinite(median) else float(median)

    # One historical origin is copied into both joint filters.
    params['xS0_E'] = 0.01
    params['xS0_N'] = -0.02
    mod = fitter.get_model(params)
    np.testing.assert_allclose(mod.xS0[:, 0], 0.01)
    np.testing.assert_allclose(mod.xS0[:, 1], -0.02)

    # A length-1 array is that same scalar, not a one-filter vector.
    params['xS0_E'] = np.array([0.01])
    params['xS0_N'] = np.array([-0.02])
    mod = fitter.get_model(params)
    np.testing.assert_allclose(mod.xS0[:, 0], 0.01)
    np.testing.assert_allclose(mod.xS0[:, 1], -0.02)
    return None


def test_unsuffixed_origin_vector_is_per_filter():
    """A length-n origin supplies element k to suffix k+1."""
    data = make_data(['ogle', 'keck'], ['ogle', 'keck'])
    fitter = _solver(data, model.PSPL_PhotAstrom_noPar_Param1)
    params = {}
    for name in fitter.fitter_param_names:
        if name.startswith('xS0_'):
            continue
        median = fitter.priors[name].ppf(0.5)
        params[name] = 0.0 if not np.isfinite(median) else float(median)
    params['xS0_E'] = np.array([0.1, 0.2])
    params['xS0_N'] = np.array([-0.3, -0.4])
    mod = fitter.get_model(params)
    np.testing.assert_allclose(mod.xS0, [[0.1, -0.3], [0.2, -0.4]])

    # Photometry-only slots stay at the fixed origin. The fitted
    # astrometric filter reads its own element, not the whole vector.
    holed = make_data(['ogle', 'spitzer', 'keck'], ['keck'])
    holed_fit = _solver(holed, model.PSPL_PhotAstrom_noPar_Param1)
    holed_params = {}
    for name in holed_fit.fitter_param_names:
        if name.startswith('xS0_'):
            continue
        median = holed_fit.priors[name].ppf(0.5)
        holed_params[name] = (
            0.0 if not np.isfinite(median) else float(median)
        )
    holed_params['xS0_E'] = np.array([0.1, 0.2, 0.3])
    holed_params['xS0_N'] = np.array([-0.1, -0.2, -0.3])
    holed_mod = holed_fit.get_model(holed_params)
    np.testing.assert_allclose(holed_mod.xS0[0], 0.0)
    np.testing.assert_allclose(holed_mod.xS0[1], 0.0)
    np.testing.assert_allclose(holed_mod.xS0[2], [0.3, -0.3])
    return None


def test_sim_string_is_not_a_catalog_list():
    """The historical ``phot_data='sim'`` label still builds a fitter."""
    data = make_data(['ogle'], ['ogle'])
    data['phot_data'] = 'sim'
    data['ast_data'] = 'sim'
    fitter = _solver(data, model.PSPL_PhotAstrom_noPar_Param1)
    assert fitter.filt_names == ['phot1']
    assert 'xS0_E1' in fitter.fitter_param_names
    return None


def test_refpar_jax_likelihood_uses_per_filter_pi_ref(monkeypatch):
    """NumPy and JAX log-likelihoods both apply each filter's offset."""
    def _fake(ra, dec, mjd, obsLocation='earth'):
        times = np.atleast_1d(np.asarray(mjd, dtype=float))
        if str(obsLocation) == 'spitzer':
            east, north = 0.4, -0.2
        else:
            east, north = 0.05, 0.01
        return np.column_stack([
            np.full(times.size, east),
            np.full(times.size, north),
        ])

    monkeypatch.setattr(
        'bagle.parallax.parallax_in_direction', _fake
    )
    data = make_data(
        ['ogle', 'spitzer'],
        ['ogle', 'spitzer'],
        obs={'ogle': 'earth', 'spitzer': 'spitzer'},
    )
    numpy_fit = _solver(data, model.PSPL_PhotAstrom_RefPar_Param3)
    names = list(numpy_fit.fitter_param_names)
    assert 'pi_ref_frame1' in names
    assert 'pi_ref_frame2' in names
    # Prior medians put piE at 0, which makes thetaE_hat undefined.
    # Use a physical point, with a different offset on each filter.
    defaults = {
        't0': 57000.0,
        'u0_amp': 0.05,
        'tE': 30.0,
        'log10_thetaE': float(np.log10(0.8)),
        'piS': 0.15,
        'piE_E': 0.01,
        'piE_N': 0.02,
        'xS0_E': 0.0,
        'xS0_N': 0.0,
        'muS_E': 0.0,
        'muS_N': 0.0,
        'b_sff': 0.8,
        'mag_base': 19.0,
    }
    cube = []
    for name in names:
        if name == 'pi_ref_frame1':
            cube.append(0.4)
        elif name == 'pi_ref_frame2':
            cube.append(-0.7)
        else:
            cube.append(defaults[name.rstrip('123456789')])
    cube = np.asarray(cube, dtype=float)
    ln_numpy = float(numpy_fit.log_likely(cube))

    from bagle import model_fitter_jax
    jax_fit = model_fitter_jax.MicrolensSolver(
        data,
        model_fitter_jax.mmodel.PSPL_PhotAstrom_RefPar_Param3,
        outputfiles_basename='/tmp/bagle_refpar_jax_',
        verbose=False,
        seed=FIT_SEED,
    )
    assert list(jax_fit.fitter_param_names) == names
    assert list(jax_fit.obs_locations) == ['earth', 'spitzer']
    ln_jax = float(jax_fit.evaluate_loglik_jax(cube))
    assert np.isfinite(ln_numpy) and np.isfinite(ln_jax)
    np.testing.assert_allclose(ln_jax, ln_numpy, rtol=1e-5, atol=1e-4)

    # Filter 2's offset is in the likelihood, not ignored.
    shifted = cube.copy()
    shifted[names.index('pi_ref_frame2')] = 1.5
    ln_shift = float(numpy_fit.log_likely(shifted))
    ln_shift_jax = float(jax_fit.evaluate_loglik_jax(shifted))
    assert abs(ln_shift - ln_numpy) > 1.0
    np.testing.assert_allclose(
        ln_shift_jax, ln_shift, rtol=1e-5, atol=1e-4
    )
    return None


def _physical_cube(fitter):
    """Fitted values that keep piE and the GP dictionaries finite.

    Parameters
    ----------
    fitter : MicrolensSolver
        Solver whose ``fitter_param_names`` set the cube order.

    Returns
    -------
    values : list of float
        One value per fitted name.
    """
    defaults = {
        't0': 57000.0,
        'u0_amp': 0.1,
        'tE': 30.0,
        'thetaE': 0.8,
        'log10_thetaE': float(np.log10(0.8)),
        'piS': 0.15,
        'piE_E': 0.05,
        'piE_N': 0.05,
        'xS0_E': 0.0,
        'xS0_N': 0.0,
        'muS_E': 0.0,
        'muS_N': 0.0,
        'b_sff': 0.9,
        'mag_src': 19.0,
        'mag_base': 19.0,
        'gp_log_sigma': -1.0,
        'gp_log_rho': 0.5,
        'gp_log_S0': -2.0,
        'gp_log_omega0': 0.0,
        'gp_rho': 1.5,
        'gp_log_omega04_S0': -6.0,
        'gp_log_omega0_S0': -2.0,
        'gp_log_jit_sigma': -4.0,
        'pi_ref_frame': 0.0,
        'mL': 1.0,
        'beta': 0.4,
        'dL': 4000.0,
        'dL_dS': 0.5,
        'muL_E': 1.0,
        'muL_N': -1.0,
    }
    values = []
    for name in fitter.fitter_param_names:
        base = name.rstrip('123456789')
        if base in defaults:
            values.append(defaults[base])
            continue
        raw = fitter.priors[name].ppf(0.5)
        value = float(np.asarray(raw).ravel()[0])
        if not np.isfinite(value):
            value = 1.0
        values.append(value)
    return values


def _ctypes_cube(values, n_params):
    """A PyMultiNest-style pointer plus the backing buffer.

    Parameters
    ----------
    values : sequence of float
        Fitted parameters. Derived slots stay zero.
    n_params : int
        Full MultiNest length, including derived parameters.

    Returns
    -------
    pointer : ctypes.POINTER(ctypes.c_double)
        What ``pymultinest`` passes into the likelihood.
    buffer : ctypes.Array
        The allocation ``pointer`` refers to. Keep this alive.
    """
    import ctypes

    buf = (ctypes.c_double * int(n_params))()
    for i, value in enumerate(values):
        buf[i] = float(value)
    pointer = ctypes.cast(buf, ctypes.POINTER(ctypes.c_double))
    return pointer, buf


def test_get_model_accepts_ctypes_multinest_cube():
    """A ctypes cube builds the model; LogLikelihood writes derived params."""
    import ctypes

    data = make_data(['ogle'], ['ogle'])
    fitter = _solver(data, model.PSPL_PhotAstrom_noPar_Param1)
    fitted = _physical_cube(fitter)
    pointer, buf = _ctypes_cube(fitted, fitter.n_params)
    # This is the TypeError on 3ecd079: LP_c_double has no len().
    with pytest.raises(TypeError):
        len(pointer)
    assert isinstance(pointer, ctypes._Pointer)

    # get_model reads the cube but leaves the derived slots alone.
    n_add = len(fitter.additional_param_names)
    mod = fitter.get_model(pointer)
    assert np.isfinite(mod.t0)
    assert all(pointer[fitter.n_dims + i] == 0.0 for i in range(n_add))

    # LogLikelihood writes the derived values after the fitted ones.
    lnL = float(fitter.LogLikelihood(pointer))
    assert np.isfinite(lnL)
    written = [pointer[fitter.n_dims + i] for i in range(n_add)]
    np.testing.assert_allclose(written, fitter.get_derived_param_values(mod))
    assert any(np.isfinite(value) and value != 0.0 for value in written)

    # A fitted-only list is not extended.
    short = list(fitted)
    fitter.get_model(short)
    assert len(short) == fitter.n_dims

    # Dict, Row, and positional inputs give the same likelihood.
    names = fitter.fitter_param_names
    row = Table(rows=[list(fitted)], names=names)[0]
    for params in (dict(zip(names, fitted)), row, short):
        np.testing.assert_allclose(fitter.log_likely(params), lnL)

    from bagle import model_fitter_jax
    jax_fit = model_fitter_jax.MicrolensSolver(
        data,
        model_fitter_jax.mmodel.PSPL_PhotAstrom_noPar_Param1,
        outputfiles_basename='/tmp/bagle_ctypes_jax_',
        verbose=False,
        seed=FIT_SEED,
    )
    jax_pointer, _jax_buf = _ctypes_cube(
        _physical_cube(jax_fit), jax_fit.n_params
    )
    jax_mod = jax_fit.get_model(jax_pointer)
    assert np.isfinite(jax_mod.t0)
    ln_jax = float(jax_fit.log_likely(jax_pointer))
    assert np.isfinite(ln_jax)
    np.testing.assert_allclose(ln_jax, lnL, rtol=1e-5, atol=1e-4)
    return None


def test_jaxlike_results_get_derived_params_on_load(tmp_path):
    """JaxLike chains have zero derived columns; loading fills them."""
    from bagle import model_fitter_jax

    data = make_data(['ogle'], ['ogle'])
    fitter = model_fitter_jax.MicrolensSolverJaxLike(
        data, model_fitter_jax.mmodel.PSPL_PhotAstrom_noPar_Param1,
        outputfiles_basename=str(tmp_path / 'jaxlike_'), verbose=False,
        seed=FIT_SEED)
    assert not fitter.derived_in_cube

    # MultiNest .txt rows: weight, -2 lnL, fitted values, zero derived values.
    fitted = np.array(_physical_cube(fitter))
    rows = [fitted, fitted * 1.001]
    n_add = len(fitter.additional_param_names)
    np.savetxt(fitter.outputfiles_basename + '.txt',
               [[0.5, 10.0, *row, *np.zeros(n_add)] for row in rows])

    tab = fitter.load_mnest_results(remake_fits=True)
    for row, tab_row in zip(rows, tab):
        expected = fitter.get_derived_param_values(fitter.get_model(row))
        np.testing.assert_allclose(
            [tab_row[name] for name in fitter.additional_param_names], expected)

    # The .fits cache keeps the derived values.
    cached = fitter.load_mnest_results()
    for name in fitter.additional_param_names:
        np.testing.assert_allclose(cached[name], tab[name])
    return None


def test_gp_get_model_passes_optional_dicts():
    """GP hyperparameters reach the constructor as per-filter dicts."""
    cases = [
        (
            ['ogle'],
            [],
            model.PSPL_Phot_Par_GP_Param2,
            'PSPL_Phot_Par_GP_Param2',
        ),
        (
            ['ogle'],
            ['ogle'],
            model.PSPL_PhotAstrom_Par_GP_Param2,
            'PSPL_PhotAstrom_Par_GP_Param2',
        ),
    ]
    from bagle import model_fitter_jax

    for phot, ast, numpy_cls, jax_name in cases:
        data = make_data(phot, ast)
        fitter = _solver(data, numpy_cls)
        assert any(name.startswith('gp_') for name in fitter.fitter_param_names)
        pointer, _buf = _ctypes_cube(
            _physical_cube(fitter), fitter.n_params
        )
        mod = fitter.get_model(pointer)
        assert isinstance(mod.gp_log_sigma, dict)
        assert 0 in mod.gp_log_sigma
        assert list(mod.use_gp_phot) == [True]
        lnL = float(fitter.log_likely(pointer))
        assert np.isfinite(lnL)

        jax_cls = getattr(model_fitter_jax.mmodel, jax_name)
        jax_fit = model_fitter_jax.MicrolensSolver(
            data,
            jax_cls,
            outputfiles_basename='/tmp/bagle_gp_jax_',
            verbose=False,
            seed=FIT_SEED,
        )
        jax_pointer, _jax_buf = _ctypes_cube(
            _physical_cube(jax_fit), jax_fit.n_params
        )
        jax_mod = jax_fit.get_model(jax_pointer)
        assert isinstance(jax_mod.gp_log_sigma, dict)
        assert 0 in jax_mod.gp_log_sigma
        ln_jax = float(jax_fit.log_likely(jax_pointer))
        assert np.isfinite(ln_jax)
    return None


def test_auto_observer_names():
    """Catalog auto-mapping sends Spitzer off Earth and leaves OGLE."""
    from bagle.data import _auto_observer

    assert _auto_observer('Ch1_Spitzer') == 'spitzer'
    assert _auto_observer('I_OGLE') == 'earth'
    assert _auto_observer('Kp_Keck') == 'earth'
    assert _auto_observer('HST_F814W') == 'earth'
    assert _auto_observer('MOA') == 'earth'
    assert _auto_observer('KMT_DIA') == 'earth'
    return None


def test_observer_ranges_are_lazy_and_cached(monkeypatch):
    """
    Horizons is queried on first use only, once per observer, and an
    unreachable Horizons falls back to the unclipped times with one warning.
    """
    calls = []

    def fail(observer):
        # Stand-in for an offline JPL Horizons query.
        calls.append(observer)
        raise ConnectionError('offline')

    monkeypatch.setattr(model_fitter, 'get_horizons_mjd_range', fail)
    monkeypatch.setattr(model_fitter, 't_lim_obsLocation', {})
    t_mod = np.arange(56700.0, 56710.0)

    # Earth needs no ephemeris range: no query at all.
    earth = model_fitter._observer_limited_plot_times(t_mod, 10, 'earth')
    assert calls == []
    assert earth[0] == 56690.0

    # First JWST use queries once, warns, and keeps the data times.
    with pytest.warns(RuntimeWarning, match='JWST ephemeris date range'):
        jwst = model_fitter._observer_limited_plot_times(t_mod, 10, 'jwst')
    np.testing.assert_array_equal(jwst, t_mod)

    # The failure is cached: no second query.
    model_fitter._observer_limited_plot_times(t_mod, 10, 'JWST')
    assert calls == ['JWST']

    return None


def test_gaia_1d_chi2_and_residuals_use_scan_frame():
    """
    Along-scan (1-D) astrometry made from the model has zero chi^2 and zero
    residuals in calc_chi2_manual, get_residual and the likelihood.
    """
    from bagle import frame_convert

    cls = model.PSPL_PhotAstrom_noPar_Param1
    data = make_data(['ogle'], ['ogle'])
    fitter = _solver(data, cls)

    # Parameters at the prior medians, and the model they define.
    names = fitter.fitter_param_names
    params = {n: fitter.priors[n].ppf(0.5) for n in names}
    params['t0'] = 57000.0
    mod = fitter.get_model(params)

    # Noise-free along-scan positions; no across-scan (ypos) data.
    t_ast = data['t_ast1']
    scan = np.linspace(10.0, 170.0, t_ast.size)
    pos = mod.get_astrometry(t_ast, filt_idx=0)
    w, _z = frame_convert.convert_astrometry_to_scan_frame(pos[:, 0],
                                                           pos[:, 1], scan)
    data_1d = dict(data)
    data_1d['xpos1'] = w
    data_1d['scan_angle1'] = scan
    data_1d.pop('ypos1')
    data_1d.pop('ypos_err1')
    fitter_1d = _solver(data_1d, cls)

    # Astrometric chi^2 and residuals vanish only in the scan frame: the
    # total chi^2 is the photometric part alone.
    mag = mod.get_photometry(data['t_phot1'], 0)
    chi2_phot = np.sum(((data['mag1'] - mag) / data['mag_err1']) ** 2)
    chi2 = fitter_1d.calc_chi2_manual(params)
    assert np.isclose(chi2, chi2_phot, rtol=1e-10)

    chi_x, chi_y, _chi_m = fitter_1d.get_residual(params)
    np.testing.assert_allclose(chi_x[0], 0.0, atol=1e-9)
    assert chi_y[0] is None

    return None


@pytest.mark.parametrize('backend', ['numpy', 'jax'])
@pytest.mark.parametrize('along_scan', [False, True], ids=['2d', 'gaia'])
def test_plot_model_and_data_zoomed_astrometry(tmp_path, along_scan, backend):
    """
    plot_model_and_data saves zoomed astrometry figures for RA/Dec data and
    for along-scan (Gaia) data, which have no across-scan figures.
    """
    from bagle import frame_convert

    # Model and fitter modules under test.
    mod_module, fit_module = model, model_fitter
    if backend == 'jax':
        mod_module = pytest.importorskip('bagle.model_jax')
        fit_module = pytest.importorskip('bagle.model_fitter_jax')

    cls = mod_module.PSPL_PhotAstrom_noPar_Param1
    out = str(tmp_path) + '/'
    data = make_data(['ogle'], ['ogle'])
    fitter = fit_module.MicrolensSolver(data, cls, outputfiles_basename=out)

    # Model at the prior medians.
    params = {n: fitter.priors[n].ppf(0.5) for n in fitter.fitter_param_names}
    params['t0'] = 57000.0
    mod = fitter.get_model(params)

    if along_scan:
        # Replace RA/Dec by noise-free along-scan positions.
        scan = np.linspace(10.0, 170.0, data['t_ast1'].size)
        pos = mod.get_astrometry(data['t_ast1'], filt_idx=0)
        data = dict(data)
        data['xpos1'] = frame_convert.convert_astrometry_to_scan_frame(
            pos[:, 0], pos[:, 1], scan)[0]
        data['scan_angle1'] = scan
        del data['ypos1'], data['ypos_err1']
        fitter = fit_module.MicrolensSolver(data, cls, outputfiles_basename=out)
        names = ['time_AL_1', 'time_AL_remove_pm_1']
    else:
        names = ['time_RA_1', 'time_Dec_1',
                 'time_RA_remove_pm_1', 'time_Dec_remove_pm_1',
                 'longtime_RA_remove_pm1', 'longtime_Dec_remove_pm1']

    # The input model exercises the residual-panel comparison as well.
    fitter.plot_model_and_data(mod, input_model=mod, suffix='_z',
                               zoomx=[[56990.0, 57010.0]], zoomy=[[-5.0, 5.0]],
                               zoomy_res=[[-1.0, 1.0]])

    saved = {p.name for p in tmp_path.glob('astr_*zoom.png')}
    assert saved == {f'astr_{name}_zzoom.png' for name in names}

    return None


def test_plot_model_and_data_zoom_more_astrometry_than_photometry(tmp_path):
    """
    Zoom lists have one entry per photometric data set; astrometric data sets
    beyond that get no zoomed figure and raise no error.
    """
    cls = model.PSPL_PhotAstrom_noPar_Param1
    data = make_data(['ogle'], ['ogle', 'keck'])
    fitter = MicrolensSolver(data, cls, outputfiles_basename=str(tmp_path) + '/')
    assert (fitter.n_phot_sets, fitter.n_ast_sets) == (1, 2)

    params = {n: fitter.priors[n].ppf(0.5) for n in fitter.fitter_param_names}
    params['t0'] = 57000.0
    fitter.plot_model_and_data(fitter.get_model(params),
                               zoomx=[[56990.0, 57010.0]])

    # Zoomed figures for the first data set only; both have the normal ones.
    assert (tmp_path / 'astr_time_RA_1zoom.png').exists()
    assert not (tmp_path / 'astr_time_RA_2zoom.png').exists()
    assert (tmp_path / 'astr_time_RA_2.png').exists()

    return None
