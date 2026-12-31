import os
import inspect
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np
import pytest
from bagle import model
from bagle import plot_models


def _make_psbl_photastrom():
    """
    Build a simple PSBL photometry+astrometry test model.

    Returns
    -------
    psbl : bagle.model.PSBL_PhotAstrom_noPar_Param2
        A caustic-crossing PSBL event used by plotter smoke tests.
    """
    # Geometric and photometric parameters, matching other PSBL tests.
    raL = 259.5
    decL = -29.0
    t0 = 57000.0
    u0 = 0.3
    tE = 200.0
    piE_E = 0.01
    piE_N = -0.01
    b_sff = np.array([1.0])
    mag_src = np.array([18.0])
    thetaE = 3.0
    xS0_E = 0.0
    xS0_N = 0.01
    muS_E = 3.0
    muS_N = 0.0
    piS = (1.0 / 8000.0) * 1e3
    q = 0.8
    sep = 3.0
    alpha = 135.0
    dmag_L1_L2 = np.array([0.0])

    psbl = model.PSBL_PhotAstrom_noPar_Param2(
        t0, u0, tE, thetaE, piS, piE_E, piE_N,
        xS0_E, xS0_N, muS_E, muS_N, q, sep, alpha,
        b_sff, mag_src, dmag_L1_L2,
        raL=raL, decL=decL, root_tol=1e-4,
    )

    return psbl


def test_plot_PSBL_static_writes_png():
    """
    Smoke-test the static PSBL geometry plotter.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Notes
    -----
    Uses a short time window and few samples so the image-array
    calculation stays cheap. The Agg backend avoids a GUI display.
    """
    psbl = _make_psbl_photastrom()

    # Write into a temp dir so the test does not litter the repo.
    tmpdir = tempfile.mkdtemp()
    outfile = os.path.join(tmpdir, 'psbl_geometry_static.png')

    result = plot_models.plot_PSBL_static(
        psbl, duration=2, time_steps=40, outfile=outfile,
    )

    # Explicit None return is part of the plotter contract.
    assert result is None
    assert os.path.isfile(outfile)
    assert os.path.getsize(outfile) > 0

    return None


def test_plot_PSBL_signature_unchanged():
    """
    Confirm plot_PSBL keeps its public signature.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Notes
    -----
    This only checks the call signature so ``plot_PSBL`` stays frozen.
    """
    sig = inspect.signature(plot_models.plot_PSBL)
    params = list(sig.parameters)

    assert params == ['psbl', 'duration', 'time_steps', 'outfile']
    assert sig.parameters['duration'].default == 10
    assert sig.parameters['time_steps'].default == 300
    assert sig.parameters['outfile'].default == 'psbl_geometry.png'

    return None


def _make_bsbl_photastrom():
    """
    Build a simple BSBL photometry+astrometry test model.

    Returns
    -------
    bsbl : bagle.model.BSBL_PhotAstrom_noPar_Param1
        A static-binary BSBL event used by plotter smoke tests.
        Parameters match ``test_BSBL_PhotAstrom_Par_Param1`` in
        ``tests/test_model.py``.
    """
    # Physical parameters from the existing BSBL unit tests.
    raL = 259.5
    decL = -28.5
    mLp = 10.0
    mLs = 3.0
    t0 = 57000.0
    xS0_E = 0.001
    xS0_N = 0.0
    beta = 1.0
    muL_E = 0.0
    muL_N = 0.0
    muS_E = -3.0
    muS_N = 0.0
    dL = 4000.0
    dS = 8000.0
    sepL = 3.0
    alphaL = -35.0
    sepS = 0.5
    alphaS = 0.0
    mag_src_pri = np.array([18.0])
    mag_src_sec = np.array([19.0])
    b_sff = np.array([1.0])
    dmag_Lp_Ls = np.array([20.0])

    bsbl = model.BSBL_PhotAstrom_noPar_Param1(
        mLp, mLs, t0, xS0_E, xS0_N,
        beta, muL_E, muL_N, muS_E, muS_N,
        dL, dS, sepL, alphaL, sepS, alphaS,
        mag_src_pri, mag_src_sec, b_sff, dmag_Lp_Ls,
        raL=raL, decL=decL, root_tol=1e-4,
    )

    return bsbl


def test_plot_BSBL_static_writes_png():
    """
    Smoke-test the static BSBL geometry plotter.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Notes
    -----
    Uses a short time window and few samples so the image-array
    calculation stays cheap. The Agg backend avoids a GUI display.
    """
    bsbl = _make_bsbl_photastrom()

    tmpdir = tempfile.mkdtemp()
    outfile = os.path.join(tmpdir, 'bsbl_geometry_static.png')

    result = plot_models.plot_BSBL_static(
        bsbl, duration=2, time_steps=40, outfile=outfile,
    )

    assert result is None
    assert os.path.isfile(outfile)
    assert os.path.getsize(outfile) > 0

    return None


def test_plot_BSBL_signature():
    """
    Confirm plot_BSBL has a stable public signature.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Notes
    -----
    Mirrors ``test_plot_PSBL_signature_unchanged``. The animated
    plotter is not executed here because it writes an mp4.
    """
    sig = inspect.signature(plot_models.plot_BSBL)
    params = list(sig.parameters)

    assert params == ['bsbl', 'duration', 'time_steps', 'outfile']
    assert sig.parameters['duration'].default == 10
    assert sig.parameters['time_steps'].default == 300
    assert sig.parameters['outfile'].default == 'bsbl_movie'

    return None


def _fig_text_blob():
    """
    Concatenate figure-level text, restoring wrapped class names.

    Returns
    -------
    blob : str
        All ``figtext`` strings joined with newlines replaced by
        underscores so ``PhotAstrom`` wraps reconstruct the class name.
    """
    fig = plt.gcf()
    parts = [t.get_text().replace('\n', '_') for t in fig.texts]
    blob = ' '.join(parts)

    return blob


def test_plot_PSBL_static_shows_class_name():
    """
    The static PSBL panel title is the concrete model class name.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    psbl = _make_psbl_photastrom()
    tmpdir = tempfile.mkdtemp()
    outfile = os.path.join(tmpdir, 'psbl_class.png')

    plot_models.plot_PSBL_static(
        psbl, duration=2, time_steps=40, outfile=outfile,
    )

    blob = _fig_text_blob()
    assert type(psbl).__name__ in blob

    return None


def _make_psbl_par_ellorbs():
    """
    Build a PSBL model with parallax and Keplerian lens orbits.

    Returns
    -------
    psbl : bagle.model.PSBL_PhotAstrom_Par_EllOrbs_Param1
        Nearby-lens event used to show curved orbits and parallax.
    """
    # Nearby lens + bulge source so parallax wobble is visible.
    # Short-period Keplerian orbit (a = 5 mas at 300 pc ~ 1.5 AU).
    mLp = 0.8
    mLs = 0.5
    t0_com = 57000.0
    xS0_E = 0.0
    xS0_N = 0.0
    beta_com = 1.5
    muL_E = 5.0
    muL_N = 2.0
    muS_E = -1.0
    muS_N = 3.0
    omega_pri = 90.0
    big_omega_sec = 20.0
    i = 55.0
    e = 0.35
    tp = 57000.0
    a = 5.0
    dL = 300.0
    dS = 8000.0
    b_sff = np.array([1.0])
    mag_src = np.array([18.0])
    dmag_Lp_Ls = np.array([0.0])
    raL = 259.5
    decL = -29.0

    psbl = model.PSBL_PhotAstrom_Par_EllOrbs_Param1(
        mLp, mLs, t0_com, xS0_E, xS0_N,
        beta_com, muL_E, muL_N,
        omega_pri, big_omega_sec, i, e, tp, a,
        muS_E, muS_N, dL, dS,
        b_sff, mag_src, dmag_Lp_Ls,
        raL=raL, decL=decL, root_tol=1e-8,
    )

    return psbl


def _make_bsbl_par_ellorbs():
    """
    Build a BSBL model with parallax and Keplerian orbits.

    Returns
    -------
    bsbl : bagle.model.BSBL_PhotAstrom_Par_EllOrbs_Param1
        Nearby event with lens and source orbital motion plus parallax.
    """
    # Nearby lens + bulge source for a large parallax wobble.
    # Lens and source both have Keplerian orbits.
    mLp = 0.8
    mLs = 0.4
    t0_com = 57000.0
    xS0_E = 0.0
    xS0_N = 0.0
    beta = 1.5
    muL_E = 4.0
    muL_N = 1.0
    muS_E = -2.0
    muS_N = 3.0
    dL = 300.0
    dS = 8000.0
    omegaL_pri = 90.0
    big_omegaL_sec = 20.0
    iL = 55.0
    eL = 0.35
    tpL = 57000.0
    aL = 5.0
    omegaS_pri = 0.0
    big_omegaS_sec = 90.0
    iS = 50.0
    eS = 0.25
    pS = 500.0
    tpS = 57000.0
    alephS = 1.5
    aleph_secS = 2.0
    mag_src_pri = 18.0
    mag_src_sec = 19.0
    b_sff = np.array([1.0])
    dmag_Lp_Ls = np.array([20.0])
    raL = 259.5
    decL = -29.0

    bsbl = model.BSBL_PhotAstrom_Par_EllOrbs_Param1(
        mLp, mLs, t0_com, xS0_E, xS0_N,
        beta, muL_E, muL_N, muS_E, muS_N, dL, dS,
        omegaL_pri, big_omegaL_sec, iL, eL, tpL, aL,
        omegaS_pri, big_omegaS_sec, iS, eS, pS, tpS,
        alephS, aleph_secS,
        mag_src_pri, mag_src_sec, b_sff, dmag_Lp_Ls,
        raL=raL, decL=decL, root_tol=1e-8,
    )

    return bsbl


def test_plot_PSBL_par_ellorbs_static_writes_png():
    """
    Smoke-test plot_PSBL_static on a Par + EllOrbs model.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    psbl = _make_psbl_par_ellorbs()
    tmpdir = tempfile.mkdtemp()
    outfile = os.path.join(tmpdir, 'psbl_par_ellorbs.png')

    result = plot_models.plot_PSBL_static(
        psbl, duration=4, time_steps=40, outfile=outfile,
    )

    assert result is None
    assert os.path.isfile(outfile)
    assert os.path.getsize(outfile) > 0
    assert type(psbl).__name__ in _fig_text_blob()

    return None


def test_plot_BSBL_par_ellorbs_static_writes_png():
    """
    Smoke-test plot_BSBL_static on a Par + EllOrbs model.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    bsbl = _make_bsbl_par_ellorbs()
    tmpdir = tempfile.mkdtemp()
    outfile = os.path.join(tmpdir, 'bsbl_par_ellorbs.png')

    result = plot_models.plot_BSBL_static(
        bsbl, duration=4, time_steps=40, outfile=outfile,
    )

    assert result is None
    assert os.path.isfile(outfile)
    assert os.path.getsize(outfile) > 0
    assert type(bsbl).__name__ in _fig_text_blob()

    return None


def _make_bspl_photastrom():
    """
    Build a simple BSPL photometry+astrometry test model.

    Returns
    -------
    bspl : bagle.model.BSPL_PhotAstrom_noPar_Param1
        A static-binary BSPL event used by plotter smoke tests.
        Parameters match ``test_BSPL_PhotAstrom_Par_Param1_lumlens``
        in ``tests/test_model.py``.
    """
    # Physical parameters from the existing BSPL unit tests.
    raL = 259.5
    decL = -28.5
    mL = 10.0
    t0 = 57000.0
    beta = 1.0
    dL = 4000.0
    dS = 8000.0
    dL_dS = dL / dS
    xS0_E = 0.001
    xS0_N = 0.0
    muL_E = 0.0
    muL_N = 0.0
    muS_E = -3.0
    muS_N = 0.0
    sepS = 0.5
    alphaS = 0.0
    mag_src_pri = np.array([18.0])
    mag_src_sec = np.array([19.0])
    b_sff = np.array([1.0])

    bspl = model.BSPL_PhotAstrom_noPar_Param1(
        mL, t0, beta, dL, dL_dS,
        xS0_E, xS0_N,
        muL_E, muL_N, muS_E, muS_N,
        sepS, alphaS,
        mag_src_pri, mag_src_sec, b_sff,
        raL=raL, decL=decL,
    )

    return bspl


def test_plot_BSPL_static_writes_png():
    """
    Smoke-test the static BSPL geometry plotter.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Notes
    -----
    Uses a short time window and few samples so the calculation
    stays cheap. The Agg backend avoids a GUI display.
    """
    bspl = _make_bspl_photastrom()
    tmpdir = tempfile.mkdtemp()
    outfile = os.path.join(tmpdir, 'bspl_geometry_static.png')

    result = plot_models.plot_BSPL_static(
        bspl, duration=2, time_steps=40, outfile=outfile,
    )

    assert result is None
    assert os.path.isfile(outfile)
    assert os.path.getsize(outfile) > 0
    assert type(bspl).__name__ in _fig_text_blob()

    return None


def test_get_centroid_shift_map_writes_png():
    """
    Smoke-test the PSBL source-plane centroid-shift map.

    Returns
    -------
    None
    """
    psbl = _make_psbl_photastrom()
    tmpdir = tempfile.mkdtemp()
    outfile = os.path.join(tmpdir, 'csmap.png')

    # Small grid keeps the forward solve cheap.
    shift_map = plot_models.get_centroid_shift_map(
        psbl, grid_size=4.0, lim=4.0, bins=41, savefile=outfile, show=False)

    assert shift_map.shape == (41, 41)
    assert np.nanmax(shift_map) > 0.0
    assert np.isfinite(shift_map).any()
    assert os.path.isfile(outfile)
    assert os.path.getsize(outfile) > 0

    return None



def test_ast_filter_indices_follow_fitter_layout():
    """Astrometry-only filters come after the photometric ones."""
    data = {'phot_data': ['ogle', 'kmt'], 'ast_data': ['hst', 'kmt']}
    idx = plot_models._ast_filter_indices(data, n_phot_sets=2, n_ast_sets=2)
    assert idx == [2, 1]

    # Unlabeled data pair photometry and astrometry in order.
    assert plot_models._ast_filter_indices({}, 1, 2) == [0, 1]

    return None


@pytest.mark.parametrize("along_scan", [False, True], ids=['2d', 'gaia'])
def test_plot_model_and_data(tmp_path, along_scan):
    """
    Model-and-data figures from a model and a data dict, with the fitter's
    file names; Gaia along-scan data give the along-scan time series.
    """
    from bagle import frame_convert

    # PSPL photometry + astrometry with 30 noisy epochs.
    mod = model.PSPL_PhotAstrom_noPar_Param1(
        mL=1.0, t0=57100.0, beta=0.4, dL=4000.0, dL_dS=0.5,
        xS0_E=0.0, xS0_N=0.0, muL_E=1.0, muL_N=-1.0, muS_E=0.0, muS_N=0.0,
        b_sff=[0.8], mag_src=[18.5])
    t = np.linspace(56900.0, 57300.0, 30)
    rng = np.random.default_rng(0)
    pos = mod.get_astrometry(t)
    data = {
        't_phot1': t, 'mag1': mod.get_photometry(t) + rng.normal(0, 0.01, 30),
        'mag_err1': np.full(30, 0.01),
        't_ast1': t, 'xpos1': pos[:, 0], 'ypos1': pos[:, 1],
        'xpos_err1': np.full(30, 1e-4), 'ypos_err1': np.full(30, 1e-4),
    }
    if along_scan:
        scan = rng.uniform(0.0, 360.0, 30)
        data['xpos1'], _z = frame_convert.convert_astrometry_to_scan_frame(
            pos[:, 0], pos[:, 1], scan)
        data['scan_angle1'] = scan
        del data['ypos1'], data['ypos_err1']

    root = str(tmp_path / 'ev_')
    figs = plot_models.plot_model_and_data(mod, data, outfile_root=root)

    # Same names as MicrolensSolver.plot_model_and_data; one figure each.
    expected = {'parameters', 'phot_and_residuals_1', 'astr_on_sky_1',
                'astr_remove_pm_1', 'astr_on_sky_unlensed1',
                'astr_longtime_remove_pm1'}
    expected |= ({'astr_time_AL_1'} if along_scan else
                 {'astr_time_RA_1', 'astr_time_Dec_1'})
    assert expected <= set(figs)
    assert len({id(f) for f in figs.values()}) == len(figs)
    for name in figs:
        assert (tmp_path / ('ev_' + name + '.png')).exists()
    assert (tmp_path / 'ev_parameters_png.txt').exists()

    # Without an output root nothing is written.
    figs2 = plot_models.plot_model_and_data(mod, data, plot_parameters=False)
    assert 'parameters' not in figs2 and 'phot_and_residuals_1' in figs2

    return None


def _two_filter_event():
    """Two-filter PSPL photometry + astrometry event and its data dict."""
    mod = model.PSPL_PhotAstrom_noPar_Param1(
        mL=10.0, t0=57000.0, beta=-0.4, dL=4000.0, dL_dS=0.5,
        xS0_E=[0.0, 0.0], xS0_N=[0.0, 0.0], muL_E=0.0, muL_N=-7.0,
        muS_E=1.5, muS_N=-0.5, b_sff=[0.9, 0.6], mag_src=[19.0, 20.3])
    rng = np.random.default_rng(0)
    t1 = np.linspace(56700.0, 57300.0, 40)
    t2 = np.linspace(56900.0, 57100.0, 15)
    t_ast = np.linspace(56600.0, 57600.0, 12)
    pos = mod.get_astrometry(t_ast, 0)
    data = {
        'target': 'demo', 'phot_data': ['OGLE I', 'KMT V'], 'ast_data': ['OGLE I'],
        't_phot1': t1, 'mag1': mod.get_photometry(t1, 0) + rng.normal(0, 0.02, 40),
        'mag_err1': np.full(40, 0.02),
        't_phot2': t2, 'mag2': mod.get_photometry(t2, 1) + rng.normal(0, 0.03, 15),
        'mag_err2': np.full(15, 0.03),
        't_ast1': t_ast, 'xpos1': pos[:, 0], 'ypos1': pos[:, 1],
        'xpos_err1': np.full(12, 1e-4), 'ypos_err1': np.full(12, 1e-4),
    }
    return mod, data


def test_event_parameter_rows_units_and_filters():
    """Parameter rows: units (t0 in MJD), per-filter columns, derived."""
    mod, data = _two_filter_event()
    rows, filters = plot_models.event_parameter_rows(mod, data)
    by_name = {name: (sec, vals, unit) for sec, name, vals, unit in rows}

    assert filters[:2] == ['OGLE I', 'KMT V']
    assert by_name['t0'] == ('fitted', ['57000'], 'MJD')
    assert by_name['mag_src'][0] == 'per filter'
    assert by_name['mag_src'][1] == ['19', '20.3']
    assert by_name['tE'][0] == 'derived' and by_name['tE'][2] == 'days'

    # No parameter listed twice.
    names = [name for _s, name, _v, _u in rows]
    assert len(names) == len(set(names))

    return None


def test_baseline_alignment_shift():
    """Filters are shifted by their baseline difference."""
    mod, _data = _two_filter_event()
    base1 = plot_models._baseline_mag(mod, 0)
    base2 = plot_models._baseline_mag(mod, 1)
    assert np.isclose(base1, 19.0 + 2.5 * np.log10(0.9))
    assert np.isclose(base2, 20.3 + 2.5 * np.log10(0.6))

    # The model far from the peak sits at the baseline.
    far = np.array([50000.0])
    assert np.isclose(mod.get_photometry(far, 1)[0], base2, atol=1e-3)

    return None


@pytest.mark.parametrize("along_scan", [False, True], ids=['2d', 'gaia'])
def test_make_event_summary(tmp_path, along_scan):
    """One self-contained HTML page with figures and tables."""
    from bagle import frame_convert

    mod, data = _two_filter_event()
    if along_scan:
        scan = np.linspace(10.0, 350.0, data['t_ast1'].size)
        data['xpos1'] = frame_convert.convert_astrometry_to_scan_frame(
            data['xpos1'], data['ypos1'], scan)[0]
        data['scan_angle1'] = scan
        del data['ypos1'], data['ypos_err1']

    out = tmp_path / 'summary.html'
    figs = plot_models.make_event_summary(mod, data, str(out), notes='test')
    assert set(figs) == {'photometry', 'astrometry_sky_1', 'astrometry_time_1'}

    text = out.read_text()
    assert text.count('data:image/png;base64,') == 3
    assert 'Per filter' in text and 'KMT V' in text and 'MJD' in text
    assert '<h2>Fit quality</h2>' in text

    # Each figure is a separate object, also saveable on its own.
    assert len({id(f) for f in figs.values()}) == 3
    figs['photometry'].savefig(tmp_path / 'phot.png')

    # Parameter-table figure.
    fig = plot_models.plot_event_parameters(mod, data)
    assert len(fig.axes) == 2
    plt.close(fig)

    return None


def test_along_scan_sky_points_geometry():
    """Along-scan points: w from data, z from model, errors along scan."""
    from bagle import frame_convert

    mod, data = _two_filter_event()

    # Gaia-style data: along-scan offset from the model by a known amount.
    rng = np.random.default_rng(1)
    scan = rng.uniform(0.0, 360.0, data['t_ast1'].size)
    w_true, z_true = frame_convert.convert_astrometry_to_scan_frame(
        data['xpos1'], data['ypos1'], scan)
    dw = rng.normal(0.0, 3e-4, scan.size)
    data['xpos1'] = w_true + dw
    data['scan_angle1'] = scan
    del data['ypos1'], data['ypos_err1']

    x, y, seg = plot_models._along_scan_sky_points(mod, data, 0, 0)

    # Back into the scan frame (arcsec): w is the data, z is the model.
    w, z = frame_convert.convert_astrometry_to_scan_frame(
        x * 1e-3, y * 1e-3, scan)
    assert np.allclose(w, data['xpos1'], atol=1e-10)
    assert np.allclose(z, z_true, atol=1e-10)

    # Error segments: centred on the point, +-1 sigma along scan only.
    sw, sz = frame_convert.convert_astrometry_to_scan_frame(
        seg[:, :, 0] * 1e-3, seg[:, :, 1] * 1e-3, scan[:, None])
    assert np.allclose(sz[:, 0], sz[:, 1], atol=1e-12)
    assert np.allclose(sw[:, 1] - sw[:, 0], 2 * data['xpos_err1'])
    assert np.allclose(seg.mean(axis=1), np.column_stack([x, y]))

    # The on-sky figure draws them with a time colour bar.
    fig = plot_models.plot_event_astrometry_sky(mod, data)
    assert len(fig.axes) == 2
    plt.close(fig)

    return None


def _gaia_keck_event():
    """
    Gaia along-scan + Keck 2-D astrometry with offset frames.

    Filter 0 is Gaia G (photometry and along-scan astrometry), filter 1 is
    Keck Kp (2-D astrometry only, origin offset by (+12, -4) mas). Equal
    flux fractions, so the two filters' models differ only by the origin.
    """
    from bagle import frame_convert

    mod = model.PSPL_PhotAstrom_noPar_Param1(
        mL=10.0, t0=57000.0, beta=-0.4, dL=4000.0, dL_dS=0.5,
        xS0_E=[0.0, 0.012], xS0_N=[0.0, -0.004], muL_E=0.0, muL_N=-7.0,
        muS_E=1.5, muS_N=-0.5, b_sff=[0.9, 0.9], mag_src=[19.0, 0.0])
    rng = np.random.default_rng(3)

    # Gaia: along-scan astrometry and photometry.
    t_g = np.sort(rng.uniform(56500.0, 57500.0, 30))
    scan = rng.uniform(0.0, 360.0, t_g.size)
    pos_g = mod.get_astrometry(t_g, 0)
    w, _z = frame_convert.convert_astrometry_to_scan_frame(
        pos_g[:, 0], pos_g[:, 1], scan)

    # Keck: 2-D astrometry in its own frame.
    t_k = np.linspace(56700.0, 57600.0, 8)
    pos_k = mod.get_astrometry(t_k, 1)

    data = {
        'target': 'gaia+keck', 'phot_data': ['Gaia G'],
        'ast_data': ['Gaia G', 'Keck Kp'],
        't_phot1': t_g, 'mag1': mod.get_photometry(t_g, 0),
        'mag_err1': np.full(t_g.size, 0.01),
        't_ast1': t_g, 'xpos1': w + rng.normal(0, 2e-4, t_g.size),
        'xpos_err1': np.full(t_g.size, 2e-4), 'scan_angle1': scan,
        't_ast2': t_k, 'xpos2': pos_k[:, 0], 'ypos2': pos_k[:, 1],
        'xpos_err2': np.full(t_k.size, 1e-4), 'ypos_err2': np.full(t_k.size, 1e-4),
    }
    return mod, data


def test_frame_offset_from_origins():
    """Offset into the reference frame is xS0[ref] - xS0[filt], in mas."""
    mod, data = _gaia_keck_event()

    assert np.allclose(plot_models._frame_offset(mod, 1, 0), [-12.0, 4.0])
    assert np.allclose(plot_models._frame_offset(mod, 0, 1), [12.0, -4.0])
    assert np.allclose(plot_models._frame_offset(mod, 0, 0), [0.0, 0.0])

    # Setup: Gaia is the reference (first data set), Keck is shifted.
    sets, ref_filt = plot_models._joint_ast_setup(mod, data, None, True)
    assert ref_filt == 0
    assert [s['filt'] for s in sets] == [0, 1]
    assert np.allclose(sets[1]['offset'], [-12.0, 4.0])

    # Without alignment, no offsets.
    sets, _ = plot_models._joint_ast_setup(mod, data, None, False)
    assert np.allclose(sets[1]['offset'], 0.0)

    # Reference chosen by ast_sets order.
    sets, ref_filt = plot_models._joint_ast_setup(mod, data, [1, 0], True)
    assert ref_filt == 1 and np.allclose(sets[1]['offset'], [12.0, -4.0])

    return None


def test_joint_astrometry_alignment_and_chi2():
    """Shifted Keck lands on the Gaia-frame model; Gaia chi^2 is along-scan."""
    mod, data = _gaia_keck_event()

    # Keck data shifted into the Gaia frame = Gaia-filter model at those times.
    pts = plot_models._ast_set_points(mod, data, 1, 1)
    shifted = pts['pos'] + plot_models._frame_offset(mod, 1, 0)
    ref_model = np.asarray(mod.get_astrometry(data['t_ast2'], 0)) * 1e3
    assert np.allclose(shifted, ref_model, atol=1e-9)
    assert pts['chi2'] < 1e-12 and pts['n_meas'] == 2 * data['t_ast2'].size

    # Gaia: chi^2 equals the model's along-scan chi^2; errors are the
    # projections of the along-scan error.
    pts = plot_models._ast_set_points(mod, data, 0, 0)
    chi2 = np.nansum(mod.get_chi2_astrometry(
        data['t_ast1'], data['xpos1'], None, data['xpos_err1'], None,
        filt_idx=0, scan_angle=data['scan_angle1']))
    assert np.isclose(pts['chi2'], chi2)
    assert pts['n_meas'] == data['t_ast1'].size
    theta = np.deg2rad(data['scan_angle1'])
    sig = data['xpos_err1'] * 1e3
    assert np.allclose(pts['err'][:, 0], sig * np.abs(np.sin(theta)))
    assert np.allclose(pts['err'][:, 1], sig * np.abs(np.cos(theta)))

    return None


def test_joint_astrometry_figures_and_summary(tmp_path):
    """Joint figures build and are added to the summary page."""
    mod, data = _gaia_keck_event()

    fig = plot_models.plot_event_astrometry_joint_sky(mod, data, input_model=mod)
    labels = fig.axes[0].get_legend_handles_labels()[1]
    assert any('Keck Kp (shifted -12.00 E, +4.00 N mas)' in l for l in labels)
    assert any('Gaia G, along-scan' in l for l in labels)
    plt.close(fig)

    fig = plot_models.plot_event_astrometry_joint_time(mod, data, remove_pm=False)
    assert len(fig.axes) == 4
    plt.close(fig)

    figs = plot_models.make_event_summary(mod, data, str(tmp_path / 's.html'))
    assert {'astrometry_sky_joint', 'astrometry_time_joint',
            'astrometry_sky_1', 'astrometry_sky_2'} <= set(figs)

    return None


def test_event_plots_use_one_symbol_per_data_set():
    """Data sets get different marker symbols, by model filter."""
    mod, data = _gaia_keck_event()

    # Joint astrometry: Gaia G (filter 0) circle, Keck Kp (filter 1) square.
    sets, _ = plot_models._joint_ast_setup(mod, data, None, True)
    assert [s['marker'] for s in sets] == ['o', 's']

    # The drawn markers on the sky panel match.
    fig = plot_models.plot_event_astrometry_joint_sky(mod, data)
    markers = {line.get_label(): line.get_marker()
               for line in fig.axes[0].get_lines() if line.get_label()[0] != '_'}
    assert markers['Gaia G, along-scan'] == 'o'
    plt.close(fig)

    # Light curve: one symbol per filter.
    mod2, data2 = _two_filter_event()
    fig = plot_models.plot_event_photometry(mod2, data2)
    drawn = [c.lines[0].get_marker() for c in fig.axes[0].containers]
    assert drawn == ['o', 's']
    plt.close(fig)

    return None
