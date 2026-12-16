"""``params='best'``, a dict and an array give the same fit statistics.

The fitter methods that take ``params='best'`` used to test
``params == 'best'``. For an array that comparison runs element by
element, and in the NumPy fitter ``calc_chi2()`` never loaded the best
fit at all. These tests build real fitters on small fake data and check
that the three ways of passing parameters agree in both fitters.
"""

import numpy as np
import pytest
from sampler_agreement import FIT_SEED
from test_model_fitter_multi_location import _physical_cube, make_data

from bagle import model
from bagle import model_fitter
from bagle import model_fitter_jax


def _build_fitter(kind, tmp_path):
    """Build a photometry + astrometry PSPL fitter without sampling.

    Parameters
    ----------
    kind : {'numpy', 'jax'}
        Which fitter stack to build.
    tmp_path : pathlib.Path
        Directory for the fitter's output basename.

    Returns
    -------
    fitter : MicrolensSolver
        The NumPy or JAX solver.
    """
    # One photometric and one astrometric data set from the same filter.
    data = make_data(['ogle'], ['ogle'])
    basename = str(tmp_path / f'best_{kind}_')

    # The two stacks have their own model modules.
    if kind == 'numpy':
        fitter = model_fitter.MicrolensSolver(
            data, model.PSPL_PhotAstrom_noPar_Param1,
            outputfiles_basename=basename, verbose=False, seed=FIT_SEED)
    else:
        fitter = model_fitter_jax.MicrolensSolver(
            data, model_fitter_jax.mmodel.PSPL_PhotAstrom_noPar_Param1,
            outputfiles_basename=basename, verbose=False, seed=FIT_SEED)

    return fitter


def _patch_best(fitter, monkeypatch, best):
    """Make ``get_best_fit`` return ``best`` and record each call.

    Parameters
    ----------
    fitter : MicrolensSolver
        Solver to patch.
    monkeypatch : pytest.MonkeyPatch
        Fixture that undoes the patch after the test.
    best : dict
        Parameter dictionary to return as the best fit.

    Returns
    -------
    calls : list of str
        Filled with the ``def_best`` of each ``get_best_fit`` call.
    """
    calls = []

    def fake_get_best_fit(def_best='maxl'):
        """Record ``def_best`` and return a copy of the fixed best fit.

        Parameters
        ----------
        def_best : str, optional
            Best-fit definition requested by the caller.

        Returns
        -------
        best : dict
            Copy of the fixed parameter dictionary.
        """
        calls.append(def_best)
        return dict(best)

    monkeypatch.setattr(fitter, 'get_best_fit', fake_get_best_fit)

    return calls


@pytest.fixture(params=['numpy', 'jax'])
def fitter_and_params(request, tmp_path, monkeypatch):
    """A fitter whose best fit is a fixed, physical parameter set.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the fitter kind.
    tmp_path : pathlib.Path
        Output directory.
    monkeypatch : pytest.MonkeyPatch
        Used to patch ``get_best_fit``.

    Returns
    -------
    fitter : MicrolensSolver
        Solver with ``get_best_fit`` patched.
    values : numpy.ndarray
        Parameter values in ``fitter_param_names`` order.
    as_dict : dict
        The same values keyed by name.
    calls : list of str
        ``def_best`` of each ``get_best_fit`` call.
    """
    fitter = _build_fitter(request.param, tmp_path)

    # A parameter set the model can evaluate, in both array and dict form.
    names = list(fitter.fitter_param_names)
    values = np.asarray(_physical_cube(fitter), dtype=float)
    as_dict = dict(zip(names, values))

    calls = _patch_best(fitter, monkeypatch, as_dict)

    return fitter, values, as_dict, calls


@pytest.mark.parametrize('method', ['calc_chi2', 'calc_chi2_manual'])
def test_chi2_best_dict_array_agree(fitter_and_params, method):
    """``'best'``, a dict and an array give the same chi-squared."""
    fitter, values, as_dict, calls = fitter_and_params
    func = getattr(fitter, method)

    # The default loads the best fit with the default definition.
    chi2_best = func()
    assert calls == ['maxl']

    # Neither explicit form goes through get_best_fit.
    chi2_dict = func(as_dict)
    chi2_array = func(values)
    assert calls == ['maxl']

    assert np.isfinite(chi2_best)
    np.testing.assert_allclose(chi2_dict, chi2_best, rtol=1e-12)
    np.testing.assert_allclose(chi2_array, chi2_best, rtol=1e-12)

    # A non-default definition is forwarded.
    func(def_best='median')
    assert calls == ['maxl', 'median']
    return None


def test_residual_best_dict_array_agree(fitter_and_params):
    """``get_residual`` gives the same residuals for all three forms."""
    fitter, values, as_dict, calls = fitter_and_params

    res_best = fitter.get_residual()
    res_dict = fitter.get_residual(as_dict)
    res_array = fitter.get_residual(values)
    assert calls == ['maxl']

    # Compare the East, North and photometric residual lists in turn.
    for part_best, part_dict, part_array in zip(res_best, res_dict, res_array):
        assert len(part_best) == len(part_dict) == len(part_array)
        for r_best, r_dict, r_array in zip(part_best, part_dict, part_array):
            np.testing.assert_allclose(r_dict, r_best, rtol=1e-12)
            np.testing.assert_allclose(r_array, r_best, rtol=1e-12)
    return None


def test_print_likelihood_accepts_array(fitter_and_params, capsys):
    """``print_likelihood`` runs on an array and on ``'best'``."""
    fitter, values, as_dict, calls = fitter_and_params

    fitter.print_likelihood(values, verbose=False)
    assert calls == []

    fitter.print_likelihood(verbose=False)
    assert calls == ['maxl']

    # Both calls print the log-likelihood and chi-squared lines.
    out = capsys.readouterr().out
    assert out.count('logL :') == 2
    assert out.count('chi2 :') == 2
    return None


@pytest.mark.parametrize('kind', ['numpy', 'jax'])
def test_print_likelihood_passes_verbose_by_keyword(kind, tmp_path, monkeypatch):
    """``verbose`` reaches ``calc_chi2`` as ``verbose``, not ``def_best``."""
    fitter = _build_fitter(kind, tmp_path)
    seen = {}

    def fake_log_likely(params, verbose=False):
        """Stand-in log-likelihood.

        Parameters
        ----------
        params : dict or array_like
            Ignored.
        verbose : bool, optional
            Ignored.

        Returns
        -------
        lnL : float
            Always zero.
        """
        return 0.0

    def fake_calc_chi2(params='best', def_best='maxl', verbose=False):
        """Record the arguments ``print_likelihood`` passes.

        Parameters
        ----------
        params : dict or array_like
            Parameters passed through.
        def_best : str, optional
            Best-fit definition passed through.
        verbose : bool, optional
            Verbosity passed through.

        Returns
        -------
        chi2 : float
            Always zero.
        """
        seen['def_best'] = def_best
        seen['verbose'] = verbose
        return 0.0

    monkeypatch.setattr(fitter, 'log_likely', fake_log_likely)
    monkeypatch.setattr(fitter, 'calc_chi2', fake_calc_chi2)

    fitter.print_likelihood(np.zeros(len(fitter.fitter_param_names)),
                            verbose=True)
    assert seen == {'def_best': 'maxl', 'verbose': True}
    return None
