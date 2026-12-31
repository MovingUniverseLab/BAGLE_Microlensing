"""The NumPy stack works without the optional ``jax`` extra.

Each check runs in a fresh interpreter with the JAX-family packages
blocked (``sys.modules[name] = None``), since the test process itself
has already imported JAX.
"""

import os
import subprocess
import sys
import textwrap

import pytest

# Packages installed by the "jax" extra, plus the extra samplers.
JAX_FAMILY = ('jax', 'jaxlib', 'numpyro', 'tinygp', 'pymc', 'pytensor',
              'arviz', 'blackjax', 'jaxns', 'nautilus', 'pocomc')

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'src')


def _run_without_jax(body, tmp_path):
    """Run ``body`` in a fresh interpreter with the JAX family blocked.

    Parameters
    ----------
    body : str
        Python source to run after the packages are blocked.
    tmp_path : pathlib.Path
        Working directory and parallax cache location.

    Returns
    -------
    result : subprocess.CompletedProcess
        Finished process, with text ``stdout`` and ``stderr``.
    """
    # Blocking by sys.modules[name] = None makes "import name" raise
    # ImportError and importlib.util.find_spec(name) return None.
    header = textwrap.dedent(f"""
        import sys
        for name in {JAX_FAMILY!r}:
            sys.modules[name] = None
        """)
    script = header + textwrap.dedent(body)

    # Put the source tree first and keep caches out of the repository.
    env = dict(os.environ)
    env['PYTHONPATH'] = SRC + os.pathsep + env.get('PYTHONPATH', '')
    env.setdefault('PARALLAX_CACHE_DIR', str(tmp_path / 'parallax_cache'))
    env['MPLBACKEND'] = 'Agg'

    result = subprocess.run([sys.executable, '-c', script], cwd=tmp_path,
                            env=env, capture_output=True, text=True,
                            timeout=600)

    return result


def test_numpy_stack_runs_without_jax(tmp_path):
    """``bagle.model`` and ``bagle.model_fitter`` import and run."""
    body = f"""
        import numpy as np
        from bagle import model, model_fitter

        # Evaluate a parallax model (needs the ephemeris, not JAX).
        pspl = model.PSPL_Phot_Par_Param1(
            t0=60180.0, u0_amp=0.1, tE=60.0, piE_E=0.1, piE_N=-0.2,
            b_sff=[1.0], mag_src=[19.0], raL=268.5, decL=-29.5)
        mag = pspl.get_photometry(np.arange(60000.0, 60365.0, 5.0))
        assert np.all(np.isfinite(mag)), mag

        # Build a fitter and evaluate its likelihood.
        t = np.linspace(60100.0, 60260.0, 30)
        data = {{'raL': 268.5, 'decL': -29.5, 'target': 'nojax',
                 'phot_data': ['ogle'], 'ast_data': [],
                 't_phot1': t, 'mag1': pspl.get_photometry(t),
                 'mag_err1': np.full(t.size, 0.01)}}
        fitter = model_fitter.MicrolensSolver(
            data, model.PSPL_Phot_Par_Param1,
            outputfiles_basename={str(tmp_path / 'nojax_')!r},
            verbose=False)
        names = list(fitter.fitter_param_names)
        values = {{'t0': 60180.0, 'u0_amp': 0.1, 'tE': 60.0,
                   'piE_E': 0.1, 'piE_N': -0.2,
                   'b_sff1': 1.0, 'mag_src1': 19.0}}
        lnL = fitter.log_likely([values[n] for n in names])
        assert np.isfinite(lnL), lnL

        # Nothing from the JAX family was loaded.
        blocked = {JAX_FAMILY!r}
        loaded = [k for k in sys.modules
                  if k.split('.')[0] in blocked and sys.modules[k] is not None]
        assert not loaded, loaded
        print('OK')
        """
    result = _run_without_jax(body, tmp_path)

    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().endswith('OK')
    return None


@pytest.mark.parametrize('module', ['bagle.model_jax', 'bagle.model_fitter_jax',
                                    'bagle.kernels.jax_physics',
                                    'bagle.kernels.orbits',
                                    'bagle.jax.replica_exchange'])
def test_jax_modules_explain_missing_extra(module, tmp_path):
    """Importing a JAX module without JAX names the extra to install."""
    body = f"""
        import importlib
        try:
            importlib.import_module({module!r})
        except ImportError as err:
            print(err)
        else:
            raise SystemExit('imported without JAX')
        """
    result = _run_without_jax(body, tmp_path)

    assert result.returncode == 0, result.stderr[-3000:]
    assert 'pip install "bagle[jax]"' in result.stdout
    assert 'jax' in result.stdout.split('needs', 1)[1]
    return None
