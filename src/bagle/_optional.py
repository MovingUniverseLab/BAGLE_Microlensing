"""
Checks for BAGLE's optional dependencies.

The NumPy models and fitter (``bagle.model``, ``bagle.model_fitter``) need
only the core dependencies. The JAX models and fitter (``bagle.model_jax``,
``bagle.model_fitter_jax``, ``bagle.kernels.jax_physics`` and ``bagle.jax``) need
the ``jax`` extra::

    pip install "bagle[jax]"
"""
import importlib.util


def require_packages(packages, module_name, extra='jax'):
    """
    Raise a clear ImportError if any of ``packages`` is not installed.

    Parameters
    ----------
    packages : sequence of str
        Top-level package names that ``module_name`` imports.
    module_name : str
        The BAGLE module that needs them, for the error message.
    extra : str, optional
        The pip extra that installs them.

    Returns
    -------
    None

    Raises
    ------
    ImportError
        If one or more of ``packages`` cannot be found. The message lists
        the missing packages and the ``pip install`` command for ``extra``.

    Notes
    -----
    Uses ``importlib.util.find_spec``, so nothing is imported here.
    """
    missing = []

    for package in packages:
        # find_spec raises (rather than returning None) for some broken or
        # blocked installs; treat those as missing too.
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ValueError):
            spec = None

        if spec is None:
            missing.append(package)

    if missing:
        msg = (f'{module_name} needs {", ".join(missing)}, which '
               f'{"is" if len(missing) == 1 else "are"} not installed. '
               f'Install BAGLE\'s optional {extra!r} dependencies with:\n\n'
               f'    pip install "bagle[{extra}]"\n\n'
               'The NumPy models and fitter (bagle.model, '
               'bagle.model_fitter) do not need them.')
        raise ImportError(msg)

    return None
