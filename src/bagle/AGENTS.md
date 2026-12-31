# Project Instructions

## Shell and Python environment

- Use the **`py314`** conda environment
  (`/Users/jlu/.conda/envs/py314`) — not system Python and not `astro`.
- Prefer **`zsh -lic '...'`** so your full `~/.zshenv` runs, then
  **`conda activate /Users/jlu/.conda/envs/py314`** (login shells may still
  start in `astro`). Set `PARALLAX_CACHE_DIR` and **`PYTHONPATH=src`** as
  needed (`BAGLE_PARALLAX_CACHE=0` turns the parallax disk cache off). Non-interactive shells skip most of `~/.zshenv` when `PS1` is empty.
- Set **`PYTHONPATH=src`** for this repo when running BAGLE/tests.

Example:

```bash
zsh -lic 'source /opt/miniforge3/etc/profile.d/conda.sh && conda activate /Users/jlu/.conda/envs/py314 && cd /path/to/bagle && PYTHONPATH=src python -m pytest tests/test_jax_physics.py -q'
```

## Project Structure

The `bagle` package source code is in the `src/` directory, with many
subpackages. Each subpackage typically contains:

- `__init__.py` - Public API exports
- `tests/` directory with pytest tests (repo-level tests live in top-level `tests/`)

## Code Style

### Style Rules

- **Line length**: 88 characters (not PEP8's 79)
- **Indentation**: 4 spaces (no tabs)
- **Import convention**: `import numpy as np` (enforced)
- **Docstrings**: NumPy style

## Documentation

### Docstring Format

Use NumPy docstring style.

### Adding a New Function

1. Add comprehensive tests in `tests/`
2. Add docstring with examples.
3. Comment small chunks of code.

## Architecture

- **`bagle.model`**: NumPy reference physics (`origin/main`); used by fitter, fake_data, plots.
- **`bagle.model_jax`**: JAX-first implementation; forward methods call
  `bagle.kernels` functions. JAX fitter likelihoods call explicit Param-mixin
  methods via `bagle.model_fitter_jax.build_explicit_jax_loglik_fn`
  (also exposed as `kernels.jax_physics.build_jax_loglik_fn`).
- **`bagle.kernels`**: internal numerical code behind the model classes. Keep
  the top level for user-facing modules. NumPy: `psbl`, `fspl`, `fsbl`,
  `fsbl_resolved`. Everything else there is JAX (`fspl_jax`, `fsbl_jax`,
  `jax_physics`, ...); `bagle.model` must never import those.
- **`bagle.jax`**: samplers used only by `model_fitter_jax`.
- **`bagle.model_fitter_jax`**: MultiNest, PyMC, and NumPyro solvers.
  `MicrolensSolverNumPyro` supports `sampler='nuts'` (NumPyro NUTS) or
  `sampler='jaxns'` (`numpyro.contrib.nested_sampling`, jaxns under the hood).
  JAXNS extras: `pip install 'bagle[jaxns]'` (needs `jaxns` +
  `tensorflow-probability` as a transitive runtime dep). On Python 3.14,
  jaxns 2.6.x may fail to import due to a typing bug.
- Follow the repository pattern
