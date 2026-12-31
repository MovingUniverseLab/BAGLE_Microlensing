============
Installation
============

Conda - Recommended
-------------------

BAGLE is available via conda (source-forge) and pip. We recommend installing with conda or mamba for linux and macos users (windows is not supported on our conda-forge distribution for now)::

    conda install bagle

PIP
---
BAGLE can also be installed from pip (especially useful for Windows users)::

    pip install bagle

Optional dependencies
---------------------

A plain install has everything needed for the NumPy models and fitter
(``bagle.model`` and ``bagle.model_fitter``). The JAX models and fitter
(``bagle.model_jax`` and ``bagle.model_fitter_jax``) need JAX, NumPyro,
tinygp and PyMC, which are installed with the ``jax`` extra::

    pip install "bagle[jax]"

Importing a JAX module without them raises an ``ImportError`` that names
the missing packages. The JAX fitter's extra samplers each have their own
extra, which also installs the ``jax`` extra::

    pip install "bagle[jaxns]"      # nested sampling via jaxns
    pip install "bagle[nautilus]"
    pip install "bagle[pocomc]"
    pip install "bagle[blackjax]"
    pip install "bagle[all]"        # all of the above

From source
-----------

Clone the repository::

    git clone https://github.com/MovingUniverseLab/BAGLE_Microlensing.git bagle

Build and install, with the required modules, from inside your cloned
repo (add ``[jax]`` or ``[all]`` for the optional dependencies above)::

    pip install .
    pip install ".[jax]"

Or you can use the source in place (for development) by adding to your
$.bash_profile$ or $.zshenv$::

    export PYTHONPATH=$PYTHONPATH:$HOME/code/python/bagle/src


