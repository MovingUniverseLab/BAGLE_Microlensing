"""
Low-level numerical kernels behind the BAGLE model classes.

These modules are internal: use :mod:`bagle.model` or :mod:`bagle.model_jax`.

NumPy kernels (no JAX needed): ``psbl``, ``fspl``, ``fsbl`` and
``fsbl_resolved``. Every other module here is traced JAX code and needs the
``jax`` extra (``pip install "bagle[jax]"``); ``fspl_jax`` and ``fsbl_jax``
are the JAX versions of ``fspl`` and ``fsbl``. Do not import the JAX modules
from this file, or ``bagle.model`` would stop working without JAX.
"""
