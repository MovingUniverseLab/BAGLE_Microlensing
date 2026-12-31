##########################################################################
Finite-Source Point Lens (FSPL) Models
##########################################################################

Finite-source magnifications and centroids are computed from an integral
around the source limb. The part of the integrand that is not smooth (it
diverges as the lens approaches the limb) is removed exactly with complete
elliptic integrals, so a fixed number of limb nodes (``n_outline``,
default 50) gives magnifications accurate to about 1e-9 and centroids to
about 1e-10 Einstein radii for source radii up to 0.1 Einstein radii, at
every source position including the lens inside the source. The same
kernel is used by ``bagle.model`` (NumPy) and ``bagle.model_jax`` (JAX,
with exact gradients). Limb darkening sums nested uniform disks.

Resolved (per-image) outputs use the branch split: the + image is the
light outside the Einstein ring and the - image the light inside it, both
non-negative, with ``A_+ - A_- = 1``. Design and measurements:
``docs/dev/finite_source_kernels.md``.

.. toctree::
   :maxdepth: 4

   FSPL_Model.rst

FSPL Developer Classes
=======================
.. toctree::
   :maxdepth: 2

   FSPL_Param.rst
   FSPL_Data.rst
   FSPL_Parallax.rst
