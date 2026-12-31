"""JAX samplers for the fitter. The model kernels are in ``bagle.kernels``."""

# JAX is an optional dependency (pip install "bagle[jax]"); say so
# clearly if it is missing.
from bagle._optional import require_packages
require_packages(('jax', 'jaxlib'), 'bagle.jax')
