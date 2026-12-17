import importlib.metadata
import os

try:
    __version__ = importlib.metadata.version(__package__)
except importlib.metadata.PackageNotFoundError:
    # Fallback for development mode if not installed
    __version__ = "1.0.5"

# Use the on-disk joblib cache in bagle.parallax for parallax vectors
# (parallax_in_direction) and Horizons date ranges (get_horizons_mjd_range).
# The flag is read on every call, so it can be changed after import:
#
#     import bagle
#     bagle.use_parallax_cache = False
#
# The default comes from the BAGLE_PARALLAX_CACHE environment variable
# ('0', 'false', 'no' or 'off' turn it off). Use the variable for worker
# processes (multiprocessing spawn, MPI), which import bagle afresh.
use_parallax_cache = (os.environ.get('BAGLE_PARALLAX_CACHE', '1').strip().lower()
                      not in ('0', 'false', 'no', 'off'))
