print("Testing BAGLE Docker environment...")

import astropy
import numpy
import pymultinest

print("Core dependencies imported successfully.")

import bagle

print("BAGLE imported successfully.")

# Parallax needs the JPL ephemeris, so this also fills astropy's download cache.
from bagle import model

pspl = model.PSPL_Phot_Par_Param1(t0=60180.0, u0_amp=0.1, tE=60.0, piE_E=0.1, piE_N=-0.2,
                                  b_sff=[1.0], mag_src=[19.0], raL=268.5, decL=-29.5)
mag = pspl.get_photometry(numpy.arange(60000.0, 60365.0, 1.0))
assert numpy.all(numpy.isfinite(mag)) and mag.min() < 18.0, mag

print("Parallax light curve computed.")
print("Environment test PASSED.")
