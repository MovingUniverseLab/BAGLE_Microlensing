"""JAX Keplerian orbit utilities (from bagle.orbits.Orbit)."""
from __future__ import annotations

import math

from bagle._optional import require_packages
require_packages(('jax', 'jaxlib'), 'bagle.kernels.orbits')

import jax
import jax.numpy as jnp

# Fixed iteration count for the traced Kepler solver. With the bracketed
# starter below, 15 iterations reach ~1e-14 rad for all e < 1 tested
# (up to 1 - 1.6e-6); 20 leaves margin for epochs that need bisection.
_KEPLER_N_ITER = 20


def _solve_kepler(M, e):
    """
    Safeguarded Newton solve of Kepler's equation (no custom gradient).

    Parameters
    ----------
    M : jax array
        Mean anomalies in radians. Any shape.
    e : float or jax array
        Eccentricity, 0 <= e < 1, broadcastable against M.

    Returns
    -------
    E : jax array, same shape as M
        Eccentric anomalies in radians, with the same winding as M
        (E - M is in [-e, e]).

    Notes
    -----
    Kepler's equation f(E) = E - e sin(E) - M is monotonic. With M reduced
    to [-pi, pi), the root lies in [M, min(M + e, pi)] for M >= 0 (mirrored
    for M < 0). Each iteration shrinks the bracket and takes the Newton step
    only if it is finite and stays inside it; otherwise it bisects. Plain
    Newton from E = M fails for e >~ 0.99 because f'(E) = 1 - e cos(E) is
    ~1 - e near E = 0.
    """

    # Range reduction of M to [-pi, pi).
    mx = (M + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

    # Bracket the root: E - M = e sin(E) has the sign of M, |E - M| <= e.
    lo = jnp.where(mx >= 0, mx, jnp.maximum(mx - e, -jnp.pi))
    hi = jnp.where(mx >= 0, jnp.minimum(mx + e, jnp.pi), mx)

    # Danby starting guess, E0 = M + 0.85 e sign(M), clipped to the bracket.
    sgn = jnp.where(mx >= 0, 1.0, -1.0)
    E = jnp.clip(mx + 0.85 * e * sgn, lo, hi)

    # Fixed number of safeguarded Newton iterations (unrolled for XLA).
    for _ in range(_KEPLER_N_ITER):
        f = E - e * jnp.sin(E) - mx

        # Shrink the bracket using the sign of f at the current E.
        lo = jnp.where(f < 0, E, lo)
        hi = jnp.where(f > 0, E, hi)

        # Newton step, kept only if finite and inside the bracket. The
        # comparison is inclusive: a converged E sits on a bracket edge.
        E_new = E - f / (1.0 - e * jnp.cos(E))
        ok = jnp.isfinite(E_new) & (E_new >= lo) & (E_new <= hi)
        E = jnp.where(ok, E_new, 0.5 * (lo + hi))

    # Restore the winding of the input M so E is continuous in t.
    E = E + (M - mx)

    return E


@jax.custom_jvp
def eccen_anomaly(M, e):
    """
    Solve Kepler's equation M = E - e sin(E) for the eccentric anomaly.

    Parameters
    ----------
    M : jax array
        Mean anomalies in radians. Any shape.
    e : float or jax array
        Eccentricity, 0 <= e < 1, broadcastable against M.

    Returns
    -------
    E : jax array, same shape as M
        Eccentric anomalies in radians, with the same winding as M.

    Notes
    -----
    Values come from :func:`_solve_kepler`. Derivatives use the implicit
    function theorem on E - e sin(E) = M instead of differentiating through
    the iterations:

        dE = (dM + sin(E) de) / (1 - e cos(E))

    This is exact at the converged root and about 2x cheaper to
    reverse-differentiate than the unrolled loop.
    """

    E = _solve_kepler(M, e)

    return E


@eccen_anomaly.defjvp
def _eccen_anomaly_jvp(primals, tangents):
    """
    Forward-mode derivative of :func:`eccen_anomaly` (implicit function).

    Parameters
    ----------
    primals : tuple
        (M, e) as passed to :func:`eccen_anomaly`.
    tangents : tuple
        (dM, de) tangents of M and e.

    Returns
    -------
    E : jax array
        Eccentric anomalies.
    dE : jax array, same shape as E
        Tangent of E.
    """

    M, e = primals
    dM, de = tangents

    E = _solve_kepler(M, e)

    # Differentiate E - e sin(E) = M: (1 - e cos E) dE = dM + sin(E) de.
    dE = (dM + jnp.sin(E) * de) / (1.0 - e * jnp.cos(E))

    # Match E's shape when e is a scalar and only de is nonzero.
    dE = jnp.broadcast_to(dE, jnp.shape(E))

    return E, dE


def oal2xy(t, w, o, i, e, p, tp, aleph, aleph2, accel=False, ax=0.0, ay=0.0):
    """
    Port of :meth:`bagle.orbits.Orbit.oal2xy` for primary/secondary positions.

    Parameters
    ----------
    t : array_like
        Epochs, in the units of ``p`` and ``tp`` (days in the models).
    w : float
        Argument of periastron of the primary (deg).
    o : float
        Longitude of the ascending node, Omega (deg).
    i : float
        Inclination (deg).
    e : float
        Eccentricity.
    p, tp : float
        Period and time of periastron.
    aleph, aleph2 : float
        Semi-major axes of the primary and secondary about the CoM.
    accel : bool, optional
        Add a constant acceleration ``(ax, ay)`` to the secondary.
    ax, ay : float, optional
        Secondary acceleration (``aleph`` units per yr^2).

    Returns
    -------
    x, y, x2, y2 : jax arrays, shape = [len(t)]
        East / North offsets of the primary and secondary from the CoM, in
        the units of ``aleph`` / ``aleph2`` (arcsec for PhotAstrom,
        Einstein-radius units for PSBL phot-only orbit models).

    Notes
    -----
    Same angle conventions as :meth:`bagle.orbits.Orbit.oal2xy`:

    * Omega is the position angle of the ascending node, from North through
      East, shared by both components (crossing toward +Z, away from the
      observer).
    * ``w`` is measured in the orbital plane from the ascending node to the
      primary's periastron, in the direction of motion.
    * The secondary uses ``w + 180``.
    * i = 0 is face-on with motion from North through East; i > 90 is
      retrograde.
    """
    t = jnp.asarray(t, dtype=jnp.float64)
    mean_motion = 2.0 * jnp.pi / p
    M = mean_motion * (t - tp)
    E = eccen_anomaly(M, e)
    ecc_sqrt = jnp.sqrt(1.0 - e**2)
    cos_E = jnp.cos(E)
    sin_E = jnp.sin(E)
    X = cos_E - e
    Y = ecc_sqrt * sin_E
    cos_bigOm = jnp.cos(jnp.deg2rad(o))
    sin_bigOm = jnp.sin(jnp.deg2rad(o))
    cos_i = jnp.cos(jnp.deg2rad(i))
    sin_i = jnp.sin(jnp.deg2rad(i))
    cos_om = jnp.cos(jnp.deg2rad(w))
    sin_om = jnp.sin(jnp.deg2rad(w))
    con_a = aleph * (cos_om * cos_bigOm - sin_om * sin_bigOm * cos_i)
    con_b = aleph * (cos_om * sin_bigOm + sin_om * cos_bigOm * cos_i)
    con_f = aleph * (-sin_om * cos_bigOm - cos_om * sin_bigOm * cos_i)
    con_g = aleph * (-sin_om * sin_bigOm + cos_om * cos_bigOm * cos_i)
    cos_om2 = jnp.cos(jnp.deg2rad(w + 180.0))
    sin_om2 = jnp.sin(jnp.deg2rad(w + 180.0))
    con_a2 = aleph2 * (cos_om2 * cos_bigOm - sin_om2 * sin_bigOm * cos_i)
    con_b2 = aleph2 * (cos_om2 * sin_bigOm + sin_om2 * cos_bigOm * cos_i)
    con_f2 = aleph2 * (-sin_om2 * cos_bigOm - cos_om2 * sin_bigOm * cos_i)
    con_g2 = aleph2 * (-sin_om2 * sin_bigOm + cos_om2 * cos_bigOm * cos_i)
    x = con_b * X + con_g * Y
    y = con_a * X + con_f * Y
    x2 = con_b2 * X + con_g2 * Y
    y2 = con_a2 * X + con_f2 * Y
    if accel:
        dt = (t - tp) / 365.25
        x2 = x2 + ax * dt**2
        y2 = y2 + ay * dt**2
    return x, y, x2, y2


_ORBIT_KINDS = frozenset(
    {
        "linear",
        "accelerated",
        "keplerian",
    }
)


def supports_orbit_kind(orbit: str) -> bool:
    return orbit in _ORBIT_KINDS


def supports_orbit_layout(layout_or_orbit) -> bool:
    """Back-compat: accept an orbit string or an object with ``.orbit``."""
    if isinstance(layout_or_orbit, str):
        return supports_orbit_kind(layout_or_orbit)
    orbit = getattr(layout_or_orbit, "orbit", None)
    return orbit in _ORBIT_KINDS if orbit is not None else False
