"""
Resolved (per-image) finite-source binary-lens values for plotting.

The host contour integrator (:mod:`bagle.fsbl_contour`) links the images of
consecutive limb samples into closed image contours. This module keeps track
of which contour each linked segment belongs to and returns, per epoch, the
magnification and light-weighted position of each image, plus each image
contour's ordered outline.

Per-image values use the **branch (parity) split**, as for the point lens
(``docs/dev/finite_source_kernels.md``, sections 3 and 5.10): the light of
positive and of negative parity is reported separately.

* A contour of a single parity is one image.
* A contour that crosses the critical curve (the source straddles a caustic)
  is split along the critical curve: each positive-parity run of the contour,
  closed by the critical-curve arc between its two ends, is one image, and
  the rest of the contour is the negative-parity image.
* A ring image (the source covers a whole caustic loop) is bounded by a
  positive outer contour and a negative inner contour; the region inside
  the critical loop is moved from the outer to the inner image.

The per-image magnifications always sum to the total magnification, and
their light-weighted positions average to the total centroid. These values
are host-only (NumPy) and are not used in fitting.
"""
from __future__ import annotations

import numpy as np

from bagle import fsbl_contour
from bagle import psbl

# Maximum number of images reported per epoch (a point source has <= 5).
N_IMG_MAX = 5

# Phase samples of each critical-curve branch.
N_PHI_CRIT = 2048


# ---------------------------------------------------------------------------
# Critical curves and polygons.
# ---------------------------------------------------------------------------


def critical_curve_loops(z1, z2, m1, m2, n_phi=N_PHI_CRIT):
    """
    Closed critical-curve loops of a binary lens with exact areas.

    Critical points solve ``m1/(z - z1)^2 + m2/(z - z2)^2 = exp(-i phi)``,
    a quartic in ``z`` with four roots per phase. Linking each root to the
    nearest root at the next phase traces the branches, which join into one
    to three closed loops (a loop may wrap the phase more than once).

    Parameters
    ----------
    z1, z2 : complex
        Lens positions.
    m1, m2 : float
        Lens mass fractions.
    n_phi : int, optional
        Phase samples per branch.

    Returns
    -------
    loops : list of dict
        One entry per loop with keys ``'z'`` (vertices, complex ndarray),
        ``'area'`` (enclosed area) and ``'moment'`` (first moment of the
        enclosed region, complex). Area and moment come from Green's theorem
        with the analytic tangent ``dz/dphi = -i exp(-i phi) / kappa'(z)``,
        so they are exponentially accurate in ``n_phi``.
    """
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    e = np.exp(-1j * phi)

    # Monic quartic (z-z1)^2 (z-z2)^2 - [m1 (z-z2)^2 + m2 (z-z1)^2] / e.
    a1, a0 = -2.0 * z1, z1 ** 2
    b1, b0 = -2.0 * z2, z2 ** 2
    p3 = np.full(n_phi, a1 + b1)
    p2 = a0 + b0 + a1 * b1 - (m1 + m2) / e
    p1 = a1 * b0 + a0 * b1 - (m1 * b1 + m2 * a1) / e
    p0 = a0 * b0 - (m1 * b0 + m2 * a0) / e

    # Companion-matrix roots per phase, shape [n_phi, 4].
    comp = np.zeros((n_phi, 4, 4), dtype=complex)
    comp[:, 0, :] = -np.stack([p3, p2, p1, p0], axis=-1)
    comp[:, 1, 0] = comp[:, 2, 1] = comp[:, 3, 2] = 1.0
    z = np.linalg.eigvals(comp)

    # Tangent dz/dphi = -i e / kappa'(z) at every critical point.
    kappa_p = fsbl_contour.kappa_prime(z, z1, z2, m1, m2)
    zdot = -1j * e[:, None] / kappa_p

    # Link each root to the nearest root at the next phase sample.
    nxt = np.empty((n_phi, 4), dtype=int)
    for i in range(n_phi):
        j = (i + 1) % n_phi
        dist = np.abs(z[j][None, :] - z[i][:, None])
        nxt[i] = _assign(dist)

    # Follow branches until they close.
    seen = np.zeros((n_phi, 4), dtype=bool)
    loops = []
    for k0 in range(4):
        if seen[0, k0]:
            continue
        pts, tangents = [], []
        i, k = 0, k0
        while not seen[i, k]:
            seen[i, k] = True
            pts.append(z[i, k])
            tangents.append(zdot[i, k])
            k = nxt[i, k]
            i = (i + 1) % n_phi
        pts = np.array(pts)
        tangents = np.array(tangents)

        # Green's theorem with the analytic tangent (trapezoid in phase,
        # exponentially accurate for this periodic integrand):
        # area = 1/2 oint Im(conj(z) dz), moment = 1/(2i) oint |z|^2 dz.
        h = 2.0 * np.pi / n_phi
        area = 0.5 * h * np.sum((np.conj(pts) * tangents).imag)
        moment = h * np.sum(np.abs(pts) ** 2 * tangents) / 2j

        # Orient positively (counter-clockwise).
        if area < 0:
            area, moment = -area, -moment
        loops.append(dict(z=pts, area=area, moment=moment))

    return loops


def _assign(dist):
    """
    Nearest-neighbour assignment of 4 roots to 4 roots (no repeats).

    Parameters
    ----------
    dist : ndarray, shape (4, 4)
        Distances from current roots (rows) to next roots (columns).

    Returns
    -------
    nxt : ndarray of int, shape (4,)
        Column assigned to each row.
    """
    from itertools import permutations

    best, best_cost = None, np.inf
    for perm in permutations(range(4)):
        cost = dist[0, perm[0]] + dist[1, perm[1]] + dist[2, perm[2]] + dist[3, perm[3]]
        if cost < best_cost:
            best, best_cost = perm, cost

    return np.array(best)


def polygon_area_moment(v):
    """
    Signed area and first moment of a closed polygon.

    Parameters
    ----------
    v : ndarray, complex, shape (N,)
        Vertices in order (the polygon closes from the last to the first).

    Returns
    -------
    area : float
        Signed area (positive for counter-clockwise vertices).
    moment : complex
        First moment ``integral of z dA`` (East + i North).
    """
    x, y = v.real, v.imag
    x1, y1 = np.roll(x, -1), np.roll(y, -1)

    # Shoelace area and moments of the polygon.
    cross = x * y1 - x1 * y
    area = 0.5 * np.sum(cross)
    mom_x = np.sum((x + x1) * cross) / 6.0
    mom_y = np.sum((y + y1) * cross) / 6.0

    return area, mom_x + 1j * mom_y


def point_in_polygon(p, v):
    """
    Even-odd test of whether point ``p`` lies inside polygon ``v``.

    Parameters
    ----------
    p : complex
        Test point.
    v : ndarray, complex
        Polygon vertices.

    Returns
    -------
    inside : bool
    """
    x, y = v.real, v.imag
    x1, y1 = np.roll(x, -1), np.roll(y, -1)

    # Edges that straddle the horizontal line through p.
    straddle = (y > p.imag) != (y1 > p.imag)
    with np.errstate(divide='ignore', invalid='ignore'):
        x_cross = x + (p.imag - y) * (x1 - x) / (y1 - y)

    return bool(np.sum(straddle & (p.real < x_cross)) % 2 == 1)


# ---------------------------------------------------------------------------
# Contour labelling and the branch split for one epoch.
# ---------------------------------------------------------------------------


class _UnionFind:
    """Union-find over integer node ids (path halving)."""

    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, a):
        """Root of node ``a``."""
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        """Merge the sets of ``a`` and ``b``."""
        self.parent[self.find(a)] = self.find(b)
        return None


def _walk_cycle(start, adjacency):
    """
    Ordered nodes of the closed contour through ``start``.

    Parameters
    ----------
    start : int
        Any node of the contour.
    adjacency : dict
        Node -> list of its (two) neighbours along the contour.

    Returns
    -------
    cycle : list of int
        Nodes in contour order.
    """
    cycle = [start]
    prev, cur = None, start
    while True:
        # Step to the neighbour we did not come from.
        nbrs = [b for b in adjacency[cur] if b != prev] or adjacency[cur]
        nxt = nbrs[0]
        if nxt == start or len(cycle) > len(adjacency):
            break
        cycle.append(nxt)
        prev, cur = cur, nxt

    return cycle


def resolved_images_epoch(zeta_c, rho, theta, z1, z2, m1, m2, loops,
                          root_tol=fsbl_contour._ROOT_TOL):
    """
    Branch-split images of one uniform disk on a given limb sampling.

    Parameters
    ----------
    zeta_c : complex
        Source centre (same frame as the lenses).
    rho : float
        Source radius.
    theta : ndarray, shape (N_pts,)
        Sorted limb angles in ``[0, 2 pi)``.
    z1, z2 : complex
        Lens positions.
    m1, m2 : float
        Lens mass fractions.
    loops : list of dict
        Critical-curve loops from :func:`critical_curve_loops`.
    root_tol : float, optional
        Root tolerance passed to the image solver.

    Returns
    -------
    images : list of dict
        One dict per image with ``'flux'`` (image area, i.e. magnification
        times ``pi rho^2``), ``'moment'`` (first moment, complex) and
        ``'parity'`` (+1 or -1).
    outlines : list of dict
        One dict per image contour with ``'z'`` (ordered outline vertices)
        and ``'parity'`` (parity of each vertex).
    """
    z, par, dz, wedge, jac, _n = fsbl_contour._limb_sample_images(
        zeta_c, rho, theta, z1, z2, m1, m2, root_tol)
    n_pts = theta.size

    # Graph over (sample, slot) nodes: node id = 5 * sample + slot.
    union = _UnionFind(5 * n_pts)
    adjacency = {}
    seg_flux = {}       # node -> (flux, moment, parity) of the segment leaving it
    chords = []         # (positive node, flux, moment) of each chord

    def link(a, b):
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
        union.union(a, b)
        return None

    for i in range(n_pts):
        j = (i + 1) % n_pts
        step = theta[j] - theta[i] + (2.0 * np.pi if j == 0 else 0.0)
        order, _cost = fsbl_contour._match_images(z[i], par[i], z[j], par[j])

        # Matched segments, parity-signed as in the integrator.
        used_b = set()
        for ia in range(5):
            ib = order[ia]
            if ib < 0 or par[i, ia] == 0:
                continue
            used_b.add(ib)
            parabolic = abs(jac[i, ia]) > 1e-6 and abs(jac[j, ib]) > 1e-6
            a, mx, my = fsbl_contour._segment_area_moments(
                z[i, ia], z[j, ib], dz[i, ia], dz[j, ib], wedge[i, ia],
                wedge[j, ib], step, parabolic)
            p = par[i, ia]
            seg_flux[5 * i + ia] = (p * a, p * (mx + 1j * my), p)
            link(5 * i + ia, 5 * j + ib)

        # Pair created between i and j: chord at sample j.
        new_pos = [k for k in range(5) if k not in used_b and par[j, k] > 0]
        new_neg = [k for k in range(5) if k not in used_b and par[j, k] < 0]
        for ip, ineg in zip(new_pos, new_neg):
            a, mx, my = fsbl_contour._chord_area_moments(
                z[j, ineg], z[j, ip], dz[j, ineg], dz[j, ip], wedge[j, ineg],
                wedge[j, ip], sign=1.0, step=step)
            chords.append((5 * j + ip, a, mx + 1j * my))
            link(5 * j + ineg, 5 * j + ip)

        # Pair annihilated between i and j: chord at sample i.
        used_a = {ia for ia in range(5) if order[ia] >= 0}
        old_pos = [k for k in range(5) if k not in used_a and par[i, k] > 0]
        old_neg = [k for k in range(5) if k not in used_a and par[i, k] < 0]
        for ip, ineg in zip(old_pos, old_neg):
            a, mx, my = fsbl_contour._chord_area_moments(
                z[i, ip], z[i, ineg], dz[i, ip], dz[i, ineg], wedge[i, ip],
                wedge[i, ineg], sign=-1.0, step=step)
            chords.append((5 * i + ip, a, mx + 1j * my))
            link(5 * i + ip, 5 * i + ineg)

    # Accurate totals of each contour (segments plus chords) and its parities.
    contours = {}
    for nd, (a, m, p) in seg_flux.items():
        c = contours.setdefault(union.find(nd), dict(flux=0.0, moment=0j, parities=set()))
        c['flux'] += a
        c['moment'] += m
        c['parities'].add(p)
    for nd, a, m in chords:
        c = contours[union.find(nd)]
        c['flux'] += a
        c['moment'] += m

    def node_z(nd):
        return z[nd // 5, nd % 5]

    def node_par(nd):
        return par[nd // 5, nd % 5]

    images, outlines = [], []
    for root, c in contours.items():
        # Ordered outline of this contour.
        start = next(nd for nd in adjacency if union.find(nd) == root)
        cycle = _walk_cycle(start, adjacency)
        outline = np.array([node_z(nd) for nd in cycle])
        outline_par = np.array([node_par(nd) for nd in cycle])
        outlines.append(dict(z=outline, parity=outline_par))
        c['outline'] = outline

        # A contour of one parity is one image.
        if len(c['parities']) == 1:
            images.append(dict(flux=c['flux'], moment=c['moment'],
                               parity=next(iter(c['parities'])), outline=outline))
            continue

        # Mixed contour: split it along the critical curve.
        images.extend(_split_mixed_contour(outline, outline_par, c, loops,
                                           zeta_c, rho, (z1, z2, m1, m2)))

    # Ring images: move each enclosed critical loop from the positive outer
    # contour to the negative hole inside it.
    for loop in loops:
        _transfer_loop(loop, images)

    return images, outlines


def _split_mixed_contour(outline, outline_par, contour, loops, zeta_c, rho,
                         lens):
    """
    Branch split of an image contour that crosses the critical curve.

    The contour alternates between positive- and negative-parity runs; each
    change of parity (a junction) sits on the critical curve. Inside the
    image, the critical curve consists of arcs joining the junctions in
    pairs. A region of one parity is bounded by runs of that parity joined
    by those arcs.

    Steps:

    1. Project every junction onto the nearest critical loop.
    2. Along that loop, the arcs between consecutive junctions alternate
       between inside and outside the image. An arc lies inside the image
       exactly when its caustic (lens map) lies inside the source disk.
    3. Starting from a positive run, follow its end junction along the
       inside arc to its partner junction, continue along the next positive
       run, and so on until the region closes.

    Positive regions get polygon areas and moments; the negative regions
    share the remainder of the contour's accurate total, in proportion to
    their polygon areas, so the image values sum exactly to the contour.

    Parameters
    ----------
    outline : ndarray, complex
        Ordered contour vertices.
    outline_par : ndarray
        Parity of each vertex.
    contour : dict
        Accurate contour totals (``'flux'``, ``'moment'``).
    loops : list of dict
        Critical-curve loops.
    zeta_c : complex
        Source centre.
    rho : float
        Source radius.
    lens : tuple
        ``(z1, z2, m1, m2)``.

    Returns
    -------
    images : list of dict
        Branch-split images (``'flux'``, ``'moment'``, ``'parity'``,
        ``'outline'`` set to None).
    """
    # Start the cycle at a parity change; runs are [bounds[k], bounds[k+1]).
    shift = int(np.where(outline_par != np.roll(outline_par, 1))[0][0])
    outline = np.roll(outline, -shift)
    outline_par = np.roll(outline_par, -shift)
    bounds = list(np.where(outline_par != np.roll(outline_par, 1))[0]) + [outline.size]
    runs = [(outline[b0:b1], outline_par[b0]) for b0, b1 in zip(bounds[:-1], bounds[1:])]
    n_runs = len(runs)

    # Junction k joins the end of run k-1 to the start of run k.
    junction = [0.5 * (runs[k - 1][0][-1] + runs[k][0][0]) for k in range(n_runs)]

    # Project the junctions onto the critical loop closest to all of them.
    best = None
    for loop in loops:
        v = loop['z']
        idx = [int(np.argmin(np.abs(v - jz))) for jz in junction]
        dist = sum(abs(v[i] - jz) for i, jz in zip(idx, junction))
        if best is None or dist < best[0]:
            best = (dist, v, idx)
    _dist, v, idx = best
    n_v = v.size

    # Junctions in order along the loop; decide which arcs between
    # consecutive ones lie inside the image (caustic inside the source).
    order = np.argsort(idx)
    partner = {}
    for a_pos in range(n_runs):
        ka, kb = order[a_pos], order[(a_pos + 1) % n_runs]
        ia, ib = idx[ka], idx[kb]
        arc = v[(ia + np.arange((ib - ia) % n_v + 1)) % n_v]
        probe = arc[np.linspace(0, arc.size - 1, 15).astype(int)[1:-1]] if arc.size > 2 else arc
        caustic = psbl.lens_map(probe, *lens)
        if np.mean(np.abs(caustic - zeta_c) <= rho) > 0.5:
            partner[ka] = (kb, arc)
            partner[kb] = (ka, arc[::-1])

    def trace(sign):
        # Regions of one parity: runs of that sign joined by inside arcs.
        regions, used = [], set()
        for k in range(n_runs):
            if runs[k][1] != sign or k in used:
                continue
            verts, cur = [], k
            for _guard in range(n_runs):
                used.add(cur)
                verts.append(runs[cur][0])
                # The run ends at junction cur+1; follow its inside arc.
                j_end = (cur + 1) % n_runs
                if j_end not in partner:
                    break
                j_next, arc = partner[j_end]
                verts.append(arc[1:-1])
                # The partner junction starts the next run of this parity.
                cur = j_next
                if runs[cur][1] != sign or cur in used:
                    break
            area, moment = polygon_area_moment(np.concatenate(verts))
            regions.append((abs(area), np.sign(area) * moment if area != 0 else 0j))
        return regions

    pos = trace(1.0)
    neg = trace(-1.0)

    # Positive regions from their polygons; negative regions share the
    # remainder of the accurate contour total.
    pos_flux = sum(a for a, _m in pos)
    pos_moment = sum(m for _a, m in pos)
    rest_flux = contour['flux'] - pos_flux
    rest_moment = contour['moment'] - pos_moment
    neg_area = sum(a for a, _m in neg)

    images = [dict(flux=a, moment=m, parity=1, outline=None) for a, m in pos]
    for a, m in neg:
        frac = a / neg_area if neg_area > 0 else 1.0 / len(neg)
        # Share the remainder; keep each region's own centroid.
        flux = frac * rest_flux
        centroid = m / a if a > 0 else rest_moment / rest_flux
        images.append(dict(flux=flux, moment=flux * centroid, parity=-1, outline=None))
    if not neg:
        images.append(dict(flux=rest_flux, moment=rest_moment, parity=-1, outline=None))

    # Restore the exact moment sum (centroid sharing is approximate).
    if neg:
        excess = sum(im['moment'] for im in images) - contour['moment']
        images[-1]['moment'] -= excess

    return images


def _transfer_loop(loop, images):
    """
    Branch split of a ring image around one critical loop (in place).

    If a positive single-parity image's outline encloses the loop and a
    negative single-parity image (the ring's hole) lies inside the loop,
    the loop's region is moved from the positive image to the negative one.

    Parameters
    ----------
    loop : dict
        Critical-curve loop (``'z'``, ``'area'``, ``'moment'``).
    images : list of dict
        Images of the epoch (modified in place).

    Returns
    -------
    None
    """
    v = loop['z']

    # Positive contours that enclose the loop, smallest first.
    outers = [im for im in images
              if im['parity'] > 0 and im['outline'] is not None
              and point_in_polygon(v[0], im['outline'])]
    # Negative contours (holes) inside the loop.
    # (A hole has negative contour flux; an ordinary minor image inside the
    # loop has positive flux and is left alone.)
    holes = [im for im in images
             if im['parity'] < 0 and im['outline'] is not None
             and im['flux'] < 0 and point_in_polygon(im['outline'][0], v)]
    if not outers or not holes:
        return None

    outer = min(outers, key=lambda im: abs(polygon_area_moment(im['outline'])[0]))
    hole = holes[0]
    outer['flux'] -= loop['area']
    outer['moment'] -= loop['moment']
    hole['flux'] += loop['area']
    hole['moment'] += loop['moment']

    return None


# ---------------------------------------------------------------------------
# Light curves.
# ---------------------------------------------------------------------------


def resolved_limb_images(zeta_c, rho, z1, z2, m1, m2, n_init=64, tol=1e-6,
                         max_pts=4096, gamma=0.0, n_ld=fsbl_contour._N_LD):
    """
    Branch-split per-image magnifications, positions and outlines.

    Parameters
    ----------
    zeta_c : ndarray, complex, shape (N_times,)
        Source centres (same frame as the lenses).
    rho : float
        Source radius (Einstein radii).
    z1, z2 : ndarray, complex, shape (N_times,)
        Lens positions per epoch.
    m1, m2 : float
        Lens mass fractions.
    n_init, tol, max_pts : optional
        Limb sampling of :func:`bagle.fsbl_contour.adaptive_limb_images_amps`.
    gamma : float, optional
        Linear limb-darkening coefficient (0 for a uniform source).
    n_ld : int, optional
        Gauss-Legendre nodes per limb-darkening sub-interval.

    Returns
    -------
    amps : ndarray, shape (N_times, 5)
        Image magnifications, sorted by decreasing magnification; NaN in
        unused slots.
    positions : ndarray, complex, shape (N_times, 5)
        Light-weighted image positions (same frame as the input).
    parity : ndarray, shape (N_times, 5)
        Image parity (+1 / -1, 0 in unused slots).
    outlines : list of list of dict
        Per epoch, the ordered outline of each image contour of the outer
        disk (``'z'`` and per-vertex ``'parity'``).
    """
    n_times = zeta_c.size
    amps = np.full((n_times, N_IMG_MAX), np.nan)
    positions = np.full((n_times, N_IMG_MAX), np.nan + 1j * np.nan)
    parity = np.zeros((n_times, N_IMG_MAX))
    outlines = []

    for i in range(n_times):
        loops = critical_curve_loops(complex(z1[i]), complex(z2[i]), m1, m2)

        # Disk radii and brightness weights (one uniform disk, or the
        # nested disks of the limb-darkened profile).
        if gamma == 0:
            radii, weights = np.array([rho]), np.array([1.0])
        else:
            s_nodes, w_nodes = _ld_nodes(zeta_c[i], rho, complex(z1[i]),
                                         complex(z2[i]), m1, m2, n_ld)
            radii = np.concatenate([[rho], rho * np.sqrt(np.maximum(1.0 - s_nodes ** 2, 1e-24))])
            weights = np.concatenate([[1.0 - gamma], 1.5 * gamma * w_nodes])

        epoch_images = None
        for r, w in zip(radii, weights):
            # Limb sampling of this disk, then its branch-split images.
            _img, _amp, theta, counts = fsbl_contour.adaptive_limb_images_amps(
                np.array([zeta_c[i]]), r, 1.0, 1.0, n_init=n_init, tol=tol,
                max_pts=max_pts, z1=np.array([z1[i]]), z2=np.array([z2[i]]),
                m1=np.array([m1]), m2=np.array([m2]), return_theta=True)
            theta = theta[0, :counts[0]]
            imgs, outl = resolved_images_epoch(zeta_c[i], r, theta, complex(z1[i]),
                                               complex(z2[i]), m1, m2, loops)
            if epoch_images is None:
                # Outer disk: defines the images and their outlines.
                epoch_images = [dict(flux=w * im['flux'], moment=w * im['moment'],
                                     parity=im['parity'],
                                     ref=im['moment'] / im['flux'] if im['flux'] != 0 else zeta_c[i])
                                for im in imgs]
                outlines.append(outl)
                continue

            # Inner disks: add each image to the outer image of the same
            # parity with the nearest position.
            for im in imgs:
                pos = im['moment'] / im['flux'] if im['flux'] != 0 else zeta_c[i]
                cands = [e for e in epoch_images if e['parity'] == im['parity']]
                if not cands:
                    cands = epoch_images
                target = min(cands, key=lambda e: abs(e['ref'] - pos))
                target['flux'] += w * im['flux']
                target['moment'] += w * im['moment']

        # Sort by magnification and keep the first N_IMG_MAX images.
        src_area = np.pi * rho ** 2
        epoch_images.sort(key=lambda e: -e['flux'])
        for k, e in enumerate(epoch_images[:N_IMG_MAX]):
            amps[i, k] = e['flux'] / src_area
            positions[i, k] = e['moment'] / e['flux'] if e['flux'] != 0 else np.nan
            parity[i, k] = e['parity']

    return amps, positions, parity, outlines


def _ld_nodes(zeta_c, rho, z1, z2, m1, m2, n_ld):
    """
    Limb-darkening radial nodes of one epoch, as in the light-curve integrator.

    Uses the caustic-tangency split of :func:`bagle.fsbl_contour.ld_images_amps`
    so the per-image values sum exactly to the limb-darkened totals.

    Parameters
    ----------
    zeta_c : complex
        Source centre.
    rho : float
        Source radius.
    z1, z2 : complex
        Lens positions.
    m1, m2 : float
        Lens mass fractions.
    n_ld : int
        Gauss-Legendre nodes per sub-interval.

    Returns
    -------
    s, w : ndarray
        Nodes in ``s = sqrt(1 - r^2 / rho^2)`` and weights.
    """
    # Radii at which circles around the source centre touch the caustics.
    caustic = fsbl_contour.caustic_samples(z1, z2, m1, m2)
    r_tan = fsbl_contour.caustic_tangency_radii(np.array([zeta_c]), *caustic)

    # Graded Gauss-Legendre nodes split at those radii.
    s, w = fsbl_contour.ld_break_nodes(r_tan, rho, n_ld=n_ld)

    return s[0], w[0]
