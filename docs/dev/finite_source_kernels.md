# Finite-source lensing kernels in BAGLE: FSPL and FSBL design and implementation plan

**Authors:** Jessica Lu

**Type:** Technical note and implementation plan

**Date:** 2026-11-25

**Branch surveyed:** `jax_pymc_fspl_adaptive` (based on `jax_pymc`)

**Status:**
- Design approved. Per-image convention decided: branch split (§3).
- Implementation not started.
- All numbers below were measured on prototypes and on the code as it stands today.

This note replaces the kernel parts of [`finite_source_jax_plan.md`](finite_source_jax_plan.md) (§2.2–2.3, §3.2–3.3) for the finite-source point-lens (FSPL) and finite-source binary-lens (FSBL) models. Model-class layout, parameterisations and milestones for the other finite-source families stay in that document.

The gradient literature is summarised in [`caustic_autodiff_literature.md`](caustic_autodiff_literature.md). External test coverage is tracked in [`external_model_comparisons.md`](external_model_comparisons.md).

---

## Contents

0. [Summary](#0-summary)
1. [What is wrong today](#1-what-is-wrong-today)
2. [FSPL: the new kernel](#2-fspl-the-new-kernel)
3. [Per-image convention: branch, hole or merged](#3-per-image-convention-branch-hole-or-merged)
4. [FSPL: measured accuracy and speed](#4-fspl-measured-accuracy-and-speed)
5. [FSBL: design](#5-fsbl-design)
6. [FSBL: measured accuracy and speed today](#6-fsbl-measured-accuracy-and-speed-today)
7. [How other codes do it](#7-how-other-codes-do-it)
8. [Implementation plan](#8-implementation-plan)
9. [Risks and open questions](#9-risks-and-open-questions)
10. [Decision log](#10-decision-log)
11. [References](#11-references)
12. [Acknowledgements](#12-acknowledgements)

---

## 0. Summary

**FSPL.** Replace the image-contour kernel with a source-plane limb integral in which the singular part is removed in closed form.
- **Method.** The radial integral is done analytically ([Lee et al. 2009](#ref-lee09), [2010](#ref-lee10)). The piece that is not smooth when the lens is near the source limb is subtracted exactly with complete elliptic integrals; it is the [Gould (1994)](#ref-gould94) / [Yoo et al. (2004)](#ref-yoo04) term. The smooth remainder is integrated on 32 fixed limb nodes.
- **Measured** on a prototype, against an independent reference:
  - magnification good to $3\times10^{-8}$ and centroid to $4\times10^{-9}\,\theta_E$;
  - gradients good to $10^{-6}$–$10^{-5}$;
  - about $1\,\mu$s per epoch for the value and the gradient alike.
- **Compared with today's JAX kernel:** about 2.5× faster, and $10^{3}$–$10^{8}$× more accurate depending on the quantity.
- **Per-image values** follow exactly from the same integrals plus one closed-form vector. They will be reported with the **branch split** (§3).

**FSBL.** Keep image-plane contour integration and fix it in five ways.
1. **Small mass ratio.** Use cancellation-free polynomial coefficients and root-set validity checks. This fixes a correctness bug at $q \le 10^{-3}$.
2. **Speed.** Compute a hexadecapole approximation for every epoch and use contour integration only for a fixed number $K$ of epochs.
3. **Gradients at caustic crossings.** Compute gradients on a frozen final mesh, refine the mesh for the derivative as well as the value, and remove hard on/off switches from the integrand.
4. **Resolved outputs for plotting.** Compute per-image magnification, astrometry and ordered outlines on the host, with the branch (parity) split.
5. **Testing.** Use the exact FSPL kernel as a test reference.

**Plan.** Eight phases (§8).
1. FSPL kernel and branch split.
2. FSBL roots.
3. FSBL gradients.
4. FSBL tiers.
5. FSBL resolved outputs.
6. Limb-darkening speed.
7. External comparison figures: BAGLE, both `model` and `model_jax`, against VBMicrolensing, microlux, microJAX, Twinkle, MulensModel and pyLIMA.
8. Cleanup and documentation.

---

## 1. What is wrong today

### 1.1 FSPL (`bagle/kernels/fspl_jax.py`, host `bagle/kernels/fspl.py`)

The JAX kernel maps limb samples into the image plane and integrates around the image contours. It uses sinh-clustered limb angles and parabolic corrections, with $n = 50$ by default. It has three defects, measured in Phase 0:
- **Over-clustering.** With $n < 126$ it over-clusters even when the lens is at the source centre.
- **Parabolic correction switched off.** The correction is dropped for a whole epoch if any sample lies within one step of the lens.
- **Centroid error.** The centroid error grows as $1/\rho$ when the lens is inside the source. It reaches $7\,\theta_E$ at $\rho = 10^{-3}$.

The host path is accurate at tolerance $10^{-4}$ (median $10^{-8}$) but costs $254\,\mu$s per epoch. Its finite-difference gradients are noisy (§4).

### 1.2 FSBL (`bagle/kernels/fsbl_jax.py`, host `bagle/kernels/fsbl.py`)

| Problem | Measured | Where |
|---|---|---|
| Wrong images at small $q$ | At $q \le 10^{-3}$, `_binary_images` sometimes returns one image twice and loses a real one; the duplicate passes the residual test at $1.6\times10^{-8}$. This gives wrong image counts and negative or very large magnifications at 3–12% of epochs, including epochs far from caustics. | Traced path only. The host solver is correct at the same epochs. |
| Wrong gradients at caustic crossings | All 25 test epochs where the source straddles a caustic disagree with finite differences, with median relative error 20%. All other epochs agree. | Traced path. Affects HMC and NUTS. |
| Speed, uniform source | $417\,\mu$s per epoch, roughly independent of geometry. | Every epoch gets the full 192-sample contour. |
| Speed, limb-darkened | 10.7 ms per epoch. | 25 disks × 192 samples. |
| No resolved outputs | `get_resolved_amplification` and `get_resolved_astrometry` return one combined image. `get_resolved_astrometry_outline` returns unordered roots that can only be plotted as points. | `FSBL` classes in `model_jax.py`. |

---

## 2. FSPL: the new kernel

### 2.1 Notation

- **Units and frame.** Lengths are in units of $\theta_E$. The lens is at the origin. A 2-vector is also written as the complex number $x + iy$, with $x$ East and $y$ North.
- **Source points.** A point in the source plane is $\mathbf{u}$, with $u = \lvert\mathbf{u}\rvert$ and $\hat{\mathbf u} = \mathbf u/u$. In lens-centred polar coordinates, $\mathbf u = re^{i\theta}$.
- **Source disk.** The source is a disk $D$ of radius $\rho$ centred at $\boldsymbol\zeta_c$. The lens–centre distance is $d = \lvert\boldsymbol\zeta_c\rvert$ (`u_amp` in the code), and $\hat{\mathbf e} = \boldsymbol\zeta_c/d$.
- **Shorthand.** $S(u) = \sqrt{u^2+4}$.

![Geometry: lens at the origin, source disk of radius rho centred at zeta_c, limb point z(phi) at distance r and polar angle theta from the lens.](finite_source_kernels/geometry.svg)

### 2.2 Point lens, per image

A point source has two images ([Lee et al. 2010, Eq. 3](#ref-lee10)):

$$
\mathbf x_\pm = \tfrac12(u \pm S)\,\hat{\mathbf u},\qquad A = \frac{u^2+2}{uS},\qquad A_\pm = \frac{A\pm1}{2}.
$$

The kernel needs four combinations of these:

$$
A_+ + A_- = \frac{u^2+2}{uS},\quad A_+ - A_- = 1,\quad
A_+\mathbf x_+ + A_-\mathbf x_- = \frac{u^2+3}{S}\,\hat{\mathbf u},\quad
A_+\mathbf x_+ - A_-\mathbf x_- = \frac{u^2+1}{u}\,\hat{\mathbf u}.
$$

### 2.3 Three integrals

Averaging over a uniform disk ([Mao & Witt 1998](#ref-mw98)) reduces everything to three integrals:

$$
\pi\rho^2\mathcal A = \iint_D \frac{u^2+2}{uS}\,d^2u,\qquad
\mathbf N = \iint_D \frac{u^2+3}{S}\,\hat{\mathbf u}\,d^2u,\qquad
\mathbf M = \iint_D \frac{u^2+1}{u}\,\hat{\mathbf u}\,d^2u .
$$

From these, all outputs follow exactly:

$$
\mathcal A_\pm = \frac{\mathcal A\pm1}{2},\qquad \mathbf X = \frac{\mathbf N}{\pi\rho^2\mathcal A},\qquad \mathbf X_\pm = \frac{\mathbf N\pm\mathbf M}{\pi\rho^2(\mathcal A\pm1)}.
$$

Here $\mathcal A$ and $\mathbf X$ are the totals used for photometry and unresolved astrometry. $\mathcal A_\pm$ and $\mathbf X_\pm$ are the per-image values of the branch split (§3).

### 2.4 From area integrals to limb integrals

The integrands depend only on $r$, times at most $e^{i\theta}$, so the radial integral can be done analytically along each ray from the lens ([Lee et al. 2009, Eqs. 3–6](#ref-lee09); [2010, Eqs. 10–11](#ref-lee10)). That leaves a limb integral, by Green's theorem ([Gould & Gaucherel 1997](#ref-gg97)):

$$
\iint_D g(r)e^{im\theta}d^2u = \oint_{\partial D}\Phi(r)e^{im\theta}d\theta,\qquad \Phi(r) = \int_0^r g(s)\,s\,ds .
$$

This holds whether the lens is inside or outside the disk. The three antiderivatives are elementary:

$$
G = \frac{rS}{2},\qquad H = \frac{(S-2)(S+1)^2}{3},\qquad P = \frac{r^3}{3} + r .
$$

Unlike Lee et al., who use the lens-centred angle $\vartheta$, the limb is parameterised by its angle about the **source centre**, $z(\varphi) = \zeta_c + \rho e^{i\varphi}$, with $\theta'(\varphi) = \mathrm{Re}(\rho e^{i\varphi}/z)$. This gives periodic integrands with no inside/outside case split:

$$
\pi\rho^2\mathcal A = \int_0^{2\pi}G(r)\,\theta'\,d\varphi,\qquad
\mathbf N = \int_0^{2\pi}H(r)\frac{z}{r}\,\theta'\,d\varphi .
$$

### 2.5 Why a plain grid fails, and the exact subtraction

**The problem.** When the lens is within $\delta$ of the limb, $\theta'$ has a spike of height $\sim\rho/\delta$, and $G\approx r$ has a corner. The trapezoid rule's exponential convergence ([Trefethen & Weideman 2014](#ref-tw14)) is lost. Measured: about $10^{-3}$ with 256 nodes. Lee et al.'s $n = 10$ Simpson rule is off by about 0.5% near the limb ([Lee et al. 2009, Fig. 3](#ref-lee09)).

**The subtraction.** Split off the leading small-$r$ terms:

$$
\tilde G = G - r = \frac{r^3}{2(S+2)},\qquad
\tilde H = H - \tfrac34 r^2 = \frac{r^4(4S+7)}{12(S+2)^2}.
$$

These remainders are smooth on the limb. The subtracted terms are disk integrals with closed forms, verified against brute-force quadrature to 10 digits:

| | Lens inside, $d<\rho$, $k=d/\rho$ | Lens outside, $d\ge\rho$, $k=\rho/d$ |
|---|---|---|
| $I_0=\iint_D d^2u/u$ | $4\rho E(k)$ | $4d[E(k)-(1-k^2)K(k)]$ |
| $J=\hat{\mathbf e}\cdot\iint_D\hat{\mathbf u}\,d^2u$ | $\frac{4\rho^3}{3d}[(1+k^2)E-(1-k^2)K]$ | $\frac{4d^2}{3}[(1+k^2)E-(1-k^2)K]$ |

$I_0/\pi\rho^2$ is exactly the Gould/Yoo high-magnification term.

$\mathbf M$ needs no quadrature. By 2D Gauss's law,

$$
\mathbf M = \pi\rho^2\boldsymbol\zeta_c + \frac{\pi\min(d,\rho)^2}{d^2}\,\boldsymbol\zeta_c .
$$

### 2.6 Complete elliptic integrals

For modulus $0\le k<1$ ([DLMF §19.2, 19.8](#ref-dlmf198)):

$$
K(k) = \int_0^{\pi/2}\frac{d\psi}{\sqrt{1-k^2\sin^2\psi}},\qquad E(k) = \int_0^{\pi/2}\sqrt{1-k^2\sin^2\psi}\,d\psi .
$$

Both equal $\pi/2$ at $k = 0$. As $k\to1$, $E\to1$ while $K$ diverges logarithmically. That divergence is real physics: a uniform source has a logarithmically infinite light-curve slope when the lens crosses its limb. SciPy's `ellipk(m)` and `ellipe(m)` take the parameter $m=k^2$, not the modulus.

The kernel computes $K$ and $E$ with a fixed 10-step arithmetic–geometric mean:

$$
a_{n+1}=\tfrac{a_n+b_n}{2},\quad b_{n+1}=\sqrt{a_nb_n},\quad c_{n+1}=\tfrac{a_n-b_n}{2},\qquad
a_0=1,\ b_0=\sqrt{1-k^2},\ c_0=k,
$$

$$
K = \frac{\pi}{2a_\infty},\qquad E = K\Big[1-\sum_{n\ge0}2^{n-1}c_n^2\Big].
$$

It matches SciPy to $2\times10^{-15}$ for all $k\le 1-10^{-12}$, has static shapes, and is exactly differentiable.

### 2.7 Algorithm

1. Fixed nodes $\varphi_j = 2\pi(j+\frac12)/n$, with $n = 32$ by default.
2. At each node: $z_j$, $r_j$, $S_j$, $\theta'_j$, $\tilde G_j$, $\tilde H_j$.
3. Decide inside or outside. Run one AGM per epoch and disk. Form $I_0$, $J$ and $\mathbf M$.
4. Sum the remainders and add the closed-form parts:
   $\pi\rho^2\mathcal A = I_0 + \frac{2\pi}{n}\sum_j\tilde G_j\theta'_j$ and
   $\mathbf N = \tfrac32 (J/d)\,\boldsymbol\zeta_c + \frac{2\pi}{n}\sum_j\tilde H_j\frac{z_j}{r_j}\theta'_j$.
5. Compute the totals $\mathcal A$, $\mathbf X$, and the per-image values of §2.3 (branch split).

**Guards.**
- Clamp $k\le 1-10^{-12}$, so values and gradients stay finite at $d=\rho$.
- Use a series for $J/d$ when $k<10^{-3}$: $[(1+k^2)E-(1-k^2)K]/k^2 \approx \tfrac{3\pi}{4}(1-k^2/8)$.
- Use a double-`where` for $d$ at the exact centre.
- Floor $\lvert z_j\rvert^2$ at $10^{-30}$.
- When $\mathcal A - 1 < 10^{-8}$, $\mathbf X_-$ falls back to the point-source $\mathbf x_-$.

**Gradients.** Every step is fixed, smooth arithmetic at fixed nodes, so JAX autodiff is exact and no `stop_gradient` is needed. The same design underlies analytic transit light curves and their derivatives ([Agol, Luger & Foreman-Mackey 2020](#ref-agol20)).

**Limb darkening.** A linear-law disk is $(1-\Gamma)$ times the full disk plus $\tfrac32\Gamma\int_0^1(\text{disk of radius }\rho\sqrt{1-s^2})\,ds$. The integral over $s$ uses the existing graded Gauss–Legendre nodes in `_ld_radius_nodes`: 17 disks for $n_{\rm ld}=8$. $\pi\rho_j^2\mathcal A^{(j)}$, $\mathbf N^{(j)}$ and $\mathbf M^{(j)}$ are summed with these weights before any ratio is formed. [Wang (2026)](#ref-wang26) reports that integrating by parts needs as few as two disks; this is evaluated in Phase 6.

### 2.8 Relation to earlier work

- **Closed forms for the totals** exist: [Witt & Mao (1994)](#ref-wm94) for the magnification and [Mao & Witt (1998)](#ref-mw98) for the centroid. They use $K$, $E$ and $\Pi$, and need a separate formula at $u=\rho$. VBMicrolensing tabulates both.
- **Not found in the literature** (targeted search, so absence is not proof):
  - the source-centred limb parameterisation of the Lee et al. integral;
  - exact subtraction of the Gould/Yoo term with a smooth numerical remainder;
  - per-image finite-source centroids, including the ring case, via the closed-form $\mathbf M$.

  [Mao & Witt (1998)](#ref-mw98) and [Rattenbury & Mao (2006)](#ref-rm06) write the $\pm$ terms separately but report only their sum. [Cassan (2023)](#ref-cassan23) gives per-image visibilities.
- **The Witt & Mao closed forms will be implemented as a test oracle.** $\Pi$ via [DLMF 19.8.7](#ref-dlmf198) or Carlson's $R_J$ ([Carlson 1995](#ref-carlson95)).

---

## 3. Per-image convention: branch, hole or merged

When the lens is outside the source there are two separate crescent images, and every convention agrees. When the lens is inside the source, the images join into one ring, and "per image" has to be defined. Three choices were considered.

- **Branch split.** $\mathcal A_\pm = (\mathcal A\pm1)/2$: the light outside (+) and inside (−) the Einstein ring. Equivalently, the light of positive and negative parity.
- **Hole split** (contour split; what `model.py` and `model_jax` report today). One value per image contour. The "+" contour is the ring's outer edge and includes the dark hole; the "−" contour is minus the hole. The difference is the unit Einstein disk, of area $\pi$ and zero first moment:
  $\mathcal A^{\rm hole}_\pm = \mathcal A_\pm \pm 1/\rho^2$, with the same moments $\mathbf N_\pm$.
- **Merged regions.** One value per connected image. The ring is a single image with the total $\mathcal A$ and $\mathbf X$; the second slot is NaN.

Values for an example with $\rho = 0.222$, $u_0\approx0.5\rho$, at $t_0$ (total 8.496):

| | Branch | Hole (today) | Merged |
|---|---|---|---|
| $\mathcal A_+,\ \mathcal A_-$ | 4.748, 3.748 | 25.108, −16.612 | 8.496, — |

### 3.1 Pros and cons

| | Branch split | Hole split (today) | Merged regions |
|---|---|---|---|
| Values are light | Yes: both positive, both real light fractions | No: "+" includes the dark hole, "−" is minus the hole | Yes |
| Continuous when the lens crosses the limb | Yes, as smooth as the total | No: each value jumps by $\pm1/\rho^2$ at $d=\rho$. That is ±20 at $\rho = 0.222$, and **±$10^6$ at $\rho=10^{-3}$** against a total of about 2000 | The image count drops from 2 to 1 and the "+" slot jumps by $\mathcal A_-$, which is what physically happens |
| Per-image positions meaningful | Yes, light-weighted | No: $\mathbf X^{\rm hole}_- = \mathbf N_-/(\pi\rho^2\mathcal A^{\rm hole}_-)$ with a negative denominator. Both positions collapse toward the lens (Fig. 4) | Yes |
| FSBL cost | Higher: each image is split along the critical curve (§5.10) | Free: each linked contour is a unit | Cheap: point-in-polygon on the host |
| FSBL as $q\to0$ matches FSPL | Yes, if FSBL uses the parity split | Yes, if both use it | Yes, if both use it |
| Matches the outlines | The split runs along the critical curve, not along an outline | Yes | Yes |
| Parity with today's outputs | Changes lens-inside epochs in `model.py` and `model_jax` | Unchanged | Changes both |
| Fitting resolved data | Smooth, so usable with gradients | Discontinuous | The image count changes, which is awkward |

**When to merge** (merged option, for reference).
- **FSPL:** exactly when $d<\rho$, i.e. the source covers the lens, which is the point-lens caustic.
- **FSBL:** topologically. Images joined across a fold are already one linked contour. A contour with negative parity-signed area is a hole, and is attached to the smallest enclosing positive contour.

### 3.2 Decision: branch split

**Decided 2026-11-25:** BAGLE reports the **branch (parity) split** for resolved FSPL and FSBL outputs, in both `model.py` and `model_jax`.

Reasons:
- the values are physical light fractions;
- they are continuous through limb crossings;
- they are usable in fits to resolved data;
- they have the right limits: point source as $\rho\to0$, and FSPL as $q\to0$.

Consequences:
- **Resolved values change at lens-inside epochs**, in both modules. `model.py` and `model_jax` change together, so they stay in parity.
- **The FSPL minus image is never negative any more**, so the NaN rule in `docs/resolved_layouts.rst` for "non-positive flux" no longer triggers for FSPL. The text needs updating.
- **FSBL needs the critical-curve cut** described in §5.10.
- **Outlines** (`get_resolved_astrometry_outline`) still show the image boundaries, i.e. the images of the limb, labelled by parity.

---

## 4. FSPL: measured accuracy and speed

**Setup.**
- **Tracks.** 1000 epochs at each of $\rho = 10^{-3}, 10^{-2}, 10^{-1}$, with $u_0 = 0.3\rho$ and $\lvert\tau\rvert\le5\rho$, so every track crosses the limb twice.
- **Reference.** Independent of every method tested: Lee et al. 1D integrals by adaptive Gauss–Kronrod quadrature, relative tolerance $10^{-13}$.
- **Gradients.** Per-epoch derivatives with respect to $(x, y, \rho)$. The reference gradient is a central difference of the reference with step $10^{-5}\rho$. Epochs within $10^{-3}\rho$ of the limb are excluded, because the slope is logarithmically singular there.
- **Error metric.** Errors are median / max. Gradient error is $\lVert\nabla-\nabla_{\rm ref}\rVert/\lVert\nabla_{\rm ref}\rVert$ per epoch.
- **Timing.** Per epoch on the $\rho=10^{-2}$ track, on one CPU core.

| Uniform FSPL | $\lvert\Delta\mathcal A\rvert/\mathcal A$ | $\lvert\Delta\mathbf X\rvert$ ($\theta_E$) | Grad. error $\mathcal A$ | Grad. error $\mathbf X$ | Value ($\mu$s) | Value + grad., phot. ($\mu$s) | Value + grad., astrom. ($\mu$s) |
|---|---|---|---|---|---|---|---|
| BAGLE host today (adaptive contour, tol $10^{-4}$) | 1e-8 / 4e-7 | 5e-8 / 5e-4 | 3e-7 / 8e-3 (FD) | 1e-5 / 1e2 (FD) | 254 | 1781 (FD) | 1781 (FD) |
| BAGLE JAX today ($n = 50$) | 3e-6 / 5e-5 | 2e-4 / 0.5 | 4e-6 / 4e-3 | 2e-2 / 1e5 | 2.5 | 2.1 | 2.5 |
| **Proposed JAX ($n = 32$)** | **1e-15 / 3e-8** | **9e-15 / 4e-9** | **7e-11 / 1e-6** | **5e-8 / 1e-5** | **1.0** | **0.8** | **1.5** |
| VBMicrolensing `ESPLMag2` (tables) | 3e-6 / 1e-3 | 2e-7 / 1e-4 | 1e-3 / 0.2 (FD) | 1e-3 / 0.2 (FD) | 1.4 | 9.8 (FD) | 9.8 (FD) |

Notes on the table:
- **FD rows.** Neither the host path nor VBMicrolensing provides derivatives, so those gradients are central differences with step $10^{-3}\rho$. Their gradient time is 7× the value time, i.e. 6 extra evaluations for 3 parameters. For $P$ parameters this is $(1+2P)\times$, while JAX reverse mode costs about the same for any $P$.
- **VBMicrolensing timings** include one Python call per epoch. Its accuracy matches its tables' stated goal of $10^{-3}$ ([Bozza et al. 2018](#ref-bozza18)).
- **Earlier comparison** against BAGLE's adaptive integrator at tolerance $10^{-7}$, over 361 separations: the proposed kernel gives $\le3\times10^{-8}$ in $\mathcal A$ for $\rho\le0.1$, and $2\times10^{-6}$ at $\rho=1$ ($2\times10^{-7}$ with $n=64$). For the centroid it gives $\le4\times10^{-9}\,\theta_E$ at $\rho = 10^{-2}$–$10^{-1}$.

The figures below use one track ($\rho = 0.01$, $u_0 = 0.3\rho$) and show the quantity on top with its error below. Dotted guides mark the limb crossings. The resolved figures use today's **hole** split, so all methods are compared like for like.

![FSPL unresolved photometry](finite_source_kernels/f1_fspl_phot.png)

**Figure 1.** Unresolved photometry. Errors: proposed $10^{-16}$–$3\times10^{-10}$; host today $10^{-8}$–$3\times10^{-7}$; JAX today $2\times10^{-6}$–$5\times10^{-5}$.

![FSPL unresolved astrometry](finite_source_kernels/f2_fspl_astrom.png)

**Figure 2.** Unresolved astrometry, the centroid track relative to the lens. Near the limb crossings, today's JAX centroid swings about $10^{-2}\,\theta_E$ off the reference. That is more than the centroid's own offset from the lens.

![FSPL resolved photometry](finite_source_kernels/f3_fspl_resolved_phot.png)

**Figure 3.** Resolved photometry, hole split. The ±$10^4 = \pm1/\rho^2$ jump while the lens is inside the source is the convention, not an error, and is one reason for §3.2.

![FSPL resolved astrometry](finite_source_kernels/f4_fspl_resolved_astrom.png)

**Figure 4.** Resolved astrometry, hole split. Inside the source, both image positions collapse toward the lens. Today's JAX per-image positions are off by up to about $1\,\theta_E$ at the limb crossings.

---

## 5. FSBL: design

### 5.1 What the kernel does today

- **Lens equation.** With lens positions $z_{1,2}$ and mass fractions $m_1+m_2=1$:

  $$\zeta = z - \sum_k \frac{m_k}{\bar z - \bar z_k},\qquad J = 1 - \Big\lvert\sum_k \frac{m_k}{(z-z_k)^2}\Big\rvert^2 .$$

  Each source point has 3 or 5 images, the roots of a quintic ([Skowron & Gould 2012](#ref-sg12)).
- **Contour integration.** The kernel samples the limb, solves the quintic at each sample, and links images into closed contours. Gaps where an image pair appears or disappears are closed with chords ([Gould & Gaucherel 1997](#ref-gg97)). Green's theorem then gives

  $$\pi\rho^2\mathcal A = \sum_k p_k\frac{1}{2i}\oint_{C_k}\bar z\,dz,\qquad \mathbf N = \sum_k p_k \frac{1}{2i}\oint_{C_k}\lvert z\rvert^2dz,$$

  using trapezoid plus parabolic terms ([Dominik 1998](#ref-dom98); [Bozza 2010](#ref-bozza10); [Bozza et al. 2021](#ref-bozza21)).
- **Fixed budget.** 64 initial samples plus 16 passes of 8 refinements, i.e. 192 samples.
- **Roots.** Solved under `stop_gradient`, followed by one differentiable Newton step.
- **Limb darkening.** 25 disks.

### 5.2 Why the FSPL construction does not transfer

- **No radial symmetry.** The binary magnification has no centre of symmetry, so there is no ray antiderivative.
- **The singularities are curves.** The magnification diverges along caustics ([Schneider & Weiss 1987](#ref-sw87); [Gaudi & Petters 2002](#ref-gp02)), whose shape depends on $s$ and $q$.
- **So the image-plane contour stays.** What carries over from FSPL:
  - totals first;
  - static shapes;
  - no gradient through node placement;
  - analytic handling of singular pieces;
  - the exact FSPL kernel as a test reference.

### 5.3 Small-$q$ roots (Phase 2)

- **Coefficients.** Use the cancellation-free coefficients of [Wang, Wang & Dong (2025, §2.2, Eq. 6)](#ref-twinkle), with the origin on the low-mass lens. microlux uses the same form, and VBMicrolensing also puts the smaller mass at the origin. They are robust to $q\ge10^{-9}$.
- **Detect bad root sets.** Flag a sample when:
  - two roots coincide;
  - Vieta's sum or product relation fails;
  - the parities of the accepted images do not sum to −1;
  - or Twinkle's residual-sum ghost detector fires.
- **Repair.** Re-solve flagged samples from a cold start (companion matrix, or Aberth from fixed starting points). The warm start from neighbouring samples is the likely cause of the duplicate root.
- **Shared code.** `quintic_coefficients` is shared with the PSBL point-source path, so both switch together, with PSBL parity tests.

### 5.4 Tiers with static shapes (Phase 4)

**Tier 1: hexadecapole, every epoch** ([Gould 2008](#ref-gould08); [Pejcha & Heyrovský 2009](#ref-ph09)). Let $A_{\rho,+}$, $A_{\rho,\times}$ and $A_{\rho/2,+}$ be the 4-point ring averages minus $A_0$. Then

$$
A_2\rho^2 = \frac{16A_{\rho/2,+}-A_{\rho,+}}{3},\quad A_4\rho^4 = \frac{A_{\rho,+}+A_{\rho,\times}}{2}-A_2\rho^2,
$$

$$
\mathcal A\approx A_0 + \frac{A_2\rho^2}{2}\Big(1-\frac\Gamma5\Big) + \frac{A_4\rho^4}{3}\Big(1-\frac{11\Gamma}{35}\Big).
$$

The same stencil applied to $\mathbf F=\sum_kA_k\mathbf x_k$ gives the centroid. That is 13 solves per epoch; limb darkening costs nothing extra, and the result is exactly differentiable.

**Tier 2: contour integration on the top $K$ epochs.**
- **Selection.** VBMicrolensing-style quadrupole/cusp, ghost and planetary tests ([Bozza et al. 2018](#ref-bozza18)), plus a stricter **centroid** test, all under `stop_gradient`. `lax.top_k` picks the epochs; the results are gathered and scattered back.
- **K.** Static. The default is estimated on the host from the starting parameters.
- **Overflow.** An overflow count is returned. microJAX silently keeps the hexadecapole value instead.
- **Smooth hand-off.** Optional, if HMC notices the step between tiers.

**Measured hexadecapole error.**

Point lens:

| $u/\rho$ | 1.5 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| $\lvert\Delta\mathcal A\rvert/\mathcal A$ | 2e-3 | 3e-4 | 2e-5 | 8e-7 | 1e-8 |
| $\lvert\Delta\mathbf X\rvert/\rho$ | 6e-3 | 1e-3 | 1e-4 | 8e-6 | 3e-7 |

Planetary case, $q=10^{-3}$, $s=0.5$, $\rho=0.005$, near the primary. "CV" is the exact FSPL of the primary used as a control variate.

| $u/\rho$ | 1.5 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| plain $\lvert\Delta\mathcal A\rvert/\mathcal A$ | 4e-3 | 4e-4 | 1e-5 | 5e-8 | 2e-9 |
| CV $\lvert\Delta\mathcal A\rvert/\mathcal A$ | 5e-5 | 2e-5 | 8e-7 | 2e-8 | 8e-11 |
| plain or CV $\lvert\Delta\mathbf X\rvert/\rho$ | 0.7 | 5e-2 | 1e-3 | 1–2e-5 | 1–2e-7 |

What the tables show:
- **Magnification:** good to $10^{-5}$ from about $3\rho$ away from the caustic. The control variate gains 10–80× near the primary.
- **Centroid:** much more fragile, and the control variate does not help. Hence a separate centroid test.

### 5.5 Gradients at caustic crossings (Phase 3)

Evidence from microlux ([Ren & Zhu 2025](#ref-microlux)):
- **Frozen final mesh.** Compute the adaptive mesh under `stop_gradient`, then recompute the area on the final limb angles with analytic image derivatives, inside a `custom_jvp`. This supports reverse mode and second derivatives. BAGLE effectively freezes its mesh already.
- **Refine the mesh for the derivative too.** Add $E^d=\tfrac1{240}\lvert(x'\wedge x''')_i-(x'\wedge x''')_{i+1}\rvert\Delta\theta^3$ at crossings. Without it, $\partial A/\partial q$ spikes at caustic crossings (their Fig. 5). BAGLE's 192 samples are placed by the value's error only.
- **No hard switches.** BAGLE drops the parabolic correction when $\lvert J\rvert$ is below `_J_PARABOLIC`. VBMicrolensing dev v5.7.1 adds a similar clamp. Such switches are invisible to autodiff and move with the parameters.

**Cross-check.** For the source parameters there is an exact limb identity (Reynolds transport; [Flanders 1973](#ref-flanders73)). It has been verified on FSPL to $10^{-10}$:

$$
\frac{\partial(\pi\rho^2\mathcal A)}{\partial\zeta_{c,x}} + i\frac{\partial(\pi\rho^2\mathcal A)}{\partial\zeta_{c,y}} = \rho\oint A(z(\varphi))e^{i\varphi}d\varphi,\qquad
\frac{\partial(\pi\rho^2\mathcal A)}{\partial\rho} = \rho\oint A(z(\varphi))\,d\varphi .
$$

Differentiable rendering uses the same edge terms ([Li et al. 2018](#ref-li18); [Loubet et al. 2019](#ref-loubet19)).

### 5.6 Limb darkening

- **Tier 1:** free, via the factors in §5.4.
- **Tier 2:** the nested disks, but only for the $K$ epochs.
- **Phase 6:** evaluate [Wang (2026)](#ref-wang26) integration by parts.

### 5.10 Resolved FSBL outputs with the branch (parity) split (Phase 5)

These outputs are host-only, built with NumPy `bagle.kernels.fsbl`, and are not used for fitting.

1. **Contour labels.** The host integrator already links each image at sample $i$ to one at $i+1$, and closes creation and annihilation gaps with chords. A union–find over these links gives the closed image contours. Walking the links gives ordered vertices for the outlines.
2. **Parity tracks.** Each contour is a sequence of positive- and negative-parity tracks. They meet at junction points, which are the images of the points where the limb crosses a caustic; those images lie on the critical curve.
3. **Cut along the critical curve.** The branch (parity) region of each sign is bounded by its tracks plus the arc of the critical curve between its junction points.
   - **Region area and moment:** Green's integral over the tracks plus the integral along that arc. The arc terms enter the + and − regions with opposite signs, so the totals are unchanged.
   - **Junction points:** found by bisection in $\varphi$ between the samples where the image count changes.
   - **Critical curve:** taken from the same sampling as `caustic_samples`.
   - **Ring-like images** surround a whole critical-curve loop. There the + region is the outer contour minus the loop, and the − region is the loop minus the hole. This generalises FSPL, where the loop is the unit circle and its area is $\pi$.
4. **Outputs** (`FSBL` classes in `model_jax.py`):

| Method | Today | New |
|---|---|---|
| `get_resolved_amplification(t)` | total only, `[N, 1, 1]` | per parity region, `[N, 1, 5]`, NaN-padded, sorted by decreasing magnification |
| `get_resolved_astrometry(t)` | combined centroid, `[N, 1, 1, 2]` | per region, `[N, 1, 5, 2]`, same order; Einstein radii (`FSBL_Phot`) or arcsec (`FSBL_PhotAstrom`) |
| `get_resolved_astrometry_outline(t)`, `get_resolved_shift_outline`, `_image_outline` | unordered roots, `[N, N_pts, 5, 2]` | ordered closed polylines per contour, `[N, 5, N_pts_max, 2]`, plus a parity label per vertex; `ordered=False` keeps today's output |
| `get_all_arrays`, `get_amplification`, `get_astrometry`, `get_centroid_shift` | totals | unchanged |
| `FSBL_PhotAstrom.animate` | one combined image | per-image shape |

5. **Limb darkening.** Each nested disk gets its own regions. Inner-disk regions are matched to outer-disk regions of the same parity by containment (point-in-polygon), and the weighted sums give per-image values.
6. **Checks.**
   - Sum rules: per-image totals reproduce $\mathcal A$ and $\mathbf X$.
   - As $\rho\to0$, values match PSBL's per-image $1/\lvert J_k\rvert$ and positions.
   - As $q\to0$, values match the FSPL branch values.
   - Behaviour across a caustic crossing is continuous.

---

## 6. FSBL: measured accuracy and speed today

**Setup.**
- **Tracks.** Three tracks of 400 epochs, all with $\rho=0.01$:
  - central caustic, $q=1$, $s=1$;
  - central caustic, $q=10^{-3}$, $s=1$;
  - planetary caustic, $q=10^{-3}$, $s=1.5$.
- **Reference.** VBMicrolensing with Tol $10^{-8}$ and RelTol $10^{-9}$.
- **Gradients.** With respect to the source shift $(x,y)$, $\rho$ and $\ln q$.
- **Errors.** Median / 95th percentile / max.

| Uniform FSBL | $\lvert\Delta\mathcal A\rvert/\mathcal A$ | $\lvert\Delta\mathbf X\rvert$ ($\theta_E$) | Grad. error $\mathcal A$ | Grad. error $\mathbf X$ | Value ($\mu$s) | Value + grad., phot. ($\mu$s) | Value + grad., astrom. ($\mu$s) |
|---|---|---|---|---|---|---|---|
| BAGLE host today (adaptive, tol $10^{-4}$) | 8e-8 / 2e-6 / 8e-5 | 1e-8 / 7e-7 / 8e-5 | 1e-4 / 7e-2 / 1e2 (FD) | 5e-5 / 7e-2 / 7e1 (FD) | 68 400 | 616 000 (FD) | 616 000 (FD) |
| BAGLE JAX today (192 samples) | 5e-8 / 3e-5 / **3e1** | 1e-8 / 1e-5 / **2e1** | 3e-7 / 2e-1 / 4e3 | 4e-7 / 5e-1 / 4e4 | 417 | 470 | 459 |
| Proposed (§5), *not built: targets and estimates* | ≤ 1e-5 | ≤ 1e-6 | ≤ 1e-4 | ≤ 1e-4 | ~50 | ~100–150 | ~100–150 |
| VBMicrolensing `BinaryMag2`, default (Tol $10^{-2}$) | 3e-5 / 2e-4 / 1e-3 | 1e-4 / 4e-4 / 2e-3 | 6e-4 / 8e-2 / 1e2 (FD) | 4e-3 / 2e-1 / 7e1 (FD) | 29 | 263 (FD) | 263 (FD) |
| VBMicrolensing `BinaryMag2`, Tol $10^{-5}$ | 7e-8 / 4e-7 / 2e-6 | 3e-7 / 6e-7 / 2e-6 | 5e-7 / 4e-4 / 2e-3 (FD) | 2e-6 / 3e-3 / 3e-2 (FD) | 158 | 1425 (FD) | 1425 (FD) |

Notes on the table:
- **JAX today.** The 30× and 20 $\theta_E$ maxima are the small-$q$ root bug, on the two $q=10^{-3}$ tracks.
- **Gradient maxima of order $10^2$** in the FD rows come from steps that straddle a caustic crossing, where finite differences are unreliable. The median and 95th percentile are the meaningful columns. The VBMicrolensing rows share an algorithm with the reference, which flatters them.
- **Timing.** FD costs value + 8 evaluations for 4 parameters. The host time is dominated by Python loops.

![FSBL today](finite_source_kernels/f5_fsbl_today.png)

**Figure 5.** FSBL today: the $q=10^{-3}$, $s=1$ central-caustic track against VBMicrolensing. Inside the caustic, the JAX errors reach $10^{-2}$ in $\mathcal A$ and $10^{-3}\,\theta_E$ in $\mathbf X$. The proposed FSBL is not built yet, so it is not shown.

---

## 7. How other codes do it

Source was read at these commits; nothing was run:
- VBMicrolensing `dev` at `3c678dc` (v5.7.1)
- microlux at `abda3cc`
- microJAX at `9f97d03` (v0.1.1)
- Twinkle at `6cdc660`

### 7.1 FSPL

| Method | Approach | Accuracy | Centroid | Per image | Gradients |
|---|---|---|---|---|---|
| BAGLE, proposed | Limb integral with exact elliptic subtraction, 32 nodes | ≤ 3e-8 measured | yes | branch split | exact AD |
| BAGLE today | Image contour with clustered nodes | ~1e-4; centroid up to $7\,\theta_E$ | yes | hole split | AD; centroid wrong |
| VBMicrolensing | Bilinear tables from Witt & Mao (mag) and Mao & Witt (centroid along $u$); quadrupole far away | goal 1e-3; 1.8e-3 measured | yes | no | no |
| microJAX | FFT method ([Sugiyama 2022](#ref-sug22)) in the repo, not wired into the binary path | < 0.3% | no | no | AD |
| microlux, Twinkle | no single-lens path | — | — | — | — |
| pyLIMA ([Bachelet et al. 2017](#ref-bach17)) | Yoo-style elliptic table | table-limited | — | — | — |
| Lee et al. 2009/2010 | Lens-centred 1D integral, Simpson $n=10$ | ≲ 0.5% near the limb | total | pointwise only | analytic in $\rho$, $u$ |
| Witt & Mao 1994; Mao & Witt 1998 | Closed form in $K$, $E$, $\Pi$ | exact | total | ± terms summed | — |

### 7.2 FSBL

| | BAGLE today | BAGLE proposed | VBMicrolensing | microlux | microJAX | Twinkle |
|---|---|---|---|---|---|---|
| Paper | — | — | [Bozza 2010](#ref-bozza10), [2018](#ref-bozza18), [2021](#ref-bozza21), [2025](#ref-bozza25) | [Ren & Zhu 2025](#ref-microlux) | [Miyazaki & Kawahara 2025](#ref-microjax) | [Wang, Wang & Dong 2025](#ref-twinkle) |
| Method | contour | hexadecapole + top-$K$ contour | contour | contour | image-centred ray shooting | contour (CUDA) |
| Roots | companion + Aberth warm start | stable coefficients + checks + cold re-solve | Skowron & Gould | Aberth, `custom_root` | Aberth, implicit-diff JVP | Skowron & Gould, Vieta check |
| Small $q$ | broken at $q \le 10^{-3}$ | target $q\ge10^{-9}$ | < 1/1000 failures to $10^{-9}$ | tested to $10^{-6}$ | not addressed | reliable to $q\ge10^{-9}$ |
| Adaptivity | fixed 192 | same, plus $E^d$ | priority queue, ≤ $10^4$ | layered buffers 30→480 | none (fixed grids) | 32 points per iteration, ≤ 4096 |
| Point-source / finite-source switch | none | tests + top-$K$ + overflow count | quadrupole, ghost, planetary | same; `lax.map` + `cond` | hexadecapole + budget (silent overflow) | quadrupole, ghost, planetary |
| Limb darkening | 25 disks | free in tier 1 | adaptive annuli ≤ 100 | 10 fixed annuli (static coefficient) | edge correction (static coefficient) | adaptive Simpson ≤ 512 |
| Centroid | total | total + own test | total (not error-controlled) | no | no | total (not error-controlled) |
| Per image / outlines | no / unordered | branch split / ordered | no / `ImageContours` | no / raw | no | no / raw |
| Gradients | AD, wrong at crossings | frozen-mesh JVP + $E^d$ | none | frozen-mesh `custom_jvp`, reverse + 2nd order | forward mode only, sigmoid surrogates | none |
| Speed (stated or measured) | 417 µs/epoch | ~50 µs/epoch (est.) | 29 µs (default) | 1.5–5× slower than VBBinaryLensing | A100 0.25 ms; M2 CPU 31 ms | ~100× one VBBinaryLensing core (GPU) |

### 7.3 Adopt and avoid

- **Adopt:**
  - from **Twinkle:** cancellation-free coefficients, Vieta and residual-sum checks, cold starts, and a cap at the point-lens maximum magnification;
  - from **microlux:** the frozen-mesh `custom_jvp`, the $E^d$ estimator, and layered buffers;
  - from **microJAX:** the fixed contour budget selected by the switch test, with an overflow count added;
  - from **VBMicrolensing:** the point-source tests, the parity-sum check, ordered image contours, and adaptive limb darkening as the reference;
  - from **Wang 2026:** limb darkening by integration by parts.
- **Avoid:**
  - hard switches inside differentiated code;
  - surrogate gradients that change the forward value;
  - silent budget overflow;
  - static limb-darkening coefficients, which have no gradient and force recompiles.

---

## 8. Implementation plan

**General rules:**
- One phase per PR, onto `jax_pymc`.
- Every new or modified function follows the repository Python style.
- Run tests in the `py314` environment with `PYTHONPATH=src`.
- Each phase ends with `pytest tests/` passing and its acceptance criteria met.

**Dependencies:**
- Phase 1 stands alone.
- Phase 2 comes before Phases 3, 4 and 5.
- Phases 3 and 4 can run in parallel.
- Phase 5 is host-only and needs only Phase 2.
- Phase 7 comes after Phases 1–5.

### Phase 1 — FSPL kernel and branch split (size: M)

**Kernel (JAX)**, in `bagle/kernels/fspl_jax.py`:
- [x] New `_ellip_ke_agm(k, n_iter=10)` and `_disk_area_moments(zeta_c, rho, n_nodes)`. The latter returns $\pi\rho^2\mathcal A$, $\mathbf N$ and $\mathbf M$ with the §2.7 guards. Start from the prototype in §2.7. *(implemented as `_ellip_ke_agm`, returning $K$, $E$ and $D$, and `_disk_moments`)*
- [x] Rewrite `_disk_images_amps` on top of it, with branch-split per-image values. Keep the shapes `(N, 2, 2)` and `(N, 2)`: index 0 is the + image, index 1 the − image, and the − amplitude is now ≥ 0. Add the $\mathbf X_-$ fallback for $\mathcal A-1<10^{-8}$.
- [x] Keep the signatures of `fspl_images_amps`, `fspl_magnification_centroid`, `fspl_magnification` and `static_n_outline`. `n_outline` becomes the number of limb nodes (default 32; 64 when $\rho>0.3$). Add a totals-only fast path to `fspl_magnification_centroid`. *(`static_n_outline` now wraps `limb_node_count`; models keep `n_outline` = 50)*
- [x] Remove `_clustered_limb_angles`, `_contour_area_moments` and `_image_derivative_wedge`, plus `_point_lens_images` if it becomes unused.

**Kernel (NumPy twin)**, in `bagle/kernels/fspl.py`:
- [x] New `green_limb_images_amps(zeta_c, rho, n_nodes=32)`, with the same AGM, nodes and branch split, so host and traced paths agree to rounding.
- [x] Keep `adaptive_limb_images_amps` as a test reference.
- [~] New test-only `witt_mao_magnification_centroid`, using SciPy `elliprf`/`elliprj` for $\Pi$. *(replaced by the independent Lee et al. quadrature reference)*

**Models:**
- [x] `bagle/model.py`: `FSPL.get_all_arrays_CI`, `FSPL.amg_numpy`, `FSPL_Limb`, `BFSPL` and `BFSPL_Limb` call `green_limb_images_amps`, through `ld_images_amps` for limb darkening.
- [x] `bagle/model_jax.py`: the same switch in `FSPL.get_all_arrays_CI`, `FSPL._get_all_arrays_real`, `FSPL_Limb` and `BFSPL`. The traced paths (`fspl_log_likely_*`, `bagle/kernels/bfs.py`) pick up the new kernel automatically.
- [x] Resolved outputs in both modules (`get_resolved_amplification`, `get_resolved_astrometry`) now return branch values. Outlines (`get_resolved_astrometry_outline`, `get_u_outline`, `get_resolved_shift_outline`) are unchanged.

**Documentation:**
- [x] `docs/resolved_layouts.rst`: the FSPL minus image is never negative any more. Rewrite the NaN note and state the branch convention.
- [x] `docs/FSPL*.rst`: describe the method and cite this note. *(done in Phase 8: `docs/FSPL.rst`)*
- [x] `docs/changelog.rst`: new entry.

**Tests:**
- [x] `tests/test_fspl_kernel.py`:
  - closed forms ($I_0$, $J$, $\mathbf M$) against brute force;
  - the AGM against SciPy;
  - the Lee-quadrature reference over $\rho\in[10^{-4},1]$ and $d/\rho\in[0,5]$, including the limb and the exact centre;
  - the Witt & Mao oracle;
  - gradients against finite differences;
  - per-image sum rules: $\mathcal A_++\mathcal A_-=\mathcal A$, $\mathcal A_+-\mathcal A_-=1$ and $\sum\mathcal A_\pm\mathbf X_\pm=\mathcal A\mathbf X$.
- [x] `tests/test_swap_parity.py`: FSPL NumPy-vs-JAX at $10^{-5}$. *(covered by the existing FSPL parity cases)*
- [x] Update expected per-image values at lens-inside epochs in:
  - `tests/test_model.py`
  - `tests/test_model_jax.py`
  - `tests/test_model_vs_vbm.py`
  - `tests/test_resolved_layouts.py`
  - `tests/test_model_old_vs_jax.py`
  - `tests/model_old_vs_jax_fixtures.py`
  - `tests/test_jax_direct_forward.py`

  Find them with `grep -rn "get_resolved_amplification\|get_resolved_astrometry" tests`.
- [x] ~~Port the Phase 0 scripts into `docs/dev/finite_source_kernels/scripts/` as maintained benchmarks: `bench_table.py`, `make_figs.py`, and the hexadecapole and control-variate checks.~~ *(Superseded, 2026-12-10. The Phase 0 scripts compared the old kernels with the prototype, and both are gone. The current kernels are covered by `scripts/compare_external.py` (Phase 7) and by `tests/test_fspl_kernel.py` and `tests/test_fsbl_tiers.py`. The tables in §4, §5.4 and §6 and figures 1–5 stand as the Phase 0 record.)*

**Acceptance:**
- **Accuracy**, $n=32$, against the quadrature reference:
  - $\lvert\Delta\mathcal A\rvert/\mathcal A\le10^{-7}$ and $\lvert\Delta\mathbf X\rvert\le10^{-8}\theta_E$ for $10^{-4}\le\rho\le0.1$;
  - $\le10^{-6}$ for $\rho\le1$ with automatic $n$.
- **Gradients:** relative error $\le10^{-5}$ away from the limb, and finite everywhere, including $d=0$ and $d=\rho$.
- **Parity:** `model.py` vs `model_jax` FSPL agree to $10^{-10}$.
- **Limb darkening:** $\le10^{-6}$ against a high-$n$ reference, and within $10^{-3}$ of VBMicrolensing `ESPLMagDark`.
- **Speed:** value $\le2\,\mu$s per epoch, and value + gradient $\le2\times$ the value (CPU, 1000 epochs).

### Phase 2 — FSBL root robustness (size: M)

- [x] `bagle/kernels/jax_physics.py`: new `quintic_coefficients_stable`, with cancellation-free coefficients and the origin on the low-mass lens. Switch the PSBL point-source solver and `bagle/kernels/fsbl_jax.py` together. *(implemented as `stable_frame` + `stable_quintic_coeffs`, Twinkle Eq. 6; origin in a stable frame rather than on the low-mass lens)*
- [x] `bagle/kernels/fsbl_jax.py`, in `_binary_images`, `_aberth_roots` and `_limb_samples`: duplicate, Vieta, parity-sum and residual-sum checks, then a cold re-solve of flagged samples via `where` or a fixed top-$K$ of flagged samples. *(implemented as polynomial Newton polish plus a ranked Newton-step classifier that always keeps 3 or 5 images; no cold re-solve needed)*
- [x] `bagle/kernels/psbl.py`, in `binary_images`: the same coefficients and checks, for host–traced parity.
- [x] Tests: *(new `tests/test_fsbl_roots.py`)*
  - extend `tests/test_fsbl_vs_vbm.py` and `tests/test_fsbl_jax_contour.py` to $q\in\{10^{-9},10^{-7},10^{-5},10^{-3},10^{-1},1\}$ and $s\in\{0.1,0.5,0.7,1,1.5,3,10\}$, on central and planetary tracks;
  - PSBL parity tests.
- [x] **Acceptance:**
  - zero image-count mismatches between traced and host paths on that grid;
  - $\lvert\Delta\mathcal A\rvert/\mathcal A\le10^{-4}$ against VBMicrolensing (Tol $10^{-8}$) at every epoch;
  - PSBL results unchanged to $10^{-10}$ where they were already correct.

### Phase 3 — FSBL gradients (size: L)

> **Closed without a gradient fix** (decisions 2026-11-27 and 2026-12-01). Option (b), a larger tier-2 limb budget, was measured and then reverted in favour of speed: the error falls only slowly with budget and stops converging at caustic epochs (implementation log, Phases 3 and 7). The custom-JVP and $E^d$ items below remain the route to microlux-level gradients if HMC needs them.

- [x] **Diagnostic first.** Compare AD with finite differences segment by segment on the 25 crossing epochs and the §6 tracks, and record which term dominates.
- [x] `_segment_sums` and `_segment_terms`: replace the `_J_PARABOLIC` hard switch with a smooth taper. *(Done 2026-12-01: $J^4/(J^4+J_P^4)$ with $J_P=10^{-6}$, host and JAX.)*
- [ ] Add the $E^d$ term to `seg_err`.
- [ ] `fsbl_disk_moments` and `fsbl_magnification_centroid`: an explicit frozen-mesh `custom_jvp` with analytic image derivatives.
- [ ] A test-only limb-identity gradient (§5.5) as an independent check for $\boldsymbol\zeta_c$ and $\rho$.
- [ ] **Acceptance** at crossing epochs, against finite differences of VBMicrolensing at Tol $10^{-8}$:
  - gradient relative error with median $\le10^{-5}$ and 95th percentile $\le10^{-3}$;
  - agreement with the limb identity to $10^{-4}$;
  - no NaN;
  - reverse mode works.

### Phase 4 — FSBL tiers (size: L)

- [x] `bagle/kernels/fsbl_jax.py`: new `fsbl_hexadecapole` and `fsbl_tiered_magnification_centroid(..., k_contour)`, with top-$K$ gather/scatter and an overflow count. The switch tests are folded into `fsbl_hexadecapole` (error proxies, image-count guard, caustic-distance guard) rather than a separate `fsbl_switch_tests`.
- [x] `bagle/kernels/fsbl_jax.py`: the likelihood and track functions call the dispatcher `fsbl_mag_centroid` and take a new static `k_contour` argument. The same plumbing is in `bagle/kernels/bfs.py`, `bfsbl.py`, `binary_kepler.py` and `psbl_frames.py`.
- [x] `model_jax.py` FSBL and BFSBL `jax_log_likely_*` methods take `k_contour`. $K$ is chosen by the fitter (`model_fitter_jax.estimate_k_contour`), not stored on the model; `fitter.data['k_contour']` overrides it.
- [x] Overflow check: a compiled likelihood cannot warn, so `model_fitter_jax.k_contour_overflow(fitter, params)` recounts the hard epochs on the host (`count_hard_epochs`) and reports, per data set, how many exceed $K$ — run it at the best fit.
- [ ] `bagle/kernels/fsbl.py`: host twin `hexadecapole_images_amps`.
- [ ] **Acceptance:**
  - tiered results match the full contour to $\le10^{-5}$ in $\mathcal A$ and $\le10^{-6}\theta_E$ in $\mathbf X$ on the §6 tracks;
  - mean cost $\le100\,\mu$s per epoch on CPU for 1000 epochs with $K=50$;
  - the overflow count is correct.

### Phase 5 — FSBL resolved outputs, branch split (size: M)

- [x] `bagle/kernels/fsbl.py`: *(implemented in a new module, `bagle/kernels/fsbl_resolved.py`, rather than inside `_integrate_epoch`)*
  - contour labelling in `_integrate_epoch` (union–find);
  - parity tracks and junction points;
  - the critical-curve cut (§5.10);
  - `adaptive_limb_images_amps(..., per_image=True)`;
  - limb-darkening label propagation in `ld_images_amps`.
- [x] `model_jax.py` `FSBL`: new `get_all_arrays_resolved`; update `get_resolved_amplification`, `get_resolved_astrometry`, `_image_outline`, `get_resolved_shift_outline`, `get_resolved_astrometry_outline` (with `ordered=True`) and `animate`. *(`ordered=False` stays the default)*
- [x] `docs/resolved_layouts.rst`: FSBL now has 5 image slots, plus the outline layout.
- [x] New `tests/test_fsbl_resolved.py`, covering the §5.10 checks.
- [x] **Acceptance:**
  - sum rules to $10^{-10}$;
  - the $\rho\to0$ and $q\to0$ limits to $10^{-6}$;
  - outlines close and their areas match;
  - continuity across crossings.

### Phase 6 — Limb-darkening speed (size: S, optional)

- [x] Prototype the [Wang (2026)](#ref-wang26) integration by parts for FSPL. *(BAGLE already used the same decomposition; the gain is in the radial quadrature — see the implementation log.)*
- [x] **Adopted for FSPL** (9 limb sums per epoch instead of 17, ≤ 2e-7 for $\rho\le0.1$). The FSBL contour tier still uses the 25-disk caustic-split rule.
- [x] **$\Gamma$ is a traced argument** in the FSPL kernel (enters linearly).

### Phase 7 — External comparison figures (size: M, after Phases 1–5)

**Goal.** Photometric and astrometric comparison of BAGLE's new implementation, in both `model.py` and `model_jax`, against external codes, for the technical note and the paper.

**Codes:**
- **VBMicrolensing:** FSPL and FSBL, photometry and astrometry.
- **microlux:** FSBL photometry, including AD gradients.
- **microJAX:** FSBL photometry with forward-mode gradients, and FSPL photometry through its FFT module.
- **Twinkle:** FSBL photometry and astrometry. Needs a CUDA GPU, or the separate CPU repository.
- **MulensModel and pyLIMA:** FSPL photometry.
- **caustics** (Bartolić): FSBL photometry, if it installs.

**Figures** (in `docs/dev/finite_source_kernels/`):
1. FSPL light curves and centroid tracks with error panels against the quadrature reference, for every code.
2. FSBL light curves and centroid tracks on a grid of $(q, s, \rho)$: central and planetary caustics, small $q$, resonant.
3. Gradient comparisons: BAGLE AD against microlux AD, microJAX JVP, and finite differences of VBMicrolensing.
4. Resolved per-image magnification and positions, BAGLE against VBMicrolensing `ImageContours` outlines.
5. Timing against number of epochs, with value and value + gradient on CPU (and GPU where available).

**Implementation:**
- `docs/dev/finite_source_kernels/scripts/compare_external.py`.
- External packages are optional and not added to `requirements.txt`; each comparison is skipped if its package is missing.
- A pytest version of the VBMicrolensing parts goes into `tests/test_model_vs_vbm.py`, and `external_model_comparisons.md` gets an update.

**Acceptance:** figures and a results table added to this note, with each code's version and commit recorded.

### Phase 8 — Cleanup and documentation (size: S)

- [x] Remove the legacy kernels in `bagle/jax/fsbl.py` (now `bagle/kernels/fsbl_jax.py`) (`fsbl_magnification`, `fsbl_magnification_adaptive`, `magnification_one_static`, `images_on_source_limb_*`) and their tests in `tests/test_fsbl_kernel.py`. *(Done 2026-12-01 without a deprecation release, since the JAX kernels were never released; `bagle/jax/linear_sum_assignment.py` removed too; the remaining `test_fsbl_kernel.py` tests now exercise `fsbl_magnification_centroid`.)*
- [x] Update `finite_source_jax_plan.md` to point here; update `docs/changelog.rst`. *(`Gen_Use.rst` is an autodoc list; user-facing text went into `docs/FSPL.rst` and a "Finite-source models" section of `docs/fitting.rst` instead.)*
- [x] Update the status and decision log of this note.

### Status

| Item | Status |
|---|---|
| FSPL equations, closed forms, AGM | verified |
| FSPL JAX prototype benchmarked (§4) | measured |
| FSBL today benchmarked (§6) | measured |
| Survey of other codes and literature (§7, §11) | done |
| Per-image convention | **decided: branch split** |
| Phase 1 — FSPL kernel and branch split | implemented (2026-11-27) |
| Phase 2 — binary-lens roots (PSBL and FSBL) | implemented (2026-11-27) |
| Phase 3 — FSBL gradients at caustic crossings | stopped here (decision 2026-12-02): smooth parabolic taper and crossing seeds cut the median error 4×; a limb-identity `custom_jvp` for crossing epochs is the documented next step |
| Phase 4 — FSBL tiers | implemented: kernels, likelihood plumbing, fitter $K$ estimate and post-fit overflow check (2026-11-30); host twin not done |
| Phase 5 — FSBL resolved outputs | implemented (2026-11-27) |
| Phase 6 — limb-darkening speed (optional) | FSPL done (2026-12-01, 3.5× faster); FSBL contour tier scanned, current rule kept |
| Lens inside the source / caustic-crossing accuracy | done (2026-12-01): ~300× smaller worst-case FSBL error for +35% contour cost |
| Phase 7 — external comparisons | done (2026-12-01): FSPL, FSBL, gradients, timing, resolved images |
| Phase 8 — cleanup | done (2026-12-01): legacy JAX FSBL kernels removed, docs updated |

### Implementation log (2026-11-27 to 2026-11-29)

**Phase 1.**
- `kernels.fspl.green_limb_images_amps` (NumPy) and `kernels.fspl_jax.fspl_images_amps` (JAX) implement §2.
- Both model modules use the kernel for every epoch; the adaptive-mesh paths (`get_all_arrays_amg`, `amg_numpy`, `amg_*`) are removed.
- Resolved outputs use the branch split.
- **Measured.** Magnification error ≤ 1e-9 and centroid error ≤ 1e-10 $\theta_E$ for $\rho\le0.1$, against the Lee et al. quadrature reference. JAX costs 1.1 µs per epoch for the value and 1.4–1.6 µs for value plus gradient (50 nodes); the NumPy host costs 0.8 µs per epoch.
- **Deviations from the plan:**
  - Models keep `n_outline` (default 50) as the node count.
  - The Witt & Mao oracle was replaced by the independent Lee et al. quadrature reference.
  - $D=E-(1-k^2)K$ is taken from the AGM sums, because the plain difference cancels at small $k$.
  - Limb darkening stays at $n_{\rm ld}=8$ (good to 1.1e-6).

**Phase 2.**
- `jax_physics.stable_frame`, `stable_quintic_coeffs`, `stable_quintic_roots`, `poly_newton` and `physical_root_mask` implement the cancellation-free quintic, polynomial polish and ranked Newton-step image classifier.
- These are used by PSBL (`psbl_image_positions`), the traced FSBL kernel and the host integrator.
- **Found while testing:** PSBL point-source magnifications were off by 40–99% for $q\lesssim10^{-5}$ near planetary caustics. They now agree with VBMicrolensing to ~1e-6 down to $q=10^{-9}$.
- Image counts and parities agree between the host and traced paths on a grid of $q\in[10^{-9},1]$, $s\in[0.1,10]$.
- Chords get the critical-point parabolic correction.

**Phase 3 (diagnosed).**
- All gradient errors are at epochs where the limb crosses a caustic: median 3%, 90th percentile ~15% at 192 samples. Elsewhere they are ≤ 4e-5.
- Mass-ratio derivatives are fine (~1e-4); the errors are in the source-position and $\rho$ derivatives.
- The parabolic switch is not the cause.
- The error scales roughly as (value error) / (limb-node spacing near the crossing): 1% at 2× samples, 0.6% at 4×.
- A prototype of the limb (Reynolds) identity converged no faster at these sample counts.
- Options are listed in the decision log.

**Phase 4 (kernels).** `kernels.fsbl_jax.fsbl_hexadecapole` is tier 1:
- 13 point-source solves per epoch, with the centre solved from the companion matrix and the other 12 warm-started by Aberth iterations;
- error proxies from the fourth-order terms, plus two guards: a change in image count across the stencil, and a caustic distance below 3ρ.

`fsbl_tiered_magnification_centroid` takes the top-$K$ epochs by error proxy, gathers and scatters them, and returns an overflow count.

**Measured:**
- Tier 1 costs 58 µs per epoch, against ~450 µs for the contour.
- Where it passes the test (relative magnification error ≤ 1e-4, centroid error ≤ 1e-5 $\theta_E$), it agrees with VBMicrolensing to ≤ 6e-5 in magnification and ≤ 2.5e-7 $\theta_E$ in centroid.
- 91% of epochs on a typical track pass the test.

**Phase 3 (option b, 2026-11-29).** Gradient error at caustic-crossing epochs against the limb schedule (initial samples, passes, samples per pass), $\rho=0.01$, $q=10^{-3}$, central ($s=1$) and planetary ($s=1.5$) tracks. Errors are relative to a 4096-sample reference; cost is the JAX value per contour epoch on CPU.

| Schedule | Samples | Central median / p90 | Planetary median / p90 | Value µs/epoch | Compile + first grad |
|---|---|---|---|---|---|
| (64, 16, 8) — default | 192 | 2.9e-2 / 1.8e-1 | 3.7e-2 / 1.5e-1 | 1017 | 45 s |
| (128, 16, 16) | 384 | 1.0e-2 / 5.0e-2 | 1.4e-2 / 7.1e-2 | 1563 | 47 s |
| (128, 16, 24) | 512 | 7.9e-3 / 2.6e-2 | 9.0e-3 / 4.8e-2 | 1722 | 47 s |
| (128, 24, 24) | 704 | 4.8e-3 / 3.9e-2 | 6.1e-3 / 3.1e-2 | 2819 | 82 s |
| **(192, 24, 32) — tier 2** | 960 | 2.8e-3 / 1.3e-2 | 3.6e-3 / 1.5e-2 | 3235 | 62 s |

- The error falls roughly as 1/samples, so the Phase 3 acceptance target (median $10^{-5}$) is out of reach by budget alone; the 960-sample schedule gives a 10× improvement for 3.2× the cost of a tier-2 epoch.
- The 960-sample schedule was first made the tier-2 default (2026-11-29). Phase 7 showed it removes the speed gain of the tiers on caustic-dense tracks and that the gradient error does not converge with budget, so it was **reverted on 2026-12-01**: both paths use (64, 16, 8). Pass `n_init`, `n_pass` and `n_add` to `fsbl_tiered_magnification_centroid` for a larger budget.
- The frozen-mesh `custom_jvp` and the $E^d$ refinement term remain options if HMC needs better crossing gradients.

**Phase 4 (wiring, 2026-11-29).**
- `kernels.fsbl_jax.fsbl_mag_centroid(..., n_outline, k_contour)` is the single dispatcher: `k_contour=None` runs the contour on every epoch, an integer runs the tiered kernel.
- A static `k_contour` argument is threaded through `kernels/fsbl_jax.py` (`fsbl_log_likely_photometry`, `fsbl_sky_images`, `fsbl_astrometry`, `fsbl_log_likely_astrometry`, `fsbl_photometry_tracks`, `fsbl_log_likely_photometry_tracks`), `kernels/bfs.py` and `kernels/bfsbl.py` (over the stacked 2N rows of both sources), `kernels/binary_kepler.py`, `kernels/psbl_frames.py` and the FSBL / BFSBL `jax_log_likely_*` methods in `model_jax.py`.
- Tier tolerances are module constants `TIER_TOL_MAG = 1e-4` and `TIER_TOL_CEN = 1e-5`.
- **Fitter.** `model_fitter_jax.build_explicit_jax_loglik_fn` chooses $K$ per data set with `estimate_k_contour`: the hexadecapole tier is evaluated at the prior median and 8 seeded prior draws, the failing epochs are counted, and $K=\lceil1.5\max_i n_{\rm fail,i}\rceil+16$. If $K\ge N$ the full contour is used. Results are stored in `fitter.k_contour_estimates`.
- **Override.** `fitter.data['k_contour']` may be an int, `'full'` (contour at every epoch) or `'auto'` (default). It is part of the compile cache key.
- **Overflow.** `k_contour_overflow(fitter, params)` reports hard epochs beyond $K$ per data set after a fit.
- **Deviation:** binary-source (BFSBL) models have no contour frame, so `'auto'` gives the full contour for them; an integer override still applies.

**Phase 5.** `bagle.kernels.fsbl_resolved` gives per-image values with the branch split:
- contour labelling by union–find;
- critical-curve loops with exact Green's-theorem areas;
- junction pairing of mixed contours by a source-plane test;
- the ring-image transfer.

Results:
- Sum rules hold to 1e-10, including limb darkening.
- $q\to0$ matches the FSPL branch values to 2e-6.
- $\rho\to0$ matches PSBL's point-source images.
- `FSBL.get_resolved_amplification` returns `[N, 1, 5]` and `get_resolved_astrometry` returns `[N, 1, 5, 2]`; outlines take `ordered=True`.
- **Deviation:** outlines keep the old layout by default (`ordered=False`), so existing scripts keep working.

**Phase 7 (2026-12-01).** The "tiered" numbers below use the 960-sample tier-2 schedule in force at the time (since reverted). Script: `docs/dev/finite_source_kernels/scripts/compare_external.py`; numbers in `compare_external.json`. Versions: VBMicrolensing 5.6, microlux 0.3.0, microJAX (`microjaxx`) 0.1.1, MulensModel 3.12.0, pyLIMA 1.9.8, JAX 0.10.2; CPU (Apple silicon). "BAGLE NumPy" is the kernel behind the `model.py` FSPL classes and the `model_jax` FSBL host methods (`model.py` has no FSBL classes); "BAGLE JAX" is the traced kernel behind the `model_jax` likelihoods; "tiered" adds the hexadecapole tier with the fitter's $K$.

*FSPL* (`f7_fspl_external.png`), maximum error over $u/\rho\in[0.02,5]$ (dense at the limb) against the Lee et al. quadrature:

| Code | $\rho=0.01$: $\lvert\Delta A\rvert/A$ | $\lvert\Delta X\rvert$ ($\theta_E$) | $\rho=0.1$: $\lvert\Delta A\rvert/A$ | $\lvert\Delta X\rvert$ |
|---|---|---|---|---|
| BAGLE NumPy / JAX ($n=50$) | 7e-11 | 7e-13 | 7e-9 | 7e-10 |
| VBMicrolensing `ESPLMag2` | 1.8e-3 | 2.4e-5 | 1.8e-3 | 2.4e-4 |
| MulensModel (Lee09) | 1.5e-4 | — | 1.5e-4 | — |
| pyLIMA (Yoo) | 2.2e-5 | — | 1.2e-3 | — |
| microJAX (FFT) | 4.2e-3 | — | 4.2e-3 | — |

*FSBL* (`f8_fsbl_external.png`), 300 epochs per track against VBMicrolensing `BinaryMag2` at Tol $10^{-8}$ (one VBM centroid failure, $\lvert X\rvert\sim10^9$, masked). Maximum (median) relative magnification error; centroid error in $\theta_E$ for BAGLE:

| Track | BAGLE NumPy | BAGLE JAX | BAGLE JAX tiered | microlux | microJAX |
|---|---|---|---|---|---|
| central $q=10^{-3}$, $\rho=0.005$, lens inside source | 6e-2 (6e-8); X 7e-2 | 6e-2 (9e-7); X 4e-2 | 1.9e-3 (2e-9); X 1.2e-3 | 2.3e-3 (1e-6) | 1.4e-1 (3e-5) |
| planetary $q=10^{-3}$, $s=1.3$ | 1.4e-5 (2e-7) | 6.9e-5 (3e-8) | 2.8e-8 (3e-12) | 6.0e-6 (2.5e-6) | 1.8e-1 (1e-6) |
| resonant $q=0.3$, $s=0.9$ | 5.2e-7 (8e-8) | 2.1e-6 (3e-8) | 5.7e-9 (3e-11) | 1.2e-5 (2.6e-6) | 6.1e-5 (9e-11) |
| central $q=10^{-6}$, $\rho=0.001$, lens inside source | 1.8e-2 (2e-9); X 1.9e-2 | 7.0e-2 (9e-8); X 1.4e-1 | 2.3e-3 (8e-11); X 6.1e-3 | 1.2 (1e-7) | 6.0e-3 (5e-5) |

*Gradients* (`f9_fsbl_gradients.png`), $\partial A/\partial y$ along the central $q=10^{-3}$ track (150 epochs, all within $3\rho$ of a caustic), against central differences of VBMicrolensing at Tol $10^{-10}$: median (90th percentile) relative error — BAGLE JAX 1.1e-2 (2.1e-1); BAGLE JAX tiered (960-sample contour) 8.6e-4 (3.7e-2); microlux 6.2e-5 (2.7e-3); microJAX 3.5e-4 (9.8e-3). Forward and reverse mode agree to 1e-12. At individual epochs the BAGLE error **does not converge** with the limb budget (e.g. 4.6e-3 at 960 samples, 3.3e-3 at 2560), so a systematic term remains — most likely the derivative of the critical-point chords as the crossing angle moves, which microlux treats with a dedicated derivative rule.

*Cost* (`f10_timing.png`), central $q=10^{-3}$ track over $\pm1\theta_E$, µs per epoch (value / value + JVP):

| Code | N = 100 | N = 1000 |
|---|---|---|
| BAGLE JAX (contour every epoch) | 736 / 764 | 431 / 451 |
| BAGLE JAX tiered ($K$ = 30 / 150) | 1497 / 1326 | 484 / 483 |
| microlux | 276 / 391 | 293 / 406 |
| microJAX | 1.1e5 / 4.5e5 | 5.4e4 / 3.1e5 |
| BAGLE NumPy (host) | 2.6e4 | 3.0e4 |
| VBMicrolensing (Tol $10^{-4}$) | 66 | 72 |

*Resolved images* (`f11_fsbl_resolved.png`), resonant $q=0.3$ track, 60 epochs: BAGLE branch-split outlines overlay VBMicrolensing `ImageContours`. At the 54 epochs where no image touches a critical curve (each contour is one image), per-image magnifications agree with the shoelace areas of the VBM contours to ≤ 3.3e-4 (median 2.7e-4). That level is set by the polygon sampling of the VBM contours; BAGLE's own sum rules hold to 1e-10.

*FSPL per image* (`f12_fspl_resolved.png`, added 2026-12-10), same distances as `f7`: no external code returns FSPL per-image values, so BAGLE's branch-split images are compared with a reference built from the Lee quadrature (first moment $\mathbf N$) and the closed-form $\mathbf M$ of §2. NumPy and JAX agree with each other to rounding. Worst error, at the limb: per-image magnification 7e-11 and position 6e-11 $\theta_E$ at $\rho=0.01$; 7e-9 and 6e-9 $\theta_E$ at $\rho=0.1$. Away from the limb both are at rounding level.

What the comparison shows:
- **FSPL:** BAGLE is the most accurate code by 4–6 orders of magnitude, in both photometry and astrometry.
- **FSBL values:** BAGLE matches or beats microlux everywhere except where the lens is inside the source at high magnification, where all BAGLE paths reach 2–7% (tiered: 0.2%). This is the open lens-inside-source case (§9).
- **FSBL gradients:** BAGLE is 10–100× less accurate than microlux at caustic epochs.
- **Speed:** on this caustic-dense track (15% of epochs hard), the 960-sample tier-2 schedule used in this run cancels the saving of the tiers; the tiered kernel only pays off when few epochs are near caustics. BAGLE JAX is about 1.5× slower than microlux. The tier-2 schedule was reverted to 192 samples afterwards (decision log, 2026-12-01). With the reverted schedule the same track costs **150 / 154 µs per epoch** (value / value + JVP) at N = 1000 with K = 150 (508 / 496 at N = 100, K = 30): 2.9× faster than the full contour and about 2× faster than microlux, with gradient error median 1.1e-2 (90th percentile 2.1e-1) at caustic epochs.

![FSPL against external codes](finite_source_kernels/f7_fspl_external.png)
![FSBL against external codes](finite_source_kernels/f8_fsbl_external.png)
![FSBL gradients](finite_source_kernels/f9_fsbl_gradients.png)
![FSBL cost per epoch](finite_source_kernels/f10_timing.png)
![Resolved image outlines](finite_source_kernels/f11_fsbl_resolved.png)
![FSPL per-image values](finite_source_kernels/f12_fspl_resolved.png)

**Phase 6 (2026-12-01).** [Wang (2026)](#ref-wang26) writes the linear-law magnification as $(1-\Gamma)A_0(\rho)+\tfrac32\Gamma\int_0^1 A_0(\rho\sqrt{1-\mu^2})(1-\mu^2)\,d\mu$ — the nested-disk form BAGLE already used — and gains speed from adaptive Simpson in $\mu$. For static shapes BAGLE now splits each disk value into the parts of §2 instead:
- the closed-form elliptic parts ($I_0$, $J$, $\mathbf M$; `kernels.fspl.disk_closed_moments`) carry the logarithmic kink where the disk edge crosses the lens, but cost one AGM each (11 ns against 377 ns for a 50-node limb sum), so they get 12 graded Gauss–Legendre nodes per side of the kink;
- the limb-sum remainders (`disk_remainder_moments`) are smooth, so they get only $2n_{\rm rem}=8$ disks: Gauss–Legendre on each side of the kink with the lens inside, and Gauss–Jacobi in $t=\mu^2$ (weight $t^{-1/2}$) outside, where the integrand is an even analytic function of $\mu$.

`kernels.fspl.green_ld_images_amps` (NumPy) and `kernels.fspl_jax._ld_disk_moments` (JAX) implement it; models default to `ld_n_nodes = LD_N_REM = 4`. Against a 129-disk reference with $\Gamma=1$: magnification $\le2\times10^{-7}$ for $\rho\le0.1$, $2\times10^{-6}$ at $\rho=0.3$, $6\times10^{-6}$ at $\rho=0.5$; centroid $\le10^{-7}\rho$ for $\rho\le0.1$. JAX cost 3.95 → 1.12 µs per epoch (4× the uniform source). Two observations from the scan: quadratic grading of smooth integrands hurts (it raises the polynomial degree), and graded nodes are only needed where there is a kink.

*FSBL contour tier (not adopted).* The 25-disk rule (3 intervals split at caustic-tangency radii × 8 smoothstep-graded nodes) was scanned against a 73-disk reference on the central, resonant and planetary tracks ($\Gamma=0.6$, 40 epochs each). Ungraded nodes cut the *median* error from ~1e-3 to 1e-11 at 10 disks (grading spoils the smooth epochs, as for FSPL), but the *maximum*, at epochs where a disk edge is tangent to a caustic, converges slowly whatever the grading or the number of split slots: at 13–21 disks it is 2e-4–8e-4 (central), 5e-5–1e-4 (resonant), 1e-6–6e-5 (planetary), against 5.4e-4, 1.8e-5 and 2e-7 for the current 25 disks. The current rule stays; a cheaper one needs a better treatment of the tangency singularity (or Wang's adaptive splitting).

**Limb crossings and singular points (2026-12-01).** The FSBL failures where the lens lies inside the source (2–7% in the Phase 7 table) had two causes, both found by running the host and JAX integrators on identical limb samples:
1. **Parabolic cut.** The JAX integrator dropped the parabolic correction whenever $|J|<10^{-3}$ at a segment end (the host used $10^{-6}$). At $\mathcal A\gtrsim100$ the main images have $|J|\sim10^{-2}$–$10^{-3}$, so the correction was lost exactly where it matters: 2–8% errors on identical samples, 1e-4 after the fix. Both integrators now taper it smoothly, $w=J^4/(J^4+J_P^4)$ with $J_P=10^{-6}$, at each segment end.
2. **Creation chords and image swings.** A created image pair separates like $\sqrt{\theta-\theta_c}$ with a large coefficient near cusps and grazing crossings (gap ≈ $5\sqrt{\Delta\theta}\,\theta_E$ in the worst case), so the first sample after a crossing was far from the critical point and the creation chord was wrong by an amount that jumped with sample placement (uniform sampling gave −91%, +2%, −45%, −1% for 256…16384 samples). When the limb passes near a singular point $\zeta_k^*=z_k-\sum_{j\ne k}m_j/\overline{(z_k-z_j)}$ the image near lens $k$ swings around it. The limb is now **seeded** before refinement (`_seed_angles` / `seed_limb_angles`): the uniform $n_{\rm init}$ samples; up to 6 limb–caustic crossings, located on the caustic polyline and refined by Newton steps on the cubic Hermite caustic segment (no lens-equation solves; agrees with image-count bisection to $10^{-8}$ rad), each with 6 nodes per side at offsets $h\,6^{-k}$; and 12 limb angles uniform in the direction seen from each $\zeta_k^*$ (Lee et al. lens-centred angles).

JAX contour, 300 epochs per track, maximum (median) relative magnification error against VBMicrolensing at Tol $10^{-10}$:

| Track | Before | After |
|---|---|---|
| central $q=10^{-3}$, $\rho=0.005$ | 6.1e-2 (9.4e-7) | 1.7e-4 (2.0e-7) |
| planetary $q=10^{-3}$ | 6.9e-5 (2.6e-8) | 1.9e-7 (1.4e-8) |
| resonant $q=0.3$ | 2.1e-6 (2.6e-8) | 4.6e-7 (1.4e-8) |
| central $q=10^{-6}$, $\rho=0.001$ | 7.0e-2 (9.0e-8) | 2.2e-4 (6.4e-8) |

Cost: 192 → 288 limb samples per disk (64 uniform + 72 crossing + 24 lens-centred + 128 refinement); 571 → 771 µs per contour epoch (+35%); compile time unchanged. The caustic polyline is computed once for a static lens (once per epoch for orbiting lenses) and shared by all disks of an epoch. The host integrator (`adaptive_limb_images_amps`) uses the same seeds; with its default `max_pts = 1024` the $q=10^{-6}$ track still reaches 1.6e-2 at a few epochs (≤ 9e-4 with `max_pts = 4096`).

**Phase 3, gradients (2026-12-01).** With the fixes above, $\partial\mathcal A/\partial y$ on the central $q=10^{-3}$ track has median relative error 2.6e-3 (was 1.1e-2) and 90th percentile 1.1e-1 (was 2.1e-1). At a few crossing epochs the frozen-mesh derivative is still far off, and **gets worse with more samples** (AD 3630 vs true 615; −9.3e6 vs 2806 at 1024 refinement samples), while finite differences of BAGLE's own value agree with VBMicrolensing to 1e-3. The cause is the derivative at fixed limb angles near a moving creation point (image velocities diverge there and the pair's large terms only cancel in principle). The fix is to replace AD for source position and radius by the exact limb identity (§5.5), $\partial(\pi\rho^2\mathcal A)/\partial\zeta_c=\rho\oint A_{\rm ps}e^{i\varphi}d\varphi$, with the $|\theta-\theta_c|^{-1/2}$ singularity of $A_{\rm ps}$ integrated analytically (product integration on the crossing-graded nodes). A host prototype gives 1e-4–2.5e-3 at ~1100 samples and 2e-3–4e-2 at ~300 samples on the hard epochs (plain trapezoid: 1e-3–5e-2 at 4000). Lens-position derivatives map onto it by translation and rotation invariance; separation and mass-ratio derivatives were already accurate. Not implemented (decision 2026-12-02); the prototype is described here for a future change.

---

## 9. Risks and open questions

- **Branch split changes published outputs.** Resolved FSPL values at lens-inside epochs change in both modules. Users' plotting scripts that relied on the hole values will change; the changelog must say so.
- **Critical-curve cut for FSBL.**
  - Finding junction points and arcs is new code. Degenerate cases, such as a source tangent to a caustic or a cusp crossing, need care.
  - It is host-only and not used for fitting, so a fallback to the merged-region values with a warning is acceptable for rare failures.
- **Choosing $K$.** A static $K$ can overflow during sampling if the trajectory moves far from where $K$ was estimated. Mitigations: the overflow count, a warning, and recompiling with a larger $K$.
- **Centroid tier test.** The hexadecapole centroid is fragile at high magnification (§5.4). The test threshold may push many epochs to tier 2 in astrometric fits.
- **Gradient diagnosis (Phase 3)** may find a cause not covered by the frozen mesh, $E^d$ and the smooth taper. The limb-identity rule is the fallback for the source parameters.
- **External codes** (Phase 7) evolve quickly; record versions. Twinkle needs a GPU.

---

## 10. Decision log

| Date | Decision |
|---|---|
| 2026-11-25 | Replace the FSPL kernel with the limb-integral, elliptic-subtraction design (§2). |
| 2026-11-25 | Per-image convention: **branch split** for FSPL and FSBL (§3.2). |
| 2026-11-25 | FSBL resolved outputs are host-only; the traced kernel stays totals-only. |
| 2026-11-25 | Phase order as in §8; FSBL root fix before other FSBL work. |
| 2026-11-27 | Phase 2 extends the stable quintic to PSBL (it fixes a PSBL small-q bug). |
| 2026-11-27 | FSBL outlines: `ordered=False` stays the default for backward compatibility. |
| 2026-11-27 | Phase 3: option (b), a larger contour budget for the tier-2 epochs. |
| 2026-11-27 | Phase 4: $K$ estimated automatically when the fitter is built; a model's `k_contour` overrides it. |
| 2026-11-27 | Phase 7: microlux, microJAX, MulensModel and pyLIMA may be installed into `py314`. |
| 2026-11-29 | Phase 3 tier-2 schedule set to (192, 24, 32); untiered default unchanged at (64, 16, 8). |
| 2026-11-29 | $K$ lives on the fitter (`data['k_contour']`: int, `'full'` or `'auto'`), not on the model classes. |
| 2026-12-01 | Phase 8: legacy JAX FSBL kernels removed without deprecation (never released). |
| 2026-12-01 | Phase 6 adopted for FSPL (split radial rule, `LD_N_REM = 4`). |
| 2026-12-01 | FSBL contour: smooth parabolic taper ($J_P=10^{-6}$) and seeded limb (crossings + singular points), +35% contour cost. |
| 2026-12-01 | Tier-2 schedule reverted to (64, 16, 8): speed preferred over the ~10× gradient gain at caustic epochs. Full Phase 3 gradient fix (microlux-style) deferred. |
| 2026-12-02 | Phase 3 left at the taper + seeding improvements; the limb-identity `custom_jvp` is not implemented. |

---

## 11. References

### Finite source, point lens
- <a id="ref-wm94"></a>Witt, H. J. & Mao, S. 1994, ApJ 430, 505. [doi:10.1086/174426](https://doi.org/10.1086/174426)
- <a id="ref-gould94"></a>Gould, A. 1994, ApJ 421, L71. [doi:10.1086/187190](https://doi.org/10.1086/187190)
- <a id="ref-yoo04"></a>Yoo, J. et al. 2004, ApJ 603, 139. [arXiv:astro-ph/0309302](https://arxiv.org/abs/astro-ph/0309302)
- <a id="ref-lee09"></a>Lee, C.-H., Riffeser, A., Seitz, S. & Bender, R. 2009, ApJ 695, 200. [arXiv:0901.1316](https://arxiv.org/abs/0901.1316)
- <a id="ref-lee10"></a>Lee, C.-H., Seitz, S., Riffeser, A. & Bender, R. 2010, MNRAS 407, 1597. [arXiv:1005.3021](https://arxiv.org/abs/1005.3021)
- <a id="ref-mw98"></a>Mao, S. & Witt, H. J. 1998, MNRAS 300, 1041. [arXiv:astro-ph/9804045](https://arxiv.org/abs/astro-ph/9804045)
- <a id="ref-rm06"></a>Rattenbury, N. J. & Mao, S. 2006, MNRAS 365, 792. [arXiv:astro-ph/0510179](https://arxiv.org/abs/astro-ph/0510179)
- <a id="ref-cassan23"></a>Cassan, A. 2023, A&A 676, A110. [arXiv:2109.11947](https://arxiv.org/abs/2109.11947)
- <a id="ref-wab19"></a>Witt, H. J. & Atrio-Barandela, F. 2019, ApJ 880, 152. [arXiv:1906.08378](https://arxiv.org/abs/1906.08378)
- <a id="ref-sug22"></a>Sugiyama, S. 2022, ApJ 937, 63. [arXiv:2203.06637](https://arxiv.org/abs/2203.06637)
- <a id="ref-wang26"></a>Wang, S. 2026, preprint. [arXiv:2607.12483](https://arxiv.org/abs/2607.12483) (journal status not verified)
- <a id="ref-bach17"></a>Bachelet, E. et al. 2017, AJ 154, 203 (pyLIMA). [arXiv:1709.08704](https://arxiv.org/abs/1709.08704)

### Resolved images
- <a id="ref-dong19"></a>Dong, S. et al. 2019, ApJ 871, 70. [arXiv:1809.08243](https://arxiv.org/abs/1809.08243)
- <a id="ref-cassan22"></a>Cassan, A. et al. 2022, Nat. Astron. 6, 121. [doi:10.1038/s41550-021-01514-w](https://doi.org/10.1038/s41550-021-01514-w)
- <a id="ref-wu24"></a>Wu, Z. et al. 2024, ApJ 977, 229. [arXiv:2409.13015](https://arxiv.org/abs/2409.13015)
- <a id="ref-mroz25"></a>Mróz, P. et al. 2025, ApJ 980, 47. [arXiv:2409.12227](https://arxiv.org/abs/2409.12227)

### Finite source, binary lens
- <a id="ref-gg97"></a>Gould, A. & Gaucherel, C. 1997, ApJ 477, 580. [doi:10.1086/303751](https://doi.org/10.1086/303751)
- <a id="ref-dom98"></a>Dominik, M. 1998, A&A 333, L79. [arXiv:astro-ph/9804059](https://arxiv.org/abs/astro-ph/9804059)
- <a id="ref-dom04"></a>Dominik, M. 2004, MNRAS 353, 69. [arXiv:astro-ph/0309581](https://arxiv.org/abs/astro-ph/0309581)
- <a id="ref-bozza10"></a>Bozza, V. 2010, MNRAS 408, 2188. [arXiv:1004.2796](https://arxiv.org/abs/1004.2796)
- <a id="ref-bozza18"></a>Bozza, V. et al. 2018, MNRAS 479, 5157. [arXiv:1805.05653](https://arxiv.org/abs/1805.05653)
- <a id="ref-bozza21"></a>Bozza, V., Khalouei, E. & Bachelet, E. 2021, MNRAS 505, 126. [arXiv:2011.04780](https://arxiv.org/abs/2011.04780)
- <a id="ref-bozza25"></a>Bozza, V. et al. 2025, A&A 694, A219. [arXiv:2410.13660](https://arxiv.org/abs/2410.13660). Code: [github.com/valboz/VBMicrolensing](https://github.com/valboz/VBMicrolensing)
- <a id="ref-gould08"></a>Gould, A. 2008, ApJ 681, 1593. [arXiv:0801.2578](https://arxiv.org/abs/0801.2578)
- <a id="ref-ph09"></a>Pejcha, O. & Heyrovský, D. 2009, ApJ 690, 1772. [arXiv:0712.2217](https://arxiv.org/abs/0712.2217)
- <a id="ref-cassan17"></a>Cassan, A. 2017, MNRAS 468, 3993. [arXiv:1703.03600](https://arxiv.org/abs/1703.03600)
- <a id="ref-sg12"></a>Skowron, J. & Gould, A. 2012, preprint. [arXiv:1203.1034](https://arxiv.org/abs/1203.1034)
- <a id="ref-bennett10"></a>Bennett, D. P. 2010, ApJ 716, 1408. [arXiv:0911.2703](https://arxiv.org/abs/0911.2703)
- <a id="ref-sw87"></a>Schneider, P. & Weiss, A. 1987, A&A 171, 49 (verified via citing papers only)
- <a id="ref-gp02"></a>Gaudi, B. S. & Petters, A. O. 2002, ApJ 574, 970. [arXiv:astro-ph/0112531](https://arxiv.org/abs/astro-ph/0112531)
- <a id="ref-microlux"></a>Ren, H. & Zhu, W. 2025, AJ 169, 170 (microlux). [arXiv:2501.07268](https://arxiv.org/abs/2501.07268). Code: [github.com/CoastEgo/microlux](https://github.com/CoastEgo/microlux)
- <a id="ref-microjax"></a>Miyazaki, S. & Kawahara, H. 2025, ApJ 994, 144 (microJAX). [arXiv:2510.02639](https://arxiv.org/abs/2510.02639). Code: [github.com/ShotaMiyazaki94/microjax](https://github.com/ShotaMiyazaki94/microjax)
- <a id="ref-twinkle"></a>Wang, S., Wang, L. & Dong, S. 2025, ApJS 276, 40 (Twinkle). [arXiv:2501.03322](https://arxiv.org/abs/2501.03322). Code: [github.com/AsterLight0626/Twinkle](https://github.com/AsterLight0626/Twinkle)

### Gradients and numerical methods
- <a id="ref-agol20"></a>Agol, E., Luger, R. & Foreman-Mackey, D. 2020, AJ 159, 123. [arXiv:1908.03222](https://arxiv.org/abs/1908.03222)
- <a id="ref-flanders73"></a>Flanders, H. 1973, Amer. Math. Monthly 80, 615. [doi:10.1080/00029890.1973.11993339](https://doi.org/10.1080/00029890.1973.11993339)
- <a id="ref-li18"></a>Li, T.-M., Aittala, M., Durand, F. & Lehtinen, J. 2018, ACM TOG 37(6). [doi:10.1145/3272127.3275109](https://doi.org/10.1145/3272127.3275109)
- <a id="ref-loubet19"></a>Loubet, G., Holzschuch, N. & Jakob, W. 2019, ACM TOG 38(6). [doi:10.1145/3355089.3356510](https://doi.org/10.1145/3355089.3356510)
- <a id="ref-dlmf198"></a>NIST DLMF §19.8, quadratic transformations (AGM for $K$, $E$, $\Pi$). [dlmf.nist.gov/19.8](https://dlmf.nist.gov/19.8)
- <a id="ref-carlson95"></a>Carlson, B. C. 1995, Numer. Algorithms 10, 13. [doi:10.1007/BF02198293](https://doi.org/10.1007/BF02198293)
- <a id="ref-tw14"></a>Trefethen, L. N. & Weideman, J. A. C. 2014, SIAM Review 56, 385. [doi:10.1137/130932132](https://doi.org/10.1137/130932132)

Citations were checked against Crossref and arXiv metadata. Code descriptions come from reading source at the commits listed in §7; none of those codes was run.

---

## 12. Acknowledgements

This note was prepared with the assistance of Claude (Anthropic), an AI model, working in Claude Code under the author's direction. Claude:
- derived the equations and checked them numerically;
- built the prototype kernel;
- ran the benchmarks and made the figures;
- surveyed the external codes and the literature.

The author reviewed the design and made the decisions recorded in §10.
