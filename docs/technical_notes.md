# kpfm-bem technical notes

These notes describe the formulation and the numerical methods of kpfm-bem, and the
evidence for their accuracy. They are meant for readers who want to know how the
results are obtained, judge their limits, or extend the program. The
[user manual](manual/user_manual.md) describes how to use it.

**Contents**

- [Motivation](#motivation)
1. [The electrostatic problem](#1-the-electrostatic-problem)
2. [From the auxiliary problem to V_KPFM](#2-from-the-auxiliary-problem-to-v_kpfm)
3. [The flat film: axisymmetric solver](#3-the-flat-film-axisymmetric-solver)
4. [The full BEM](#4-the-full-bem)
5. [Perturbative methods](#5-perturbative-methods)
6. [Charge and topography outside the rasters](#6-charge-and-topography-outside-the-rasters)
7. [Validation](#7-validation)
8. [Accuracy and limits](#8-accuracy-and-limits)
9. [Code organization](#9-code-organization)
10. [References](#10-references)

---

## Motivation

Atomic force microscopy, and Kelvin probe force microscopy (KPFM) in particular, is
an essential tool to study the electrostatic properties of surfaces at the
nanoscale: contrast in work function, trapped or injected charge, charged
adsorbates [3, 4]. The measured potential, however, is not a local quantity. It is
a weighted average over a region of the size of the tip and of the tip–sample
distance, set by the geometry of the tip, of the dielectric film and of the
substrate. To give the measurements a quantitative value, for example to obtain
the surface charge density $\sigma_p(x, y)$ from a map $V^\mathrm{KPFM}(x, y)$, this
average has to be computed.

For flat samples this is well established: the signal is the convolution of the
charge with a transfer function of the tip, and it can be inverted [5, 6]. Real
surfaces are not flat. The topography changes the tip–sample distance and the
dielectric geometry under the tip. It therefore changes the signal even where the
charge is uniform, and it can create contrast where there is no charge at all.
Any quantitative study of the KPFM signal must include the topography, either to
compute its effect or to show that it can be neglected.

A problem of current interest is contact electrification (triboelectric
charging). The charge transferred when two surfaces touch and separate forms
nanoscale mosaics of both signs [16], and its mechanism is still debated [17].
The roughness of the surface is known to play an important role: samples of the
same material, for example, order spontaneously into a triboelectric series as
repeated contacts change their surface at the nanoscale [18]. KPFM is one of the
few tools that can map this charge. Since the topography matters for the charging
itself, and contact and rubbing change it, the two contributions to the signal
appear together, and separating them requires a model that includes both.

kpfm-bem computes $V^\mathrm{KPFM}$ in AM and FM detection for a given topography
$h(x, y)$ and charge $\sigma_p(x, y)$: with a full boundary-element solution, and
with faster expansions in the topography. It is meant as the forward model for
quantitative KPFM and for the inverse problem, the recovery of $\sigma_p$ from
$V^\mathrm{KPFM}$ and the topography.

---

## 1. The electrostatic problem

**Physical model.** KPFM on an insulating sample measures the electrostatic
interaction between a conducting tip and charges at the surface of a dielectric
film that lies on a conducting substrate. Examples are charge domains injected or
deposited on polymer films such as PMMA [5, 6], or charged adsorbates. The model
rests on the following assumptions.
- **Electrostatics.** The tip oscillation and the bias modulation (kHz to MHz) are
  slow compared with the time light takes to cross the system (micrometres). The
  fields are therefore quasi-static: the potential obeys Laplace's equation away
  from the charges, and every conductor is an equipotential [1, ch. 1].
- **Linear dielectric.** The film is homogeneous, isotropic and linear,
  $\mathbf{D} = \varepsilon_0\varepsilon_r\mathbf{E}$, with a constant $\varepsilon_r$
  [1, §4.3]. At its surface the potential is continuous, and the normal
  displacement jumps by the free surface charge [1, §4.4].
- **Grounded substrate.** The film lies on a conducting electrode at ground
  potential, the plane $z = 0$. The potential vanishes far from the tip. The
  cantilever and the rest of the set-up are not modelled; the tip is a sphere or a
  sphere-and-cone of finite length.
- **Charge only at the surface.** An insulating film has no mobile carriers, so no
  space charge forms in it. Injected or deposited charge stays trapped at, or very
  near, the surface [5, 6]. The model represents it as a sheet $\sigma_p(x, y)$ on the
  interface.
  - A charge trapped at a depth small compared with the tip–sample distance and the
    tip radius is described by the same sheet, to a good approximation.
  - A distribution in depth cannot be recovered from a single map
    $V^\mathrm{KPFM}(x, y)$ anyway: such a map determines at most one function of
    $(x, y)$ [6].
  - Since the problem is linear, a bulk charge could be added by superposition, but
    this is not implemented.
- **Contact potential.** The work-function difference between tip and electrode
  acts as a constant bias. It enters as the offset $V_\mathrm{CPD}$ [3, 4].
- **Tip position.** In the measurement, the topography feedback keeps the tip at a
  set distance from the surface. The model places the apex at a fixed gap $d$
  above the surface point below the tip axis.

**Geometry.**
- A grounded electrode occupies $z < 0$.
- A homogeneous, linear dielectric film of relative permittivity
  $\varepsilon_r$ lies on it, with no charge in its bulk.
- Its upper surface, the interface with the vacuum (permittivity $\varepsilon_0$),
  is $z = t + h(x, y)$. Here $t$ is the mean thickness and $h$ the topography,
  measured from the mean surface $h = 0$.
- A surface charge of projected density $\sigma_p(x, y)$ lies on that interface.
- A conducting tip, a body of revolution with a vertical axis, has its apex at
  height $d$ (the gap) above the surface point below it: at
  $z_\mathrm{tip} = t + h(\mathbf r_\mathrm{tip}) + d$ over the scan position $\mathbf r_\mathrm{tip}$.

**What is measured.** The KPFM controller nulls the electrostatic force (AM) or its
vertical gradient (FM) at the modulation frequency [3, 4]. With the tip at bias $V$,
the electrostatic energy of the system is quadratic in $V$ [1, §1.11, §4.7]. The
term linear in $V$ comes from the interaction of the tip with $\sigma_p$. The
compensation voltages are

$$V_\mathrm{AM} = V_\mathrm{CPD} + \frac{\partial_{z_\mathrm{tip}} \int \sigma_p\,\Phi\,d^2r}{\partial_{z_\mathrm{tip}} C}, \qquad
V_\mathrm{FM} = V_\mathrm{CPD} + \frac{\partial^2_{z_\mathrm{tip}} \int \sigma_p\,\Phi\,d^2r}{\partial^2_{z_\mathrm{tip}} C},$$

with $\Phi(r)$ the potential at the point $r$ of the sample surface when the tip is
at 1 V, the electrode is grounded and there is no charge. By Green's reciprocity
theorem [1, ch. 1], $-\int\sigma_p\Phi\,d^2r$ is the charge that $\sigma_p$ induces on the
grounded tip. Both
signals are therefore linear in $\sigma_p$:

$$V_m - V_\mathrm{CPD} = \int \sigma_p(\mathbf r)\, \omega_m(\mathbf r_\mathrm{tip}, \mathbf r)\, d^2r, \qquad m = \mathrm{AM}, \mathrm{FM},$$

with response kernels (charge-weighting functions) $\omega_m$ that depend only on the geometry: the tip, the film and
the topography. The program solves the *auxiliary problem* (tip at 1 V, no charge)
and its derivatives in $z_\mathrm{tip}$, from which $C$, $C'$, $C''$ and $\omega_m$ follow, and then
applies the kernels to $\sigma_p$.

**Two results.** Every tip position gives:
- $V_B$, the flat film ($h = 0$ everywhere, tip at $t + d$), with the same projected
  charge;
- $V_\mathrm{rough}$, the rough film, tip at $t + h(\mathbf r_\mathrm{tip}) + d$.

The difference $V_\mathrm{rough} - V_B$ is the effect of the topography.

**Charge convention.** $\sigma_p$ is the charge per unit of projected area
(`CHARGE_DENSITY_REFERENCE = "projected"`). With `"surface"`, the input is per
unit of actual area and is converted once to
$\sigma_p = \sigma_S\sqrt{1+|\nabla h|^2}$ ($\sigma_S$: charge per unit of actual area), with the gradient of the real topography.
$V_B$ and $V_\mathrm{rough}$ then carry the same projected charge $\sigma_p$, so
their difference is the effect of the geometry alone with both conventions.

---

## 2. From the auxiliary problem to V_KPFM

**Boundary integral formulation.**
- The ground plane is eliminated with an image [1, ch. 2]: the Green function is
  $G = 1/(4\pi|x-y|) - 1/(4\pi|x-y^*|)$, with $y^*$ the mirror of $y$ in $z = 0$.
- **The film as a sheet of charge.** A dielectric acts on the field only through the
  bound charge of its polarization $\mathbf{P} = \varepsilon_0(\varepsilon_r - 1)\mathbf{E}$:
  a volume density $-\nabla\cdot\mathbf{P}$ and a surface density
  $\mathbf{P}\cdot\mathbf{n}$ [1, §4.1–4.3]. In the auxiliary problem the film holds no
  free charge, so $\nabla\cdot\mathbf{D} = 0$. With a constant $\varepsilon_r$ this
  gives $\nabla\cdot\mathbf{E} = 0$, and hence $\nabla\cdot\mathbf{P} = 0$: there is no
  bound charge inside the film, only on its surfaces.
  - On the lower face the film touches the grounded electrode. The bound charge there
    lies on the plane $z = 0$, together with the charge induced on the electrode, and
    the image accounts for the total charge of that plane.
  - On the upper face, the interface, the bound charge is a sheet of density $\mu$.
    The film is not removed, but its effect on $\Phi$ and $\mathbf{E}$ is that of this
    sheet, in the whole region $z > 0$, inside the film as well as above it. $\Phi$
    can therefore be computed with Coulomb's law in vacuum, from the charge on the
    tip and the sheet. The film still enters in two ways:
    - through $\mu$, which is unknown: it depends on the field, which it contributes
      to create, and on $\varepsilon_r$. It is found from the condition at the
      interface below;
    - inside the film, $\mathbf{D} = \varepsilon_0\varepsilon_r\mathbf{E}$, not
      $\varepsilon_0\mathbf{E}$. This is what enters the interface condition, and
      also, for example, the energy density of the field in the film.
- **Potential.** The potential, at any point with $z > 0$, is the sum of the Coulomb
  contributions of the charge on the tip and of the sheet (a *single-layer
  potential*):
  $$\Phi(x) = \frac{1}{\varepsilon_0}\left[\int_\mathrm{tip} G(x, y)\, q(y)\, dS_y +
  \int_\mathrm{interface} G(x, y)\, \mu(y)\, dS_y\right],$$
  with $q$ the free charge density on the tip.
- **Conditions.** Let $\mathbf{n}$ be the unit normal of the interface pointing into
  the vacuum, and $\partial_n = \mathbf{n}\cdot\nabla$ the derivative along it, so
  that $E_n = -\partial_n\Phi$ is the normal component of the field. The two sides of
  the interface are denoted $+$ (vacuum) and $-$ (film). Three conditions must hold:
  $\Phi = 1$ V on the tip, $\Phi$ continuous across the interface, and the normal
  displacement $D_n = -\varepsilon\,\partial_n\Phi$ continuous across it (there is no
  free charge on the interface in the auxiliary problem).
  - The potential of a sheet of charge is continuous across the sheet, whatever its
    density, so the second condition holds by construction [2, ch. 6].
  - Its normal derivative is not [2, ch. 6]:
    $$\partial_n\Phi^\pm = \frac{1}{\varepsilon_0}\left[\mp\tfrac{1}{2}\mu + K'\mu + K'_{st}\,q\right].$$
    The term $\mp\mu/2$ is the field of the sheet next to the point: by Gauss's law,
    $\mu/(2\varepsilon_0)$ on each side, pointing away from the sheet, so the normal
    field jumps by $\mu/\varepsilon_0$. The terms $K'\mu$ and $K'_{st}q$ are the normal
    derivatives of the potential of the rest of the sheet (the *adjoint double-layer
    operator* $K'$, a principal-value integral) and of the tip charge.
  - Continuity of the normal displacement, $1\cdot\partial_n\Phi^+ =
    \varepsilon_r\,\partial_n\Phi^-$, then reads
    $$-\tfrac{1}{2}\mu + K'\mu + K'_{st}\,q = \varepsilon_r\left(\tfrac{1}{2}\mu + K'\mu + K'_{st}\,q\right).$$
- **Equations.** Two unknowns and two equations remain:
  - **Tip:** the potential is 1 V, $\;A_{tt}\,q + A_{ts}\,\mu = \varepsilon_0$, with
    $A_{tt}$ and $A_{ts}$ the single-layer integrals of the tip and of the sheet,
    evaluated on the tip.
  - **Interface:** rearranging the condition above,
    $$(I + 2\lambda K')\,\mu + 2\lambda K'_{st}\,q = 0, \qquad
    \lambda = \frac{\varepsilon_r - 1}{\varepsilon_r + 1}.$$
    The factor $\lambda$ goes from 0 (no film, $\mu = 0$) to 1 (a conductor); it is
    the same factor as in the image of a point charge in front of a flat dielectric,
    $-\lambda q$ [1, §4.4]. The sheet density is thus proportional to the normal field
    at the interface, without the jump: $\mu = 2\lambda\varepsilon_0 \bar E_n$, with $\bar E_n$ the normal field of the tip and of the rest of the sheet.
  - The interface equation is an integral equation *of the second kind*: the unknown
    $\mu$ appears outside the integral (the term $I\mu$) as well as inside it. Such
    equations remain well conditioned when the mesh is refined, unlike equations in
    which the unknown appears only inside the integral [2, 8].
- The tip is a conductor, so no condition is needed inside it.

**Kernels by the adjoint method.** The derivatives in $z_\mathrm{tip}$ are those of the
*discrete* system with respect to a rigid vertical displacement of the tip. They
are obtained analytically (3D solver) or from a 7-point finite difference [10] of the
discrete system with frozen quadrature rules (axisymmetric solver). One transposed
solve with the tip areas as right-hand side gives the kernels:

$$\omega_\mathrm{AM} = -f_f\, y'/C', \qquad \omega_\mathrm{FM} = -f_f\, y''/C'', \qquad A_0^T y = (\text{tip areas}),$$

with $f_f = 2/(1+\varepsilon_r)$ the transmission factor of a charge bound to the
interface. A single LU factorization therefore gives $C$, $C'$, $C''$ and both
kernels.

**Equilibration.** The tip rows of the matrix (potentials, ~$10^{-10}$ m) are
scaled by $1/R$ to balance them with the interface rows. The axisymmetric solver
also equilibrates rows and columns with the scale of $A(0)$. Without this its
condition number was ~$10^{10}$, which put up to 1.7 % of rounding noise on the FM
kernel at the axis; with it, the condition number is ~450.

---

## 3. The flat film: axisymmetric solver

For a flat film the problem is axisymmetric and is solved as a body of revolution
(`bem/axisymmetric.py`):
- **Rings.** Every panel is a ring. The azimuthal integrals are exact (complete
  elliptic integrals, as for the potential of a charged ring [7]).
- **Meridians.** The meridian integrals use Gauss rules [10] graded towards the
  closest point, which also handles the logarithmic self-singularity [12].
- **Discretization.** The unknown densities are replaced by a finite number of
  values, which turns the integral equations into a linear system.
  - *Tip: constant elements.* The charge $q$ is taken as constant on every ring, one
    unknown per ring. The condition $\Phi = 1$ V is imposed at one point of every ring
    (*collocation*), the area-weighted centroid, which makes the error of second
    order in the ring size, as in the midpoint rule.
  - *Interface: Nyström method [8].* The unknowns are the values of $\mu$ at the 6
    Gauss–Legendre nodes of every ring, and the integrals over the interface are
    replaced by the Gauss rule on those same nodes,
    $\int G\mu\,dS \approx \sum_j w_j\, G(x, y_j)\,\mu(y_j)$. The interface
    condition is imposed at every node. For rings close to the observation point,
    where the kernel is peaked, $\mu$ is interpolated by the polynomial through its 6
    values and integrated with a graded rule. The method is of high order: on the
    flat interface $\mu$ is smooth, and 6 nodes resolve it well within each ring.
  - *Ring sizes.* With $\ell = \sqrt{2Rd}$, the rings of the tip are at most
    $0.05\sqrt{\ell^2 + s^2}$ long, with $s$ the arc length from the apex, and are
    refined further towards corners of the profile (the rim of a flat lid), where the
    charge density is singular. The rings of the interface are at most $0.2\sqrt{\ell^2 + r^2}$ wide. Both
    are small under the apex and grow with the distance from it.
  - *Extent.* The interface ends at 50 µm, or at 5 times the cone length if that is
    larger; beyond it $\mu$ is neglected.
- **Cost.** A few hundred unknowns and milliseconds per solve.

**Accuracy.** Against the exact sphere–plane image series ($\varepsilon_r \to \infty$) [7] and
a layered-film solution by the method of fundamental solutions [15], the error is
≤ 0.02 % for $d/R$ between 0.47 and 0.01 (`kpfm-bem validate axisymmetric`).

**Sum rule of the far kernel.** The signal is linear in the charge,
$V^\mathrm{KPFM} = \int \omega_m\sigma_p\,d^2r$, so a uniform charge gives $\sigma_p\int \omega_m\,d^2r$.
That value is known exactly:
- A uniform charge $\sigma_p$ on an infinite film over the grounded electrode is a
  parallel-plate capacitor: the field is $\sigma_p/(\varepsilon_0\varepsilon_r)$ inside
  the film and zero above it, and the whole region above the film is at the
  potential $V_s = \sigma_p t/(\varepsilon_0\varepsilon_r)$.
- A tip biased at $V_s$ changes nothing: it is already at the potential of its
  surroundings, no charge is induced on it, and it feels no force at any height.
  KPFM therefore measures exactly $V_s$, in AM and in FM, for any tip.
- Hence $\int \omega_m\,d^2r = t/(\varepsilon_0\varepsilon_r)$ for any tip shape. This *sum
  rule* checks the kernel computed by the solver, including its far tail.

Far from the tip a charge and its image in the electrode act as a dipole, so $\omega_m$
decays as $1/r^3$, and the integral up to a radius $W$ differs from its limit by a
term proportional to $1/W$. The limit is extrapolated as $a + b/W$ from $W$
between 60 and 90 % of a 400 µm domain, where the kernel of the cone has reached its
$1/r^3$ form. The solver satisfies the rule to better than $10^{-6}$ for the sphere
and for the cone in FM, and to 0.005 % for the cone in AM
(`kpfm-bem validate axisymmetric`). In AM the cone makes the kernel very
long-ranged. For a 10 µm cone over a 750 nm film, the integral overshoots, to 120 %
of its limit at $W$ = 10 µm and still 104 % at 100 µm: the kernel changes sign
between 10 and 20 µm, and reaches its $1/r^3$ form only beyond ~100 µm. The AM
signal therefore depends on the charge tens of micrometres away.

**Uses.**
- $V_B$: the kernel at the gap $d$ on a grid of offsets
  (±`KERNEL_HALF_WIDTH_NM`, `KERNEL_N` nodes), correlated with the charge.
- The local flat references $V_A(h)$ (film at height $h$, tip at $h + d$), stored
  as a polynomial in $h$ (`FLAT_CACHE_*`).
- The vertical spectroscopy, which solves both at every gap.

---

## 4. The full BEM

### 4.1 Decomposition

The rough sample is solved in 3D at every tip position, as a difference:

$$V_\mathrm{rough} = V_B + [V_A(h_p) - V_A(0)] + \Delta V_\mathrm{pair}, \qquad h_p = h(\mathbf r_\mathrm{tip}).$$

- **The pair.** $\Delta V_\mathrm{pair}$ is the rough sample minus the flat film at
  the local height $h_p$, both solved in 3D with the same tip mesh and the same
  sample mesh. Each 3D solve alone has a discretization error of ~0.3 % (production
  mesh on a flat film). Under the tip the two geometries differ only by $h - h_p$,
  so their errors cancel and the pair is accurate to ~0.01–0.02 %.
- **The flat parts** come from the axisymmetric solver. $V_A$ enters only through
  the difference $V_A(h_p) - V_A(0)$, so the error of its polynomial largely
  cancels, and a flat sample gives $V_\mathrm{rough} = V_B$ exactly.
- **The C parts.** The same decomposition gives $C$, $C'$ and $C''$.

### 4.2 Sample mesh

- **Interpolation of the raster.** The topography is known only at the pixels, but
  the mesh needs the surface, its slope and its curvature everywhere: the panels are
  curved, and $K'$ depends on the normal. The surface is the bicubic spline through
  the pixel values [10, 11]: a cubic polynomial in $x$ and $y$ in every pixel, with
  slope and curvature continuous across the pixel edges.
  - *Test.* The surfaces are analytic, 2–5 nm high and 5–30 nm wide, of the kinds
    described in the [user manual, §1.4](manual/user_manual.md#14-topography). The
    charges are Gaussian distributions 5, 20 and 100 nm wide. For each surface, $C'$,
    $C''$ and $V_\mathrm{rough}$ in AM and FM are computed twice with the same mesh:
    on the exact surface, and on the spline through its values on a raster. The two
    differ by ≤ 0.002 % with 2 nm pixels, ≤ 0.013 % with 4 nm, and up to 0.5 % with
    8 nm, where the pixels no longer resolve the narrowest features (development study,
    not part of the test suite).
- **Surface.** Around the tip the rough surface is brought smoothly to the mean
  surface, $z = t + w(r)\,h$, with $w = 1$ up to `BEM_ROUGH_INNER_NM` (150 nm),
  $w = 0$ beyond `BEM_ROUGH_OUTER_NM` (300 nm) and a cosine transition in between.
  - Truncating the topography at 300 nm changes $V_\mathrm{rough}$ by 0.075 % (100 nm: 0.51 %,
    200 nm: 0.13 %; development study, not part of the test suite).
- **Quadtree.** The mesh is a quadtree of square pixel blocks, anchored to the pixel
  that contains the tip, so that the mesh relative to the tip depends only on the
  position of the tip inside its pixel.
  - The block size is at most $\kappa\sqrt{\ell^2 + r^2}$, with
    $\kappa$ = `PIXEL_KAPPA` = 0.15, $r$ the distance to the tip and
    $\ell = \sqrt{2R\,d_\mathrm{min}}$ the size of the apex region
    ($d_\mathrm{min}$: minimum tip–surface distance).
  - The rule holds over the whole rough region, up to `BEM_ROUGH_OUTER_NM` (300 nm).
    Beyond it, where the surface is the mean plane, blocks may grow as $0.8\,r$. The
    largest blocks are `PIXEL_MAX_BLOCK_NM` (256 nm) within 1200 nm and
    `PIXEL_FAR_MAX_BLOCK_NM` (2048 nm) beyond.
  - **Domain.** The mesh extends to `BEM_SAMPLE_RADIUS_NM` (`"auto"`: 1200 nm for
    the sphere, the cone length for the sphere with cone; larger with a charge raster,
    section 6.1). Beyond it nothing is
    meshed: the far sample enters only through $V_A(h_p)$, as a flat film at the
    local height $h_p$, whereas the real sample there is at the mean height 0. The
    error of the truncation is therefore the effect of a height offset $h_p$ beyond
    the domain.
    - For the sphere it is negligible at 1200 nm.
    - With a cone the domain must be much larger. The cone is long and wide: its
      surface faces the sample over a region of several micrometres, and in AM a
      large part of the force acts on it. AM therefore feels the height of the
      sample far from the apex; FM, dominated by the apex, is much less sensitive.
      For example, with a 10 µm cone, a Gaussian bump 3 nm high and 15 nm wide and a
      Gaussian charge 15 nm wide, a 1200 nm domain would change $V_\mathrm{rough}$
      by up to 0.25 % in AM (6.5 % of the roughness effect) and 0.09 % in FM;
      2400 nm by 0.09 % and 5000 nm by 0.02 % in AM. The default domain, the cone
      length, brings this below 0.01 %. It costs little, since beyond 1200 nm the
      blocks grow to `PIXEL_FAR_MAX_BLOCK_NM` (2048 nm).
- **Curved panels.** Each block is a piece of the spline surface itself, not a flat
  facet. The panels therefore follow the surface exactly, and blocks of different
  sizes fit together without gaps even where they do not share corners.
  - *Unknowns.* On every panel the density $\mu$ is constant. The interface
    condition is imposed at one point, the centre of the block lifted onto the
    surface (collocation), with the normal of the surface there.
  - *Quadrature points.* The integrals over a panel use Gauss points of the square
    block, lifted onto the surface. Their weights include the factor
    $\sqrt{1 + |\nabla h|^2}$ (the Jacobian), which converts an element of the
    projected square into the element of surface above it.
  - *Rule by distance.* The number of quadrature points depends on the distance
    $|\mathbf{x} - \mathbf{y}_c|$ from the collocation point $\mathbf{x}$ to the
    centre $\mathbf{y}_c$ of the source panel, compared with the block side $s$.
    Near panels need more points, because the kernels vary strongly across them:
    - $|\mathbf{x} - \mathbf{y}_c| < 2s$: the panel is divided into 4×4 sub-blocks
      with 3×3 Gauss points each (144 points);
    - $2s \le |\mathbf{x} - \mathbf{y}_c| < 6s$: 3×3 Gauss points;
    - $|\mathbf{x} - \mathbf{y}_c| \ge 6s$: a single point, the centre of the
      panel, with the true area of the curved panel.

    The image of the panel in the electrode is treated in the same way, with its
    own distance.
  - *Self term.* On its own panel the kernels are singular at the collocation
    point: they grow as $1/r$ for the potential and as $1/r^2$ for $K'$. In polar
    coordinates centred there, the area element $\rho\,d\rho\,d\theta$ cancels the
    $1/r$, and the integrand becomes smooth. The square is split into four
    triangles, one per side, each integrated with 6×6 Gauss points in $\rho$ and
    $\theta$ [12]. For $K'$ the numerator $\mathbf{n}\cdot(\mathbf{y}-\mathbf{x})$
    is of order of the curvature times $\rho^2$ near the point, so its kernel also
    behaves as $1/r$ and the same rule applies. On a flat panel this numerator
    vanishes and the self term of $K'$ is zero; on a curved panel it is set by the
    curvature, which is one reason why the curvature of the surface must be
    continuous.
- **Charge.** The kernel is constant on each panel (one unknown per panel), so
  the free charge enters only through the charge of each block,
  $Q_j = \int_\mathrm{block} \sigma_p\,d^2r$, with $\sigma_p$ the projected density over the
  projected square of the block (section 1). It is computed according to the type
  of charge:
  - *analytic charges* (Gaussian, disk, …): with 4×4 sub-blocks and 3×3 Gauss
    points in each;
  - *a point charge*: all of it goes to the block that contains it;
  - *a charge raster* (`CHARGE_FILE`): between the pixel centres the density is the
    bilinear interpolant of the pixel values, as everywhere in the program. The
    integral over each block is performed analytically.

### 4.3 Tip mesh

- **Shapes.** The tip is a body of revolution:
  - a sphere;
  - or a sphere with a tangent cone and a closed top (a cap tangent to the cone, or
    a flat lid).
- **Mesh.** The tip is covered with nearly equilateral triangles arranged in rings
  around the axis. As on the sample, the panels are curved:
  - *Exact surface.* Each flat triangle serves only as a parameter domain. Its
    quadrature points (a 7-point rule for triangles) and its collocation point (the
    image of its centroid) are projected onto the exact surface of the tip
    (sphere, cone or lid), and the weights include the area factor of that
    projection.
  - *Unknowns.* The charge density $q$ is constant on each panel, and
    $\Phi = 1$ V is imposed at its collocation point.
  - *Self term.* In polar coordinates about the collocation point on the curved
    panel, as on the sample.
  - *Neighbouring panels of the tip.* When two panels of the tip are closer than
    about twice the sum of their sizes, the 7-point rule on the source panel is not
    accurate enough.
    The source triangle is then divided into 4 triangles, each of them again into
    4, and the 7-point rule is applied on each of these 16 *children*
    (112 points). Only the direct interaction needs this: the image in the
    electrode is far from the tip.
  - *Tip–sample pairs.* A sample block whose centre is closer to a collocation
    point of the tip than 3 block sides is integrated on $m \times m$ sub-blocks,
    with sub-blocks no larger than 0.4 times that distance ($m \le 16$). This
    matters at small gaps, where the blocks under the apex are not small compared
    with the tip–sample distance. As between sample panels, pairs farther apart
    than 6 panel sizes use a single point.
  - *Panel size.*
    $\min(0.25\,d_\mathrm{min} + 0.25\,s,\; 0.8\,\rho,\; 0.5\,(d_\mathrm{min} + z(s)))$,
    with $s$ the arc length from the apex, $\rho$ the azimuthal radius of curvature
    and $z(s)$ the height above the apex; coarser above 300 nm on the cone.
- **Accuracy.** Against the axisymmetric solver: ≤ 0.044 % in $C'$ and $C''$ for
  the sphere and the sphere with cone, gaps from 7 to 0.5 nm, cones from 150 nm to
  10 µm.

---

## 5. Perturbative methods

### 5.1 Expansion about the local flat film

The perturbative methods use the same decomposition as the full BEM, with the pair
replaced by its expansion in the deformation $f = w\,h - h_p$ of the surface
relative to the local plane, with $w$ the taper of section 4.2:

$$V_\mathrm{rough} = V_B + [V_A(h_p) - V_A(0)] + V^{(1)}[f] + V^{(2)}[f] + \dots$$

$f$ is small under the tip and equals $-h_p$ far from it, so the expansion parameter
is the topography under the tip relative to the gap and the tip radius.

**First order.** It is the derivative of the auxiliary problem with respect to the
shape of the surface, called the *shape derivative* in the mathematical literature
[9, 13]. Since the surface is a graph, $z = t + h(x, y)$, it is simply the functional
derivative with respect to $h$, evaluated at the local flat film and applied to the
deformation $f$. The result is therefore linear in $f$: an integral of $f$ times
fields of the flat problem. The derivation is given in [19].

The signals of section 1 are quotients, $V_\mathrm{AM} - V_\mathrm{CPD} = u_1'/C'$ and
$V_\mathrm{FM} - V_\mathrm{CPD} = u_1''/C''$, with $u_1 = \int\sigma_p\Phi\,d^2r$ and the primes
derivatives with respect to the tip height. The first order therefore needs the
changes $\delta u_1$ and $\delta C$ that the deformation $f$ causes at a fixed tip
height. Let:
- $\mathbf E_\mathrm{tip}$ be the field of the tip at 1 V over the flat film. It is computed with the
  BEM of section 4 for a flat sample (the same tip mesh and quadtree), at each tip
  height;
- $\mathbf E_q$ be the zeroth-order field of the charge: its field in the flat film, from the
  image series of a charge on a film over a grounded electrode [7], plus the field
  of the charges it induces on the grounded tip, from the same flat BEM solution.

Then

$$\delta u_1 = -\Big[(\varepsilon-\varepsilon_0)\int f\,(\mathbf E_{q,\parallel}\cdot\mathbf E_{\mathrm{tip},\parallel} + E_{q,z} E_{\mathrm{tip},z}/\varepsilon_r)\,d^2r + f_f \int \sigma_p f E_{\mathrm{tip},z}\,d^2r\Big],$$

$$\delta C = \int f\,(\varepsilon-\varepsilon_0)\,(|\mathbf E_{\mathrm{tip},\parallel}|^2 + E_{\mathrm{tip},z}^2/\varepsilon_r)\,d^2r.$$

The signals need the derivatives of these changes with respect to the tip height.
They are computed at the 7 tip heights $d + k\,\Delta$, $k = -3, \dots, 3$, with
$\Delta = 0.08\,d$ ($\delta u_{1,k}$, $\delta C_k$), and differentiated with the 7-point
stencils of the first and second derivative, as in section 2 [10]. These give
$\mathcal D_m$, the derivative that defines each signal, $\mathcal D_\mathrm{AM} = \partial_{z_\mathrm{tip}}$
and $\mathcal D_\mathrm{FM} = \partial^2_{z_\mathrm{tip}}$, so that
$V_m - V_\mathrm{CPD} = \mathcal D_m u_1/\mathcal D_m C$. Expanding the quotient in
powers of $f$, with the superscript $(n)$ for the order ($u_1^{(1)} = \delta u_1$,
$C^{(1)} = \delta C$), the first order is

$$V_m^{(1)} = \frac{\mathcal D_m u_1^{(1)} - V_m^{(0)}\,\mathcal D_m C^{(1)}}{\mathcal D_m C^{(0)}}, \qquad m = \mathrm{AM}, \mathrm{FM},$$

with $V_m^{(0)}$ the flat-film signal (without $V_\mathrm{CPD}$) and
$\mathcal D_m C^{(0)}$ the flat $C'$ or $C''$. Both parts
of $f$ ($w\,h$ and $-h_p$) are integrated with the same discretization, as in the
pair of the full BEM. Separating $-h_p$ with an axisymmetric response instead gave
errors of up to 9 % in $C''$.

**Second order.** It is the second functional derivative, quadratic in $f$. It uses
the surface form of the second shape derivative [13], derived in [19]:
- The deformation acts on the flat problem through equivalent interface sources, a
  charge layer $s_1 = (\varepsilon_d - \varepsilon_a)\nabla\cdot(f\nabla\phi_0)$ and
  a dipole layer $j_1 = -f\,[\partial_z\phi_0]$.
- Their fields in the flat system (film plus grounded tip) give the second-order
  terms through a bilinear form $R[f;\phi]$.
- With $u_1^{(2)}$ and $C^{(2)}$ these second-order changes, the next order of the
  quotient is

  $$V_m^{(2)} = \frac{\mathcal D_m u_1^{(2)} - V_m^{(1)}\,\mathcal D_m C^{(1)} - V_m^{(0)}\,\mathcal D_m C^{(2)}}{\mathcal D_m C^{(0)}}.$$

**Tests.** The perturbative methods were tested in the following way:
- *First order.* A single pixel of the surface is raised and lowered, and the
  change of $C$, $C'$ and $C''$ is computed with the full BEM by finite
  differences. It agrees with the first-order kernel to 0.02–0.25 % (development
  study, not part of the test suite).
- *Second order, complete.* With the tip, the quadratic part of the full BEM is
  obtained by fitting full-BEM results at three amplitudes of the topography. The
  second order agrees with it to 0.1–1.2 % rms of its maximum, a difference set by
  the numerical errors of both calculations and of the fit (development study).
- *In the test suite.* `kpfm-bem validate perturbative` compares both orders with the full
  BEM on a Gaussian bump (3 nm high, 15 nm wide) next to a disk charge, at 36 tip positions
  (section 7):
  - Both methods are run at $\pm A$ and $\pm A/2$. The odd part of the effect,
    $[E(a)-E(-a)]/2 = L\,a + T\,a^3$, has no even terms, and the even part,
    $[E(a)+E(-a)]/2 = Q\,a^2 + Q_4\,a^4$, no odd ones. Each is fitted at the two
    amplitudes.
  - *Linear part.* The first order reproduces the $L$ of the full BEM to ~1 % of
    max$|L|$ for $V$ and to 0.1–0.2 % for $C$, $C'$ and $C''$.
  - *Quadratic part.* The second order reproduces the $Q$ of the full BEM. For $C$, $C'$ and $C''$ the two agree to ≤ 0.2 % rms of max$|Q|$. For
    $V$ the quadratic part is only ~1.5 % of the effect in this case, and the two methods
    differ in it by a few µV (~1.5 % rms of max$|Q|$, ~0.1 % of the effect), the
    difference of their discretizations.
  - *Whole effect at amplitude $A$.* The second order differs from the full BEM by
    ≤ 1.3 % of the maximum effect in $V$ and 2 % in $C''$, against 2.5 % and 21 % for
    the first order. The test requires ≤ 1.5 % of the effect, or a fifth of the error of
    the first order; the comparison with the first order is reported, not required. Here
    the second order improves on the first, as expected while the expansion converges. It
    is not guaranteed in general: at large slopes or amplitudes
    the higher orders take over (see the limits in slope in the
    [user manual, §5.4](manual/user_manual.md#54-limits-in-slope-which-method-to-use)).

### 5.2 Implementations

The four perturbative methods evaluate the formulas of section 5.1; they differ in how they
compute the integrals over the sample.

Most of these integrals are *correlations*: a map on the sample (the charge, the topography or
a product of them) is multiplied by a kernel that is fixed in the frame of the tip, and summed,
$X(\mathbf r_\mathrm{tip}) = \sum_{\mathbf u} a(\mathbf r_\mathrm{tip} + \mathbf u)\,k(\mathbf u)$, where
$\mathbf r_\mathrm{tip}$ is the scan position and $\mathbf u$ runs over a grid. Computed point by point,
an image costs (number of scan points) × (number of kernel nodes) operations. The fast Fourier
transform (FFT) gives the correlation at all scan points at once, at a cost of order
$N\log N$ for a grid of $N$ nodes [11]. The FFT computes the correlation as if the
map were repeated periodically, so near an edge the copy of the image beyond it would
contribute [11]. The maps are therefore extended with zeros over at least the reach of the
kernel, which moves the copies out of its reach. This removes the artificial copies, but it does
not tell what lies outside the raster: the result is that of a map equal to zero there. It is the
same assumption as in the full BEM, and section 6 describes how to correct it.

**`zero_order_fft`.** It computes only the flat film, $V_\mathrm{rough} = V_B$, and does not
use the topography. $V_B$ is the correlation of the charge with the flat-film kernel of
section 3, the same kernel as in the $V_B$ of the full BEM. It is computed at the nodes of a
grid, which depends on the scan points:
- *Regular points* (images, straight profiles). The grid step is the scan step divided by
  an integer, at most the 2 nm of the kernel grid, so that every scan point is a node.
  - If the scan step is a multiple of 2 nm, the grid is the kernel grid of the full BEM, and
    the result agrees with the $V_B$ of the full BEM to $10^{-9}$
    (test `test_zero_order_vs_full_bem` in `tests/test_solvers.py`). Both
    compute the same sum, so this checks the code, not the accuracy of the sum.
  - With another scan step (3 nm, for instance, gives a 1.5 nm grid), the charge is sampled
    at a different step. The result differs from the full BEM by the sampling error of the
    charge, small for a charge that is smooth on the scale of the step.
- *Irregular points* (a curved profile, scattered points). $V_B$ is computed on a grid of
  2 nm and interpolated at each point with the cubic spline through the grid values.

A point charge is not sampled on a grid: its $V_B$ is evaluated at each point as in the full
BEM.

**`first_order_real_space`.** It integrates $\delta u_1$ and $\delta C$ point by point on the
quadtree of the full BEM (section 4.2), with 6×6 Gauss points per block in the rough zone and
3×3 beyond. It is slow and serves as the reference for the FFT version.

**`first_order_fft`.** The charge and the topography are sampled on a grid of step
`FIRST_ORDER_FFT_DELTA` × pixel (half a pixel by default; the charge is averaged over 8×8
sub-samples per cell). The integrals of section 5.1 are split into four parts:
- *Rough zone* (300 nm around the tip, where $f = w\,h - h_p$ with the taper $w$ of
  section 4.2). The products of $w\,h$ with the film field of the charge and with the tip
  field are correlations, computed by FFT.
- *The $-h_p$ part.* Beyond the rough zone the surface is brought to $h = 0$, so
  $f = -h_p$ is a constant for each scan point. Its contribution is $h_p$ times an integral
  over the whole sample of the response to the charge. Since the flat system is
  axisymmetric, the response to a unit charge depends only on its distance to the tip axis;
  it is computed once, at ~180 distances, and interpolated. Its correlation with the charge
  gives the integral at every point.
- *Charges induced on the tip by the sample charge.* They are needed at every tip height of
  the stencil. They depend on charge far from the tip (the kernel decays slowly): truncating
  it at 150 nm gave errors of 12–16 % of the effect with a charge spread over the whole
  sample. The kernels therefore cover the full range, on the grid near the tip and on 4 nm
  cells far from it. They are compressed with the singular value decomposition (SVD) [10]: the
  kernel, a matrix (tip panel × grid node), is written as a short sum of products of a
  function of the panel and a function of the node, keeping only the terms above a tolerance.
- *Flat signal $V_m^{(0)}$.* The formulas of $V_m^{(1)}$ and $V_m^{(2)}$ contain $V_m^{(0)}$, the flat-film signal of
  the charge. It is the sum, over the charge, of the signal $\phi_1(r)$ of a unit point
  charge at a distance $r$ from the tip axis. Since the flat system is axisymmetric, $\phi_1$
  depends on $r$ only. It is computed once, at the same ~180 distances, and interpolated;
  its correlation with the charge gives $V_m^{(0)}$ at every scan point. By Green's reciprocity
  theorem [1], the charge that a unit point charge induces on the grounded tip equals minus
  the potential that the tip at 1 V creates at the position of the charge. $\phi_1$ is
  computed this way, with the same discrete flat system (tip mesh and matrix) as $C'$,
  $C''$ and the tip field. It is done in this way because the two terms of $V_m^{(1)}$
  cancel to a large extent, so that a small error in $\phi_1$ becomes a large error in the
  effect. An earlier $\phi_1$, computed with the deep images of the film lumped at a
  single point of the tip, was accurate for a sphere, but with a 10 µm cone it gave errors
  of ~8 % of the roughness effect in FM.

**`second_order_fft`.** It computes the first order as `first_order_fft` and adds the
quadratic term $R[f;\phi]$ of section 5.1. This term is more costly than the first order.
The first order is a single integral over the surface: each element of the deformation acts
on the tip by itself. The second order is a double integral: the deformation at one point
changes the field, through the film and through the tip, and this change acts on the
deformation at every other point. Computed directly on a 2 nm grid over ±200 nm around the
tip (~40 000 nodes), it would need ~10⁹ pairs of nodes at every scan point. The method
makes it affordable with a few ideas, each described in one of the items below:
- Only the surroundings of the tip need the double integral, because the integrand decays
  away from it. It is computed on a square window of half size $R$ around each scan point
  (`SECOND_ORDER_HALF_NM`, chosen automatically by default: *window size*). Beyond the
  window $f = -h_p$ is a constant, and its contribution is obtained from fields computed
  once per image (*far region*).
- The flat system has two parts with different symmetries. The film is invariant under
  translations, so its response is a multiplication in Fourier space (*film part*). The
  tip is not, but it moves with the window, so its response to the window is the same at
  every scan point and is computed once (*tip part*).
- The windows of all the scan points lie on one common grid (*window grid*), so the
  fields on it are computed once per image.
- The tip part, the most costly one, uses a coarse step away from the tip
  (*two-step window*).

The derivatives with respect to the tip height are taken from a few tip heights, as in the
first order (*vertical derivatives*). The items are:
- *Window grid.* Its step $d$ is the step closest to `SECOND_ORDER_DELTA_NM` (2 nm) that is
  commensurate with the spacing $s$ of the scan points: $d = s/n$ with $n$ the integer
  closest to $s$/2 nm when $s \ge 2$ nm, and $d = n s$ with $n$ the integer closest to
  2 nm/$s$ otherwise. For example, $s$ = 1.5625 nm and 2.94 nm give $d = s$, and
  $s$ = 5 nm gives $d$ = 2.5 nm. The windows of all scan points then lie on one common grid,
  so the fields on it are computed once per image.
- *Film part.* It involves products of $f$ with the fields on the window. Because the flat
  film is invariant under translations, its response is a simple multiplication in Fourier
  space. The products are transformed once (with zero padding), and the bilinear form is
  evaluated directly in Fourier space through Parseval's theorem (the integral of a product
  of two functions equals the sum over wave vectors of the product of their transforms
  [11]), so no inverse transform is needed.
- *Tip part.* The window is fixed in the frame of the tip, so the response of the tip to the
  sources on the window is a set of matrices that is computed once per tip height. Each scan
  point then needs only matrix–vector products, which are grouped over many points.
- *Far region.* Outside the window, $f = -h_p$ is constant for each point. The film field
  that a unit displacement ($f = 1$) of the whole grid produces is computed once per image;
  at each point it is multiplied by $-h_p$, after removing the part inside the window.
- *Two-step window.* The window is computed with a coarse step $m\,d$, where $m$ is the
  integer closest to `SECOND_ORDER_COARSE_NM`/$d$ (4 nm/$d$), and corrected near the tip with
  the fine step $d$:
  $Q = Q(m d, R) + Q(d, r) - Q(m d, r)$, with $r$ = `SECOND_ORDER_FINE_HALF_NM` (75 nm).
  This works because the integrands are smooth away from the tip. In addition, the
  interaction between two parts of the window far apart can be described with few numbers:
  in mathematical terms, those blocks of the quadratic form have low rank [14] (4–37 of 289 at
  a relative tolerance of $10^{-3}$), although the form as a whole has full rank. On the
  realistic image the two-step window is 1.9× faster and differs from the single-step
  window by 0.03 % rms (0.2 % max) of the effect in $V$ and ≤ 0.05 % in $C'$, $C''$. When
  $m < 2$, i.e. $d$ > 2.67 nm, the whole window is computed with the step $d$. With the
  rule above this happens only for a scan spacing between 2.67 and 3 nm (e.g. 2.94 nm,
  where $d = s$).
- *Window size* (`"auto"`). The second order is computed at a few pilot points with windows
  of 100, 150, 225, … nm (each 1.5 times the previous one). If the truncation error decays as
  $1/R^2$, the error of the window $R$ is $1.8\,|X(1.5R) - X(R)|$ (since
  $1/(1 - 1/1.5^2) = 1.8$). The search stops when this estimate is below 0.1 % of the
  first-order effect (`SECOND_ORDER_WINDOW_TOL`). The pilots are spread over the scan and include the point of most
  unusual height and the points of largest first-order effect, where the window error is
  largest. Two limits can stop the search before: a window may not reach beyond the charge
  raster (the last size tried is the largest that fits), and the window matrices may not use
  more than half of the available memory (counted with the steps actually used: the pilot
  step, and the two-step window of the image). The outcome is recorded as `second_order_window`
  in `run_summary.json` (status `within_tolerance`, `memory_limit`, `raster_edge`, or `fixed`
  for a window given by the user, with the last estimated error) and as
  `second_order_window_status` in `image.npz`, and a warning is printed when the tolerance
  was not reached. The tolerance is checked at the pilot points only, so `within_tolerance`
  is an estimate, not a bound.

  The estimate assumes a $1/R^2$ decay. In a real measured AFM image the roughness usually
  covers the whole raster, so every ring beyond $R$ still contains roughness that the
  window leaves out, and in a single image its contributions need not average out. On
  256 × 256 images of two-mode sinusoidal surfaces (400 nm field of view), the second
  order was computed with windows of ±225, ±338 and ±506 nm and compared with ±759 nm:
  the differences are 0.15–0.17 %, 0.08–0.09 % and 0.03–0.04 % of the effect in FM
  (≤ 0.02 % in AM). With these windows the error does not decay as $1/R^2$, so the
  estimate can be optimistic. Even so, it is small compared with the difference between
  the second order and the full BEM on the same images (0.5–1.9 % max, from the higher
  orders), so a tolerance of 0.1 % is enough. A smaller window error can be obtained by
  lowering `SECOND_ORDER_WINDOW_TOL` or by setting `SECOND_ORDER_HALF_NM` to a larger
  window, at a cost in time, since the window part grows as $R^2$.
- *Vertical derivatives.* They are taken from 5 tip heights by default (3 or 7 optional).
  The difference to the next smaller stencil (the inner 3, or the inner 5 with 7 heights) is
  returned as a check (`*_stencil_check_*`). It estimates the error of the vertical
  derivatives if those derivatives are smooth; it is not a bound, and it says nothing about
  the other errors of the second order.

---

## 6. Charge and topography outside the rasters

A measured raster covers a finite field of view, but $V^\mathrm{KPFM}$ at a tip position
depends on the charge far from it. The flat kernel $\omega_B(\rho)$ of section 3 gives the
contribution $\omega_B\,\sigma_p\,d^2r$ of the charge at a distance $\rho$ from the tip:
- Up to $\rho \sim t$, $\omega_B$ decays roughly as $1/\rho$, like the potential of a point
  charge.
- Farther away, the grounded electrode screens the charge: with its image it forms a
  dipole, whose potential decays as $1/\rho^3$.

The area at distance $\rho$ grows as $\rho$, so the far charge still counts. The table
gives the signal of a uniform charge on a disk of radius $R$ centred under the tip,
$\bar\sigma\int_{\rho<R}\omega_B\,d^2r$, as a fraction of the signal of the same charge over the
whole plane, $\bar\sigma\,t/(\varepsilon_0\varepsilon_r)$ (the sum rule below), on the flat
film (default film: 750 nm, $\varepsilon_r$ = 4.1; 7 nm gap). It is therefore the part of
the signal that comes from the charge within $R$ of the tip:

| $R$ | sphere, AM | sphere, FM | sphere + 10 µm cone (default), AM | sphere + cone, FM |
|---|---|---|---|---|
| 300 nm | 34 % | 29 % | 23 % | 34 % |
| 750 nm | 62 % | 57 % | 52 % | 64 % |
| 3 µm | 95 % | 93 % | 99.5 % | 97 % |
| 10 µm | 99 % | 98 % | 120 % | 99.8 % |

With the cone, the AM signal includes the electrostatic force on the whole cone, so the
charge under the cone, micrometres away from the apex, counts. The AM kernel changes sign
at ~13 µm, just beyond the end of the cone. As a result, the fraction exceeds 100 %
between ~3 and ~30 µm (maximum 121 % at 13 µm) and returns slowly to 100 % beyond. FM
measures the gradient of the force, which is concentrated at the apex, and is much less
sensitive to the cone.

Outside the rasters two things are unknown: the charge, which matters far from the tip
(table above), and the topography, which matters only within `BEM_ROUGH_OUTER_NM`
(300 nm). The charge outside a charge raster is zero: the program assumes that the charge
far from the tip averages out (section 6.1). `OUTSIDE_RASTER` chooses whether the unknown
outside gets error bars (sections 6.2 and 6.3).

### 6.1 Charge far from the tip

The charge is sampled with the exact kernels of the rough sample only near the tip. The
full BEM and `zero_order_fft` work on a kernel grid within `KERNEL_HALF_WIDTH_NM`
(1200 nm) of the tip, and the pair of the full BEM on the sample domain
(`BEM_SAMPLE_RADIUS_NM`), which contains the grid. With a charge raster wider than the grid
(`sample/far.py`, `sample/outside.py`):
- The raster charge beyond the grid is added to $V_B$ and $V_\mathrm{rough}$ with the flat
  kernel $\omega_B$, by correlation of the raster with $\omega_B$ (output columns `dVB_outside_*`,
  `dVrough_outside_*`).
- Inside the sample domain, $V_\mathrm{rough}$ also gets the lift
  $\omega_A(h_p) - \omega_A(0)$ of that charge, on the blocks of the pair. There the kernel of the
  rough sample is therefore exact.
- Beyond the domain, the kernel of the rough sample is taken as $\omega_B$. The topography
  under the tip changes the charge of the tip and its distribution, and with them its far
  kernel, by a fraction of a percent of $\omega_B$, and this change is neglected.

The neglected part is small when the far charge averages out. For a random charge of zero
mean, the far contributions of the charges of both signs cancel, and what remains adds in
quadrature over patches of the size of the correlation length $\xi$. The test used a
Gaussian random charge (covariance $\sigma_\mathrm{rms}^2 e^{-r^2/\xi^2}$) and the exact
kernels of the rough sample on a large domain, at 8 tip positions ($h_p$ from −2.5 to
+3.8 nm, 1.5 nm rms). The standard deviations were computed exactly from the covariance of
the block charges, and a Monte Carlo check agreed within its 4 % noise. The table gives the
error of $\omega_B$ beyond a radius $R$, as a fraction of the standard deviation of the
roughness effect $V_\mathrm{rough} - V_B$ (largest value over the 8 positions)
(development study, not part of the test suite):

| tip, $R$ | AM, $\xi$ = 60 nm | AM, $\xi$ = 400 nm | FM, $\xi$ = 60 nm | FM, $\xi$ = 400 nm |
|---|---|---|---|---|
| sphere, kernel grid (±1.2 µm) | 1.0 % | 3.8 % | 1.1 % | 4.6 % |
| sphere, 2.4 µm | 0.4 % | 1.5 % | 0.3 % | 1.2 % |
| sphere + 10 µm cone, kernel grid | 20 % | 47 % | 1.0 % | 4.1 % |
| sphere + cone, 10 µm | 1.1 % | 2.7 % | < 0.1 % | < 0.1 % |
| sphere + cone, 20 µm | 0.8 % | 1.9 % | < 0.1 % | < 0.1 % |

The cut at the kernel grid, without the lift, would be too coarse for the cone in AM.
With a charge raster, `BEM_SAMPLE_RADIUS_NM = "auto"` takes the radius of the tip type, but
at least the kernel grid ($2\times$`KERNEL_HALF_WIDTH_NM`), and at least 1.5 times the reach of
the charge (the largest distance from a point of the topography raster to one of the charge
raster) up to 4 times the radius of the tip type (sphere 4.8 µm, cone 40 µm). The charge is zero
outside its raster, so a domain that reaches all of it needs no far kernel; only a charge raster
wider than these radii gets $\omega_B$ beyond the domain. The margin of 1.5 is needed: a domain that
ends where the charge ends gives 0.8 % of the roughness effect in AM (sphere, 7 nm bump), 1.2
times the reach 0.006 %; with the cone and a uniform 20 µm charge raster, 1.5 times the reach
gives 0.14 % in AM against a domain of 80 µm (0.02 % for a random charge). A wider domain is not free: with the cone, 40 µm
instead of 10 µm costs 1.8 times more per point. A flat kernel at the gap $d_0 + h_p$ for the far charge,
the simpler alternative, is 3 to 10 times worse in AM.

A uniform charge does not cancel. With the cone, a uniform charge beyond 10–20 µm still
carries 30–45 % of its roughness effect in AM. A uniform charge outside the raster is
therefore not supported, and a charge raster whose mean exceeds 5 % of its rms gives a
warning before the run.

### 6.2 `OUTSIDE_RASTER = "unknown"` (default)

It makes no assumption about the outside: the charge there is zero. Every scan point needs
300 nm of topography raster around it. An image is reduced to the rectangle of pixels that
have this margin, and a profile to its points that have it, with a warning
(`INVALID_POINT_POLICY = "valid"`); with `INVALID_POINT_POLICY = "nan"` the requested scan
is kept, with NaN at those points. The fluctuations of the charge outside the raster are
not estimated. The result is exact for a sample without charge outside the raster, such as
the synthetic test samples. For a measured image the uncertainty from the outside charge
remains, without an error bar.

### 6.3 `OUTSIDE_RASTER = "model"`

It is meant for measured images. It gives error bars for what cannot be known, and it
allows points up to the edges: the unknown charge outside the raster (random, of zero
mean) and the unknown topography give uncertainties. In detail
(`sample/outside.py`):

- **Random charge.** The unknown random part gives the uncertainty
  $u_\sigma = \sqrt{S_\sigma \int_\mathrm{out} \omega_B^2\,d^2r}$ (`uV_charge_*`).
  - $S_\sigma = \int C_\sigma(\mathbf u)\,d^2u$ is the integral of the correlation
    function $C_\sigma$ of the charge. For a Gaussian correlation of rms $\sigma_\mathrm{rms}$
    and length $\xi$, $S_\sigma = \pi\xi^2\sigma_\mathrm{rms}^2$.
  - The formula treats the outside charge as $\sim A/\xi^2$ independent patches of area
    $\sim\xi^2$, whose contributions add in quadrature. It assumes that $\xi$ is small
    compared with the distance over which $\omega_B$ changes.
  - `uV_charge_effect_*`, the part on the roughness effect, uses the flat kernel at the gap
    $d_0 + h_p$ minus $\omega_B$ for the change of the far kernel. This is an upper bound: by the
    test of section 6.1 the actual change is 3–10 times smaller in AM and about the same in
    FM.
- **Topography.** It matters only within `BEM_ROUGH_OUTER_NM` (300 nm) of the tip
  (section 4.2), so only for points near the edge of its raster.
  - The raster is continued by reflection, so that every method can run up to the edge.
  - The unknown heights give the uncertainty
    $u_h = \sqrt{S_h \int_\mathrm{out} w^2 \langle\Lambda^2\rangle\,dA}$ of the roughness
    effect (`uV_topo_*`), with $w$ the taper of section 4.2, $\Lambda$ the first-order
    response per unit height (section 5.1), and $\langle\Lambda^2\rangle$ its mean square
    over the charges of the image. The cross terms of the charge and the term of the
    induced tip charges are neglected.
- **$S_\sigma$ and $S_h$** are estimated from the rasters, or given with
  `CHARGE_OUTSIDE_S` and `TOPOGRAPHY_OUTSIDE_S`. The estimate removes the trend at scales
  above $6\xi$ (steps or islands are not part of the random field) and integrates the
  autocorrelation up to its first zero.
- **Test.** The central 1000 nm of a 2200 nm raster were used as data, and the full
  raster as the truth. The bars give the size of the actual error to within a
  factor of ~1.5; near the edge the topography bar is conservative (~3×)
  (development study, not part of the test suite).

---

## 7. Validation

`kpfm-bem validate all` runs five suites:

| suite | what it checks | criterion |
|---|---|---|
| `regression` | the production path against a frozen reference (AM, FM, C, C′, C″ at a few points) | 0.01 % (`--strict`: 1e-5 %) |
| `axisymmetric` | the flat-film solver against the exact sphere–plane series and the layered film, $d/R$ = 0.47–0.01; the sum rule $\int \omega_m\,d^2r = t/(\varepsilon_0\varepsilon_r)$ of the far kernel (sphere and 10 µm cone) | 0.05 % |
| `exact` | the 3D solver on a flat film against the exact solutions (fine radial mesh, and the production quadtree) | 0.1 % |
| `pixel` | the sample mesh: exact flat result, production against a fine quadtree, the flat-quadtree cache, the 10 µm cone (domain, far blocks) | 0.1 %, cone 0.02 % |
| `perturbative` | first and second order against the full BEM (sphere): linear and quadratic parts (odd and even parts at $\pm A$, $\pm A/2$), total; FFT against real space with the 10 µm cone | 2 % of the linear part; 1.5 % of the quadratic part or 0.5 % of the effect; total 1.5 % of the effect or 1/5 of the first-order error; 1 % of the effect |

The automatic tests (`pytest`, folder `tests/`) add invariances and consistency checks:
- flat sample gives $V_\mathrm{rough} = V_B$ exactly, and mirror symmetry (`test_solvers.py`);
- `zero_order_fft` equals the $V_B$ of the full BEM (`test_solvers.py`);
- the first order is linear and the second order quadratic in the amplitude (`test_solvers.py`);
- the charge conversions and the samples (`test_sample.py`);
- the configuration system and the commands (`test_config.py`, `test_cli.py`).

**Typical errors of the perturbative methods** against the full BEM, in % of the
maximum roughness effect:

| case | first order | second order |
|---|---|---|
| 3 nm bumps, 7 nm gap, sphere | 11 (AM), 4.5 (FM) max | 0.9, 0.6 max |
| the same with the 10 µm cone (tutorial) | 3.8, 4.1 max | 1.3, 1.0 max |
| disk charge, 3 nm bump, 7 nm gap | 0.45, 0.59 rms | 0.18, 0.14 rms |
| random surface 1 nm rms, 7 nm gap | 2.5, 3.3 rms | 0.39, 0.52 rms |
| disk charge, 2 nm gap | 0.35, 0.79 rms | 0.13, 0.07 rms |
| random surface 1.5 nm rms, random charge of zero mean on an 8 µm raster ($\xi$ = 60 nm), sphere | 2.3, 1.9 max | 0.5, 0.9 max |
| the same with the 10 µm cone, $\xi$ = 60 / 400 nm | 8.1 / 17, 3.3 / 1.7 max | 2.3 / 5.2, 2.7 / 2.1 max |

In the last row the AM effect is small (2.4 mV), and the error of the first order is
local: with the charge cropped to 2 µm it is the same. The part of the effect due to the
charge between 1 and 4 µm (5 % / 17 % of the AM effect) is reproduced by the first order
within 1.3 / 2.3 % of the effect in AM and 0.3 / 0.6 % in FM. The full-BEM reference
changes by 0.5 % (AM) and 0.16 % (FM) with `PIXEL_KAPPA` halved (development study, not
part of the test suite).

---

## 8. Accuracy and limits

**Numerical accuracy** for a given tip geometry:

| part | error |
|---|---|
| $V_B$, $V_A$ (flat film) | ≤ 0.02 % for $d/R \ge 0.01$ |
| pair, $d/R \ge 0.13$ | ≤ 0.1 % of $V$ |
| pair, $d/R = 0.033$ | ≤ 0.17 % of $V$ |
| pair, $d/R \approx 0.01$ | 0.5–1.3 % of $V$ |
| region outside the domain (`"auto"`) | < 0.01 % of $V$ |
| topography truncated at 300 nm | 0.075 % of $V$ |

**Known limits.**
- **Very small gaps.** For $d/R \lesssim 0.02$ the constant density per block is
  not enough under the apex. With the default 15 nm tip this means gaps below ~0.3 nm,
  outside the intended range ($d/R = 0.033$ in the table above is a 0.5 nm gap, and
  $d/R \approx 0.01$ a gap of 0.15 nm).
- **Extended roughness.** With roughness (~10 nm correlation) and charge
  everywhere, the default blocks (16–32 nm between 150 and 300 nm from the tip) do
  not fully resolve the surface away from the tip. The default full BEM then has
  errors of ~3 % rms of the roughness effect (~0.2 % of $V$); `PIXEL_KAPPA = 0.07`
  brings them to ~0.03 % of $V$ at ~10× the cost. An earlier rule that let blocks
  grow as 0.3 × distance over 150–300 nm gave ~0.7 % of $V$. For such images the
  second order is the method of choice.
- **Point charges.** A point charge sits in one block of the sample mesh, so its
  roughness effect depends on the mesh by 6–7 % (its $V$ by ~0.02 %).
- **Run-to-run differences.** The full BEM shows differences of ~$10^{-11}$
  (relative) between runs, from the order of parallel sums.

**Physical uncertainties.** The numerical accuracy holds for a given tip. The real
tip is the largest uncertainty, especially in AM. Measured in the tutorial case
(Gaussian charge of 15 nm width, $R$ = 15 nm, $d$ = 7 nm):

| change | AM | FM |
|---|---|---|
| sphere → sphere with a 15° cone of 10 µm | −65 % | +18 % |
| cone half-angle 15° → 10° / 20° | +26 % / −21 % | −1 % / +1 % |
| cone length 10 µm → 5 µm / 20 µm | +14 % / −11 % | < 0.1 % |

FM converges for cones of 5–10 µm, whereas AM depends on the whole cone and on the
cantilever, which is not modelled.

---

## 9. Code organization

| package | content |
|---|---|
| `kpfm_bem.config` | the table of options (`schema.py`), the loader with name checks, the templates |
| `kpfm_bem.cli` | the `kpfm-bem` commands |
| `kpfm_bem.run` | preflight, worker pools, checkpoints, run summaries |
| `kpfm_bem.bem` | panels and quadratures, the 3D solver, the axisymmetric solver, sample and tip meshes, the flat cache |
| `kpfm_bem.methods` | the solution methods (`METHODS` table): full BEM, zero, first and second order |
| `kpfm_bem.sample` | topography (rasters, synthetic surfaces), charge types, the outside-raster model |
| `kpfm_bem.tips` | tip geometries (sphere, sphere with cone) |
| `kpfm_bem.exact` | exact reference solutions for the validation |
| `kpfm_bem.validation` | the validation suites |

Tips, synthetic surfaces, charge types and methods are registries. A new type is a
registered class in its package, and it appears in the options and the
documentation without other changes.

---

## 10. References

1. J. D. Jackson, *Classical Electrodynamics*, 3rd ed. (Wiley, New York, 1999).
2. R. Kress, *Linear Integral Equations*, 3rd ed. (Springer, New York, 2014).
3. S. Sadewasser and T. Glatzel (eds.), *Kelvin Probe Force Microscopy: Measuring
   and Compensating Electrostatic Forces*, Springer Series in Surface Sciences 48
   (Springer, Berlin, 2012).
4. S. Sadewasser and T. Glatzel (eds.), *Kelvin Probe Force Microscopy: From Single
   Charge Detection to Device Characterization*, Springer Series in Surface Sciences
   65 (Springer, Cham, 2018).
5. M. F. Orihuela, A. M. Somoza, J. Colchero, M. Ortuño and E. Palacios-Lidón,
   Localized charge imaging with scanning Kelvin probe microscopy,
   *Nanotechnology* **28**, 025703 (2017).
6. J. F. Gonzalez, A. M. Somoza and E. Palacios-Lidón, Charge distribution from SKPM
   images, *Phys. Chem. Chem. Phys.* **19**, 27299 (2017).
7. W. R. Smythe, *Static and Dynamic Electricity*, 3rd ed. (McGraw-Hill, New York,
   1968).
8. K. E. Atkinson, *The Numerical Solution of Integral Equations of the Second Kind*
   (Cambridge University Press, Cambridge, 1997).
9. J. Sokolowski and J.-P. Zolésio, *Introduction to Shape Optimization: Shape
   Sensitivity Analysis* (Springer, Berlin, 1992).
10. A. Quarteroni, R. Sacco and F. Saleri, *Numerical Mathematics*, 2nd ed., Texts in
    Applied Mathematics 37 (Springer, Berlin, 2007).
11. W. H. Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery, *Numerical
    Recipes: The Art of Scientific Computing*, 3rd ed. (Cambridge University Press,
    Cambridge, 2007).
12. S. A. Sauter and C. Schwab, *Boundary Element Methods*, Springer Series in
    Computational Mathematics 39 (Springer, Berlin, 2011).
13. A. Henrot and M. Pierre, *Shape Variation and Optimization: A Geometrical
    Analysis*, EMS Tracts in Mathematics 28 (European Mathematical Society, Zürich,
    2018).
14. W. Hackbusch, *Hierarchical Matrices: Algorithms and Analysis*, Springer Series in
    Computational Mathematics 49 (Springer, Berlin, 2015).
15. G. Fairweather and A. Karageorghis, The method of fundamental solutions for
    elliptic boundary value problems, *Adv. Comput. Math.* **9**, 69 (1998).
16. H. T. Baytekin, A. Z. Patashinski, M. Branicki, B. Baytekin, S. Soh and
    B. A. Grzybowski, The mosaic of surface charge in contact electrification,
    *Science* **333**, 308 (2011).
17. D. J. Lacks and T. Shinbrot, Long-standing and unresolved issues in
    triboelectric charging, *Nat. Rev. Chem.* **3**, 465 (2019).
18. J. C. Sobarzo, F. Pertl, D. M. Balazs et al., Spontaneous ordering of identical
    materials into a triboelectric series, *Nature* **638**, 664 (2025),
    doi:10.1038/s41586-024-08530-6.
19. A. M. Somoza and E. Palacios-Lidón, Electrostatic effects of surface roughness on Kelvin
    probe force microscopy of charged dielectrics, submitted (2026).
