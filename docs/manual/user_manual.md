# kpfm-bem user manual

This manual describes what kpfm-bem computes, how to configure and run it, how to
read its results, and how to judge their accuracy. If you have not used the
program before, start with the [tutorial](tutorial.md), which runs a complete
example in about 20 minutes. Every option is listed in the
[options reference](options.md), and the formulation and the numerical methods are
described in the [technical notes](../technical_notes.md).

**Contents**

1. [The model](#1-the-model)
2. [Configuration files](#2-configuration-files)
3. [Commands](#3-commands)
4. [Results](#4-results)
5. [Solution methods](#5-solution-methods)
6. [Accuracy and how to check it](#6-accuracy-and-how-to-check-it)
7. [Points near the edges of the rasters](#7-points-near-the-edges-of-the-rasters)
8. [Performance and hardware](#8-performance-and-hardware)
9. [Using kpfm-bem from Python](#9-using-kpfm-bem-from-python)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. The model

### 1.1 Geometry

- The origin of $z$ is the electrode: a **grounded electrode** fills the half space
  $z < 0$.
- A **dielectric film** of mean thickness $t$ (`THICKNESS_NM`) and relative permittivity
  $\varepsilon_r$ (`EPSILON_R`) lies on it. The film is homogeneous and linear, and
  has no charge in its bulk.
- The upper surface of the film is at $z = t + h(x, y)$, with $h$ the
  **topography**. The topography is the deviation from the mean surface of the
  film, the plane $z = t$, so $h = 0$ is the mean surface, not the electrode. (For
  the analytic surfaces of [section 1.4](#14-topography), $t$ is the thickness far
  from their features.)
- The film carries a **surface charge** of density $\sigma_p(x, y)$ on that upper
  surface, per unit of projected area (see *Projected or surface density* in
  [section 1.5](#15-charge)).
- Above the film is vacuum (or air), of permittivity $\varepsilon_0$.
- The **tip** is a conducting body of revolution with a vertical axis. Over the
  scan point $\mathbf r_\mathrm{tip} = (x_\mathrm{tip}, y_\mathrm{tip})$, its apex is at $z = t + h(\mathbf r_\mathrm{tip}) + d$, where $d$ is
  the gap (`GAP_NM`). The tip therefore follows the topography at a constant
  vertical gap $d$ above the surface point below it.

All lengths in the configuration are in nm. Densities are in C/m², voltages in V,
and capacitances in F (F/m, F/m² for the derivatives).

### 1.2 What is computed

For every tip position kpfm-bem returns the KPFM signal, the contact-potential
compensation voltage, in the two usual detection modes:

$$V_\mathrm{AM} = V_\mathrm{CPD} + \int \sigma_p(\mathbf r)\,\frac{\partial \Phi(\mathbf r)/\partial z_\mathrm{tip}}{\partial C/\partial z_\mathrm{tip}}\,d^2r, \qquad
V_\mathrm{FM} = V_\mathrm{CPD} + \int \sigma_p(\mathbf r)\,\frac{\partial^2 \Phi(\mathbf r)/\partial z_\mathrm{tip}^2}{\partial^2 C/\partial z_\mathrm{tip}^2}\,d^2r .$$

Here:
- $\Phi(\mathbf r)$ is the potential at the point $\mathbf r$ of the sample surface when the tip is
  at 1 V, with the electrode grounded and no charge on the sample;
- $C$ is the tip–sample capacitance;
- $z_\mathrm{tip}$ is the vertical position of the tip;
- the fractions are the **response kernels** $\omega_\mathrm{AM}(\mathbf r_\mathrm{tip}, \mathbf r)$ and
  $\omega_\mathrm{FM}(\mathbf r_\mathrm{tip}, \mathbf r)$, the weights of the charge at $\mathbf r$ in the signal
  at the tip position $\mathbf r_\mathrm{tip}$. They depend on the tip, the film and the topography,
  not on the charge;
- $V_\mathrm{CPD}$ is the contact potential difference (`V_CPD_V`).

AM (amplitude modulation) detects the force, and FM (frequency modulation) its
gradient. That is why FM depends on the second derivatives and is more local.
`KPFM_MODE` selects `"AM"`, `"FM"` or `"BOTH"`. With `"AM"` alone, the
FM-only parts of the solution are skipped. With this sign convention a
positive charge gives a positive $V^\mathrm{KPFM}$.

Every result comes in two versions:

| | meaning |
|---|---|
| $V_B$ | the flat film (uniform thickness $t$, $h = 0$ everywhere), same charge, tip at the gap $d$ |
| $V_\mathrm{rough}$ | the real, rough film, tip at $h(\mathbf r_\mathrm{tip}) + d$ |

The **roughness effect** $V_\mathrm{rough} - V_B$ is the contrast that the
topography adds to the contrast of the charge. The capacitance $C$ and its
derivatives $C' = \partial C/\partial z_\mathrm{tip}$ and $C'' = \partial^2 C/\partial z_\mathrm{tip}^2$
are given for both, as well.

### 1.3 The tip

`TIP_GEOMETRY` selects the shape:

| tip | description | options |
|---|---|---|
| `sphere_cone` (default) | a sphere of radius `TIP_RADIUS_NM` with a cone tangent to it | `CONE_HALF_ANGLE_DEG` (15°), `CONE_LENGTH_NM` (10 µm), `CONE_TOP` |
| `sphere` | the sphere alone | |

The sphere models the apex alone. A real tip also has a cone, and a cantilever
above it, and the cone matters a lot in AM. AM measures the force, which collects
contributions from the whole tip, so its signal is much less local than FM.

In the tutorial case (a Gaussian charge of 15 nm under a 15 nm tip at 7 nm), the
peak value of $V^\mathrm{KPFM}$ changes as follows:

| change | AM | FM |
|---|---|---|
| sphere → sphere with a 15° cone of 10 µm | −65 % | +18 % |
| cone half-angle 15° → 10° / 20° | +26 % / −21 % | −1 % / +1 % |
| cone length 10 µm → 5 µm / 20 µm | +14 % / −11 % | < 0.1 % |

This is why the sphere with cone is the default. Set the cone angle and length of
your tip, especially for AM. FM depends much less on the cone, and converges for
cones of 5–10 µm. The sphere alone is useful for comparisons and tests, and is about
twice as fast. The
cantilever is not modelled; in AM it adds a further uncertainty. `CONE_TOP` closes
the top of the cone: `"round"` with a cap tangent to the cone (default), or `"lid"`
with a flat disk.

New tips of revolution can be added as plug-ins: a subclass of `TipGeometry` in
`src/kpfm_bem/tips/` that gives the meridian profile.

### 1.4 Topography

`TOPOGRAPHY_SOURCE` selects where $h(x, y)$ comes from:

- **`"file"`** reads a measured raster (`TOPOGRAPHY_FILE`). The formats are
  `.npy`, `.npz` (`TOPOGRAPHY_NPZ_KEY` names the array if there are several),
  `.csv` (comma separated) and `.txt`/`.dat` (whitespace separated).
  `TOPOGRAPHY_HEIGHT_SCALE` converts the values to nm (for example `1e9` for heights
  in m), and `LX_NM`, `LY_NM` give the field of view.
- **`"synthetic"`** uses the surface `SURFACE_TYPE`:

| `SURFACE_TYPE` | $h(x, y)$ | parameters |
|---|---|---|
| `flat` | 0 (for verification) | |
| `gaussian_bump` | $A\,e^{-r^2/2s^2}$ about the centre | amplitude, scale, centre |
| `gaussian_valley` | $-A\,e^{-r^2/2s^2}$ | amplitude, scale, centre |
| `double_bump` | two Gaussian bumps of heights $A$ and $0.8A$ at (−70, 0) and (90, 30) nm from the centre | amplitude, scale, centre |
| `ridge` | $A\,e^{-x^2/2s^2}$, along y | amplitude, scale, centre |
| `trench` | $-A\,e^{-x^2/2s^2}$, along y | amplitude, scale, centre |
| `sine1d` | $A\cos(2\pi x/\lambda)$ | amplitude, wavelength, centre |
| `sine2d` | $A\cos(2\pi x/\lambda)\cos(2\pi y/\lambda)$ | amplitude, wavelength, centre |
| `gaussian_random` | random surface of rms $A$ and correlation length $s$ | amplitude, scale, `RANDOM_SEED` |
| `composite` | sum of the analytic surfaces in `SURFACE_COMPONENTS` | a list of dicts |

The parameters are `SURFACE_AMPLITUDE_NM` ($A$), `SURFACE_SCALE_NM` ($s$),
`SURFACE_WAVELENGTH_NM` ($\lambda$) and `SURFACE_CENTER_X_NM`, `SURFACE_CENTER_Y_NM`.
A composite surface lists its components, and each component takes the
`SURFACE_*` values for the parameters it does not give:

```python
SURFACE_TYPE = 'composite'
SURFACE_COMPONENTS = [
    {"type": "gaussian_bump", "amplitude_nm": 3.0, "scale_nm": 15.0, "center_x_nm": -50.0},
    {"type": "trench", "amplitude_nm": 1.5, "scale_nm": 10.0, "center_x_nm": 60.0},
]
```

The analytic surfaces are used exactly as defined, and their far plane is $h = 0$.
`gaussian_random` is generated on a raster of `TOPOGRAPHY_NX` × `TOPOGRAPHY_NY`
pixels over `LX_NM` × `LY_NM`, like a measurement.

**Rasters.** A measured or generated raster follows these conventions:
- Row `j` is y and column `i` is x, and row 0 is the lowest y.
- The raster is centred on the origin, with values at the pixel centres.
- Pixels must be square.
- The mean of the raster is removed, so $t$ is the mean thickness of the film and
  $h = 0$ its mean surface, to which $V_B$ refers.

The raster is interpolated with a bicubic spline. A smooth surface is needed by
the full BEM and by the derivatives of the perturbative methods.

**Rough zone.** Around each tip position the full BEM uses the real topography up
to `BEM_ROUGH_INNER_NM` (150 nm). Between that distance and `BEM_ROUGH_OUTER_NM`
(300 nm) it brings the surface smoothly to the mean surface $h = 0$. The far sample is
therefore flat, as a macroscopically flat film is. Truncating the topography at
300 nm changes $V$ by less than 0.1 % (section [6.4](#64-errors-of-the-inputs)).
Every scan point therefore needs 300 nm of topography raster around it (see
[section 7](#7-points-near-the-edges-of-the-rasters)).

### 1.5 Charge

`CHARGE_TYPE` selects the charge density:

| `CHARGE_TYPE` | density | parameters |
|---|---|---|
| `gaussian` | $\sigma_0\,e^{-r^2/2s^2}$ | `SIGMA0_C_M2`, `CHARGE_SCALE_NM`, centre |
| `disk` | $\sigma_0$ inside a disk | `SIGMA0_C_M2`, `CHARGE_RADIUS_NM`, centre |
| `dipole` | a ± pair of Gaussians separated along x | `SIGMA0_C_M2`, `CHARGE_SCALE_NM`, `DIPOLE_SEPARATION_NM`, centre |
| `point` | a point charge of `POINT_Q_E` elementary charges | centre |
| `file` | a measured raster `CHARGE_FILE` (C/m²) | `CHARGE_FILE_LX_NM`, `CHARGE_FILE_LY_NM` |

The centre is (`CHARGE_X_NM`, `CHARGE_Y_NM`).

- **Charge rasters** follow the same conventions as the topography rasters. They
  may have their own size and field of view (by default that of the topography).
  They are interpolated bilinearly, and the charge outside them is zero (but see
  [section 7](#7-points-near-the-edges-of-the-rasters)).
- **Real charges are smooth.** A physical point charge is spread over at least the
  Bohr radius, and measured charge maps are limited by the resolution of the
  measurement.
  - A sharp disk is integrated on the charge grid of `full_bem` and `zero_order_fft`
    with a polar rule centred on the disk, so its edge is exact. The error of $V_B$ is
    0.025 % of $V$ for a radius of 5 nm, 0.003 % for 15 nm and 0.001 % for 40 nm.
    `DISK_SUBPIXEL` (1) sets the number of points of the rule per grid step; more
    points do not change these numbers, which come from the grid step itself.
  - A point charge sits inside one block of the full-BEM mesh, so its roughness
    effect depends on the mesh by 6–7 %. Its $V$ is still accurate to ~0.02 %.
  - The perturbative methods do not accept point charges. Use a small Gaussian.
- **Projected or surface density.** `CHARGE_DENSITY_REFERENCE` says what the
  density means on a rough surface:
  - `"projected"` (default): charge per unit of projected area, the area of the
    $(x, y)$ plane, as a raster gives it. The rough film carries the charge
    $\sigma_p\,dx\,dy$ over each element $dx\,dy$.
  - `"surface"`: charge per unit of area of the actual surface, $\sigma_S$. The program
    converts it once to the projected density
    $\sigma_p = \sigma_S\sqrt{1+|\nabla h|^2}$, with the gradient of the measured
    topography, so the film carries slightly more charge where the surface is
    inclined.

  In both cases the flat film of $V_B$ carries the same projected charge as the
  rough film. $V_\mathrm{rough} - V_B$ is therefore the effect of the geometry
  alone. Outside the topography raster the factor is 1.

---

## 2. Configuration files

A configuration is a Python file of `NAME = value` lines. `kpfm-bem init FOLDER`
writes two templates, generated from the table of options of the installed
version:

- **`CONFIG_BASIC.py`** has the essential options: physics, tip, method,
  topography, charge, scan, output and computer.
- **`CONFIG_ADVANCED.py`** has all the options, including the discretization
  settings, the caches and the parameters of the perturbative methods.

Both are complete and interchangeable. Every option not set in a file takes its
default, so a configuration can be as short as the options that differ from the
defaults. Rules:

- **Names are checked.** A misspelt option stops the run with a suggestion
  (`unknown option GAP_MN (did you mean GAP_NM?)`). It is not silently ignored.
- **Helpers.** Names that start with `_` are helpers and are not options, for
  example `_R = 20.0` then `TIP_RADIUS_NM = _R`. Any Python expression is allowed.
- **A configuration is code.** The file is run as Python, so it can do anything a
  script can: run only configurations that you wrote or trust. Topography and
  charge rasters, checkpoints and caches are read as plain numbers and cannot run
  code.
- **Paths.** Relative paths (rasters, `OUTPUT_DIR`, `PROFILE_PATH_FILE`, ...) are
  relative to the configuration file, not to the current folder. On Windows, write
  paths with forward slashes (`"C:/data/topo.npy"`) or as raw strings
  (`r"C:\data\topo.npy"`): the file is Python, so in `"C:\data\topo.npy"` the `\t`
  becomes a tab.
- **Help.** `kpfm-bem options TEXT` prints the meaning and default of every option
  whose name contains `TEXT`.

The options are grouped in sections. The [options reference](options.md) lists
them all.

| section | content |
|---|---|
| Physics | film thickness and permittivity, AM/FM, $V_\mathrm{CPD}$ |
| Tip | geometry, radius, gap, cone |
| Solution method | `SOLUTION_METHOD` |
| Topography | source, raster file and scale, synthetic surfaces |
| Charge | type and parameters, raster file |
| Edges of the rasters | `OUTSIDE_RASTER`, `INVALID_POINT_POLICY` |
| Tasks | profile, image and spectroscopy positions; run names |
| Output | output folder, plots, checkpoints, saved kernels |
| Computer | workers and threads (never change the result) |
| Full BEM sample mesh | mesh fineness, rough zone, kernel grid of the charge |
| Flat-film reference cache | cache use, heights, folder |
| Perturbative methods | FFT grid, second-order window and stencils |
| Charge (details) | projected or surface density, disk sampling |

---

## 3. Commands

All the commands are subcommands of `kpfm-bem`. `kpfm-bem --help` lists them, and
`kpfm-bem COMMAND --help` describes each one.

| command | what it does |
|---|---|
| `init [FOLDER]` | writes `CONFIG_BASIC.py` and `CONFIG_ADVANCED.py` (`--force` overwrites) |
| `check [CONFIG]` | prints the library versions and the settings, and checks the scans without solving |
| `profile CONFIG` | $V^\mathrm{KPFM}$ along a line or a path |
| `image CONFIG` | $V^\mathrm{KPFM}$ on a rectangular grid of points |
| `spectroscopy CONFIG` | $V^\mathrm{KPFM}$ versus the gap at one position (full BEM only) |
| `convergence CONFIG` | the change of the result when each discretization setting is refined ([section 6.2](#62-the-convergence-command)) |
| `build-cache CONFIG` | builds the flat-film reference cache in advance |
| `benchmark [CONFIG]` | measures the full-BEM speed for several numbers of workers |
| `options [TEXT]` | lists the options (`--markdown`: the options reference) |
| `clean [CONFIG]` | deletes the files the program regenerates ([section 8](#8-performance-and-hardware)) |
| `validate [NAME ...]` | validates the installation (`quick`, `all`, or by name; [section 6.5](#65-validation-of-the-program)) |

The commands `profile`, `image` and `spectroscopy` first run a *preflight*: they
check the scan positions, the margins around them and the reference cache. Any
error stops the run before the first solve.

### Scan positions

- **Profile.** A straight line from `PROFILE_START_NM` to `PROFILE_END_NM` with
  `PROFILE_N_POINTS` points, or the path of a CSV file `PROFILE_PATH_FILE` with
  columns `x_nm` and `y_nm`. The output column `s_nm` is the distance along the
  path.
- **Image.** `IMAGE_NX` × `IMAGE_NY` points over the rectangle
  [`IMAGE_X_MIN_NM`, `IMAGE_X_MAX_NM`] × [`IMAGE_Y_MIN_NM`, `IMAGE_Y_MAX_NM`],
  edges included.
- **Spectroscopy.** The position (`SPECTROSCOPY_X_NM`, `SPECTROSCOPY_Y_NM`) and the
  gaps from `SPECTROSCOPY_GAP_START_NM` to `SPECTROSCOPY_GAP_END_NM`
  (`SPECTROSCOPY_N_POINTS`, `SPECTROSCOPY_SPACING` `"linear"` or `"log"`), or the
  column `gap_nm` of a CSV file `SPECTROSCOPY_GAP_FILE`, in its order.

---

## 4. Results

Each run writes to `OUTPUT_DIR/RUN_NAME/`, where the run name is
`PROFILE_RUN_NAME`, `IMAGE_RUN_NAME` or `SPECTROSCOPY_RUN_NAME`.

| file | content |
|---|---|
| `profile.npz`, `spectroscopy.npz` | the results as NumPy arrays, one entry per column |
| `image.npz` | the columns as 2D arrays `[ny, nx]`, plus `x_nm`, `y_nm` and `valid` |
| `profile.csv`, `image_long.csv`, `spectroscopy.csv` | only with `SAVE_CSV = True`: the same data, one row per point, plus text columns that describe the run |
| `*.png` | figures of $V$, of the roughness effect, of $C$, $C'$, $C''$ and of the topography |
| `config_used.json` | all the settings of the run |
| `run_summary.json` | versions, timing, method and scan of the run |
| `preflight_report.json` | the result of the preflight |
| `kernels.npz` | only with `SAVE_POINT_KERNELS = True`: the saved kernels ([section 4](#saved-kernels)) |
| `checkpoints/` | one file per point, only while the run is going or after an interruption |

### Columns

| column | meaning | unit |
|---|---|---|
| `x_nm`, `y_nm` | tip position | nm |
| `s_nm` | distance along the profile | nm |
| `gap_nm` | gap (spectroscopy) | nm |
| `h_nm` | topography below the tip | nm |
| `VB_AM_V`, `VB_FM_V` | $V_B$ | V |
| `Vrough_AM_V`, `Vrough_FM_V` | $V_\mathrm{rough}$ | V |
| `C_B_F`, `C_rough_F` | $C$ | F |
| `Cprime_B_F_per_m`, `Cprime_rough_F_per_m` | $C'$ | F/m |
| `Csecond_B_F_per_m2`, `Csecond_rough_F_per_m2` | $C''$ | F/m² |
| `valid` | False for points recorded as NaN (`INVALID_POINT_POLICY = "nan"`) | |
| `method`, `runtime_s`, `mesh_faces` | how the point was computed | |

The perturbative methods add the parts of $V_\mathrm{rough} - V_B$:
- `dVA_*`: the exact flat film at the local height;
- `dV1_*`: the first order;
- `dV2_*`: the second order;
- `*_stencil_check_*`: the difference between the second order with 5 (or 7) and
  with 3 (or 5) tip heights. It only indicates the error of the vertical
  derivatives. It is not a bound and it is usually far below the total error of
  the second order.

The same parts are given for $C$, $C'$ and $C''$. With `OUTSIDE_RASTER = "model"`
the outside corrections and uncertainties are added
([section 7](#7-points-near-the-edges-of-the-rasters)).

The plots use matplotlib. `SAVE_PNG = False` skips them, and `SHOW_PLOTS = True`
opens them on the screen.

### Checkpoints and interrupted runs

Each point is saved in `checkpoints/` as soon as it is computed. If a run stops,
running the same command again continues where it stopped (`RESUME = True`).
When the run finishes and its results are written, the checkpoints are deleted:
every number they hold is already in the output files.
Ctrl+C (or `kill`, or the stop button of an IDE) stops the full BEM within a second:
the workers are stopped too, and the message `interrupted: N of M points computed
and saved` tells how many points the next run will reuse. The FFT methods compute
the whole scan at once and keep nothing of an interrupted run.

Every checkpoint carries a signature of the settings, so points computed with
other settings are never reused. The signature covers all the options except the
computer and plotting settings. To keep earlier results, give the new run another
name.

### Saved kernels

The full BEM can save the response kernels $\omega_m(\mathbf r_\mathrm{tip}, \mathbf r)$ of chosen points, the functions
that multiply $\sigma_p$ in [section 1.2](#12-what-is-computed). Set
`SAVE_POINT_KERNELS = True` and give the point indices in `SAVE_KERNEL_INDICES`
(or `SPECTROSCOPY_SAVE_KERNEL_INDICES`). At the end of the run they are all in one
file of the run folder, `kernels.npz`:

| entry | meaning |
|---|---|
| `idx` | the indices of the saved points (or gaps) |
| `x_nm`, `y_nm` (`gap_nm`) | the tip position of each one |
| `xk_nm`, `yk_nm` | the kernel grid, measured from the tip position (±`KERNEL_HALF_WIDTH_NM`, `KERNEL_N` nodes) |
| `AM_KB`, `AM_Krough`, `FM_KB`, `FM_Krough` | the kernels, arrays `[n, KERNEL_N, KERNEL_N]` in the order of `idx` |

While the run is going, each kernel is kept in its own file,
`checkpoints/kernel_point_NNNNNN.npz` (`kernel_gap_NNNNNN.npz` in spectroscopy).

---

## 5. Solution methods

`SOLUTION_METHOD` selects how $V_\mathrm{rough}$ is computed. $V_B$, the flat film,
is the same in all of them: an accurate axisymmetric solution, correlated with the
charge.

| method | what it is | when to use it | cost |
|---|---|---|---|
| `full_bem` (default) | boundary-element solution of the rough sample at every tip position | reference results; profiles, spectroscopy, points | ~0.7–1.1 s per point and core in an image |
| `zero_order_fft` | the flat film only: $V_\mathrm{rough} = V_B$ | the contrast of the charge alone, any image size | seconds |
| `first_order_fft` | first order in $h$, whole scan at once by FFT | quick large images, small topography | minutes |
| `second_order_fft` | first plus second order (local windows) | large images of real samples | ~40–56 min for 256 × 256 |
| `first_order_real_space` | the first order point by point | validation of the FFT version | like `full_bem` |

### 5.1 Full BEM

The rough sample is solved directly, with no small-height or small-slope
approximation:

$$V_\mathrm{rough} = V_B + [V_A(h_p) - V_A(0)] + \Delta V_\mathrm{pair} .$$

- $V_A(h_p)$ is the flat film at the local height $h_p = h(\mathbf r_\mathrm{tip})$ under the tip. It
  comes from the axisymmetric solver, through a cache that is a polynomial in the
  height (`FLAT_CACHE_*`).
- $\Delta V_\mathrm{pair}$ is the difference between the rough sample and that
  local flat film. Both are solved in 3D on the same mesh, so their
  discretization errors cancel under the tip.

The sample mesh is a quadtree of curved blocks on the spline of the topography.
Its blocks are small under the tip and grow with the distance (`PIXEL_KAPPA`,
`PIXEL_MAX_BLOCK_NM`, `PIXEL_FAR_MAX_BLOCK_NM`). It extends to
`BEM_SAMPLE_RADIUS_NM`: by default 1200 nm for the sphere and the cone length for
`sphere_cone`. With a charge raster it also covers the kernel grid and, up to 4 times
those radii, all the charge of the raster with a margin (1.5 times its farthest distance from the scan).

The full BEM is the only method for vertical spectroscopy and for saved kernels.

### 5.2 Zero order

`zero_order_fft` computes only the flat film, with the same kernel as the $V_B$ of
the full BEM. When the scan points lie on the kernel grid (2 nm by default) the two
are the same sum and agree to 10⁻⁹, which checks the code, not the accuracy of the
sum. On other points its lattice samples the charge differently: the difference is
negligible for smooth charges and reaches ~1 % of $V$ for a sharp 5 nm disk. It does
not use the topography, so it needs no margins around the scan and
can scan up to the edges of the rasters. A 256 × 256 image takes a few seconds.

It answers the question "what would the charge give on a perfectly flat film?". The
row *expansion* of `kpfm-bem convergence` then shows how much the real topography
changes the result.

**Near the edges of a charge raster.** Being able to scan up to the edges does not
make the result there reliable. Outside its raster the charge is zero
([section 7](#7-points-near-the-edges-of-the-rasters)). Near an edge, a large part of
the response therefore comes from a region where the charge is unknown.

**The FFT methods do not assume a periodic charge.** Their correlations are linear:
the grids are padded with zeros, so charge at one edge never reappears at the
opposite edge. The edge errors are those of the missing charge outside the raster,
the same for all the methods.

### 5.3 First and second order

The perturbative methods expand $V_\mathrm{rough}$ in powers of the topography
about the flat film at the local height under the tip:
- the **first order** computes the whole scan at once with FFT correlations;
- the **second order** adds a correction computed on a local window around every
  point.

**Validity.** The expansion is accurate when the topography is small compared with
the gap and the tip radius, measured as heights under the tip relative to the
local plane. Typical errors of the roughness effect, against the full BEM:

| case | first order | second order |
|---|---|---|
| 3 nm bumps, 7 nm gap (tutorial) | 11 % (AM), 4.5 % (FM) | 0.9 %, 0.6 % |
| 1 nm rms random surface, 7 nm gap | 2.5 %, 3.3 % (rms) | 0.4 %, 0.5 % |
| localized charge, 2 nm gap | 0.4 %, 0.8 % (rms) | 0.13 %, 0.07 % |
| 1.5 nm rms random surface, charge raster of zero mean, sphere | 2.3 %, 1.9 % (max) | 0.5 %, 0.9 % |
| the same, sphere and 10 µm cone | 8–17 %, 2–3 % (max) | 2–5 %, 2–3 % |

With the cone, the first order is poor in AM: the AM roughness effect of the cone is
small (a few mV here), and the first order misses 0.2–0.4 mV of it. Use the second
order for AM images with the cone. The charge far from the tip is not the cause: the
first order reproduces the part of the effect due to the charge beyond 1 µm within
~2 % of the effect.

**Recommendation.** For images of real samples, with structure everywhere,
`second_order_fft` is the recommended method up to slopes of ~0.3
([section 5.4](#54-limits-in-slope-which-method-to-use); see also
[section 6.3](#63-known-limits-of-the-full-bem-mesh)). `first_order_fft` gives a
fast preview.

Settings:
- `FIRST_ORDER_FFT_DELTA`: the FFT grid step, in pixels of the topography;
- `SECOND_ORDER_HALF_NM`: the window size, `"auto"` by default. The program picks
  the smallest window whose estimated truncation error is below
  `SECOND_ORDER_WINDOW_TOL` (0.1 % of the effect) and prints it. The window does
  not go beyond the charge raster; if the error cannot be verified within it, the
  program uses the largest window that fits and warns. It also stops when the next
  window would need more than half of the available memory.
- `SECOND_ORDER_DELTA_NM`: the step of the window (2 nm), adjusted to a step
  commensurate with the spacing of the scan points (technical notes, section 5.2);
- `SECOND_ORDER_COARSE_NM`, `SECOND_ORDER_FINE_HALF_NM`: the window is computed
  with a 4 nm step away from the tip and with the window step within 75 nm of it
  (~2× faster, ~0.2 % of the effect). `SECOND_ORDER_COARSE_NM = None` computes the
  whole window at the window step;
- `SECOND_ORDER_HEIGHTS`: the tip heights of the vertical derivatives (5). The
  program prints the stencil check and warns when it exceeds
  `SECOND_ORDER_STENCIL_WARN` (3 % of the effect). In that case use 7 heights.

The second order requires `FIRST_ORDER_REFERENCE = "local"` (the default). The
perturbative methods do not accept point charges.

### 5.4 Limits in slope: which method to use

The errors of the expansion grow with the slope of the topography. The table gives
the measured range for a sinusoidal surface $A\cos(2\pi x/\lambda)\cos(2\pi y/\lambda)$,
of maximum slope $2\pi A/\lambda$. The case is a 15 nm sphere at a 7 nm gap over a
500 nm film, with $\lambda$ = 30–120 nm, a 15 nm Gaussian or a 60 nm disk with a soft
edge. The errors are in % of the maximum of $V_\mathrm{rough} - V_B$, AM and FM,
against the full BEM with `PIXEL_KAPPA = 0.07`, whose own error is not included.

| maximum slope | `first_order_fft` rms / max | `second_order_fft` rms / max | `full_bem` (κ = 0.15) max |
|---|---|---|---|
| 0.1 | 0.5–1.1 / 1.3–3.4 | 0.1–0.35 / 0.5–1.3 | 0.2–2.4 |
| 0.2 | 1.1–3.4 / 2.4–7 | 0.2–0.7 / 0.6–1.1 | 0.2–2.4 |
| 0.4 | 2.3–7 / 5–15 | 0.3–1.0 / 0.8–3.1 | 0.4–3.0 |
| 0.6 | 3.6–10 / 7–25 | 0.4–2.4 / 1–8 | 0.4–4.1 |
| 0.8 ($\lambda$ = 30 nm) | 5–10 / 9–41 | 0.5–4.4 / 2–17 | 1.6–5.2 |

As a starting point:

| maximum slope | method |
|---|---|
| $\lesssim$ 0.1 | `first_order_fft` |
| $\lesssim$ 0.3 | `second_order_fft` (~0.1–0.2 % of $V$ for these charges) |
| $\lesssim$ 0.4–0.6 | `full_bem` (~0.1 % of $V$; 0.4 for the extended charge at $\lambda$ = 30 nm) |
| above, or charge narrower than ~3 nm | `full_bem` with `PIXEL_KAPPA = 0.07` |

Take these as first estimates, and check your case with `kpfm-bem convergence`
([section 6.2](#62-the-convergence-command)):

- **The slope is not the only parameter.** The errors also depend on $A$ against the
  gap and on $\lambda$ against the size of the tip. With a 3 nm gap the limit of the
  second order drops to a slope of ~0.15–0.2.
- **Other surfaces can be worse than this sinusoid.** Sine ridges along one direction
  ($\lambda$ = 30 nm, slope 0.74) give 4.6–4.8 % rms and 8–13 % max with the second
  order. A random multiscale surface (rms slope 0.18, maximum 0.6) gives 0.7–1.6 % rms
  and 1.6–4.5 % max.
- **The full BEM with an extended charge.** With a charge spread over more than the
  tip and $\lambda \lesssim$ 30 nm, the default mesh does not resolve the surface far
  from the tip ([section 6.3](#63-known-limits-of-the-full-bem-mesh)). This gives the
  upper values of the last column.
- **Only this tip was studied.** Neither the cone nor measured topographies are
  included in these numbers.

**Charge.** The gradient of the charge is much less limiting than the slope of the
topography. The rms error of the second order stays at 0.2–0.35 % of the effect down
to a Gaussian of 1.5 nm. What limits it is the charge grid of `full_bem` and
`zero_order_fft` (2 nm). For an edge $\tfrac12\sigma_0\,\mathrm{erfc}((r-R)/w)$, of
maximum gradient $\sigma_0/(w\sqrt\pi)$ and 10–90 % width $1.8\,w$, the error of $V_B$
in % of $V$ is:

| $w$ | maximum gradient / $\sigma_0$ | error of $V_B$ |
|---|---|---|
| ≥ 2 nm | ≤ 0.28 nm⁻¹ | < 0.001 % |
| 1 nm | 0.56 nm⁻¹ | 0.03–0.04 % |
| 0.5 nm | 1.1 nm⁻¹ | 0.2–0.25 % |
| 0.25 nm | 2.3 nm⁻¹ | 0.3–0.4 % |

So keep $w \gtrsim$ half the grid step, or refine the grid with `KERNEL_N`.
A sharp disk is not affected: it is integrated with its own polar rule ([section 1.5](#15-charge)).

---

## 6. Accuracy and how to check it

The defaults aim at errors of about **0.1 % of $V^\mathrm{KPFM}$** from the
numerical discretization. This is a reference, not a guarantee: the error depends
on the case. The program gives you the means to measure it on your own case.

There are two kinds of errors:
- **numerical errors**, which come from the discretization and can be measured by
  refining it ([6.1](#61-numerical-settings)–[6.3](#63-known-limits-of-the-full-bem-mesh));
- **errors of the inputs**, which no refinement removes and are often larger
  ([6.4](#64-errors-of-the-inputs)).

### 6.1 Numerical settings

| setting | controls | default and typical error |
|---|---|---|
| axisymmetric solver (`V_B`, flat references) | the flat film | ≤ 0.02 % of $V$ against exact solutions |
| `KERNEL_N`, `KERNEL_HALF_WIDTH_NM` | the grid on which the charge acts (±1200 nm, 2 nm step; `full_bem`, `zero_order_fft`) | < 0.01 % for smooth charges; 0.1–0.2 % for charge edges of 1–2 nm (the realistic case of section 8), 4× less with `KERNEL_N = 2401` |
| `PIXEL_KAPPA` | mesh fineness under the tip | < 1 % of the effect for localized features |
| `PIXEL_MAX_BLOCK_NM` | largest mesh blocks | see [6.3](#63-known-limits-of-the-full-bem-mesh) |
| `BEM_ROUGH_INNER_NM`, `BEM_ROUGH_OUTER_NM` | topography used around the tip | 0.075 % of $V$ (300 nm) |
| `BEM_SAMPLE_RADIUS_NM` | extent of the sample mesh | < 0.03 % of the effect |
| `USE_FLAT_CACHE` | polynomial in $h$ of the flat references | < 0.001 % |
| `FIRST_ORDER_FFT_DELTA`, `SECOND_ORDER_*` | the perturbative methods | [section 5.3](#53-first-and-second-order) |

### 6.2 The convergence command

```bash
kpfm-bem convergence CONFIG [--points 5] [--task image|profile]
```

The command chooses a few points of the configured image (or profile):
- the points with the largest height, slope and charge density;
- the centre;
- points spread over the scan.

It then recomputes them, refining one setting at a time: the sample mesh, the
largest blocks, the domain, the charge grid, the rough zone and the reference
cache. For the perturbative methods it refines their own settings, and also
compares with the full BEM at the same points (the row *expansion*). It prints
two tables:

- **A.** The largest change of the roughness effect $V_\mathrm{rough} - V_B$, in %
  of its maximum at those points. Use it when the effect of the topography is what
  you study.
- **B.** The largest change of $V_B$ and of $V_\mathrm{rough}$, in mV and in % of
  $V$. Use it when $V$ itself is what you compare with a measurement.

If a change is larger than you can accept, refine that setting in your
configuration (copy the option from `CONFIG_ADVANCED.py`) and check again. The
check takes about as long as computing its points a few times over. The details
of every run go to `outputs/convergence/convergence.log` and `convergence.json`.

### 6.3 Known limits of the full-BEM mesh

The default mesh is designed for features near the tip. Its blocks grow with the
distance as `PIXEL_KAPPA` × distance: ~16 nm at 150 nm from the tip and ~32 nm at
300 nm. Beyond `BEM_ROUGH_OUTER_NM` (300 nm), where the surface is the mean plane,
they grow faster.

- For **localized topography** (bumps, single features) this is accurate (section
  6.1).
- For **rough surfaces with charge everywhere** the blocks do not fully resolve
  structure of 10–20 nm away from the tip. On a 1 nm rms surface with 10 nm
  correlation, a zero-mean random charge with 20 nm correlation, and a 15 nm sphere
  at 7 nm, the default full BEM has errors of ~3 % rms (5 % max) of the roughness
  effect, ~0.2 % of $V$.
- `PIXEL_KAPPA = 0.07` brings this to ~0.03 % of $V$. It costs ~9000 faces and
  ~10× the time per point.

For such images use `second_order_fft` (within ~0.5–1.5 % of the effect of the
converged full BEM there), and check single points with the refined full BEM.

- For **strongly curved topography** the blocks under the tip are too coarse. This
  happens when the radius of curvature of the surface (for a sinusoid
  $\lambda^2/(4\pi^2 A)$) is comparable with or smaller than the size of the apex
  region, $\ell = \sqrt{2R\,d}$ (14.5 nm for a 15 nm sphere at 7 nm). For a
  sinusoid with $\lambda$ = 40 nm and $A$ = 5 nm (radius of curvature 8 nm) and that
  tip with a 10 µm cone, the errors of the roughness effect over a 33 × 33 image
  of ±80 nm, against `PIXEL_KAPPA = 0.035`, are, in % of its maximum (rms / max,
  FM; AM about half):
  - default `PIXEL_KAPPA = 0.15`: 0.9 / 3.5 %;
  - `PIXEL_KAPPA = 0.07`: 0.2 / 0.7 % (~11000 faces, ~6× the time per point);
  - `PIXEL_KAPPA = 0.035` (~41000 faces, ~60× the time) is itself within
    ~0.2 / 0.3 %, by extrapolation in κ.

  The error decreases as ~κ². With $\lambda$ = 80 nm and $A$ = 7 nm (radius of
  curvature 23 nm) the default mesh is within 0.4 %. For such surfaces, lower
  `PIXEL_KAPPA` and check with `kpfm-bem convergence`, which refines it by a factor
  0.7.

### 6.4 Errors of the inputs

These errors do not decrease with any numerical setting. They are often the
dominant ones:

- **Structure below the working resolution.** Topography or charge that varies
  on a scale smaller than the grid the program works on is not seen, but it does
  change $V^\mathrm{KPFM}$. No numerical setting can recover it: it is not in the
  inputs.
  - The working grids are the raster pixels, the charge grid of `full_bem` and
    `zero_order_fft` (2 nm by default, `KERNEL_N`), and the FFT grid of the
    perturbative methods (`FIRST_ORDER_FFT_DELTA` × pixel).
  - The topography is interpolated smoothly, so steps are rounded over a pixel.
  - For reliable results, every abrupt change of topography or charge should
    extend over at least the working grid step. Sharper changes give results
    that depend on the grid. For example, charge edges of 1–2 nm with the
    default 2 nm grid give errors of 0.1–0.2 % of $V$, and a point charge changes
    its roughness effect by 6–7 % with the mesh
    ([section 1.5](#15-charge)).
  - Measured rasters are limited by the resolution of the measurement anyway.
    Synthetic inputs should follow the same rule.
- **Charge and topography outside the rasters.** $V^\mathrm{KPFM}$ has a long
  reach.
  - Over a film of thickness $t$ the flat kernel decays as $1/\rho$ up to
    $\rho \sim t$. Over the default 750 nm film, with the default tip, a uniform
    charge within 300 nm of the tip gives only 23 % (AM) or 34 % (FM) of the full
    response, within 750 nm 52 % or 64 %, and within 3 µm ~100 %. In AM the cone
    makes the response overshoot to 120 % at ~10 µm
    ([technical notes, section 6](../technical_notes.md#6-charge-and-topography-outside-the-rasters)).
  - A random charge of zero mean outside the image weighs much less, but still
    gives uncertainties of mV.
  - The topography matters only within ~300 nm.
  - `OUTSIDE_RASTER = "model"` estimates both effects
    ([section 7](#7-points-near-the-edges-of-the-rasters)).
- **Noise of the measured topography.** It enters the roughness effect directly.
  Filter the raster if its noise is not real topography.
- **The real tip.** The shape of the tip is usually the largest uncertainty:
  - In AM, the cone changes $V^\mathrm{KPFM}$ by tens of percent, and ±5° of cone
    angle by ~20 % (table in [section 1.3](#13-the-tip)).
  - FM is much less sensitive: ~1 % for the cone angle.
  - The cantilever is not modelled.

  Compare a few cone angles and lengths to see how much your conclusions depend on
  them. `zero_order_fft` makes this comparison take seconds.
- **The model itself.** The film is assumed homogeneous, linear and without bulk
  charge. The charge is on its upper surface, and the tip–sample system is
  electrostatic (no dynamics, no tip charge state).

### 6.5 Validation of the program

`kpfm-bem validate` compares the program with exact solutions and frozen
references:

| name | checks | time |
|---|---|---|
| `regression` | the production path against a frozen reference | seconds |
| `axisymmetric` | the axisymmetric flat-film solver against exact solutions and the sum rule of its far kernel | ~1 min |
| `exact` | the 3D solver against exact solutions (flat film) | ~1 min |
| `pixel` | the sample mesh, also with the 10 µm cone | ~2 min |
| `perturbative` | the first and second order against the full BEM | ~11 min |
| `extended` | charge rasters wider than the kernel grid, and a charge far from the tip | ~1.5 min |

The times are for 4 cores of a 2.3 GHz Xeon on Linux; an older desktop on Windows
took about twice as long. `quick` runs `regression` and `axisymmetric` (~1 min),
and `all` runs all of them (~16 min). Each one ends with `PASS` or `FAIL`. The
`regression` reference allows for the small differences between library versions
and processors. `--strict` applies the tolerance of the same machine.

Some validations also print accuracy reports, which are not failures. `exact`
checks a fine mesh against the exact solutions (that is the `PASS`), and then lists
the quantities where the production mesh differs by more than 0.1 %, marked `WARN` (up to about
0.5 % in C''). `axisymmetric` skips one case whose reference (method of fundamental
solutions) is not accurate enough, and says so.

---

## 7. Points near the edges of the rasters

A measured image covers a finite field of view, but $V^\mathrm{KPFM}$ depends on
the charge far away and, much less, on the topography within 300 nm of the tip.

**Charge outside the charge raster.** It is zero. The program assumes that the charge
far from the tip averages out (zero mean on scales well below a micrometre): the
contributions of far charges of both signs then cancel. A uniform charge does not
cancel, and a uniform (mean) charge outside the raster is not supported. A charge
raster whose mean exceeds 5 % of its rms gives a warning before the run.

**Raster charge far from the tip.** `full_bem` and `zero_order_fft` sample the charge
on a grid within ±`KERNEL_HALF_WIDTH_NM` (1200 nm) of the tip. The raster charge beyond
it is added with the flat kernel (columns `dVB_outside_*`, `dVrough_outside_*`,
included in $V$), so that every method sees the whole raster. Within the sample domain
(`BEM_SAMPLE_RADIUS_NM`), the full BEM uses the exact kernel of the rough sample for
that charge as well. Beyond it, the flat kernel misses how the topography under the tip
changes the far kernel. For a random charge of zero mean this error stays below 1–3 % of
the roughness effect with the automatic domain ([technical notes, section
6.1](../technical_notes.md#61-charge-far-from-the-tip)).

`OUTSIDE_RASTER` decides the rest:

- **`"unknown"` (default).** No other assumption is made about the outside, and no
  error is estimated. Every scan point needs `BEM_ROUGH_OUTER_NM` (300 nm) of
  topography raster around it. By default (`INVALID_POINT_POLICY = "valid"`) the
  image is reduced to the rectangle of pixels that have this margin, and the profile
  to its points that have it, with a warning; the requested and the computed ranges
  are recorded in `run_summary.json`. The run stops only when no point has the margin.
  - `zero_order_fft` does not use the topography and has no such limit. Its points
    can reach the edges of the charge raster.
  - The margin does not protect against the outside charge either. Over the default
    750 nm film, the charge within 750 nm of the tip gives only ~50–65 % of the
    response of a uniform charge (default tip: 52 % in AM, 64 % in FM; see the
    [technical notes, section 6](../technical_notes.md#6-charge-and-topography-outside-the-rasters)),
    so even at the centre of a 1 µm image a sizeable part of $V$ depends on the
    charge outside it, without an error bar.
  `INVALID_POINT_POLICY = "nan"` keeps the requested scan instead and records the
  points without the margin as NaN. With a 1000 nm raster the computed points stay
  within ±200 nm of the centre.
- **`"model"`.** Points can go up to the edges, and the unknown parts get error
  bars. The topography raster is continued by reflection, and the charge outside the
  charge raster is taken as random, of zero mean:
  - it gives the uncertainty `uV_charge_*` of $V$ and `uV_charge_effect_*` of the
    roughness effect (an upper bound);
  - the unknown topography gives the uncertainty `uV_topo_*` of the effect.

  The uncertainties come from the correlation of the rasters (the integral $S$ of
  their autocorrelation), which can also be given with `CHARGE_OUTSIDE_S` and
  `TOPOGRAPHY_OUTSIDE_S`. Tested on a large raster cut to its central part, the
  error bars give the size of the actual error to within a factor of ~1.5. Near
  the edge the topography bar is conservative.

---

## 8. Performance and hardware

**Parallel workers.**
- The full BEM computes the points in `N_WORKERS` parallel processes, each with
  `NUMBA_THREADS_PER_WORKER` and `BLAS_THREADS_PER_WORKER` threads (1 by default).
- The FFT methods compute the whole scan in one process with
  `N_WORKERS` × `NUMBA_THREADS_PER_WORKER` threads (Numba, FFT and BLAS), so two runs
  with `N_WORKERS = 4` share an 8-core computer without slowing each other down.
- The program never uses more threads than cores: it reduces `N_WORKERS` if
  needed.
- `kpfm-bem benchmark` measures the speed for the worker counts
  `BENCHMARK_WORKER_COUNTS` on this computer and ranks them.
- One worker per core with one thread each is usually best.

**The flat-film cache.**
- The flat references for a given film, tip and gap are built once (10–60 s) and
  stored.
- Default folder: `~/.cache/kpfm-bem` on Linux, `~/Library/Caches/kpfm-bem` on
  macOS, `%LOCALAPPDATA%\kpfm-bem\Cache` on Windows; `FLAT_CACHE_DIR` changes it.
- A cache is reused only if it matches the settings exactly, and the files can be
  deleted at any time.

**Cleaning up.** `kpfm-bem clean [CONFIG]` deletes the files that the program
regenerates by itself:
- the checkpoints left in `OUTPUT_DIR` by interrupted runs (a finished run deletes its own);
- the flat-film caches of `FLAT_CACHE_DIR`;
- the compiled Numba kernels.

It lists them with their size, and asks before deleting unless you add `--yes`.
`--checkpoints`, `--caches` or `--numba` select one category. `--outputs` also
deletes the run folders with the results, which are not regenerable without
computing again. Only files that the program itself writes are deleted.

**Numba.** The first run compiles the numerical kernels and stores them, so it is
slower.

**Typical cost.** A 256 × 256 image of a realistic case: rasters of 1120 nm, rough
surface, charge everywhere, tip of 15 nm at 7 nm, 4 workers on 2.3 GHz Xeon cores.

| method | sphere: time | peak memory | sphere and 10 µm cone: time | peak memory |
|---|---|---|---|---|
| `full_bem` | ~0.76 s per point and core (~3.5 h) | 1.9 GB | ~1.1 s per point and core (~5.1 h) | 2.1 GB |
| `zero_order_fft` | 5 s | 0.6 GB | 7 s | 0.6 GB |
| `first_order_fft` | 1.4 min | 4.2 GB | 2.9 min | 8.1 GB |
| `second_order_fft` | 42 min | 6.0 GB | 56 min | 12.5 GB |

The full-BEM times are the mean per point on a contiguous block of 400 points of the
image (the image time is extrapolated); the memory is that of the 4 workers together
(~0.5 GB each). Scattered points cost more, 1.7 s (sphere) and 2.9 s (cone) per point
on 36 random points: each worker first fills its cache of flat references for the tip
heights it meets. The second order stopped at a window of ±305 nm, limited by the edge
of the charge raster (it warns). The FFT methods need memory in proportion to the area covered by
the charge and by the scan with `BEM_ROUGH_OUTER_NM` (300 nm) around it, so even a
small image needs several GB: the 21 × 21 image of the tutorial takes ~3 GB with a
sphere and ~6.5 GB with the cone (`first_order_fft`; 9 GB with `second_order_fft`).
With a localized charge they are much faster: a 1600-point image takes ~2 min.

**Windows and macOS.** There is no `fork()`, so `second_order_fft` computes its
windows in one process with `N_WORKERS` FFT and BLAS threads instead of `N_WORKERS`
processes: on a Windows 10 desktop it took about 4 times as long as on Linux for
the same work (the other methods ran about as fast as the hardware allows, ~1.8
times slower than the Xeon). It prints `second order: no fork() on this system`.

**Large charge rasters.** The FFT methods put the whole charge raster on their grid
(half a topography pixel), so their memory grows with the area of the charge raster,
not only with the scan. For a 17-point profile with the sphere and 10 µm cone, peak
memory:

| charge raster | `first_order_fft` | `second_order_fft` |
|---|---|---|
| 2 µm | 6 GB | 13.5 GB with 16 GB of memory; 26 GB with 110 GB free |
| 8 µm | 43 GB | more than 43 GB |

`second_order_fft` needs the memory of `first_order_fft` and its window matrices, which
it limits to half the memory available: with less memory the window is smaller, and if
it does not reach its tolerance a warning says so (`memory_limit`). Before building
their grids, a few seconds after the start, both methods estimate the memory they
need and stop with `not enough memory: ...` if it exceeds 90 % of the memory
available, instead of slowing the computer down by swapping. The message says what
sets the size of the grids (the charge, or the scan) and what to do.

The memory of `full_bem` (~0.5 GB per worker) and `zero_order_fft` (~1 GB) does not depend on
it. With a charge raster much wider than the scan, crop it for the FFT methods, or use
`full_bem`. Cropping drops the charge beyond the crop: with the cone, the charge between
1 and 4 µm from the tip gave up to 17 % of the AM roughness effect for a random charge
of 400 nm correlation length (5 % for 60 nm). Check a few points with `full_bem` and the
whole raster.

---

## 9. Using kpfm-bem from Python

The commands are thin layers over the package, which can also be used from a
script or a notebook:

```python
import numpy as np
from kpfm_bem.config import load_config
from kpfm_bem.run.tasks import run_full_bem_points

if __name__ == "__main__":
    C = load_config("CONFIG_BASIC.py", gap_nm=5.0)     # a file, with optional overrides
    cfg = C.settings()                                 # the settings dictionary
    points = np.array([[0.0, 0.0], [20.0, 0.0]])       # tip positions (nm)
    rows, meta = run_full_bem_points(points, cfg, "outputs/my_points")
    print(rows[0]["Vrough_AM_V"], rows[0]["VB_AM_V"])
```

- The `if __name__ == "__main__":` guard is required in a script. The workers are
  started as new Python processes that import the script, on every system.

- `load_config(path, **overrides)` reads a file, or all the defaults with
  `path = None`. Overrides take option names in any case.
- `run_full_bem_points` runs the method of `SOLUTION_METHOD` and returns one
  dictionary per point, with the columns of [section 4](#4-results).

---

## 10. Troubleshooting

| message | cause and remedy |
|---|---|
| `unknown option X (did you mean Y?)` | a misspelt option name in the configuration |
| `the charge raster has a mean of ...` (warning) | the raster charge is far from zero mean, which the far kernel assumes ([section 7](#7-points-near-the-edges-of-the-rasters)) |
| `not enough memory: ...` (FFT methods) | the charge raster is much wider than the scan: crop it or use `full_bem` ([section 8](#8-performance-and-hardware)) |
| a file is not found on Windows | a path with `\` in the configuration: use `/` or `r"..."` ([section 2](#2-configuration-files)) |
| `image reduced to the pixels that have 300 nm of topography raster around the tip` (warning) | part of the scan is too close to the edge of the topography raster: only the points with the margin are computed. Use `OUTSIDE_RASTER = "model"` to compute up to the edges, or `INVALID_POINT_POLICY = "nan"` to keep the requested scan with NaN there |
| `no image point has 300 nm of topography raster around the tip` | the whole scan is too close to the edges: move it inwards or use `OUTSIDE_RASTER = "model"` |
| `Flat cache mismatch` | a cache file does not match the settings: it is rebuilt automatically (`AUTO_BUILD_FLAT_CACHE`); delete the cache folder if the problem persists |
| `... outside flat-cache height range` (warning) | the topography under the tip goes beyond the cached heights: an exact solve is used for those points (slower, same accuracy) |
| `second order: the stencil check reaches ...` | the vertical derivatives of the second order are poorly resolved: use `SECOND_ORDER_HEIGHTS = 7` |
| `first order: point charges are not supported` | use a small Gaussian charge with the perturbative methods |
| `vertical spectroscopy is only available with SOLUTION_METHOD = 'full_bem'` | spectroscopy needs the full BEM |
| the first run is slow | Numba compiles the kernels once, and the flat cache is built once per film, tip and gap |
| fewer workers than requested | the program reduced `N_WORKERS` to the available cores |

If a result looks wrong:
1. run `kpfm-bem validate quick` to check the installation;
2. run `kpfm-bem check CONFIG` to see the settings actually used;
3. run `kpfm-bem convergence CONFIG` to see whether the discretization is the cause.
