# Tutorial: from installation to your first image

This tutorial takes about 25 minutes, about 15 of them waiting for calculations. It
covers:
- installing kpfm-bem and checking that it works;
- computing a profile and an image for the built-in example;
- reading the results;
- changing the case, using your own topography and charge rasters;
- the fast perturbative methods;
- checking the accuracy of a result.

The timings quoted were measured on Linux, on a 2.3 GHz Xeon workstation with the
default 4 parallel workers. An older desktop (a 4 GHz Core i7 of 2014, Windows 10)
took about twice as long. On Windows and macOS `second_order_fft` is slower still
(section 9).

---

## 1. Install and validate

You need Python 3.10 to 3.13 and git (see [Installation](../../README.md#installation)
in the README; Anaconda or Miniforge also work). Check them in a terminal (on
Windows, the "Anaconda Prompt" or PowerShell):

```bash
python --version                      # Python 3.10 ... 3.13
git --version
```

Install kpfm-bem in an environment of its own. With venv:

```bash
python -m venv kpfm-env
source kpfm-env/bin/activate          # Windows: kpfm-env\Scripts\activate
git clone https://github.com/kpfm-bem/kpfm-bem.git
python -m pip install ./kpfm-bem
```

or with conda:

```bash
conda create -n kpfm python=3.12
conda activate kpfm
git clone https://github.com/kpfm-bem/kpfm-bem.git
python -m pip install ./kpfm-bem
```

The environment must be active (`source kpfm-env/bin/activate` or `conda activate
kpfm`) in every new terminal where you use `kpfm-bem`. Without git, download the ZIP
file instead and install the unpacked folder (`./kpfm-bem-main`); see the README.

Check the installation:

```bash
kpfm-bem --version
kpfm-bem validate quick
```

`validate quick` takes about a minute. It runs the production code on a small
case against a frozen reference, and the flat-film solver against exact
solutions. Every line should end in `PASS`. `kpfm-bem validate all` (about 16
minutes on 4 cores) also checks the 3D solver, the sample mesh and the perturbative
methods.

> The first run of any command is slower: Numba compiles the numerical kernels
> and stores them for the next runs.

## 2. Create a configuration

```bash
kpfm-bem init mycase
cd mycase
```

This writes two configuration files:

- **`CONFIG_BASIC.py`** has the essential options: the physics, the tip, the
  topography, the charge, the scan and the computer.
- **`CONFIG_ADVANCED.py`** has all the options, also those of the meshes, the
  caches and the perturbative methods, which trade accuracy for speed.

Both are complete, interchangeable configurations: **run whichever you prefer.**
Every option not set in a file takes its default. You can therefore start with
the basic file, and later copy options from the advanced one into it, or start
from the advanced one and delete what you do not need.

A configuration is a Python file of `NAME = value` lines. Helper variables are
allowed if their names start with `_`:

```python
_R = 20.0
TIP_RADIUS_NM = _R
```

A misspelt option name stops the run with a suggestion, instead of being
silently ignored:

```
configuration error in CONFIG_BASIC.py:
  unknown option GAP_MN (did you mean GAP_NM?)
```

To see the meaning and default of any option, use `kpfm-bem options`. It takes
part of a name, for example `kpfm-bem options CHARGE`.

## 3. The example case

Without changes, `CONFIG_BASIC.py` describes the case below. The options of the
topography, the charge and the image window are set to this example (they are marked
`# example case` in the file); all the others keep their defaults.

| | |
|---|---|
| film | 750 nm thick, $\varepsilon_r$ = 4.1, on a grounded electrode |
| tip | sphere of radius 15 nm with a 15° cone 10 µm long (`TIP_GEOMETRY = 'sphere_cone'`), 7 nm above the surface below it |
| topography | two Gaussian bumps (`SURFACE_TYPE = 'composite'`, `SURFACE_COMPONENTS`), 3 and 2.4 nm high and 15 and 12 nm wide, at (−35, 0) and (45, 15) nm, on a 1000 × 1000 nm raster |
| charge | a Gaussian of width 20 nm and peak density 7.65 × 10⁻⁴ C/m² at the origin, 12 elementary charges in total (`CHARGE_TYPE = 'gaussian'`) |
| measurement | AM and FM (`KPFM_MODE = 'BOTH'`) |
| method | full BEM (`SOLUTION_METHOD = 'full_bem'`) |

Check it before running anything long:

```bash
kpfm-bem check CONFIG_BASIC.py
```

This reports the installed library versions, the settings that will be used, and
a *preflight* of the profile, image and spectroscopy. The preflight checks the
scan positions, the margins around them and the reference cache, without solving
anything. It ends with:

```
[PASS] Installation and configuration checks passed.
```

## 4. A profile

```bash
kpfm-bem profile CONFIG_BASIC.py
```

This computes $V^\mathrm{KPFM}$ at 151 points from (−100, 0) to (100, 0) nm (see
`PROFILE_START_NM`, `PROFILE_END_NM`, `PROFILE_N_POINTS`). It takes about 1 min:

```
[   1/151] point    0  runtime=4.43s  ETA~...
[   2/151] point    3  runtime=4.48s  ETA~...
...
Full BEM profile finished
Results: .../mycase/outputs/profile
Wall time: 63.3 s
```

The first point of each worker is slower (here 4.4 s, against 1.5 s for the
others), because it prepares the meshes of the flat references. The very first run
is slower still, because Numba compiles the numerical kernels. The first time a
given film, tip and gap are used,
kpfm-bem builds that cache, which takes 10–60 s, and stores it for later runs
(see [the flat-film cache](#the-flat-film-cache)).

The folder `outputs/profile/` contains:

| file | content |
|---|---|
| `profile.npz` | all the results as NumPy arrays (below) |
| `profile_AM.png`, `profile_FM.png` | $V_B$ and $V_\mathrm{rough}$ along the profile |
| `profile_roughness_AM.png`, `..._FM.png` | the roughness effect $V_\mathrm{rough} - V_B$ |
| `profile_topography.png` | h below the tip |
| `profile_capacitance_*.png` | C, C′, C″ |
| `config_used.json`, `run_summary.json` | the full settings and a summary of the run |
| `checkpoints/` | one file per point while the run is going: an interrupted run continues where it stopped; deleted when the run finishes |

The main entries of `profile.npz` are:

| column | meaning |
|---|---|
| `x_nm`, `y_nm`, `s_nm` | tip position and distance along the profile |
| `h_nm` | topography below the tip (the tip is at `h_nm` + `GAP_NM`) |
| `VB_AM_V`, `VB_FM_V` | $V^\mathrm{KPFM}$ over the flat film (uniform thickness, h = 0, same charge), in V |
| `Vrough_AM_V`, `Vrough_FM_V` | $V^\mathrm{KPFM}$ over the rough film, in V |
| `C_B_F`, `C_rough_F` | tip–sample capacitance (F) |
| `Cprime_*_F_per_m`, `Csecond_*_F_per_m2` | its first and second derivatives along the tip axis |

![V_KPFM along the profile](../images/tutorial_profile_AM.png)

$V^\mathrm{KPFM}$ peaks at 248 mV in AM and 649 mV in FM over the charge (s = 100 nm). On
this scale the flat and rough curves almost coincide. The topography matters near the
bumps, on the flanks of the charge: the profile crosses the top of the first one at
x = −35 nm (s = 65 nm) and passes 15 nm from the second, at x = 45 nm:

![Topography below the tip](../images/tutorial_profile_topography.png)
![Roughness effect](../images/tutorial_profile_roughness_AM.png)

The roughness effect reaches a few mV, about 2 % of the peak of the signal, well
above the resolution of KPFM:
- In AM it is negative over the first bump: −3.7 mV on its top and −5.4 mV on the
  flank that faces the charge, with +2.8 mV beyond its far flank.
- In FM (`profile_roughness_FM.png`) it has the opposite sign over the bump: +12.8 mV
  on its top and +16.6 mV just beyond it, and −5.9 mV between the bump and the charge.

The topography changes both the geometry of the tip–sample capacitor and the
distance between the tip, which follows the topography, and the charge.

## 5. An image

```bash
kpfm-bem image CONFIG_BASIC.py
```

This computes a 21 × 21 image over ±100 nm (`IMAGE_X_MIN_NM`, ...,
`IMAGE_NX`, `IMAGE_NY`), 441 points, in about 3 min. The results go to
`outputs/image/`:
- `image.npz` holds 2D arrays `[ny, nx]` plus the axes `x_nm` and `y_nm`;
- there are figures of $V_\mathrm{rough}$, of the roughness effect, of the topography and
  of the capacitances.

![Roughness effect, AM](../images/tutorial_image_roughness_AM.png)

The figure in the README is the same case on a 101 × 101 image
(`IMAGE_NX = IMAGE_NY = 101`, 10 201 points), in FM: about 13 min with
`N_WORKERS = 36`.

The run time scales with the number of points. A 128 × 128 full-BEM image is
about 40 times longer than this one, so for large images see
[faster methods](#9-faster-methods) below.

## 6. Reading the results in Python

```python
import numpy as np
import matplotlib.pyplot as plt

r = np.load("outputs/image/image.npz")
effect = 1e3 * (r["Vrough_AM_V"] - r["VB_AM_V"])          # mV
plt.pcolormesh(r["x_nm"], r["y_nm"], effect, shading="nearest")
plt.colorbar(label="V_rough - V_B (mV)")
plt.gca().set_aspect("equal")
plt.show()
```

With `SAVE_CSV = True` the results are also written as CSV, one row per point
(`profile.csv`, `image_long.csv`, `spectroscopy.csv`), for example for
`pandas.read_csv("outputs/profile/profile.csv")`.

## 7. Changing the case

Edit `CONFIG_BASIC.py` and run again. Some examples:

```python
TIP_RADIUS_NM = 25.0
GAP_NM = 5.0
TIP_GEOMETRY = 'sphere'           # the sphere alone, without the cone
CONE_HALF_ANGLE_DEG = 20.0        # or keep the cone and make it wider

CHARGE_TYPE = 'disk'              # uniform density SIGMA0_C_M2 within CHARGE_RADIUS_NM
CHARGE_RADIUS_NM = 20.0

SURFACE_TYPE = 'gaussian_random'  # random surface, SURFACE_AMPLITUDE_NM rms,
SURFACE_SCALE_NM = 20.0           # correlation length SURFACE_SCALE_NM, seed RANDOM_SEED
```

Each run writes to the folder named by `PROFILE_RUN_NAME` or `IMAGE_RUN_NAME`.
Change these names to keep earlier results. A run with the same folder and
different settings recomputes every point: each checkpoint carries a signature of
the settings, so results from different settings are never mixed.

### The flat-film cache

$V_B$ and the local flat references come from an accurate axisymmetric solver.
Its results for a given film, tip and gap are stored in a cache: `~/.cache/kpfm-bem`
on Linux, `~/Library/Caches/kpfm-bem` on macOS, `%LOCALAPPDATA%\kpfm-bem\Cache`
on Windows. When you change the thickness, $\varepsilon_r$, the tip or the gap, a new cache
is built automatically on the next run. `kpfm-bem build-cache CONFIG` builds it
in advance. The cache files can be deleted at any time; `kpfm-bem clean` deletes
them, together with the checkpoints of interrupted runs and the compiled kernels.

## 8. Your own topography and charge

Measured data enter as rasters: 2D arrays in `.npy`, `.npz`, `.csv`, `.txt` or
`.dat` files. This script writes a synthetic example of both:

```python
# make_rasters.py
import numpy as np

n, L = 400, 1000.0                             # 400 x 400 pixels over 1000 nm (2.5 nm pixels)
x = (np.arange(n) + 0.5) * L / n - L / 2       # pixel centres (nm), image centred on the origin
X, Y = np.meshgrid(x, x)                       # rows: y, columns: x

rng = np.random.default_rng(1)                 # random topography: 2 nm rms, 20 nm correlation
k = np.fft.fftfreq(n, L / n)
K2 = k[None, :]**2 + k[:, None]**2
h = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-0.5 * K2 * (2 * np.pi * 20.0)**2)))
h *= 2.0 / h.std()
np.save("height_nm.npy", h)

sigma = 2e-4 * np.exp(-0.5 * ((X - 30.0)**2 + Y**2) / 25.0**2)   # charge density (C/m^2)
np.save("sigma_C_m2.npy", sigma)
```

and these lines in the configuration use them:

```python
TOPOGRAPHY_SOURCE = 'file'
TOPOGRAPHY_FILE = 'height_nm.npy'       # relative paths are relative to the configuration file
TOPOGRAPHY_HEIGHT_SCALE = 1.0           # factor to nm (e.g. 1e9 for heights in m)
LX_NM = 1000.0                          # field of view of the raster
LY_NM = 1000.0

CHARGE_TYPE = 'file'
CHARGE_FILE = 'sigma_C_m2.npy'          # projected density, C/m^2
```

`kpfm-bem check` warns here that the charge raster has a nonzero mean. The code takes
the charge outside a raster as zero and assumes that, far from the tip, it averages
out, which is not true of a uniform charge. This example is a single Gaussian well
inside the raster, so zero outside is exact, and the warning can be ignored.

Conventions of the rasters:
- **Geometry.**
  - Row `j` of the array is y and column `i` is x. Row 0 is the lowest y.
  - The raster covers `LX_NM` × `LY_NM`, centred on the origin, with values at
    the pixel centres.
  - Pixels must be square.
- **Heights.** The mean of a topography raster is removed: `THICKNESS_NM` is the
  mean thickness of the film, and h = 0 its mean surface. $V_B$ refers to that
  surface.
- **Charge.** The charge raster may have its own size and field of view
  (`CHARGE_FILE_LX_NM`, `CHARGE_FILE_LY_NM`). It is interpolated bilinearly, and
  by default it is zero outside its field of view.
- **Margins.** The full BEM needs 300 nm of topography around every tip position
  (`BEM_ROUGH_OUTER_NM`). With a 1000 nm raster, the scan must therefore stay
  within ±200 nm of the centre. Points closer to the edge are left out, with a
  warning (`INVALID_POINT_POLICY = 'nan'` keeps them as NaN). `OUTSIDE_RASTER =
  'model'` instead computes points up to the edges, and adds error bars for the
  unknown topography and charge outside the raster.

## 9. Faster methods

For large images, the perturbative methods expand $V^\mathrm{KPFM}$ in powers of the
topography. They compute the whole image at once with FFT correlations:

```python
SOLUTION_METHOD = 'first_order_fft'     # or 'second_order_fft'
IMAGE_RUN_NAME = 'image_first_order'
```

The cost hardly depends on the number of scan points, so the method pays off for
large images. For example, the same case on a 2000 nm topography raster
(`LX_NM = LY_NM = 2000`, `TOPOGRAPHY_NX = TOPOGRAPHY_NY = 1025`, so that the scan keeps
its 300 nm margin) with a 256 × 256 image over ±500 nm takes about 4 minutes with
`first_order_fft` (2 with a sphere tip), against several hours with the full BEM.
For the 21 × 21 image of this tutorial it is slower.

The expansion is accurate when the topography is small compared with the gap and
the tip radius. The example has 3 nm bumps under a 7 nm gap:

| method | error of the roughness effect, AM | FM | time, 21 × 21 image |
|---|---|---|---|
| `first_order_fft` | 10.7 % | 2.9 % | 2.0 min |
| `second_order_fft` | 0.4 % | 1.4 % | 5.5 min |

The errors are against the full BEM, in % of the maximum of $V_\mathrm{rough} - V_B$. The
full BEM took about 3 min for this image. The second order chooses the size of its
local window by itself and reports it (here ±225 nm).

These methods need much more memory than the full BEM, even for this small image:
about 6.5 GB for `first_order_fft` with this tip (3 GB with a sphere) and 10 GB for
`second_order_fft`. Close other programs on a 16 GB computer. If the memory is not
enough, the run stops after a few seconds with a message. The second order spends
at most half of the free memory on its windows. With less memory it may stop at a
smaller window than the accuracy needs, and then it warns ("window ... stopped by
memory_limit"). On Linux the second order distributes its windows over processes
(fork); on Windows and macOS it runs them in one process with threaded FFTs, which
on Windows took about 4 times as long for the same work.

To ignore the topography altogether, use the zero order:

```python
SOLUTION_METHOD = 'zero_order_fft'      # flat film only: V_rough = V_B
```

It computes only the flat film, with the same kernel as the $V_B$ of the full BEM
(they agree to 10⁻⁸), and needs no topography margins around the scan. Any image
takes a few seconds: 5 s for this one, and also for 256 × 256 points over
±500 nm. `kpfm-bem convergence` with this method reports, in its row
*expansion*, how much the topography would change $V^\mathrm{KPFM}$ (here
5.1 mV in AM and 7.7 mV in FM at its points, 2.1 % and 1.2 % of the signal).

## 10. How accurate is the result?

```bash
kpfm-bem convergence CONFIG_BASIC.py
```

This chooses five points of the image:
- those with the largest height, slope and charge;
- the centre;
- others spread over the image.

It then recomputes them, refining one discretization setting at a time: the
sample mesh, the charge grid, the domain, the reference cache and, for the
perturbative methods, the expansion itself, which it compares with the full BEM.
It reports two tables:

- **A.** The change of the roughness effect $V_\mathrm{rough} - V_B$, in % of its maximum.
- **B.** The change of $V^\mathrm{KPFM}$ itself, in mV and in % of V.

For the example case it takes about 2 minutes:
- **Table A.** The changes of the roughness effect on $V_\mathrm{AM}$ and $V_\mathrm{FM}$
  stay below 0.2 %, except for a finer sample mesh, which changes it by 0.3 % in AM
  and 0.4 % in FM (0.016 and 0.03 mV). The column C (capacitance) changes more with
  the domain (2 %): C depends on the whole sample under the cone, and enters
  $V^\mathrm{KPFM}$ only through its derivatives, which the other columns check.
- **Table B.** $V^\mathrm{KPFM}$ itself changes by at most 0.006 % (0.03 mV).

If a row shows a change larger than you can accept, copy the corresponding
option from `CONFIG_ADVANCED.py`, refine it, and check again.

The numerical settings are not the only source of error. In a real measurement,
the raster resolution, charge or topography outside the image, noise, and the
real shape of the tip are often larger. `convergence` lists them at the end. The
user manual discusses them in
[Accuracy and how to check it](user_manual.md#6-accuracy-and-how-to-check-it).
The tip matters most in AM: without the cone (`TIP_GEOMETRY = 'sphere'`) the AM
peak would be 679 mV instead of 248 mV, and the FM peak 541 mV instead of 649 mV.

## 11. Next steps

- `kpfm-bem spectroscopy CONFIG` computes $V^\mathrm{KPFM}$ versus the gap at one position.
- `kpfm-bem benchmark` finds the best number of workers (`N_WORKERS`) for your
  computer.
- The [user manual](user_manual.md) describes the model, the methods, the results and
  the accuracy in detail, and the [options reference](options.md) lists every option.
