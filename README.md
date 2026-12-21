# kpfm-bem

**Kelvin probe force microscopy (KPFM) on rough, charged dielectric films.**

kpfm-bem computes the KPFM signal (the contact-potential compensation voltage
$V^\mathrm{KPFM}$ in amplitude- and frequency-modulation modes) that a conducting tip
measures over a dielectric film of thickness t on a grounded electrode. The film is a
homogeneous, linear dielectric of permittivity $\varepsilon_0\varepsilon_r$, with no charge in its
bulk, and the tip is in vacuum (or air), of permittivity $\varepsilon_0$. The film carries a
charge distribution σ(x, y) on its upper surface, at height t + h(x, y) above the
electrode. The topography h(x, y), measured or synthetic, is the deviation from the
mean surface of the film (h = 0). The tip scans the surface at a constant vertical
gap: over each point (x, y) its apex is at height t + h(x, y) + gap. The
electrostatics is solved with a boundary-element
method (BEM), with no small-slope or small-height approximation, or with first-
and second-order expansions in the topography for fast, large images. The flat
film alone (no topography) takes seconds for any image.

## What it computes

For each tip position $\mathbf r_\mathrm{tip}$ on a profile, an image or a vertical (gap) spectroscopy,
kpfm-bem returns:

| quantity | meaning |
|---|---|
| `VB_AM_V`, `VB_FM_V` | $V^\mathrm{KPFM}$ over the **flat** film (uniform thickness t, h = 0), the same charge |
| `Vrough_AM_V`, `Vrough_FM_V` | $V^\mathrm{KPFM}$ over the **rough** film, tip at $h(\mathbf r_\mathrm{tip})$ + gap |
| `C_*`, `Cprime_*`, `Csecond_*` | tip–sample capacitance and its first and second derivatives along the tip axis, flat and rough |

The roughness effect is `Vrough − VB`. It tells apart the contrast that comes
from the charge and the contrast the topography adds to it.

![Effect of the topography on the FM signal over a Gaussian charge](docs/images/readme_image_roughness_FM.png)

*Roughness effect on $V^\mathrm{KPFM}$ (FM), $V_\mathrm{rough} - V_B$, under a 15 nm tip with a 10 µm cone at a 7 nm gap. Two Gaussian bumps of 3 and
2.4 nm sit at (−35, 0) and (45, 15) nm, on the flanks of a Gaussian charge of 20 nm width
and 12 elementary charges at the origin. The example case of the
[tutorial](docs/manual/tutorial.md), written by `kpfm-bem init`, is a 21 × 21 version of
this image.*

## Model

- **Sample:** a dielectric film (thickness t and $\varepsilon_r$) on a grounded plane.
- **Topography:** the upper surface of the film, h(x, y), is
  - a measured raster (`TOPOGRAPHY_SOURCE = "file"`: `.npy`, `.npz`, `.csv` or `.txt`), or
  - a synthetic surface: Gaussian bumps or valleys, ridges, trenches, 1D and 2D sinusoids, a Gaussian random surface, or a sum of these (`composite`).

  The raster is interpolated with a bicubic spline, and its mean is removed, so t is the mean thickness of the film (for the analytic surfaces, the thickness far from their features). Around each tip position the real topography is used within 150 nm (`BEM_ROUGH_INNER_NM`) and brought smoothly to h = 0 at 300 nm (`BEM_ROUGH_OUTER_NM`). The tip follows the topography at a constant gap. Near the edges of a measured image, `OUTSIDE_RASTER = "model"` extends the rasters and gives error bars for the unknown topography and charge outside them.
- **Tip:** a sphere with a tangent cone (default; 10 µm long, 15° half-angle), or a sphere alone. Other tips of revolution can be added as plug-ins.
- **Charge:** point, disk, Gaussian, dipole, or a measured raster. σ is, by default, the charge per unit of projected area of the (x, y) plane (`CHARGE_DENSITY_REFERENCE = "projected"`), and the flat film of V_B carries the same charge as the rough film; `"surface"` takes σ per unit of area of the actual surface (σ√(1+|∇h|²) per projected area, also for V_B).

## Solution methods

| `SOLUTION_METHOD` | what it is | typical cost |
|---|---|---|
| `full_bem` (default) | full BEM at every tip position | ~0.7–1.1 s per point and core in an image (256 × 256: 3.5–5 h on 4 cores) |
| `zero_order_fft` | the flat film only (no topography, $V_\mathrm{rough} = V_B$); whole image at once by FFT | 256 × 256 image in a few seconds |
| `first_order_fft` | first order in h(x, y); whole image at once by FFT correlations | 256 × 256 image in ~3 min (~1.5 min with a sphere tip) |
| `second_order_fft` | first plus second order, local windows | 256 × 256 image in ~40–56 min |
| `first_order_real_space` | the first order point by point (validation) | like `full_bem` |

The perturbative methods are accurate when the topography is small compared with
the tip radius and the gap. `kpfm-bem convergence` compares them with the full BEM
on your own case.

## Installation

kpfm-bem runs on Linux, macOS and Windows. It needs, installed beforehand:

- **Python 3.10 to 3.13**, either from [python.org](https://www.python.org/downloads/)
  (or the system Python on Linux) or from a conda distribution
  ([Miniforge](https://conda-forge.org/download/) or Anaconda);
- **git**, to download the code ([git-scm.com](https://git-scm.com/downloads)).
  Without git, download the ZIP file from the GitHub page ("Code" → "Download ZIP")
  and unpack it. The folder is then called `kpfm-bem-main` instead of `kpfm-bem`: use
  that name in the `pip install` line below. It must contain `pyproject.toml`
  directly; some unzip tools (7-Zip "Extract files...", Windows "Extract all") add
  a second folder level of the same name, so check it.

No compiler is needed. The other dependencies (numpy, scipy, numba, pandas,
matplotlib and threadpoolctl) are installed automatically. Install kpfm-bem in an
environment of its own, with venv:

```bash
python -m venv kpfm-env
source kpfm-env/bin/activate          # Windows: kpfm-env\Scripts\activate
git clone https://github.com/kpfm-bem/kpfm-bem.git
python -m pip install ./kpfm-bem
kpfm-bem validate quick               # ~1 min
```

or with conda:

```bash
conda create -n kpfm python=3.12
conda activate kpfm
git clone https://github.com/kpfm-bem/kpfm-bem.git
python -m pip install ./kpfm-bem
kpfm-bem validate quick
```

Activate the environment (`source kpfm-env/bin/activate` or `conda activate kpfm`)
in every new terminal before using `kpfm-bem`. On Windows, run the conda commands in
the Anaconda Prompt (in PowerShell, `conda activate` works only after
`conda init powershell` has been run once).

## Quick start

```bash
kpfm-bem init mycase                       # writes CONFIG_BASIC.py and CONFIG_ADVANCED.py
cd mycase
kpfm-bem check CONFIG_BASIC.py             # checks the installation and the configuration
kpfm-bem profile CONFIG_BASIC.py           # V_KPFM along a line   (~50 s with 4 cores)
kpfm-bem image CONFIG_BASIC.py             # V_KPFM image          (~3 min with 4 cores)
```

The results (CSV, NumPy `.npz` and figures) go to `mycase/outputs/`. A
configuration is a Python file of `NAME = value` lines; every option not set
takes its default. It is run as Python code, so run only configurations that you
wrote or trust, as with any script.
- **`CONFIG_BASIC.py`** has the essential options.
- **`CONFIG_ADVANCED.py`** lists all of them, including those that trade accuracy for speed.

Either one can be run. See the **[tutorial](docs/manual/tutorial.md)**.

## Commands

| command | |
|---|---|
| `kpfm-bem init [FOLDER]` | write the configuration templates |
| `kpfm-bem check [CONFIG]` | installation, configuration and preflight checks (no solve) |
| `kpfm-bem profile CONFIG` | $V^\mathrm{KPFM}$ along a line or a path |
| `kpfm-bem image CONFIG` | $V^\mathrm{KPFM}$ image |
| `kpfm-bem spectroscopy CONFIG` | $V^\mathrm{KPFM}$ versus the gap |
| `kpfm-bem convergence CONFIG` | how much the result changes when each discretization setting is refined |
| `kpfm-bem build-cache CONFIG` | build the flat-film reference cache now |
| `kpfm-bem benchmark [CONFIG]` | best number of parallel workers on this computer |
| `kpfm-bem options [TEXT]` | list the options and their defaults |
| `kpfm-bem clean [CONFIG]` | delete checkpoints, flat-film caches and compiled kernels (all regenerable) |
| `kpfm-bem validate [quick\|all\|NAME]` | validate the installation against exact solutions and references |

## Accuracy and validation

- **Against exact solutions.** The solvers are checked against the sphere–plane series and the layered-film Green function (`kpfm-bem validate exact`, `axisymmetric`). The full BEM is also checked against refined meshes (`pixel`), and the perturbative methods against the full BEM (`perturbative`).
- **On your own case.** `kpfm-bem convergence` refines each setting in turn and reports the change of $V^\mathrm{KPFM}$ and of the roughness effect. The default settings target errors of about 0.1 % of $V^\mathrm{KPFM}$.
- **What cannot be checked numerically.** In real measurements the dominant uncertainties usually come from the inputs: the raster resolution, charge or topography outside the image, noise, and the real tip shape. See the user manual, [Accuracy and how to check it](docs/manual/user_manual.md#6-accuracy-and-how-to-check-it).

## Documentation

- [Tutorial](docs/manual/tutorial.md): from installation to your first image
- [User manual](docs/manual/user_manual.md): the model, configuration, commands, results, methods and accuracy
- [Options reference](docs/manual/options.md): every option, with its default
- [Technical notes](docs/technical_notes.md): the formulation, the numerical methods, their validation and limits

PDF versions of these documents are attached to every
[release](https://github.com/kpfm-bem/kpfm-bem/releases).

## How to cite

If you use kpfm-bem in published work, please cite:

> E. Palacios-Lidon and A. M. Somoza, *kpfm-bem: …*, SoftwareX, submitted (2026).

and the software version you used. Each release has its own DOI on Zenodo; version
1.0.0 is [doi:10.5281/zenodo.25478285](https://doi.org/10.5281/zenodo.25478285). GitHub's
"Cite this repository" button gives the reference in APA and BibTeX
(`CITATION.cff`).

## Authors

- Elisa Palacios-Lidón ([ORCID 0000-0002-0785-8566](https://orcid.org/0000-0002-0785-8566))
- Andrés M. Somoza ([ORCID 0000-0002-7402-4668](https://orcid.org/0000-0002-7402-4668))

Centro de Investigación en Óptica y Nanofísica (CIOyN), Department of Physics,
University of Murcia, E-30100 Murcia, Spain. Both are corresponding authors.

## Acknowledgements

This work was supported by Grant PID2025-172636NB-I00 funded by
MICIU/AEI/10.13039/501100011033.

The development of kpfm-bem was assisted by AI tools: Claude (Anthropic, Claude
Opus 5.5) and ChatGPT (OpenAI, ChatGPT 6). They helped write and review code,
tests and documentation under the direction of the authors, who designed the
physics and the numerical methods, checked the results and take full
responsibility for the software.

## License

Copyright © 2026 Universidad de Murcia.

kpfm-bem is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version (GPL-3.0-or-later). It is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. See [`LICENSE`](LICENSE) for the full text.
