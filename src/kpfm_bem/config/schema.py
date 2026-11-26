# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""The configuration options: name, default, level, section, documentation and conversion.

This table is the single source of the defaults.  A configuration file sets any subset of the
options (missing ones take these defaults); the templates CONFIG_BASIC.py (level "basic") and
CONFIG_ADVANCED.py (all options) are generated from it by `kpfm-bem init`.  The options of the
tip types, and the lists of tips, surfaces, charge types and methods in the documentation, come
from their registries, so a new type appears here without editing this file.
"""
from dataclasses import dataclass
import importlib
from typing import Any, Callable


@dataclass(frozen=True)
class Option:
    name: str                               # name in the configuration file (upper case)
    default: Any
    level: str                              # "basic" or "advanced"
    section: str
    doc: str
    convert: Callable | None = None         # value -> value of the settings dictionary
    key: str | None = None                  # key of the settings dictionary (default: name.lower())

    @property
    def cfg_key(self):
        return self.key or self.name.lower()


def _lower(v):
    return str(v).lower()


def _path(v):
    return str(v) if v is not None else None


def _offsets(v):
    return str(v).lower() if isinstance(v, str) else tuple(v)


def _optional_nm(v):
    """None (off) or a positive length in nm."""
    if v is None:
        return None
    v = float(v)
    if not v > 0:
        raise ValueError(f"expected None or a positive number of nm (got {v})")
    return v


def _second_order_half(v):
    """SECOND_ORDER_HALF_NM: "auto" or a positive half size in nm."""
    if isinstance(v, str):
        if v.strip().lower() != "auto":
            raise ValueError(f'SECOND_ORDER_HALF_NM must be "auto" or a number of nm (got {v!r})')
        return "auto"
    v = float(v)
    if not v > 0:
        raise ValueError(f"SECOND_ORDER_HALF_NM must be positive (got {v})")
    return v


def _tips():
    from kpfm_bem.tips import available_tips
    return available_tips()


def _surfaces():
    from kpfm_bem.sample.surfaces import available_surfaces
    return available_surfaces()


def _charges():
    from kpfm_bem.sample.charge import available_charge_types
    return available_charge_types()


def _methods():
    from kpfm_bem.methods import METHODS
    return tuple(f'"{m.name}": {m.description}' for m in METHODS.values())


B, A = "basic", "advanced"
PHYS, TIP, METH, TOPO, CHG, EDGE, TASK, OUT, COMP = ("Physics", "Tip", "Solution method", "Topography", "Charge",
                                                     "Edges of the rasters", "Tasks", "Output", "Computer")
MESH, CACHE, PERT, CHGA = ("Full BEM sample mesh", "Flat-film reference cache", "Perturbative methods",
                           "Charge (details)")

SECTION_DOCS = {
    PHYS: "The film on its grounded electrode and the measurement.",
    TIP: "The conducting tip, a body of revolution (kpfm_bem/tips).",
    METH: "How V_rough (the rough, charged sample at constant gap) is computed.  The program returns, for\n"
          "every tip position, V_B (flat film of uniform thickness, h = 0, tip at GAP_NM) and V_rough,\n"
          "and C, C', C'' for both; the roughness effect is V_rough - V_B.",
    TOPO: "h is measured from the mean surface of the film (z = THICKNESS_NM above the electrode).\n"
          "TOPOGRAPHY_SOURCE = \"file\": a measured raster, its mean is removed;\n"
          "\"synthetic\": SURFACE_TYPE sampled on TOPOGRAPHY_NX x TOPOGRAPHY_NY pixels over LX_NM x LY_NM\n"
          "(analytic surfaces are used as defined, their far plane is h = 0).",
    CHG: "The surface charge of the film.",
    EDGE: "Scan points near the edges of the topography and charge rasters.",
    TASK: "The scan positions of the profile, image and vertical-spectroscopy commands.",
    OUT: "Where the results go (paths relative to this file).",
    COMP: "How the computer is used; never changes the result.  N_WORKERS x threads per worker is\n"
          "reduced to the available cores.  `kpfm-bem benchmark` measures the best layout.",
    MESH: "Quadtree of pixel blocks on the bicubic spline of the topography, block size\n"
          "<= PIXEL_KAPPA*sqrt(l^2 + r^2), l = sqrt(2 R d_min); the rough surface goes smoothly to the\n"
          "mean surface h = 0 between BEM_ROUGH_INNER_NM and BEM_ROUGH_OUTER_NM from the tip.",
    CACHE: "Flat film at the local height under the tip, from the axisymmetric solver (polynomial in h).",
    PERT: "First and second order in the topography (SOLUTION_METHOD = first_order_* / second_order_fft).",
    CHGA: "Conventions and sampling of the charge.",
}

OPTIONS = [
    # ------------------------------------------------------------------ basic
    Option("THICKNESS_NM", 750.0, B, PHYS, "mean film thickness (nm): the mean surface is at this height above the electrode"),
    Option("EPSILON_R", 4.1, B, PHYS, "relative permittivity of the film"),
    Option("KPFM_MODE", "BOTH", B, PHYS, '"AM", "FM" or "BOTH" ("AM" skips the FM-only states)'),
    Option("V_CPD_V", 0.0, B, PHYS, "contact potential difference (V)"),
    Option("TIP_GEOMETRY", "sphere_cone", B, TIP, lambda: "one of: " + ", ".join(_tips())),
    Option("TIP_RADIUS_NM", 15.0, B, TIP, "apex radius (nm)"),
    Option("GAP_NM", 7.0, B, TIP, "apex-sample gap (nm): tip at h(r_s) + GAP_NM over the point r_s"),
    Option("SOLUTION_METHOD", "full_bem", B, METH, lambda: "\n".join(_methods()), _lower),
    Option("TOPOGRAPHY_SOURCE", "synthetic", B, TOPO, '"synthetic" or "file"'),
    Option("TOPOGRAPHY_FILE", None, B, TOPO, "raster file (.npy, .npz, .csv, .txt, .dat)", _path),
    Option("TOPOGRAPHY_NPZ_KEY", None, B, TOPO, "array name inside a .npz file"),
    Option("TOPOGRAPHY_HEIGHT_SCALE", 1.0, B, TOPO, "factor that converts the file values to nm"),
    Option("LX_NM", 1000.0, B, TOPO, "field of view of the topography raster (nm)"),
    Option("LY_NM", 1000.0, B, TOPO, ""),
    Option("TOPOGRAPHY_NX", 513, B, TOPO, "pixels of a synthetic surface"),
    Option("TOPOGRAPHY_NY", 513, B, TOPO, ""),
    Option("SURFACE_TYPE", "double_bump", B, TOPO, lambda: "synthetic surface: " + ", ".join(_surfaces())),
    Option("SURFACE_AMPLITUDE_NM", 3.0, B, TOPO, "amplitude (rms for gaussian_random) (nm)"),
    Option("SURFACE_SCALE_NM", 15.0, B, TOPO, "width or correlation length (nm)"),
    Option("SURFACE_WAVELENGTH_NM", 15.0, B, TOPO, "wavelength of the sinusoids (nm)"),
    Option("SURFACE_CENTER_X_NM", 0.0, B, TOPO, "centre (phase origin of the sinusoids) (nm)"),
    Option("SURFACE_CENTER_Y_NM", 0.0, B, TOPO, ""),
    Option("SURFACE_COMPONENTS", None, B, TOPO, 'composite: list of dicts such as {"type": "gaussian_bump",\n'
           '"amplitude_nm": 3.0, "scale_nm": 15.0, "center_x_nm": 0.0, "center_y_nm": 0.0}'),
    Option("RANDOM_SEED", 3, B, TOPO, "seed of gaussian_random"),
    Option("CHARGE_TYPE", "gaussian", B, CHG, lambda: "one of: " + ", ".join(_charges()) + ' ("file": a raster)'),
    Option("CHARGE_X_NM", 0.0, B, CHG, "centre of an analytic charge (nm)"),
    Option("CHARGE_Y_NM", 0.0, B, CHG, ""),
    Option("SIGMA0_C_M2", 20.0e-5, B, CHG, "density of a disk / peak density of a Gaussian (C/m^2)", key="sigma0_C_m2"),
    Option("POINT_Q_E", 1.0, B, CHG, "point charge (elementary charges)"),
    Option("CHARGE_RADIUS_NM", 20.0, B, CHG, "disk radius (nm)"),
    Option("CHARGE_SCALE_NM", 15.0, B, CHG, "Gaussian width (nm)"),
    Option("DIPOLE_SEPARATION_NM", 60.0, B, CHG, "separation of the two Gaussians of a dipole (nm)"),
    Option("CHARGE_FILE", None, B, CHG, "charge raster (projected density, C/m^2)", _path),
    Option("CHARGE_FILE_NPZ_KEY", None, B, CHG, "array name inside a .npz file"),
    Option("CHARGE_FILE_LX_NM", None, B, CHG, "field of view of the charge raster (nm); None: LX_NM"),
    Option("CHARGE_FILE_LY_NM", None, B, CHG, "None: LY_NM"),
    Option("OUTSIDE_RASTER", "unknown", B, EDGE, '"unknown": no assumption about the outside: the charge outside its raster is\n'
           'zero, no error is estimated, and points need BEM_ROUGH_OUTER_NM of topography around them;\n'
           '"model": points up to the raster edges, and error bars (uV_charge_*, uV_topo_*) for the\n'
           "unknown charge (random, of zero mean) and topography outside", _lower),
    Option("PROFILE_PATH_FILE", None, B, TASK, "CSV with columns x_nm, y_nm; None: straight line", _path),
    Option("PROFILE_START_NM", (-100.0, 0.0), B, TASK, "profile: start and end (x, y) nm and number of points"),
    Option("PROFILE_END_NM", (100.0, 0.0), B, TASK, ""),
    Option("PROFILE_N_POINTS", 151, B, TASK, ""),
    Option("PROFILE_RUN_NAME", "profile", B, TASK, "output folder of the profile"),
    Option("IMAGE_X_MIN_NM", -150.0, B, TASK, "image: scan rectangle (nm) and pixels"),
    Option("IMAGE_X_MAX_NM", 150.0, B, TASK, ""),
    Option("IMAGE_Y_MIN_NM", -150.0, B, TASK, ""),
    Option("IMAGE_Y_MAX_NM", 150.0, B, TASK, ""),
    Option("IMAGE_NX", 21, B, TASK, ""),
    Option("IMAGE_NY", 21, B, TASK, ""),
    Option("IMAGE_RUN_NAME", "image", B, TASK, "output folder of the image"),
    Option("SPECTROSCOPY_X_NM", 0.0, B, TASK, "vertical spectroscopy (full BEM): lateral position (nm)"),
    Option("SPECTROSCOPY_Y_NM", 0.0, B, TASK, ""),
    Option("SPECTROSCOPY_GAP_FILE", None, B, TASK, "CSV with a column gap_nm (order kept); None: the range below", _path),
    Option("SPECTROSCOPY_GAP_START_NM", 50.0, B, TASK, "gap range (nm), number of gaps and spacing"),
    Option("SPECTROSCOPY_GAP_END_NM", 2.0, B, TASK, ""),
    Option("SPECTROSCOPY_N_POINTS", 50, B, TASK, ""),
    Option("SPECTROSCOPY_SPACING", "linear", B, TASK, '"linear" or "log"'),
    Option("SPECTROSCOPY_RUN_NAME", "vertical_spectroscopy", B, TASK, "output folder of the spectroscopy"),
    Option("OUTPUT_DIR", "outputs", B, OUT, "folder of the results", _path),
    Option("N_WORKERS", 4, B, COMP, "parallel worker processes"),
    # ------------------------------------------------------------------ advanced
    Option("INVALID_POINT_POLICY", "valid", A, EDGE, 'points without enough topography around them: "valid" (image and\n'
           'profile reduced to the points that have it, with a warning) or "nan" (the requested scan, NaN there)', _lower),
    Option("CHARGE_OUTSIDE_S", None, A, EDGE, "S = integral of the charge correlation (C^2/m^2); None: from the raster"),
    Option("TOPOGRAPHY_OUTSIDE_S", None, A, EDGE, "S of the topography (m^4); None: from the raster"),
    Option("RESUME", True, A, OUT, "reuse the checkpoints of an interrupted run with the same settings"),
    Option("SAVE_PNG", True, A, OUT, "save the plots"),
    Option("SAVE_CSV", False, A, OUT, "also save the results as CSV, one row per point (the .npz has the same data)"),
    Option("SHOW_PLOTS", False, A, OUT, "show the plots"),
    Option("SAVE_POINT_KERNELS", False, A, OUT, "full BEM: save the AM/FM kernels of SAVE_KERNEL_INDICES"),
    Option("SAVE_KERNEL_INDICES", [], A, OUT, "profile/image point indices whose kernels are saved"),
    Option("SPECTROSCOPY_SAVE_KERNEL_INDICES", [], A, OUT, "spectroscopy indices whose kernels are saved"),
    Option("PROGRESS_EVERY", 1, A, OUT, "progress line every this many points"),
    Option("NUMBA_THREADS_PER_WORKER", 1, A, COMP, "Numba threads inside each worker"),
    Option("BLAS_THREADS_PER_WORKER", 1, A, COMP, "BLAS/LAPACK threads inside each worker"),
    Option("RUNTIME_PROFILE_NAME", "default_4x1", A, COMP, "label saved with every run"),
    Option("ESTIMATED_EFFECTIVE_SECONDS_PER_POINT", 0.30, A, COMP, "planning only: printed time estimates"),
    Option("SPECTROSCOPY_ESTIMATED_SECONDS_PER_POINT", 4.5, A, COMP, ""),
    Option("BENCHMARK_WORKER_COUNTS", (1, 2, 3, 4), A, COMP, "kpfm-bem benchmark: worker counts, repeats and grid"),
    Option("BENCHMARK_REPEATS", 3, A, COMP, ""),
    Option("BENCHMARK_GRID_NX", 8, A, COMP, ""),
    Option("BENCHMARK_GRID_NY", 4, A, COMP, ""),
    Option("PIXEL_KAPPA", 0.15, A, MESH, "block size factor (smaller: finer mesh)", float),
    Option("PIXEL_MAX_BLOCK_NM", 256.0, A, MESH, "largest block within 1200 nm (nm)", float),
    Option("PIXEL_FAR_MAX_BLOCK_NM", 2048.0, A, MESH, "largest block beyond 1200 nm (nm)", float),
    Option("BEM_SAMPLE_RADIUS_NM", "auto", A, MESH, 'radius of the quadtree (nm); "auto": chosen by the tip type\n'
           "(1200 nm for the sphere, the cone length for sphere_cone; with a charge raster also the kernel\n"
           "grid and, up to 4 times that radius, 1.5 times the reach of the raster charge); beyond it the sample stays at h_p"),
    Option("BEM_ROUGH_INNER_NM", 150.0, A, MESH, "real topography within this distance of the tip (nm)"),
    Option("BEM_ROUGH_OUTER_NM", 300.0, A, MESH, "brought to the mean surface h = 0 at this distance (nm)"),
    Option("KERNEL_HALF_WIDTH_NM", 1200.0, A, MESH, "half width (nm) of the charge grid: the square centred on the tip where the\n"
           "charge is sampled and acted on by the flat-film response (full_bem, zero_order_fft); charge\n"
           'of a raster farther from the tip is added afterwards with the same flat kernel'),
    Option("KERNEL_N", 1201, A, MESH, "nodes per side of the charge grid (odd: the tip on a node); step\n"
           "2 KERNEL_HALF_WIDTH_NM / (KERNEL_N - 1), 2 nm by default. The charge is sampled at this step:\n"
           "keep it well below its finest feature (1 nm, KERNEL_N 2401, for edges of 1-2 nm)"),
    Option("USE_FLAT_CACHE", True, A, CACHE, "use the cache (False: exact flat solve at every point)"),
    Option("AUTO_BUILD_FLAT_CACHE", True, A, CACHE, "build a matching cache when the physics changes"),
    Option("FLAT_CACHE_OUT_OF_RANGE_POLICY", "exact_fallback", A, CACHE,
           'outside the cached heights: "exact_fallback" (exact solve) or "error"'),
    Option("FLAT_CACHE_OFFSETS_NM", "auto", A, CACHE, 'heights of the cache (nm); "auto": from the scan', _offsets),
    Option("FLAT_CACHE_POLY_DEGREE", 2, A, CACHE, "polynomial degree in the height"),
    Option("FLAT_CACHE_DIR", None, A, CACHE, "cache folder; None: the user cache folder (shared by all runs)", _path),
    Option("FLAT_CACHE_FIT_WARN", 1e-4, A, CACHE, "warning above this relative training error of the polynomial", float),
    Option("FIRST_ORDER_REFERENCE", "local", A, PERT, '"local": exact flat film at the local height h_p, linear in\n'
           'h - h_p (more accurate; required by second_order_fft); "nominal": everything linear about h = 0', _lower),
    Option("FIRST_ORDER_FFT_DELTA", 0.5, A, PERT, "FFT grid step / pixel", float),
    Option("FIRST_ORDER_CELL_NM", 1.0, A, PERT, "real space: charge cells (nm)", float),
    Option("FIRST_ORDER_GAUSS", 6, A, PERT, "real space: Gauss points per block side", int),
    Option("SECOND_ORDER_HALF_NM", "auto", A, PERT, 'half size of the second-order window (nm) or "auto" (smallest window\n'
           "whose estimated truncation error is below SECOND_ORDER_WINDOW_TOL x max|V_rough - V_B|)",
           _second_order_half),
    Option("SECOND_ORDER_WINDOW_TOL", 1e-3, A, PERT, "", float),
    Option("SECOND_ORDER_DELTA_NM", 2.0, A, PERT, "window step (nm); 4 nm gives errors up to ~2% for small gaps", float),
    Option("SECOND_ORDER_COARSE_NM", 4.0, A, PERT, "two-step window: coarse step (nm, a multiple of the window step)\n"
           "away from the tip, corrected with the window step within SECOND_ORDER_FINE_HALF_NM; ~2x\n"
           "faster, ~0.2 % of the effect; None: the whole window at the window step", _optional_nm),
    Option("SECOND_ORDER_FINE_HALF_NM", 75.0, A, PERT, "two-step window: half size (nm) of the part at the window step", float),
    Option("SECOND_ORDER_HEIGHTS", 5, A, PERT, "tip heights of the z-derivatives (3, 5 or 7); the outputs\n"
           "*_stencil_check_* give the difference against the next smaller stencil (inner 3 or 5)", int),
    Option("SECOND_ORDER_STENCIL_WARN", 0.03, A, PERT, "warning when the stencil check exceeds this fraction of the effect",
           float),
    Option("CHARGE_DENSITY_REFERENCE", "projected", A, CHGA, '"projected": density per projected area; "surface": per\n'
           "area of the actual surface, i.e. sigma sqrt(1 + |grad h|^2) per projected area; V_B carries the\n"
           "same charge as V_rough in both cases", _lower),
    Option("DISK_SUBPIXEL", 1, A, CHGA, "polar-rule points of a disk per grid step, along the radius and the edge"),
]


def tip_options():
    """Options declared by the tip types (CONE_LENGTH_NM, ...), one Option per configuration key."""
    from kpfm_bem.tips.base import _REGISTRY
    out, seen = [], set()
    for tip in _REGISTRY.values():
        for k, default in tip.OPTIONS.items():
            if k in seen:
                continue
            seen.add(k)
            out.append(Option(k.upper(), default, A if k in tip.ADVANCED else B, TIP,
                              f"{tip.NAME}: {tip.OPTION_DOCS.get(k, '')}"))
    return out


def all_options():
    importlib.import_module("kpfm_bem.tips")          # registers the tips
    opts = list(OPTIONS)
    i = max(j for j, o in enumerate(opts) if o.section == TIP)+1
    return opts[:i]+tip_options()+opts[i:]


def option_doc(o):
    return o.doc() if callable(o.doc) else o.doc
