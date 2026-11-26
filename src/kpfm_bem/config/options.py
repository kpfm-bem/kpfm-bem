# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Configuration: the settings dictionary built from a configuration module, derived options
(solution method, requested modes, physics, sample radius) and the solver version."""

import hashlib
from pathlib import Path
import json
import numpy as np

from kpfm_bem.methods import get_method
from kpfm_bem.tips import get_tip



from kpfm_bem import __version__ as SOLVER_VERSION


def default_physics():
    """Tip-mesh defaults that are not configuration options; _physics adds the physics and tip
    options of the configuration (defaults in config/schema.py and the tip types)."""
    return dict(
        # size-field revolution mesh of the spherical tip (src/kpfm_bem/bem/tip_mesh.py):
        # h_apex = tip_h_apex_gap * (minimum tip-sample distance), growth kappa,
        # curvature cap beta.  Calibrated against the exact sphere-plane series.
        tip_h_apex_gap=0.25, tip_kappa=0.25, tip_beta=0.8, tip_gap_frac=0.5,
    )


def _requested_modes(cfg):
    mode = str(cfg.get("kpfm_mode", "BOTH")).strip().upper()
    if mode == "BOTH":
        return ("AM", "FM")
    if mode in ("AM", "FM"):
        return (mode,)
    raise ValueError("KPFM_MODE must be 'AM', 'FM', or 'BOTH'")


def _kernel_grid_from_cfg(cfg):
    n = int(cfg["kernel_n"])
    if n < 3:
        raise ValueError("KERNEL_N must be >= 3")
    half = float(cfg["kernel_half_width_nm"])
    if half <= 0:
        raise ValueError("KERNEL_HALF_WIDTH_NM must be > 0")
    x = np.linspace(-half, half, n)
    y = np.linspace(-half, half, n)
    return x, y


def _physics(cfg):
    p=default_physics()
    p.update({
        "thickness_nm":float(cfg["thickness_nm"]),
        "epsilon_r":float(cfg["epsilon_r"]),
        "tip_radius_nm":float(cfg["tip_radius_nm"]),
        "gap_nm":float(cfg["gap_nm"]),
        "tip_geometry":str(cfg["tip_geometry"]),
        "cone_half_angle_deg":float(cfg["cone_half_angle_deg"]),
        "cone_length_nm":float(cfg["cone_length_nm"]),
    })
    # options of the tip type (kpfm_bem.tips) set in the configuration
    p.update({k: cfg[k] for k in get_tip(cfg["tip_geometry"]).OPTIONS if k in cfg})
    return p




def solution_method(cfg):
    """'full_bem' (full BEM at every point), 'zero_order_fft' (the flat film only, all points at
    once by FFT), 'first_order_fft' (first order in the topography,
    all points at once by FFT correlations), 'first_order_real_space' (the same first order
    point by point: slow, mainly for validation) or 'second_order_fft' (the FFT first order
    plus the second order on a local window around every point)."""
    m = get_method(cfg.get("solution_method", "full_bem")).name
    return m


def charge_reference(cfg):
    """'projected': the charge density is given per projected (raster) area, the convention of
    the package; 'surface': per area of the actual surface, converted once to the projected
    density sigma * sqrt(1 + |grad h|^2) (sample/charge/base.py), so the flat film of V_B and the
    rough film carry the same charge.  They differ at second order in the slope."""
    r = str(cfg.get("charge_density_reference", "projected")).strip().lower()
    if r not in ("projected", "surface"):
        raise ValueError(f"CHARGE_DENSITY_REFERENCE must be 'projected' or 'surface' (got {r!r})")
    return r


INPUT_FILE_OPTIONS = ("topography_file", "charge_file", "profile_path_file", "spectroscopy_gap_file")


def input_file_hashes(cfg):
    """SHA-256 of the contents of the input files, by option (None: not readable; the run reports it)."""
    out = {}
    for k in INPUT_FILE_OPTIONS:
        if cfg.get(k) is None:
            continue
        h = hashlib.sha256()
        try:
            with open(cfg[k], "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            out[k] = h.hexdigest()
        except OSError:
            out[k] = None
    return out


def run_signature(cfg):
    """Identifies the results of a run: the settings and the contents of the input files (a checkpoint
    with another signature is computed again)."""
    keep = {k: v for k, v in cfg.items() if k not in {
        "show_plots", "save_png", "progress_every", "estimated_effective_seconds_per_point",
        "flat_cache_built_now", "n_workers", "numba_threads_per_worker",
        "blas_threads_per_worker", "runtime_profile_name"}}
    hashes = input_file_hashes(cfg)
    if hashes:
        keep["input_file_sha256"] = hashes
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:20]


def sample_radius_nm(cfg):
    """Radius of the pixel quadtree. 'auto': chosen by the tip type (1200 nm for the sphere, at
    least the cone length for sphere_cone), since beyond the quadtree the surface stays at the
    local height h_p (carried by V_A(h_p) - V_A(0)).  Beyond 1200 nm blocks grow up to
    PIXEL_FAR_MAX_BLOCK_NM.  With a charge raster see charge_raster_reach_nm."""
    v = cfg["bem_sample_radius_nm"]
    if isinstance(v, str) and v.strip().lower() == "auto":
        r = float(get_tip(cfg["tip_geometry"]).auto_sample_radius_nm(cfg))
        if str(cfg.get("charge_type", "")).lower() == "file":
            # a charge raster: beyond the domain its charge gets the flat kernel (src/kpfm_bem/sample/far.py),
            # accurate for a charge of zero mean (error below 1-3 % of the topography effect with a domain of
            # the cone length, smaller with four times it).  The charge is zero outside the raster, so the
            # domain need not reach much farther than the raster: 1.5 times its reach (a domain that ends at the
            # charge edge gives 0.8 % of the effect, sphere, 7 nm bump; 1.2 times 0.006 %; cone with a uniform
            # 20 um raster: 0.14 % in AM with 1.5 times), and four times the tip radius only for rasters wider
            # than that.  The domain also contains the kernel grid, so that all its charge gets the pair
            r = max(r, 2.0*float(cfg["kernel_half_width_nm"]), min(4.0*r, 1.5*charge_raster_reach_nm(cfg)))
        return r
    return float(v)


def charge_raster_reach_nm(cfg):
    """Largest distance (nm) from a scan point to the charge of the raster.  The scan points lie on the
    topography raster (LX_NM x LY_NM) and the charge on its raster (CHARGE_FILE_LX_NM x CHARGE_FILE_LY_NM),
    both centred on the origin."""
    lx, ly = float(cfg["lx_nm"]), float(cfg["ly_nm"])
    cx = float(cfg.get("charge_file_lx_nm") or lx); cy = float(cfg.get("charge_file_ly_nm") or ly)
    return float(np.hypot(0.5*(lx+cx), 0.5*(ly+cy)))


def config_dict(C):
    """The settings dictionary of a configuration (kpfm_bem.config.load_config, or any object with
    the options as upper-case attributes): every option of the schema, converted, with relative
    paths resolved against the configuration's folder."""
    from kpfm_bem.config.loader import user_cache_dir
    from kpfm_bem.config.schema import _path, all_options
    base = Path(getattr(C, "CONFIG_DIR", None) or Path.cwd())
    # full_bem_mesh_rule: part of the run signature, so that checkpoints of an older full-BEM
    # mesh rule are not resumed (2: no faster block growth within BEM_ROUGH_OUTER_NM; 3: automatic
    # domain limited by the reach of a charge raster)
    cfg = {"solver_runtime_version": SOLVER_VERSION, "full_bem_mesh_rule": 3, "outside_charge_rule": 2,
           "config_dir": str(base)}
    for o in all_options():
        v = getattr(C, o.name, o.default)
        if o.convert is _path and v is not None and not Path(v).is_absolute():
            v = base/v
        cfg[o.cfg_key] = o.convert(v) if o.convert else v
    if cfg["charge_file_lx_nm"] is None:
        cfg["charge_file_lx_nm"] = cfg["lx_nm"]
    if cfg["charge_file_ly_nm"] is None:
        cfg["charge_file_ly_nm"] = cfg["ly_nm"]
    if cfg["flat_cache_dir"] is None:
        cfg["flat_cache_dir"] = str(user_cache_dir())
    return cfg