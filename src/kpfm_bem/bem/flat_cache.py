# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Flat-film reference cache: the local-flat kernels K0(t0 + h) of the axisymmetric solver,
polynomial in the local height h, with its key, compatibility checks, build, save and load."""

import numpy as np
from pathlib import Path
import hashlib
import json
from kpfm_bem.bem import sample_mesh as pm

from kpfm_bem.tips import get_tip
from kpfm_bem.config.options import SOLVER_VERSION, _kernel_grid_from_cfg, _physics
from kpfm_bem.sample.topography import build_topography_context, topography_raster_nm


def flat_cache_offsets_auto(cfg):
    v = cfg.get("flat_cache_offsets_nm")
    return isinstance(v, str) and v.lower() == "auto"


def auto_flat_cache_offsets(heights_nm):
    """Flat-cache heights covering [min(h,0), max(h,0)] with 0.5 nm margin,
    rounded outwards to whole nm (so similar scans reuse one cache), at least
    [-2, 2] nm, at least 5 nodes and at most 3 nm apart."""
    h = np.asarray(heights_nm, float); h = h[np.isfinite(h)]
    lo = float(np.floor(min(h.min() if h.size else 0.0, 0.0)-0.5))
    hi = float(np.ceil(max(h.max() if h.size else 0.0, 0.0)+0.5))
    lo = min(lo, -2.0); hi = max(hi, 2.0)
    n = max(5, int(np.ceil((hi-lo)/3.0))+1)
    return tuple(float(v) for v in np.round(np.linspace(lo, hi, n), 6))


def resolve_flat_cache_offsets(cfg, points):
    """Return cfg with FLAT_CACHE_OFFSETS_NM='auto' replaced by the heights of the scan."""
    if not flat_cache_offsets_auto(cfg):
        return cfg
    return dict(cfg, flat_cache_offsets_nm=auto_flat_cache_offsets(scan_heights_nm(cfg, points)),
                flat_cache_offsets_source="auto")


def flat_cache_path_for_config(cfg):
    key = _flat_cache_key(cfg)
    geom = str(cfg["tip_geometry"])
    t = float(cfg["thickness_nm"])
    R = float(cfg["tip_radius_nm"])
    d = float(cfg["gap_nm"])
    er = float(cfg["epsilon_r"])
    name = f"flat_AM_FM_t{t:g}nm_er{er:g}_R{R:g}nm_d{d:g}nm_{geom}_{key}.npz"
    return Path(cfg["flat_cache_dir"]) / name


def _height_inside_cache(cache, hp_nm):
    offs = np.asarray(cache["offsets_nm"], float)
    return float(np.min(offs)) <= float(hp_nm) <= float(np.max(offs))


def apply_flat_cache_projection(cache, h_p_nm, mode, projection):
    """Apply K_A(h) from the flat polynomial cache without materializing K_A.

    This is algebraically the same polynomial and the same kernel grid as
    evaluate_flat_cache + apply_kernel_to_charge.
    """
    basis=np.asarray(cache[f"{str(mode).upper()}_basis"],float)
    hp=float(h_p_nm)
    if projection["sparse"]:
        idx=projection["idx"]
        if len(idx)==0:
            return 0.0
        rho=projection["rho"]
        total=0.0
        for n,K in enumerate(basis):
            total += (hp**n)*float(np.dot(K.ravel()[idx],rho))
        return float(total)
    rho=projection["rho_dense"]
    total=0.0
    for n,K in enumerate(basis):
        total += (hp**n)*float(np.sum(K*rho))
    return float(total)


def _flat_cache_key(cfg):
    relevant = {
        "flat_cache_schema_version": 5,
        "solver_version": SOLVER_VERSION,
        "thickness_nm": float(cfg["thickness_nm"]),
        "epsilon_r": float(cfg["epsilon_r"]),
        "tip_radius_nm": float(cfg["tip_radius_nm"]),
        "gap_nm": float(cfg["gap_nm"]),
        "tip_geometry": str(cfg["tip_geometry"]),
        "cone_half_angle_deg": float(cfg["cone_half_angle_deg"]),
        "cone_length_nm": float(cfg["cone_length_nm"]),
        "kernel_half_width_nm": float(cfg["kernel_half_width_nm"]),
        "kernel_n": int(cfg["kernel_n"]),
        "flat_cache_offsets_nm": [float(v) for v in cfg["flat_cache_offsets_nm"]],
        "flat_cache_poly_degree": int(cfg["flat_cache_poly_degree"]),
    }
    # the other options of the tip type (kpfm_bem.tips) that the configuration sets
    relevant.update({k: cfg[k] for k in get_tip(cfg["tip_geometry"]).OPTIONS if k in cfg and k not in relevant})
    raw = json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def scan_heights_nm(cfg, points):
    """Local surface height h_p (nm) at each scan point as the solver sees it
    (bicubic spline of the raster relative to the nominal plane); NaN outside the raster."""
    pts = np.asarray(points, float).reshape(-1, 2)
    xs, ys, H = topography_raster_nm(build_topography_context(cfg))
    spl = pm.spline_surface(xs*1e-9, ys*1e-9, H*1e-9)
    inside = ((pts[:, 0] >= xs[0]) & (pts[:, 0] <= xs[-1]) & (pts[:, 1] >= ys[0]) & (pts[:, 1] <= ys[-1]))
    h = np.full(len(pts), np.nan)
    h[inside] = spl.h(pts[inside, 0]*1e-9, pts[inside, 1]*1e-9)*1e9
    return h


def _cache_compatible(cache, cfg):
    p = cache.get("physics", {})
    checks = {"thickness_nm": cfg["thickness_nm"], "epsilon_r": cfg["epsilon_r"],
              "tip_radius_nm": cfg["tip_radius_nm"], "gap_nm": cfg["gap_nm"],
              "tip_geometry": cfg["tip_geometry"]}
    for k, v in checks.items():
        if k not in p:
            continue
        if isinstance(v, str):
            if str(p[k]) != v:
                return False, f"{k}: cache={p[k]} config={v}"
        elif abs(float(p[k])-float(v)) > 1e-12*max(1.0, abs(float(v))):
            return False, f"{k}: cache={p[k]} config={v}"
    return True, "ok"


def _cache_compatible_strict(cache, cfg):
    ok, why = _cache_compatible(cache, cfg)
    if not ok:
        return ok, why
    for key in ("C_poly_F", "Cprime_poly_F_per_m", "Csecond_poly_F_per_m2"):
        if key not in cache:
            return False, f"flat cache missing {key}"
    offs = np.asarray(cache.get("offsets_nm", []), float)
    target = np.asarray(cfg["flat_cache_offsets_nm"], float)
    if offs.shape != target.shape or not np.allclose(offs, target, rtol=0, atol=1e-12):
        return False, "flat-cache offset grid mismatch"
    x, y = _kernel_grid_from_cfg(cfg)
    cx = np.asarray(cache.get("xk_nm", []), float); cy = np.asarray(cache.get("yk_nm", []), float)
    if cx.shape != x.shape or not np.allclose(cx, x, rtol=0, atol=1e-12):
        return False, "kernel x-grid mismatch"
    if cy.shape != y.shape or not np.allclose(cy, y, rtol=0, atol=1e-12):
        return False, "kernel y-grid mismatch"
    from kpfm_bem.bem.axisymmetric import BOR_DEFAULTS
    cs = cache.get("settings", {})
    if any(cs.get(k) != v for k, v in BOR_DEFAULTS.items()):
        return False, "axisymmetric flat-cache settings mismatch"
    return True, "ok"


def ensure_flat_cache(cfg, force_rebuild=False, verbose=True):
    """Flat-film cache K0(t0 + h) from the axisymmetric solver: V_B at h = 0 and
    the internal local-flat reference at h = h_p."""
    if flat_cache_offsets_auto(cfg):
        raise ValueError("FLAT_CACHE_OFFSETS_NM='auto' must be resolved with the scan points "
                         "(resolve_flat_cache_offsets) before building the flat cache")
    path = flat_cache_path_for_config(cfg)
    if path.exists() and not force_rebuild:
        cache = load_flat_cache(path)
        ok, why = _cache_compatible_strict(cache, cfg)
        if ok:
            if verbose:
                print("Flat cache:", path)
                print("Flat cache status: compatible; reusing it")
            return path, cache, False
        if verbose:
            print("Existing flat cache is incompatible:", why)
    if not bool(cfg.get("auto_build_flat_cache", False)) and not force_rebuild:
        raise FileNotFoundError("No compatible flat cache exists. Set AUTO_BUILD_FLAT_CACHE=True.")
    xk, yk = _kernel_grid_from_cfg(cfg)
    physics = _physics(cfg)
    offsets = tuple(float(v) for v in cfg["flat_cache_offsets_nm"])
    degree = int(cfg["flat_cache_poly_degree"])
    if len(offsets) < degree+1:
        raise ValueError("Need at least FLAT_CACHE_POLY_DEGREE+1 flat offsets")
    if min(offsets) > 0 or max(offsets) < 0:
        raise ValueError("FLAT_CACHE_OFFSETS_NM must span h = 0 so that V_B is represented")
    if verbose:
        print("Building the flat-film cache (axisymmetric solver)...")
        print("  physics: t0=%g nm, er=%g, R=%g nm, gap=%g nm, tip=%s" % (
            cfg["thickness_nm"], cfg["epsilon_r"], cfg["tip_radius_nm"], cfg["gap_nm"], cfg["tip_geometry"]))
        print("  heights (nm):", offsets)
    from kpfm_bem.bem.axisymmetric import build_flat_cache_bor
    cache = build_flat_cache_bor(physics, xk, yk, offsets, degree=degree)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_flat_cache(cache, path)
    if verbose:
        print("Saved flat cache:", path)
        fit = max(float(cache[f"{m}_fit_metadata"]["training_relative_error"]) for m in ("AM", "FM"))
        fit_warn = float(cfg.get("flat_cache_fit_warn", 1e-4))
        print(f"  polynomial fit of the flat kernels: relative training error {fit:.1e}"
              + (f"  WARNING: > {fit_warn:g} (FLAT_CACHE_FIT_WARN), narrow the height range or add offsets"
                 if fit > fit_warn else ""))
    return path, cache, True


def _prepare_flat_cache(cfg):
    cfg = dict(cfg)
    if bool(cfg["use_flat_cache"]):
        cache_path, _, built = ensure_flat_cache(cfg, force_rebuild=False, verbose=True)
        cfg["flat_cache_path"] = str(cache_path); cfg["flat_cache_built_now"] = bool(built)
    else:
        cfg["flat_cache_path"] = None; cfg["flat_cache_built_now"] = False
    return cfg


def evaluate_flat_cache(cache, h_p_nm, mode):
    mode = str(mode).upper()
    basis = np.asarray(cache[f"{mode}_basis"], float)
    hp = float(h_p_nm)
    out = np.zeros_like(basis[0])
    for n, K in enumerate(basis):
        out += (hp**n)*K
    return out


def evaluate_flat_capacitance_cache(cache, h_p_nm):
    """Evaluate C, dC/dz_t and d2C/dz_t2 for the local flat reference.

    The polynomial variable is the local film-height offset h_p in nm.
    Derivatives are with respect to the vertical tip coordinate z_t and are
    returned in SI units: F, F/m and F/m^2.
    """
    hp = float(h_p_nm)
    required = (
        "C_poly_F", "Cprime_poly_F_per_m", "Csecond_poly_F_per_m2"
    )
    missing = [k for k in required if k not in cache]
    if missing:
        raise KeyError(
            "Flat cache does not contain capacitance polynomials: " + ", ".join(missing)
        )
    return {
        "C_F": float(np.polynomial.polynomial.polyval(hp, cache["C_poly_F"])),
        "Cprime_F_per_m": float(np.polynomial.polynomial.polyval(
            hp, cache["Cprime_poly_F_per_m"]
        )),
        "Csecond_F_per_m2": float(np.polynomial.polynomial.polyval(
            hp, cache["Csecond_poly_F_per_m2"]
        )),
    }


def save_flat_cache(cache, path):
    """Save numerical cache arrays to an NPZ file (atomically: temp file + rename)."""
    import json, os
    from pathlib import Path
    path = Path(path)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        tmp,
        schema_version=np.array(int(cache.get("schema_version", 1))),
        offsets_nm=np.asarray(cache["offsets_nm"], float),
        xk_nm=np.asarray(cache["xk_nm"], float),
        yk_nm=np.asarray(cache["yk_nm"], float),
        AM_basis=np.asarray(cache["AM_basis"], float),
        FM_basis=np.asarray(cache["FM_basis"], float),
        C_poly_F=np.asarray(cache["C_poly_F"], float),
        Cprime_poly_F_per_m=np.asarray(cache["Cprime_poly_F_per_m"], float),
        Csecond_poly_F_per_m2=np.asarray(cache["Csecond_poly_F_per_m2"], float),
        AM_fit_metadata_json=np.array(json.dumps(cache["AM_fit_metadata"])),
        FM_fit_metadata_json=np.array(json.dumps(cache["FM_fit_metadata"])),
        physics_json=np.array(json.dumps(cache["physics"], sort_keys=True)),
        settings_json=np.array(json.dumps(cache["settings"], sort_keys=True)),
        solve_metadata_json=np.array(json.dumps(cache["solve_metadata"])),
        joint_derivative_step_nm=np.array(cache["joint_derivative_step_nm"]),
    )
    os.replace(tmp, path)


def load_flat_cache(path):
    import json
    z = np.load(path, allow_pickle=False)
    out = {
        "schema_version": int(z["schema_version"]) if "schema_version" in z.files else 1,
        "offsets_nm": np.asarray(z["offsets_nm"], float),
        "xk_nm": np.asarray(z["xk_nm"], float),
        "yk_nm": np.asarray(z["yk_nm"], float),
        "AM_basis": np.asarray(z["AM_basis"], float),
        "FM_basis": np.asarray(z["FM_basis"], float),
        "AM_fit_metadata": json.loads(str(z["AM_fit_metadata_json"].item())),
        "FM_fit_metadata": json.loads(str(z["FM_fit_metadata_json"].item())),
        "physics": json.loads(str(z["physics_json"].item())),
        "settings": json.loads(str(z["settings_json"].item())),
        "solve_metadata": json.loads(str(z["solve_metadata_json"].item())),
        "joint_derivative_step_nm": float(z["joint_derivative_step_nm"]),
    }
    for key in ("C_poly_F", "Cprime_poly_F_per_m", "Csecond_poly_F_per_m2"):
        if key in z.files:
            out[key] = np.asarray(z[key], float)
    return out
