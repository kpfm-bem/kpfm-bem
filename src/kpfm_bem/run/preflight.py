# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
from __future__ import annotations

from pathlib import Path
import json
import os
import numpy as np

from kpfm_bem.config.options import _requested_modes, sample_radius_nm
from kpfm_bem.sample.topography import build_topography_context, topography_raster_nm
from kpfm_bem.tips import resolve_tip
from kpfm_bem.sample.charge import get_charge_type
from kpfm_bem.bem.flat_cache import flat_cache_path_for_config, flat_cache_offsets_auto, resolve_flat_cache_offsets, scan_heights_nm, _cache_compatible_strict
from kpfm_bem.bem.flat_cache import load_flat_cache


def _add(report, level, message):
    report[level].append(str(message))


def validate_common(cfg):
    r = {"errors": [], "warnings": [], "info": []}
    try:
        modes = _requested_modes(cfg)
        _add(r, "info", f"KPFM modes: {', '.join(modes)}")
    except Exception as e:
        _add(r, "errors", e)
        modes = ()

    try:
        rs = sample_radius_nm(cfg)
        _add(r, "info", f"Pixel quadtree radius: {rs:g} nm (BEM_SAMPLE_RADIUS_NM = {cfg.get('bem_sample_radius_nm')!r})")
    except Exception:
        rs = cfg.get("bem_sample_radius_nm")
    positives = (
        ("THICKNESS_NM", cfg.get("thickness_nm")),
        ("EPSILON_R", cfg.get("epsilon_r")),
        ("TIP_RADIUS_NM", cfg.get("tip_radius_nm")),
        ("GAP_NM", cfg.get("gap_nm")),
        ("BEM_SAMPLE_RADIUS_NM", rs),
        ("BEM_ROUGH_INNER_NM", cfg.get("bem_rough_inner_nm")),
        ("BEM_ROUGH_OUTER_NM", cfg.get("bem_rough_outer_nm")),
        ("KERNEL_HALF_WIDTH_NM", cfg.get("kernel_half_width_nm")),
    )
    for name, value in positives:
        try:
            if float(value) <= 0:
                _add(r, "errors", f"{name} must be > 0 (got {value})")
        except Exception:
            _add(r, "errors", f"{name} is not numeric: {value!r}")

    if float(cfg.get("epsilon_r", 0)) <= 1.0:
        _add(r, "warnings", "EPSILON_R <= 1; confirm that this is intentional")

    try:
        tip, tip_params = resolve_tip(cfg.get("tip_geometry", ""), cfg)
    except ValueError as e:
        tip = None
        _add(r, "errors", str(e))
    if tip is not None:
        for msg in tip.validate(tip_params):
            _add(r, "errors", msg)

    if not (float(cfg.get("bem_rough_inner_nm", 0)) < float(cfg.get("bem_rough_outer_nm", 0)) <= float(rs)):
        _add(r, "errors", "Require BEM_ROUGH_INNER_NM < BEM_ROUGH_OUTER_NM <= BEM_SAMPLE_RADIUS_NM")

    if int(cfg.get("kernel_n", 0)) < 3:
        _add(r, "errors", "KERNEL_N must be >= 3")
    if int(cfg.get("kernel_n", 0)) % 2 == 0:
        _add(r, "warnings", "KERNEL_N is even; an odd grid is recommended so (0,0) is a pixel center")

    if tip is not None:
        _add(r, "info", f"tip: {tip.DESCRIPTION}")

    nw = int(cfg.get("n_workers", 0))
    nt = int(cfg.get("numba_threads_per_worker", 0))
    nb = int(cfg.get("blas_threads_per_worker", 0))
    if min(nw, nt, nb) < 1:
        _add(r, "errors", "worker, Numba-thread, and BLAS-thread counts must all be >= 1")
    cpu = os.cpu_count() or 1
    if nw*max(nt, nb) > cpu:
        _add(r, "warnings", f"runtime may oversubscribe CPU: workers*max(Numba,BLAS)={nw*max(nt,nb)} > logical CPUs={cpu}")
    _add(r, "info", f"runtime profile: {cfg.get('runtime_profile_name','manual')} ({nw} workers x {nt} Numba x {nb} BLAS)")

    if str(cfg.get("outside_raster", "unknown")).lower() not in ("unknown", "model"):
        _add(r, "errors", "OUTSIDE_RASTER must be 'unknown' or 'model'")
    if str(cfg.get("invalid_point_policy", "valid")).lower() not in ("valid", "nan"):
        _add(r, "errors", "INVALID_POINT_POLICY must be 'valid' or 'nan'")

    policy = str(cfg.get("flat_cache_out_of_range_policy", "exact_fallback")).lower()
    if policy not in ("exact_fallback", "error"):
        _add(r, "errors", "FLAT_CACHE_OUT_OF_RANGE_POLICY must be 'exact_fallback' or 'error'")

    if flat_cache_offsets_auto(cfg):
        _add(r, "info", "flat-cache heights: auto (chosen from the scan's height range)")
        offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    else:
        offsets = np.asarray(cfg.get("flat_cache_offsets_nm", ()), float)
    if offsets.size < int(cfg.get("flat_cache_poly_degree", 2))+1:
        _add(r, "errors", "flat-cache offset count is too small for the polynomial degree")
    elif not (offsets.min() <= 0 <= offsets.max()):
        _add(r, "errors", "FLAT_CACHE_OFFSETS_NM must span h=0")

    topo_source = str(cfg.get("topography_source", "")).lower()
    if topo_source not in ("synthetic", "file"):
        _add(r, "errors", "TOPOGRAPHY_SOURCE must be 'synthetic' or 'file'")
    if topo_source == "file":
        f = cfg.get("topography_file")
        if not f or not Path(f).exists():
            _add(r, "errors", f"topography file does not exist: {f}")

    try:
        for msg in get_charge_type(cfg.get("charge_type", "")).validate(cfg):
            _add(r, "errors", msg)
    except ValueError as e:
        _add(r, "errors", str(e))
    msg = charge_mean_warning(cfg)
    if msg:
        _add(r, "warnings", msg)

    if float(cfg.get("pixel_kappa", 0)) <= 0:
        _add(r, "errors", "PIXEL_KAPPA must be > 0")
    _add(r, "info", "sample mesh: pixel quadtree on the bicubic spline "
         f"(block size <= kappa*sqrt(l^2+r^2), l = sqrt(2 R d_min), kappa {float(cfg['pixel_kappa']):g}); "
         f"rough surface brought to the mean surface (h = 0) between {float(cfg['bem_rough_inner_nm']):g} "
         f"and {float(cfg['bem_rough_outer_nm']):g} nm from the tip")

    if bool(cfg.get("use_flat_cache", False)) and not flat_cache_offsets_auto(cfg):
        path = flat_cache_path_for_config(cfg)
        if path.exists():
            try:
                cache = load_flat_cache(path)
                ok, why = _cache_compatible_strict(cache, cfg)
                if ok:
                    _add(r, "info", f"flat cache compatible: {path.name}")
                elif bool(cfg.get("auto_build_flat_cache", False)):
                    _add(r, "warnings", f"existing flat cache is incompatible ({why}); it will be rebuilt")
                else:
                    _add(r, "errors", f"existing flat cache is incompatible ({why}) and AUTO_BUILD_FLAT_CACHE=False")
            except Exception as e:
                _add(r, "warnings", f"flat cache could not be read ({e}); it will be rebuilt if allowed")
        elif bool(cfg.get("auto_build_flat_cache", False)):
            _add(r, "info", "no compatible flat cache found yet; it will be built automatically")
        else:
            _add(r, "errors", "no flat cache found and AUTO_BUILD_FLAT_CACHE=False")
    return r


MEAN_CHARGE_TOLERANCE = 0.05


def charge_mean_warning(cfg):
    """A warning (or None) when the charge raster has a mean that is not small next to its
    fluctuations.  The charge outside the raster is zero, and in the full BEM the charge beyond the
    sample domain enters V_rough with the flat kernel: both are accurate for a charge that averages
    out (zero mean on scales well below the domain radius), not for a uniform part (sample/far.py:
    with the cone tip a uniform charge beyond 10-20 um still carries 30-45 % of its effect on
    V_rough - V_B in AM).  The tolerance keeps that part below the error of the random part."""
    try:
        if not get_charge_type(cfg.get("charge_type", "")).RASTER:
            return None
        f = cfg.get("charge_file")
        if not f or not Path(f).exists():
            return None
        from kpfm_bem.sample.topography import _load_2d
        sig = np.asarray(_load_2d(f, cfg.get("charge_file_npz_key")), float)
    except Exception:
        return None
    mean = float(np.mean(sig)); sd = float(np.std(sig))
    if mean == 0.0 or abs(mean) <= MEAN_CHARGE_TOLERANCE*sd:
        return None
    rel = f"{abs(mean)/sd:.2g} times its rms" if sd > 0 else "a uniform raster"
    return (f"the charge raster has a mean of {mean:.3g} C/m^2 ({rel}): the code takes the charge outside the "
            "raster as zero and assumes that the charge far from the tip averages out (zero mean); a uniform "
            "charge is not supported, and its far part (beyond the sample domain in the full BEM) is computed "
            "with the flat kernel, which misses part of its topography effect (user manual, section 7)")


def points_with_topography(cfg, pts):
    """Which scan points have the topography they need: BEM_ROUGH_OUTER_NM of topography raster
    around them (OUTSIDE_RASTER = "unknown"), or a position over the raster ("model", where the
    raster is continued beyond its edges).  The zero order does not use the topography.
    Returns (mask, description of the requirement)."""
    from kpfm_bem.methods import get_method
    pts = np.asarray(pts, float).reshape(-1, 2)
    if get_method(cfg["solution_method"]).order == 0:
        return np.ones(len(pts), bool), ""
    xs, ys, _ = topography_raster_nm(build_topography_context(cfg), extend=False)
    if str(cfg.get("outside_raster", "unknown")).lower() == "model":
        hx = 0.5*(xs[1]-xs[0]) if len(xs) > 1 else 0.0; hy = 0.5*(ys[1]-ys[0]) if len(ys) > 1 else 0.0
        lo_x, hi_x, lo_y, hi_y = xs[0]-hx, xs[-1]+hx, ys[0]-hy, ys[-1]+hy        # the pixel edges
        need = "a position over the topography raster"
    else:
        m = float(cfg["bem_rough_outer_nm"])
        lo_x, hi_x, lo_y, hi_y = xs[0]+m, xs[-1]-m, ys[0]+m, ys[-1]-m
        need = f"{m:g} nm of topography raster around the tip"
    eps = 1e-9
    ok = (pts[:, 0] >= lo_x-eps) & (pts[:, 0] <= hi_x+eps) & (pts[:, 1] >= lo_y-eps) & (pts[:, 1] <= hi_y+eps)
    return ok, need


def preflight_full_bem_points(points, cfg, label="scan", output_dir=None, verbose=True):
    pts = np.asarray(points, float)
    if pts.ndim == 2 and pts.shape[1] == 2 and len(pts) >= 1 and np.all(np.isfinite(pts)):
        try:
            cfg = resolve_flat_cache_offsets(cfg, pts)
        except Exception:
            pass                      # reported by the topography checks below
    r = validate_common(cfg)
    if flat_cache_offsets_auto(cfg) is False and cfg.get("flat_cache_offsets_source") == "auto":
        _add(r, "info", f"flat-cache heights (auto): {list(cfg['flat_cache_offsets_nm'])} nm")
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 1 or not np.all(np.isfinite(pts)):
        _add(r, "errors", "scan points must be a finite Nx2 array")
        return _finish(r, cfg, label, output_dir, verbose)

    from kpfm_bem.methods import get_method
    if get_method(cfg["solution_method"]).order == 0:
        _add(r, "info", "zero order: flat film only, the topography is not used")
        r["n_points"] = int(len(pts))
        return _finish(r, cfg, label, output_dir, verbose)
    try:
        ok, need = points_with_topography(cfg, pts)
        bad = np.flatnonzero(~ok)
        if bad.size:
            _add(r, "warnings", f"{bad.size} scan point(s) lack {need}; they will be NaN")
        h = scan_heights_nm(cfg, pts)
        h = h[np.isfinite(h)]
        if h.size:
            r["height_min_nm"] = float(h.min()); r["height_max_nm"] = float(h.max())
            _add(r, "info", f"local height range over scan (mean surface h = 0): [{h.min():.6g}, {h.max():.6g}] nm")
            if float(cfg["thickness_nm"])+h.min() <= 0:
                _add(r, "errors", "topography would make the local dielectric thickness non-positive")
            if bool(cfg.get("use_flat_cache", False)):
                offs = np.asarray(cfg["flat_cache_offsets_nm"], float)
                nout = int(np.count_nonzero((h < offs.min()) | (h > offs.max())))
                r["flat_cache_outside_points"] = nout
                if nout:
                    msg = (f"{nout}/{len(h)} point(s) lie outside flat-cache height range "
                           f"[{offs.min():g}, {offs.max():g}] nm")
                    if str(cfg.get("flat_cache_out_of_range_policy", "exact_fallback")).lower() == "error":
                        _add(r, "errors", msg)
                    else:
                        _add(r, "warnings", msg+"; exact local-flat fallback will be used")
                else:
                    _add(r, "info", "all scan heights are inside the flat-cache interpolation interval")
    except Exception as e:
        _add(r, "errors", f"topography preflight failed: {e}")

    r["n_points"]=int(len(pts))
    return _finish(r, cfg, label, output_dir, verbose)


def preflight_spectroscopy(gaps_nm, px_nm, py_nm, cfg, output_dir=None, verbose=True):
    r = validate_common(cfg)
    gaps=np.asarray(gaps_nm,float).ravel()
    if gaps.size < 1 or not np.all(np.isfinite(gaps)) or np.any(gaps <= 0):
        _add(r, "errors", "spectroscopy gaps must be finite and > 0")
    if gaps.size:
        r["gap_min_nm"]=float(np.nanmin(gaps)); r["gap_max_nm"]=float(np.nanmax(gaps))
        _add(r, "info", f"spectroscopy gap range: [{np.nanmin(gaps):g}, {np.nanmax(gaps):g}] nm")

    try:
        h=float(scan_heights_nm(cfg, np.array([[float(px_nm), float(py_nm)]]))[0])
        if not np.isfinite(h):
            raise ValueError("the spectroscopy position lies outside the topography raster")
        r["height_min_nm"]=r["height_max_nm"]=h
        _add(r,"info",f"local height at spectroscopy position (mean surface h = 0): {h:.6g} nm")
        if float(cfg["thickness_nm"])+h <= 0:
            _add(r,"errors","local dielectric thickness is non-positive at spectroscopy position")
    except Exception as e:
        _add(r,"errors",f"spectroscopy-position topography/coverage check failed: {e}")

    r["n_points"]=int(gaps.size)
    return _finish(r, cfg, "vertical spectroscopy", output_dir, verbose)


def _finish(r, cfg, label, output_dir, verbose):
    r["label"]=label
    r["status"]="PASS" if not r["errors"] else "FAIL"
    r["solver_runtime_version"]=cfg.get("solver_runtime_version")
    if output_dir is not None:
        out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
        (out/"preflight_report.json").write_text(json.dumps(r,indent=2,default=str),encoding="utf-8")
    if verbose:
        print("="*78)
        print(f"PREFLIGHT: {label} -- {r['status']}")
        print("="*78)
        for msg in r["info"]:
            print("INFO :",msg)
        for msg in r["warnings"]:
            print("WARN :",msg)
        for msg in r["errors"]:
            print("ERROR:",msg)
        print()
    if r["errors"]:
        raise ValueError("Preflight failed; see messages above")
    return r
