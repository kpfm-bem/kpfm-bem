# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Validation of the pixel sample mesh.

A. Flat topography: the rough and local-flat quadtree solves coincide, so the
   rough sample gives exactly the flat-sample value: V_rough = V_B.
B. Rough surface (Gaussian bump A=3 nm, s=15 nm, sampled on the configured
   raster): Vrough of the production quadtree against a finer quadtree
   (kappa 0.08 instead of the production value) for Gaussian and disk
   charges at 5 tip positions; must agree within TOL_PCT.  Both share the flat
   references, so B measures the discretization of the rough part.

C. Flat-quadtree cache: on pixel-centre scan points (as in measured images)
   the local-flat quadtree solve is replaced after the second point by a
   polynomial in h_p (built and used from the second point on); it must agree with the direct solve within 1e-4 %.

D. Sphere + 10 um cone. Beyond the quadtree the sample stays at the local height h_p,
   and the cone's AM signal feels that far disk, so the domain is the cone length
   (BEM_SAMPLE_RADIUS_NM = "auto") with blocks up to PIXEL_FAR_MAX_BLOCK_NM beyond
   1200 nm. D1: flat topography gives V_rough = V_B exactly. D2: bump, tip on top and
   on the flank: the production mesh against far blocks of PIXEL_MAX_BLOCK_NM (same
   domain) and against a domain twice as large, within TOL_CONE_PCT (the old 1200 nm
   domain was off by up to 0.2% in AM).

Point charges are not tested: inside a block the kernel is constant, which is
equivalent to spreading the charge over the block (sub-pixel ambiguity).

Usage:  kpfm-bem validate pixel
"""
import json
import time
from pathlib import Path

import numpy as np

from kpfm_bem.config import load_config
from kpfm_bem.config import options
from kpfm_bem.run import tasks

C = load_config(tip_geometry="sphere")    # the defaults with a sphere tip; each case sets its own options

OUT = Path("outputs")/"validation_pixel"
TOL_PCT = 0.1
PTS = [(-30.0, 0.0), (-12.0, 4.0), (0.0, 0.0), (9.0, -6.0), (25.0, 0.0)]
BUMP = dict(surface_type="gaussian_bump", surface_amplitude_nm=3.0, surface_scale_nm=15.0,
            surface_center_x_nm=0.0, surface_center_y_nm=0.0, topography_source="synthetic")
FINE = dict(pixel_kappa=0.08)
TOL_CONE_PCT = 0.02
CONE = dict(tip_geometry="sphere_cone", cone_length_nm=10000.0, charge_type="gaussian", charge_scale_nm=20.0,
            charge_x_nm=0.0, charge_y_nm=0.0)
PTS_CONE = [(0.0, 0.0), (20.0, 0.0)]


def run(tag, pts=PTS, **over):
    cfg = dict(options.config_dict(C), resume=False, n_workers=min(len(pts), max(1, int(C.N_WORKERS))), **over)
    t0 = time.perf_counter()
    res, _ = tasks.run_full_bem_points(pts, cfg, OUT/tag)
    return res, time.perf_counter()-t0


def main(argv=None):
    failures = []; report = {}
    print("="*86)
    print("kpfm-bem  PIXEL SAMPLE-MESH VALIDATION")
    print("="*86)
    r, _ = run("A_flat", surface_type="flat", topography_source="synthetic", charge_type="gaussian")
    worst = max(abs(p[f"Vrough_{m}_V"]-p[f"VB_{m}_V"]) for p in r for m in ("AM", "FM"))
    ok = worst == 0.0
    print(f"\nA. flat topography: max |V_rough - V_B| = {worst:.1e} V  {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append(f"A: V_rough - V_B = {worst:.1e} V")
    report["A_max_deltaV"] = worst
    for ch in ("gaussian", "disk"):
        prod, tp = run(f"B_{ch}_prod", charge_type=ch, **BUMP)
        fine, tf = run(f"B_{ch}_fine", charge_type=ch, **BUMP, **FINE)
        errs = [100*(a[f"Vrough_{m}_V"]/b[f"Vrough_{m}_V"]-1) for a, b in zip(prod, fine) for m in ("AM", "FM")]
        e = max(map(abs, errs))
        ok = e <= TOL_PCT
        print(f"B. bump, {ch:8s} charge: max |Vrough(prod)/Vrough(fine)-1| = {e:.4f}%  "
              f"(prod {np.mean([p['runtime_s'] for p in prod]):.2f} s/point)  {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"B/{ch}: {e:.4f}%")
        report[f"B_{ch}_max_pct"] = e
    from kpfm_bem.sample import topography as topography_mod
    xs, ys, _H = topography_mod.topography_raster_nm(topography_mod.build_topography_context(dict(options.config_dict(C), **BUMP)))
    i0 = int(np.argmin(abs(xs))); j0 = int(np.argmin(abs(ys)))
    pts = [(float(xs[i0+k]), float(ys[j0+k//2])) for k in range(-10, 11, 4)]
    def run1(tag, cache):
        cfg = dict(options.config_dict(C), resume=False, n_workers=1,
                   charge_type="gaussian", pixel_flat_quadtree_cache=cache, **BUMP)
        res, _ = tasks.run_full_bem_points(pts, cfg, OUT/tag)
        return res
    cached = run1("C_cached", True); direct = run1("C_direct", False)
    n_cached = sum(p["flat_quadtree"] == "cached_polynomial" for p in cached)
    e = max(abs(100*(a[f"Vrough_{m}_V"]/b[f"Vrough_{m}_V"]-1)) for a, b in zip(cached, direct) for m in ("AM", "FM"))
    ok = e <= 1e-4 and n_cached == len(pts)-1
    print(f"C. flat-quadtree cache on pixel centres: {n_cached}/{len(pts)} points cached, "
          f"max |V(cached)/V(direct)-1| = {e:.1e}%  (cached {np.mean([p['runtime_s'] for p in cached[2:]]):.2f} s/point, "
          f"direct {np.mean([p['runtime_s'] for p in direct[2:]]):.2f} s/point)  {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append(f"C: {e:.1e}% ({n_cached} cached)")
    report["C_max_pct"] = e

    r, _ = run("D1_cone_flat", PTS_CONE, surface_type="flat", topography_source="synthetic", **CONE)
    worst = max(abs(p[f"Vrough_{m}_V"]-p[f"VB_{m}_V"]) for p in r for m in ("AM", "FM"))
    ok = worst == 0.0
    print(f"D1. cone, flat topography: max |V_rough - V_B| = {worst:.1e} V  {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append(f"D1: V_rough - V_B = {worst:.1e} V")
    report["D1_max_deltaV"] = worst
    cfg0 = dict(options.config_dict(C), **CONE)
    Rd = options.sample_radius_nm(cfg0)
    prod, _ = run("D2_cone_prod", PTS_CONE, **CONE, **BUMP)
    refs = {"far blocks %g nm" % C.PIXEL_MAX_BLOCK_NM: dict(pixel_far_max_block_nm=float(C.PIXEL_MAX_BLOCK_NM)),
            "domain %g nm" % (2*Rd): dict(bem_sample_radius_nm=2*Rd)}
    for name, over in refs.items():
        ref, _ = run("D2_cone_" + name.replace(" ", "_"), PTS_CONE, **CONE, **BUMP, **over)
        e = max(abs(100*(a[f"Vrough_{m}_V"]/b[f"Vrough_{m}_V"]-1)) for a, b in zip(prod, ref) for m in ("AM", "FM"))
        ok = e <= TOL_CONE_PCT
        print(f"D2. cone, bump: production (domain {Rd:g} nm, N={int(prod[0]['mesh_faces'])}, "
              f"{np.mean([p['runtime_s'] for p in prod]):.1f} s/point) vs {name} (N={int(ref[0]['mesh_faces'])}): "
              f"max {e:.4f}%  {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"D2/{name}: {e:.4f}%")
        report[f"D2_{name}_max_pct"] = e

    status = "PASS" if not failures else "FAIL"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"validation_pixel.json").write_text(json.dumps(
        {"status": status, "tolerance_pct": TOL_PCT, "tolerance_cone_pct": TOL_CONE_PCT, "failures": failures, "report": report}, indent=2))
    print("\n"+"="*86)
    print("FINAL STATUS:", status)
    for f in failures:
        print("  FAIL", f)
    print("="*86)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
