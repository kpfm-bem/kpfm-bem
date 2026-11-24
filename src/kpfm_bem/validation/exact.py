# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Physical validation against exact solutions (sphere tip, flat film).

Unlike the regression validation, which protects the code against changes of
its own results, this test compares the 3D solver (curved tip +
curved pixel quadtree, flat film) with solutions that do not use the BEM at all:

  A. eps_r = 1        : the interface disappears (lambda = 0); exact
                        sphere-grounded-plane bispherical series.
  B. eps_r = EPSILON_R: sphere above the dielectric film on a grounded plane;
                        method of fundamental solutions with the exact layered
                        image Green function (src/kpfm_bem/exact/sphere_film_mfs.py).
                        C, C', C'' and V_AM, V_FM for centred Gaussian charges.
  C. eps_r -> infinity: the interface becomes a grounded conductor; exact
                        sphere-plane series at the gap; V must vanish as 1/eps_r.

The production numerics (the default configuration) are used (curved size-field
tip, adjoint kernels), with a spherical tip of TIP_RADIUS_NM at GAP_NM.  Each case runs on
  * a fine radial sample mesh (L3 core, taper x2, far x2, R = 2400 nm): validates
    the formulation (curved tip, adjoint kernels, image Green function); must
    agree within TOL_PCT  -> PASS/FAIL.  The radial mesh builder is kept in
    src/kpfm_bem/methods/full_bem.py for this test only (production uses the pixel quadtree);
  * the production flat quadtree (PIXEL_KAPPA, BEM_SAMPLE_RADIUS_NM): reported as
    the absolute accuracy of the 3D pair; values above TOL_PCT are flagged WARN.
    (In production the flat parts V_B, V_A come from the axisymmetric solver,
    validated by 09; the 3D pair only adds the roughness difference, in which
    these absolute errors largely cancel.)

Usage:  kpfm-bem validate exact [--threads 8]
"""
import argparse
import json
import time
from pathlib import Path

from dataclasses import replace

import numpy as np
from scipy.integrate import trapezoid
from threadpoolctl import threadpool_limits

from kpfm_bem.config import load_config
from kpfm_bem.methods import full_bem
from kpfm_bem.config import options
from kpfm_bem.bem import panels as bem
from kpfm_bem.bem import radial_mesh
from kpfm_bem.bem import solver as bem_solver
from kpfm_bem.bem import sample_mesh as pm
from kpfm_bem.exact.sphere_film_mfs import SphereFilmMFS

C = load_config(tip_geometry="sphere")    # the defaults with a sphere tip; each case sets its own options

OUT = Path("outputs")/"validation_exact"
TOL_PCT = 0.1
WIDTHS = (5.0, 20.0, 100.0)
NM = 1e-9


def sphere_plane_exact_nm(R, d, h=1e-3):
    """Exact C, dC/dd, d2C/dd2 in eps0*nm units (lengths in nm)."""
    f = lambda x: bem.sphere_plane_capacitance_exact(R, x, eps=1.0)
    c = [f(d+k*h) for k in (-2, -1, 0, 1, 2)]
    return {"C": c[2], "Cp": (c[0]-8*c[1]+8*c[3]-c[4])/(12*h),
            "Cpp": (-c[4]+16*c[3]-30*c[2]+16*c[1]-c[0])/(12*h*h)}


def mfs_film_nm(R, d, er, t):
    m = SphereFilmMFS(R, d, er, t, n_src=160, n_col=1600)
    r = np.concatenate([np.linspace(0, 50, 2001)[:-1], np.linspace(50, 1500, 5801)])
    o = m.derivatives(r_eval=r)
    V = {mode: [float(trapezoid(np.exp(-0.5*(r/w)**2)*num*2*np.pi*r, r)/den) for w in WIDTHS]
         for mode, num, den in (("AM", o["dphi"], o["Cp"]), ("FM", o["d2phi"], o["Cpp"]))}
    return {"C": o["C"], "Cp": o["Cp"], "Cpp": o["Cpp"], "V": V, "residual": o["residual"]}


def bem_nm(physics, mesh, t_nm, er, pixel=2.0):
    """Flat film: C, C', C'' (eps0*nm units), V per unit sigma (nm/eps0).
    mesh = ("radial", RadialMeshSettings) or ("pixel", kappa, domain_radius_nm)."""
    if mesh[0] == "radial":
        smp = radial_mesh.build_radial_sample(t_nm*NM, er, radial_mesh.make_local_flat_height(0.0), mesh[1])
    else:
        _, kappa, domain = mesh
        R = float(physics["tip_radius_nm"]); d = float(physics["gap_nm"])
        opts = pm.scaled_mesh_options(pixel, np.sqrt(2*R*d), kappa, 256.0, domain)
        smp = pm.build_pixel_sample(t_nm*NM, er, None, (0.0, 0.0), 0.0, pixel*NM,
                                    (-0.5*pixel*NM, -0.5*pixel*NM), 150*NM, 300*NM, **opts)
    sol = bem_solver.solve_am_fm_joint_lu(smp, physics, modes=("AM", "FM"))
    u = bem.EPS0*NM
    out = {"C": sol["AM"]["C"]/u, "Cp": sol["AM"]["Cprime"]/u*NM, "Cpp": sol["FM"]["Csecond"]/u*NM*NM}
    if mesh[0] == "radial":
        r = np.hypot(*smp["surface_centroids"][:, :2].T)/NM
        sig = {w: np.exp(-0.5*(r/w)**2) for w in WIDTHS}
    else:
        sig = {w: pm.panel_average(smp, lambda x, y, w=w: np.exp(-0.5*(x*x+y*y)/(w*NM)**2)) for w in WIDTHS}
    out["V"] = {m: [float(np.sum(sol[m]["K_row"]*sig[w]))*bem.EPS0/NM for w in WIDTHS] for m in ("AM", "FM")}
    out["faces"] = len(smp["surface_areas"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kpfm-bem validate exact")
    ap.add_argument("--threads", type=int, default=None, help="Numba threads (default: up to 8, at most the cores)")
    args = ap.parse_args(argv)
    if args.threads is None:
        from kpfm_bem.runtime import available_cores
        args.threads = min(8, available_cores())

    cfg = options.config_dict(C)
    full_bem._init_worker(dict(cfg, use_flat_cache=False, numba_threads_per_worker=args.threads))
    physics = dict(options._physics(cfg), tip_geometry="sphere")
    R = float(cfg["tip_radius_nm"]); d = float(cfg["gap_nm"])
    t = float(cfg["thickness_nm"]); er = float(cfg["epsilon_r"])
    fine = replace(radial_mesh.adaptive_level_settings(radial_mesh.RadialMeshSettings(), 3, R), sample_radius_nm=2400.0,
                   taper_dr_nm=10.0, taper_nphi_max=96, outer_dr_start_nm=20.0, outer_dr_max_nm=70.0,
                   outer_nphi_max=48)
    meshes = {"fine": ("radial", fine),
              "production": ("pixel", float(cfg["pixel_kappa"]), options.sample_radius_nm(cfg))}

    print("="*86)
    print("kpfm-bem  EXACT-SOLUTION VALIDATION (3D solver, flat film)")
    print("="*86)
    print(f"Sphere tip R={R:g} nm, gap {d:g} nm, film t={t:g} nm, eps_r={er:g} "
          "(curved size-field tip, adjoint kernels)")
    if str(cfg["tip_geometry"]) != "sphere":
        print(f"NOTE: configured TIP_GEOMETRY={cfg['tip_geometry']!r}; exact references exist only "
              "for a sphere, so a sphere of the same radius is used here.")
    print(f"Tolerance {TOL_PCT}% (fine radial mesh = PASS/FAIL; production flat quadtree = report/WARN)\n")

    failures, warns, report = [], [], {}

    def check(case, mesh, name, got, ref):
        e = 100*(got/ref-1)
        bad = abs(e) > TOL_PCT
        tag = ("FAIL" if mesh == "fine" else "WARN") if bad else "ok"
        if bad:
            (failures if mesh == "fine" else warns).append(f"{case}/{mesh}/{name}: {e:+.4f}%")
        report.setdefault(case, {}).setdefault(mesh, {})[name] = e
        return f"{name} {e:+8.4f}% {tag:4s}"

    with threadpool_limits(limits=args.threads, user_api="blas"):
        # A: eps_r = 1 (sphere 1 nm "film" + gap d-1 -> distance d to ground)
        ref = sphere_plane_exact_nm(R, d)
        print("A. eps_r = 1 vs exact sphere-plane series")
        for mesh, s in meshes.items():
            t0 = time.perf_counter()
            b = bem_nm(dict(physics, gap_nm=d-1.0), s, 1.0, 1.0)
            print(f"   {mesh:10s} ({b['faces']:5d} faces, {time.perf_counter()-t0:5.1f} s): " +
                  "  ".join(check("A", mesh, k, b[k], ref[k]) for k in ("C", "Cp", "Cpp")), flush=True)

        # B: dielectric film vs MFS
        refB = mfs_film_nm(R, d, er, t)
        print(f"\nB. eps_r = {er:g}, t = {t:g} nm vs exact layered-Green MFS "
              f"(boundary residual {refB['residual']:.1e})")
        Vb_prod = None
        for mesh, s in meshes.items():
            t0 = time.perf_counter()
            b = bem_nm(physics, s, t, er)
            if mesh == "production":
                Vb_prod = b["V"]
            line = "  ".join(check("B", mesh, k, b[k], refB[k]) for k in ("C", "Cp", "Cpp"))
            print(f"   {mesh:10s} ({b['faces']:5d} faces, {time.perf_counter()-t0:5.1f} s): {line}")
            for m in ("AM", "FM"):
                print("        " + "  ".join(check("B", mesh, f"V_{m}_w{w:g}", b["V"][m][i], refB["V"][m][i])
                                           for i, w in enumerate(WIDTHS)), flush=True)

        # C: eps_r -> infinity
        ref = sphere_plane_exact_nm(R, d)
        print("\nC. eps_r = 1e6 (-> grounded conductor at the interface) vs exact sphere-plane series")
        for mesh, s in meshes.items():
            t0 = time.perf_counter()
            b = bem_nm(physics, s, t, 1e6)
            line = "  ".join(check("C", mesh, k, b[k], ref[k]) for k in ("C", "Cp", "Cpp"))
            # screening: V(eps=1e6) / V(eps_r) must be ~ (1+eps_r)/(1+1e6) << 1e-4
            ratio = max(abs(b["V"][m][1]/refB["V"][m][1]) for m in ("AM", "FM"))
            ok = ratio < 1e-4
            if not ok:
                (failures if mesh == "fine" else warns).append(f"C/{mesh}/screening ratio {ratio:.1e}")
            report.setdefault("C", {}).setdefault(mesh, {})["V_screening_ratio"] = ratio
            print(f"   {mesh:10s} ({b['faces']:5d} faces, {time.perf_counter()-t0:5.1f} s): {line}  "
                  f"V(1e6)/V({er:g}) {ratio:.1e} {'ok' if ok else ('FAIL' if mesh == 'fine' else 'WARN')}",
                  flush=True)

    status = "PASS" if not failures else "FAIL"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"validation_exact.json").write_text(json.dumps(
        {"status": status, "tolerance_pct": TOL_PCT, "failures": failures, "warnings": warns,
         "errors_pct": report}, indent=2, default=float), encoding="utf-8")
    print("\n"+"="*86)
    print("FINAL STATUS:", status, f"(fine mesh within {TOL_PCT}% of exact solutions)" if status == "PASS" else "")
    if warns:
        print(f"Production mesh exceeds {TOL_PCT}% in {len(warns)} quantities "
              "(accuracy report, not a failure):")
        for w in warns:
            print("  WARN", w)
    for f in failures:
        print("  FAIL", f)
    print("="*86)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
