# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Validation with charge spread over the whole sample (charge rasters), the case of measured images.

The other validations use a charge localized near the tip.  With charge everywhere, the charge far
from the tip, beyond the kernel grid, the sample domain and the charge raster, carries a large part of
the signal (over the default 750 nm film, a uniform charge within 750 nm of the tip gives only ~60 % of
it), and its contribution to the roughness effect is small and easy to get wrong.

A. A random charge of zero mean (Gaussian, correlation length 60 nm, raster of side 3 um, wider than the
   kernel grid of +-1.2 um), sphere tip, Gaussian random roughness of 1.5 nm rms.
   A1. The same charge given as the 3 um raster and padded with zeros to a 6 um raster: the physical
       problem is the same, so V_B and V_rough of the full BEM must agree within TOL_PAD_PCT of the
       roughness effect.
   A2. Full BEM with the default kernel grid (the charge beyond it gets the flat kernel and the lift on the
       blocks of the sample domain, sample/far.py) against a grid of +-2.4 um that contains all of it:
       within TOL_GRID_PCT of the roughness effect.
B. One charge far from the tip (Gaussian, 60 nm wide, 1.5 um away, same roughness): the roughness
   effect of the first order (FFT) against the full BEM with a kernel grid and a sample domain that
   contain the charge, within TOL_FAR_PCT of the flat signal V_B of that charge (the effect is a few
   tenths of a percent of it).

Usage:  kpfm-bem validate extended
"""
import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np

from kpfm_bem.config import load_config
from kpfm_bem.run import tasks

OUT = Path("outputs")/"validation_extended"
TOL_PAD_PCT = 0.05                 # A1: % of max |effect| between the raster and the padded raster
TOL_GRID_PCT = 0.3                 # A2: % of max |effect| between the default and the wide kernel grid
                                   # (0.8-1.0 % without the lift beyond the grid)
TOL_GRID_VB_PCT = 1.0              # A2: the same for V_B (0.6-0.8 %: the flat kernel beyond the grid)
TOL_FAR_PCT = 0.25                 # B: % of V_B of the far charge
SIGMA = 1e-4                       # C/m^2
ROUGH = dict(topography_source="synthetic", surface_type="gaussian_random", surface_amplitude_nm=1.5,
             surface_scale_nm=25.0, lx_nm=2048.0, ly_nm=2048.0, topography_nx=512, topography_ny=512, random_seed=7)
PTS = np.array([[-200.0, 10.0], [0.0, 10.0], [100.0, 10.0], [300.0, 10.0]])
TIMES = {}


def run(tag, pts, **over):
    cfg = load_config(**ROUGH, **over).settings()
    cfg.update(resume=False, save_png=False, progress_every=10**6)
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        res, _ = tasks.run_full_bem_points(pts, cfg, OUT/tag)
    TIMES[tag] = time.perf_counter()-t0
    return {k: np.array([r[k] for r in res], float) for k in ("VB_AM_V", "VB_FM_V", "Vrough_AM_V", "Vrough_FM_V", "h_nm")}


def main(argv=None):
    failures = []; report = {}
    print("="*86)
    print("kpfm-bem  EXTENDED-CHARGE VALIDATION (charge rasters, charge far from the tip)")
    print("="*86)
    OUT.mkdir(parents=True, exist_ok=True)
    n = 300; px = 10.0                                         # 3 um at 10 nm
    rng = np.random.default_rng(11)
    k = 2*np.pi*np.fft.fftfreq(n, px); KX, KY = np.meshgrid(k, k)
    sig = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n)))*np.exp(-(KX**2+KY**2)*60.0**2/8)))
    sig = SIGMA*(sig-sig.mean())/sig.std()
    # zero on the outer pixel ring: the raster and the padded raster then describe the same charge (the
    # interpolant is constant over the outer half pixel of a raster, a ramp to the zeros of the padding)
    sig[[0, -1], :] = 0.0; sig[:, [0, -1]] = 0.0
    rasters = {}
    for name, arr in (("3um", sig), ("6um", np.pad(sig, n//2))):
        f = (OUT/f"random_{name}.npy").resolve(); np.save(f, arr)
        rasters[name] = dict(charge_type="file", charge_file=str(f), charge_file_lx_nm=px*arr.shape[1],
                             charge_file_ly_nm=px*arr.shape[0])

    def compare(tag, a, b, tol, tol_vb=None):
        tol_vb = tol if tol_vb is None else tol_vb
        ok_all = True
        for m in ("AM", "FM"):
            ea = a[f"Vrough_{m}_V"]-a[f"VB_{m}_V"]; eb = b[f"Vrough_{m}_V"]-b[f"VB_{m}_V"]
            e = 100*np.abs(eb-ea).max()/np.abs(ea).max()
            v = 100*np.abs(b[f"VB_{m}_V"]-a[f"VB_{m}_V"]).max()/np.abs(ea).max()
            ok = e <= tol and v <= tol_vb
            print(f"   {m}: max|effect| {1e3*np.abs(ea).max():7.3f} mV; difference {e:6.3f}% of it (V_B {v:6.3f}%)  "
                  f"{'PASS' if ok else 'FAIL'}")
            report[f"{tag}/{m}"] = {"effect_pct": e, "VB_pct": v}
            if not ok:
                failures.append(f"{tag}/{m}: {e:.3f}% of the effect (V_B {v:.3f}%)")
            ok_all &= ok
        return ok_all

    d = {}
    for method in ("full_bem",):
        for name in rasters:
            d[method, name] = run(f"A1_{method}_{name}", PTS, tip_geometry="sphere", solution_method=method, n_workers=4,
                                  **rasters[name])
        print(f"A1. random charge of zero mean as a 3 um raster and padded to 6 um, {method} (h_p = "
              + ", ".join(f"{h:+.2f}" for h in d[method, '3um']["h_nm"]) + " nm)")
        compare(f"A1/{method}", d[method, "3um"], d[method, "6um"], TOL_PAD_PCT)
    wide = run("A2_full_bem_wide_grid", PTS, tip_geometry="sphere", solution_method="full_bem", n_workers=4,
               kernel_half_width_nm=2400.0, kernel_n=2401, **rasters["3um"])
    print("A2. full BEM, default kernel grid (+-1.2 um) against a grid of +-2.4 um containing all the charge")
    compare("A2", wide, d["full_bem", "3um"], TOL_GRID_PCT, TOL_GRID_VB_PCT)
    far = dict(charge_type="gaussian", charge_scale_nm=60.0, charge_x_nm=1500.0, charge_y_nm=10.0, tip_geometry="sphere")
    full = run("B_full_bem", PTS, solution_method="full_bem", kernel_half_width_nm=2400.0, kernel_n=2401,
               bem_sample_radius_nm=4800.0, n_workers=4, **far)
    fo = run("B_first_order_fft", PTS, solution_method="first_order_fft", n_workers=4, **far)
    print("B. Gaussian charge 1.5 um from the tip: first order (FFT) vs full BEM (grid and domain containing it)")
    for m in ("AM", "FM"):
        VB = full[f"VB_{m}_V"]
        e = 100*np.abs((fo[f"Vrough_{m}_V"]-fo[f"VB_{m}_V"])-(full[f"Vrough_{m}_V"]-VB)).max()/np.abs(VB).max()
        s = 100*np.abs(full[f"Vrough_{m}_V"]-VB).max()/np.abs(VB).max()
        ok = e <= TOL_FAR_PCT
        print(f"   {m}: effect {s:.3f}% of V_B; |first order - full| {e:.3f}% of V_B  {'PASS' if ok else 'FAIL'}")
        report[f"B/{m}"] = {"effect_pct_of_VB": s, "error_pct_of_VB": e}
        if not ok:
            failures.append(f"B/{m}: {e:.3f}% of V_B")
    print("\nwall time per run: "+", ".join(f"{k} {v:.0f} s" for k, v in TIMES.items()))
    status = "PASS" if not failures else "FAIL"
    (OUT/"validation_extended.json").write_text(json.dumps({"status": status, "failures": failures, "report": report},
                                                           indent=2), encoding="utf-8")
    print("\n"+"="*86)
    print("FINAL STATUS:", status)
    for f in failures:
        print("  FAIL", f)
    print("="*86)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
