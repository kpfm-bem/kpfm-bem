# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Validation of SOLUTION_METHOD = "first_order_fft" / "first_order_real_space" (src/kpfm_bem/methods/first_order.py) and
"second_order_fft" (src/kpfm_bem/methods/second_order_fft.py) against the full BEM.

A. Flat topography: the first order gives V_rough = V_B exactly (both references, both
   engines: FFT correlations and real space).
B. Gaussian bump (A = 3 nm, sigma 15 nm) with a disk charge (r 15 nm) at (15, 0) nm, sphere
   at the configured gap, 6 x 6 tip positions: the full BEM is run at +-A and +-A/2, and the
   odd part of its roughness effect, [E(a) - E(-a)]/2 = L a + T a^3, is fitted at A and A/2
   at every point (the odd part has no quadratic or quartic term to separate).  The linear
   first order (FIRST_ORDER_REFERENCE = "nominal") must reproduce L within TOL_PCT of max|L|
   for V_AM, V_FM, C, C' and C'', with both engines.  The difference from the full result (the
   second and higher orders) is reported, not tested.
C. Same case, SOLUTION_METHOD = "second_order_fft" against the full BEM at amplitude A: the
   error of V_rough - V_B must be below TOL2_PCT of its maximum or below 20% of the error of
   the first order with the same (local) reference (the third order remains: ~2% of max|C''|
   in this case, against 21% for the first order).  The first-order error is reported; that
   the second order improves on it is expected while the expansion converges, not required.
   Quadratic part: the second order is also run at A/2, -A and -A/2, and the even part of its
   effect and of that of the full BEM, [E(a) + E(-a)]/2 = Q a^2 + Q4 a^4,
   is fitted at A and A/2 (the even part has no linear or cubic term to separate).  The Q of
   the second order must reproduce the Q of the full BEM within TOL_Q_PCT of max|Q|, or
   within TOL_Q_EFFECT_PCT of the maximum effect at A.  The second alternative is for V_AM
   and V_FM: in this case their quadratic part is only ~1.5% of the effect, and the two
   methods differ in it by a few uV (~1.5% rms, ~5% max of max|Q|; ~0.1% of the effect),
   the difference of their discretizations.
D. Sphere with a 10 um cone, a 2.4 nm bump next to a Gaussian charge, at two points: the FFT
   engine of the first order against the real-space one, within TOL_CONE_PCT of the maximum
   roughness effect (with the cone, C'' depends on the sample domain and every part of the
   FFT engine must follow the same discrete flat system).

Usage:  kpfm-bem validate perturbative      (~11 min on 4 cores)
"""
import json
import time
from pathlib import Path

import numpy as np

from kpfm_bem.config import load_config
from kpfm_bem.config import options
from kpfm_bem.run import tasks

C = load_config(tip_geometry="sphere")    # the defaults with a sphere tip; each case sets its own options

OUT = Path("outputs")/"validation_first_order"
TOL_PCT = 2.0
TOL2_PCT = 1.5
TOL_Q_PCT = 1.5
TOL_Q_EFFECT_PCT = 0.5
TOL_CONE_PCT = 1.0
CASE = dict(topography_source="synthetic", surface_type="gaussian_bump", surface_amplitude_nm=3.0, surface_scale_nm=15.0,
            surface_center_x_nm=0.0, surface_center_y_nm=0.0, lx_nm=1026.0, ly_nm=1026.0, topography_nx=513,
            topography_ny=513, charge_type="disk", charge_x_nm=15.0, charge_y_nm=0.0, sigma0_C_m2=2e-4,
            charge_radius_nm=15.0, tip_geometry="sphere", kpfm_mode="BOTH")
X = np.linspace(-40.0, 40.0, 6)
PTS = np.array([(a, b) for b in X for a in X])
TIMES = {}
KEYS = [("V_AM", "Vrough_AM_V", "VB_AM_V"), ("V_FM", "Vrough_FM_V", "VB_FM_V"), ("C", "C_rough_F", "C_B_F"),
        ("C'", "Cprime_rough_F_per_m", "Cprime_B_F_per_m"), ("C''", "Csecond_rough_F_per_m2", "Csecond_B_F_per_m2")]


# second-order part of each quantity (the second-order run returns the parts by order)
SECOND = {"Vrough_AM_V": "dV2_AM_V", "Vrough_FM_V": "dV2_FM_V", "C_rough_F": "dC2_F",
          "Cprime_rough_F_per_m": "dCprime2_F_per_m", "Csecond_rough_F_per_m2": "dCsecond2_F_per_m2"}


def run(tag, pts, **over):
    cfg = options.config_dict(C)
    cfg.update(resume=False, progress_every=10**6); cfg.update(CASE); cfg.update(over)
    import contextlib, io
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        res, _ = tasks.run_full_bem_points(pts, cfg, OUT/tag)
    TIMES[tag] = time.perf_counter()-t0
    return {k: np.array([r[k] for r in res], float) for _, a, b in KEYS for k in (a, b)+((SECOND[a],) if SECOND[a] in res[0] else ())}


def main(argv=None):
    failures = []; report = {}
    print("="*86)
    print("kpfm-bem  FIRST- AND SECOND-ORDER VALIDATION")
    print("="*86)
    flat = dict(surface_type="flat", surface_amplitude_nm=0.0)
    # FFT with the nominal reference is tested against L in B; in the flat case real space covers both
    for eng, ref in (("fft", "local"), ("real_space", "local"), ("real_space", "nominal")):
        d = run(f"A_flat_{eng}_{ref}", PTS[::7], solution_method=f"first_order_{eng}", first_order_reference=ref, **flat)
        worst = max(np.abs(d[a]-d[b]).max() for _, a, b in KEYS[:2])
        ok = worst == 0.0
        print(f"A. flat topography, {eng:10s} {ref:7s} first order: max |V_rough - V_B| = {worst:.1e} V  {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"A/{eng}/{ref}: {worst:.1e} V")
    full = {s: run(f"B_full_a{s:g}", PTS, surface_amplitude_nm=3.0*s) for s in (1.0, 0.5, -1.0, -0.5)}
    Modd = np.linalg.inv(np.array([[1.0, 1.0], [0.5, 0.125]]))             # odd part at A, A/2 -> (L, T)
    Meven = np.linalg.inv(np.array([[1.0, 1.0], [0.25, 0.0625]]))          # even part at A, A/2 -> (Q, Q4)
    odd = lambda d, kr, kb, s: ((d[s][kr]-d[s][kb])-(d[-s][kr]-d[-s][kb]))/2
    even = lambda d, kr, kb, s: ((d[s][kr]-d[s][kb])+(d[-s][kr]-d[-s][kb]))/2
    for eng in ("fft", "real_space"):
      fo = run(f"B_first_order_{eng}", PTS, solution_method=f"first_order_{eng}", first_order_reference="nominal")
      print(f"B. bump + disk, {len(PTS)} points, {eng} engine: linear first order vs the linear part L of the full BEM")
      for name, kr, kb in KEYS:
          L = (Modd@np.stack([odd(full, kr, kb, 1.0), odd(full, kr, kb, 0.5)]))[0]
          sL = np.abs(L).max(); X0 = np.abs(full[1.0][kr]).max()
          e = 100*np.abs((fo[kr]-fo[kb])-L).max()/sL
          hi = 100*np.abs((fo[kr]-fo[kb])-(full[1.0][kr]-full[1.0][kb])).max()/X0
          ok = e <= TOL_PCT
          print(f"   {name:5s}: max |first order - L| = {e:5.2f}% of max|L|  {'PASS' if ok else 'FAIL'}"
                f"   (higher orders, first order vs full: max {hi:.3f}% of max|{name}|)")
          report[f"{eng}/{name}"] = {"max_pct_of_L": e, "higher_orders_max_pct": hi}
          if not ok:
              failures.append(f"B/{eng}/{name}: {e:.2f}%")
    so = run("C_second_order_fft", PTS, solution_method="second_order_fft", first_order_reference="local")
    fo = {k: v-so[SECOND[k]] if k in SECOND else v for k, v in so.items()}    # first order, local reference
    print(f"C. bump + disk, {len(PTS)} points: second order (FFT) vs the full BEM at A")
    for name, kr, kb in KEYS:
        ref = full[1.0][kr]-full[1.0][kb]; sR = np.abs(ref).max()
        e1 = 100*np.abs(fo[kr]-fo[kb]-ref).max()/sR; e2 = 100*np.abs(so[kr]-so[kb]-ref).max()/sR
        ok = e2 <= TOL2_PCT or e2 <= 0.2*e1
        print(f"   {name:5s}: max |second order - full| = {e2:5.2f}% of max|V_rough - V_B|  {'PASS' if ok else 'FAIL'}"
              f"   (first order, local reference: {e1:.2f}%)")
        report[f"second_order_fft/{name}"] = {"max_pct": e2, "first_order_local_max_pct": e1}
        if not ok:
            failures.append(f"C/{name}: {e2:.2f}% (first order {e1:.2f}%)")
    so_m = {s: run(f"C_second_order_fft_a{s:g}", PTS, solution_method="second_order_fft", first_order_reference="local",
                   surface_amplitude_nm=3.0*s) for s in (0.5, -1.0, -0.5)}
    so_m[1.0] = so
    print("   quadratic part Q of the second order vs the full BEM (even part at +-A, +-A/2)")
    for name, kr, kb in KEYS:
        Q = (Meven@np.stack([even(full, kr, kb, 1.0), even(full, kr, kb, 0.5)]))[0]
        Qs = (Meven@np.stack([even(so_m, kr, kb, 1.0), even(so_m, kr, kb, 0.5)]))[0]
        sQ = np.abs(Q).max(); e = 100*np.abs(Qs-Q).max()/sQ; r = 100*np.sqrt(np.mean((Qs-Q)**2))/sQ
        eE = 100*np.abs(Qs-Q).max()/np.abs(full[1.0][kr]-full[1.0][kb]).max()
        ok = e <= TOL_Q_PCT or eE <= TOL_Q_EFFECT_PCT
        print(f"   {name:5s}: max |Q(second order) - Q| = {e:5.2f}% of max|Q| (rms {r:.2f}%), {eE:.3f}% of the effect"
              f"  {'PASS' if ok else 'FAIL'}")
        report[f"second_order_fft_Q/{name}"] = {"max_pct_of_Q": e, "rms_pct_of_Q": r, "max_pct_of_effect": eE}
        if not ok:
            failures.append(f"C/Q/{name}: {e:.2f}%")
    # the 10 um cone: C'' depends on the sample domain, which the FFT engine must follow (an
    # inconsistent flat potential V0 once gave 4% of the effect in FM at the top of a bump)
    pts = np.array([(0.0, 0.0), (40.0, 0.0)])
    cone = dict(tip_geometry="sphere_cone", surface_amplitude_nm=2.4, surface_center_x_nm=40.0, charge_type="gaussian",
                charge_scale_nm=15.0, charge_x_nm=0.0)
    fft = run("D_cone_fft", pts, solution_method="first_order_fft", **cone)
    rs = run("D_cone_real_space", pts, solution_method="first_order_real_space", **cone)
    print(f"D. sphere with a 10 um cone, bump next to a Gaussian charge, {len(pts)} points: FFT vs real space")
    for name, kr, kb in KEYS:
        ref = rs[kr]-rs[kb]; e = 100*np.abs(fft[kr]-fft[kb]-ref).max()/np.abs(ref).max()
        ok = e <= TOL_CONE_PCT
        print(f"   {name:5s}: max |FFT - real space| = {e:5.2f}% of max|V_rough - V_B|  {'PASS' if ok else 'FAIL'}")
        report[f"cone_fft_vs_real_space/{name}"] = {"max_pct": e}
        if not ok:
            failures.append(f"D/{name}: {e:.2f}%")
    print("\nwall time per run: "+", ".join(f"{k} {v:.0f} s" for k, v in TIMES.items()))
    status = "PASS" if not failures else "FAIL"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"validation_first_order.json").write_text(json.dumps(
        {"status": status, "tolerance_pct_of_L": TOL_PCT, "failures": failures, "report": report}, indent=2))
    print("\n"+"="*86)
    print("FINAL STATUS:", status)
    for f in failures:
        print("  FAIL", f)
    print("="*86)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
