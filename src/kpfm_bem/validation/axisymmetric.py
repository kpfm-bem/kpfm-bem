# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Axisymmetric flat-film solver (src/kpfm_bem/bem/axisymmetric.py) vs exact solutions.

The solver supplies the flat references: V_B (exact) and the local-flat cache V_A.  It
is checked with its default settings over the supported gap range
d0/R = 0.47 ... 0.01 (sphere tip):
  * eps_r = 4.1 film, 750 nm, vs the layered-Green MFS (C', C'' and V_AM/FM
    for Gaussian charges of width l/2, l, 4l, l = sqrt(2 R d0)); skipped where
    the MFS itself is not accurate enough (boundary residual > 1e-6);
  * eps_r = 1e6 vs the exact sphere-plane series (C', C'');
  * the sum rule of the far kernel, sphere and sphere + 10 um cone: a uniform charge sigma on
    the film gives no field above it and the surface potential sigma t/(eps0 eps_r), so for any
    tip  int K dA = t/(eps0 eps_r)  in AM and FM.  The cumulative integral up to radius W is
    extrapolated as a + b/W (its tail is dipolar) from W = 60-90 % of a large domain
    (SUM_RULE_DOMAIN_NM), where the cone kernel has reached its 1/r^3 form.
Tolerance TOL_PCT.  About a minute (one process per case).

Usage:  kpfm-bem validate axisymmetric
"""

import json
import time
from pathlib import Path

import numpy as np

TOL_PCT = 0.05
OUT = Path("outputs")/"validation_bor"
GEOMS = [(15.0, 7.0), (15.0, 2.0), (15.0, 1.0), (15.0, 0.5), (50.0, 0.5)]
WFAC = (0.5, 1.0, 4.0)
T_FILM = 750.0
SUM_RULE_CASES = [("sphere", 7.0), ("sphere", 1.0), ("sphere_cone", 7.0)]
SUM_RULE_DOMAIN_NM = 400000.0


def job(a):
    """One case: ((R, d0) nm, "film" or "eps_inf", solver settings) -> (a, rows, MFS residual)."""
    (R, d), case, settings = a
    from kpfm_bem.bem import axisymmetric as bs
    from kpfm_bem.bem import panels as bem
    from kpfm_bem.validation import exact
    NM = 1e-9; u = bem.EPS0*NM
    l = np.sqrt(2*R*d); exact.WIDTHS = tuple(f*l for f in WFAC)
    ref = exact.mfs_film_nm(R, d, 4.1, T_FILM) if case == "film" else exact.sphere_plane_exact_nm(R, d)
    rows = []
    for kt, kf, ng in settings:
        t0 = time.perf_counter()
        er = 4.1 if case == "film" else 1e6
        s = bs.BORNystrom("sphere", R*NM, d*NM, T_FILM*NM, er, kappa_tip=kt, kappa_film=kf, n_gauss=ng)
        sol = s.solve()
        e = {"Cp": 100*(sol["Cprime"]/u*NM/ref["Cp"]-1), "Cpp": 100*(sol["Csecond"]/u*NM*NM/ref["Cpp"]-1)}
        if case == "film":
            for m in ("AM", "FM"):
                for i, f in enumerate(WFAC):
                    w = f*l*NM
                    V = s.apply_radial(sol, m, lambda r, w=w: np.exp(-0.5*(r/w)**2))*bem.EPS0/NM
                    e[f"V{m}{f:g}l"] = 100*(V/ref["V"][m][i]-1)
        rows.append((f"{kt}/{kf}/{ng}", sol["n_tip"]+len(s.node_r), time.perf_counter()-t0, e))
    return a, rows, ref.get("residual")


def sum_rule_job(a):
    """(tip, d0 nm) -> (a, {mode: extrapolated int K dA in % of t/(eps0 eps_r)}, N)."""
    tip, d = a
    from kpfm_bem.bem import axisymmetric as bs
    from kpfm_bem.bem import panels as bem
    from kpfm_bem.config import load_config
    from kpfm_bem.config.options import _physics
    ph = _physics(load_config(None, tip_geometry=tip, gap_nm=d, thickness_nm=T_FILM, epsilon_r=4.1).settings())
    s, st = bs.bor_system_for(ph, 0.0, {"domain_radius_nm": SUM_RULE_DOMAIN_NM})
    sol = s.solve(step_rel=st["step_rel"])
    exact = T_FILM*1e-9/(bem.EPS0*4.1)
    fm = s.film; W = fm.b
    fit = (W >= 0.6*W[-1]) & (W <= 0.9*W[-1])          # in the 1/r^3 tail, away from the domain edge
    out = {}
    for m in ("AM", "FM"):
        cum = np.cumsum(sol[m]["K_row"].reshape(fm.n, s.ng).sum(1))     # sigma = 1 inside radius W
        c = np.linalg.lstsq(np.vander(1/W[fit], 2, increasing=True), cum[fit], rcond=None)[0]
        out[m] = 100*c[0]/exact
    return a, out, sol["n_tip"]+len(s.node_r)


def main(argv=None):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    from kpfm_bem.bem.axisymmetric import BOR_DEFAULTS as B
    from kpfm_bem.runtime import available_cores
    settings = ((B["kappa_tip"], B["kappa_film"], B["n_gauss"]),)
    jobs = [(g, c, settings) for g in GEOMS for c in ("film", "eps_inf")]
    with ProcessPoolExecutor(min(len(jobs)+len(SUM_RULE_CASES), available_cores()), mp_context=mp.get_context("spawn")) as ex:
        fut = ex.map(sum_rule_job, SUM_RULE_CASES)
        res = list(ex.map(job, jobs))
        sums = list(fut)
    print("="*86)
    print("kpfm-bem  AXISYMMETRIC FLAT-FILM SOLVER VALIDATION")
    print("="*86)
    failures = []; report = {}
    for (g, c, _), rows, resid in res:
        R, d = g
        k, n, t, e = rows[0]
        if c == "film" and resid is not None and resid > 1e-6:
            print(f"R={R:g} d0={d:g} ({c:7s}): skipped (MFS residual {resid:.0e})")
            continue
        mx = max(abs(v) for v in e.values() if v is not None)
        ok = mx <= TOL_PCT
        report[f"R{R:g}_d{d:g}_{c}"] = mx
        print(f"R={R:g} d0={d:g} d0/R={d/R:.3f} ({c:7s}, N={n}): max error {mx:.4f}%  {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"R{R:g} d{d:g} {c}: {mx:.4f}%")
    print(f"sum rule int K dA = t/(eps0 eps_r) (uniform charge, domain {SUM_RULE_DOMAIN_NM/1e3:g} um, 1/W extrapolation):")
    for (tip, d), v, n in sums:
        mx = max(abs(x-100) for x in v.values())
        ok = mx <= TOL_PCT
        report[f"sum_rule_{tip}_d{d:g}"] = mx
        print(f"  {tip:11s} d0={d:g} (N={n}): AM {v['AM']:.4f}%  FM {v['FM']:.4f}%  max error {mx:.4f}%  {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"sum rule {tip} d{d:g}: {mx:.4f}%")
    status = "PASS" if not failures else "FAIL"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"validation_bor.json").write_text(json.dumps({"status": status, "tolerance_pct": TOL_PCT,
                                                        "max_error_pct": report, "failures": failures}, indent=2))
    print("="*86)
    print("FINAL STATUS:", status)
    for f in failures:
        print("  FAIL", f)
    print("="*86)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
