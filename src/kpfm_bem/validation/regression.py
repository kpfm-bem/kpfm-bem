# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Compact regression test for kpfm-bem (pixel quadtree, axisymmetric flat references)

Protects the production code path against unintended numerical changes.  It
uses a small BEM configuration so it runs in seconds and checks:
  1) BOTH against the frozen compact reference (Gaussian bump, Gaussian charge);
  2) AM-only reproduces the AM observables of BOTH;
  3) FM-only reproduces the FM observables of BOTH, and disabled-mode
     fields are stored as NaN.

This test compares the code with itself.  Physical accuracy against exact
solutions is tested by `kpfm-bem validate exact`.

Tolerance: a value passes if |got - ref| <= TOL_PCT % of max(|ref|, scale) (1e-2 %; 1e-5 % with
--strict, for the machine and libraries that wrote the reference),
where scale is the largest |ref| among the quantities with the same units at
that point (V, F, F/m, F/m^2).  Small quantities such as the roughness effect V_rough - V_B are
thus compared with the size of V itself, not with their own size, so roundoff
of the total signal (BLAS, platform) does not fail the test.  Regenerate the reference only
after a validated numerical change:
    kpfm-bem validate regression --write-reference
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from kpfm_bem.config import load_config
from kpfm_bem.config.options import config_dict
from kpfm_bem.run.tasks import run_full_bem_points

C = load_config(tip_geometry="sphere")    # the defaults with a sphere tip; each case sets its own options

REF_PATH = Path(__file__).resolve().parent/"data"/"compact_reference.json"
OUT = Path("outputs")/"validation_regression"
# against the frozen reference: other platforms and library versions change the result by roundoff,
# amplified in V_FM by the z-derivatives of the flat references (~5e-3 % seen with numpy 2 /
# scipy 1.18); --strict asks for the same-machine level
TOL_PCT = 1e-2
TOL_SELF_PCT = 1e-5                          # AM-only / FM-only against BOTH in the same run


def _cfg(mode, ref):
    cfg = config_dict(C)
    cfg.update(ref["compact_overrides"])
    cfg.update({"kpfm_mode": mode, "resume": False, "save_png": False, "show_plots": False,
                "progress_every": 999999, "estimated_effective_seconds_per_point": 0.5})
    return cfg


UNITS = ("_F_per_m2", "_F_per_m", "_F", "_V")


def _unit(k):
    return next(u for u in UNITS if k.endswith(u))


def _scales(row):
    """Largest |value| per unit family in a reference row (NaN ignored)."""
    out = {}
    for k, v in row.items():
        v = float(v)
        if np.isfinite(v):
            out[_unit(k)] = max(out.get(_unit(k), 0.0), abs(v))
    return out


def _err_pct(a, b, scale):
    """|a-b| in % of max(|b|, scale): the quantity compared with TOL_PCT."""
    a = float(a); b = float(b)
    if np.isnan(a) and np.isnan(b):
        return 0.0
    if np.isnan(a) or np.isnan(b):
        return float("inf")
    return abs(a-b)/max(abs(b), scale, 1e-300)*100.0


def _rel_pct(a, b):
    a = float(a); b = float(b)
    if np.isnan(a) and np.isnan(b):
        return 0.0
    if np.isnan(a) or np.isnan(b):
        return float("inf")          # NaN on one side only is a failure
    return abs(a-b)/max(abs(a), abs(b), 1e-300)*100.0


def _run(mode, ref):
    out = OUT/mode.lower()
    if out.exists():
        shutil.rmtree(out)
    res, _ = run_full_bem_points(np.asarray(ref["points_nm"], float), _cfg(mode, ref), out)
    return res


def main(argv=None):
    global TOL_PCT
    argv = sys.argv[1:] if argv is None else argv
    if "--strict" in argv:
        TOL_PCT = 1e-5
    ref = json.loads(REF_PATH.read_text(encoding="utf-8"))
    print("="*82)
    print("kpfm-bem REGRESSION TEST (pixel quadtree)")
    print("="*82)
    both = _run("BOTH", ref)
    keys = [k for k in both[0] if k.endswith(("_V", "_F", "_F_per_m", "_F_per_m2"))]

    if "--write-reference" in argv:
        ref["rows"] = [{k: float(r[k]) for k in keys} for r in both]
        REF_PATH.write_text(json.dumps(ref, indent=2), encoding="utf-8")
        print("Wrote", REF_PATH)
        return
    if not ref.get("rows"):
        raise SystemExit("reference has no rows: run with --write-reference first")

    failures = []
    print(f"Tolerance: {TOL_PCT:.1e} % of max(|value|, largest value with the same units)\n\n[1/3] BOTH vs frozen compact reference")
    for i, (got, exp) in enumerate(zip(both, ref["rows"])):
        sc = _scales(exp)
        errs = {k: _err_pct(got[k], exp[k], sc.get(_unit(k), 0.0)) for k in exp}
        worst = max(((e, k) for k, e in errs.items()), default=(0.0, None))
        worst_own = max(((_rel_pct(got[k], exp[k]), k) for k in exp), default=(0.0, None))
        for k, e in errs.items():
            if e > TOL_PCT:
                failures.append(f"reference point {i} {k}: {e:.3e}% of the signal scale "
                                f"({_rel_pct(got[k], exp[k]):.3e}% of its own value)")
        print(f"  point {i}: worst={worst[0]:.3e}% of the signal scale ({worst[1]}); "
              f"worst relative to its own value {worst_own[0]:.3e}% ({worst_own[1]}) "
              f"{'PASS' if worst[0] <= TOL_PCT else 'FAIL'}")

    for n, mode, keep, off in ((2, "AM", ("VB_AM_V", "Vrough_AM_V", "C_rough_F", "Cprime_rough_F_per_m"),
                                ("Vrough_FM_V", "VB_FM_V", "Csecond_rough_F_per_m2")),
                               (3, "FM", ("VB_FM_V", "Vrough_FM_V", "C_rough_F", "Cprime_rough_F_per_m",
                                          "Csecond_rough_F_per_m2"), ("Vrough_AM_V", "VB_AM_V"))):
        print(f"\n[{n}/3] {mode}-only consistency")
        sel = _run(mode, ref)
        for i, (full, s) in enumerate(zip(both, sel)):
            local = max(_rel_pct(full[k], s[k]) for k in keep)
            disabled = all(np.isnan(s[k]) for k in off)
            ok = local <= TOL_SELF_PCT and disabled
            if not ok:
                failures.append(f"{mode}-only point {i}: rel={local:.3e}% disabled_ok={disabled}")
            print(f"  point {i}: requested-mode worst={local:.3e}% other-mode NaN={disabled} {'PASS' if ok else 'FAIL'}")

    status = "PASS" if not failures else "FAIL"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"validation_summary.json").write_text(json.dumps(
        {"status": status, "tolerance_pct": TOL_PCT, "failures": failures}, indent=2), encoding="utf-8")
    print("\n"+"="*82)
    print("FINAL STATUS:", status)
    print("="*82)
    for f in failures:
        print("FAIL:", f)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
