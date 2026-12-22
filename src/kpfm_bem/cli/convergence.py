# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""kpfm-bem convergence: how much the result of a configuration changes when each discretization
setting is refined, at a few points of the configured image (or profile).

Every row refines one setting of the configuration and recomputes the same points; the change of
V_rough is given in % of the largest roughness effect max|V_rough - V_B| at those points (and in
mV for V).  For the perturbative methods the full BEM at the same points measures the error of
the expansion.  The sources of error the program cannot measure (charge and topography outside
the rasters, noise, the real tip) are listed at the end.
"""
import contextlib
import io
import json
import time

import numpy as np

from kpfm_bem.cli.scan import image_axes, output_folder, profile_points
from kpfm_bem.config.options import sample_radius_nm
from kpfm_bem.methods import get_method
from kpfm_bem.run.tasks import remove_checkpoints, run_full_bem_points

QUANTITIES = (("V_AM", "Vrough_AM_V", "VB_AM_V", 1e3, "mV"), ("V_FM", "Vrough_FM_V", "VB_FM_V", 1e3, "mV"),
              ("C", "C_rough_F", "C_B_F", None, None), ("C'", "Cprime_rough_F_per_m", "Cprime_B_F_per_m", None, None),
              ("C''", "Csecond_rough_F_per_m2", "Csecond_B_F_per_m2", None, None))


def _features(cfg, pts):
    """Indices of the scan points with the largest |h|, |grad h| and |sigma| (where the roughness and
    the charge matter most)."""
    from scipy.interpolate import RegularGridInterpolator
    from kpfm_bem.sample.charge import charge_context, charge_density_at
    from kpfm_bem.sample.topography import build_topography_context, topography_raster_nm
    out = []
    try:
        xs, ys, H = topography_raster_nm(build_topography_context(cfg))
        gy, gx = np.gradient(H, ys, xs)
        for F in (np.abs(H), np.hypot(gx, gy)):
            v = RegularGridInterpolator((ys, xs), F, bounds_error=False, fill_value=0.0)(pts[:, ::-1])
            if np.nanmax(v) > 0:
                out.append(int(np.nanargmax(v)))
    except Exception:                               # topography not available on a raster
        pass
    try:
        s = np.abs(charge_density_at(charge_context(cfg), pts[:, 0], pts[:, 1]))
        if np.nanmax(s) > np.nanmin(s):
            out.append(int(np.nanargmax(s)))
    except Exception:                               # point charge
        pass
    return out


def sample_points(cfg, n, task="image"):
    """n points of the configured image (or profile): those with the largest |h|, |grad h| and |sigma|,
    the centre, and points of a regular pattern over the inner 70% of the image."""
    if task == "profile":
        pts = profile_points(cfg)[0]
        sel = _features(cfg, pts)+[len(pts)//2]+[int(i) for i in np.round(np.linspace(0, len(pts)-1, max(2, n)))]
        return pts[list(dict.fromkeys(sel))[:n]]
    x, y, pts = image_axes(cfg)
    k = max(2, int(np.ceil(np.sqrt(max(1, n-1)))))
    ix = np.round(np.linspace(0.15, 0.85, k)*(len(x)-1)).astype(int)
    iy = np.round(np.linspace(0.15, 0.85, k)*(len(y)-1)).astype(int)
    grid = [j*len(x)+i for j in iy for i in ix]
    sel = _features(cfg, pts)+[(len(y)//2)*len(x)+len(x)//2]
    sel += [grid[int(i)] for i in np.round(np.linspace(0, len(grid)-1, len(grid)))]
    return pts[list(dict.fromkeys(sel))[:max(1, n)]]


def variants(cfg, base_rows):
    """(label, overrides) refining one setting at a time, for the method of cfg."""
    m = get_method(cfg["solution_method"])
    out = []
    if m.name in ("full_bem", "first_order_real_space"):
        out += [("sample mesh PIXEL_KAPPA x 0.7", {"pixel_kappa": 0.7*float(cfg["pixel_kappa"])}),
                ("largest blocks / 2 (PIXEL_MAX_BLOCK_NM, PIXEL_FAR_MAX_BLOCK_NM)",
                 {"pixel_max_block_nm": 0.5*float(cfg["pixel_max_block_nm"]),
                  "pixel_far_max_block_nm": 0.5*float(cfg["pixel_far_max_block_nm"])}),
                ("sample domain BEM_SAMPLE_RADIUS_NM x 2", {"bem_sample_radius_nm": 2.0*sample_radius_nm(cfg)})]
    if not m.whole_scan:
        # the charge acts through the kernel grid (flat references, and the full BEM)
        out.append(("charge grid KERNEL_N x 2 (half the step)", {"kernel_n": 2*int(cfg["kernel_n"])-1}))
        if str(cfg["charge_type"]).lower() == "disk":
            out.append(("disk sampling DISK_SUBPIXEL x 3", {"disk_subpixel": 3*int(cfg["disk_subpixel"])}))
    if m.name == "full_bem":
        out += [("rough zone BEM_ROUGH_INNER/OUTER_NM x 1.25", {"bem_rough_inner_nm": 1.25*float(cfg["bem_rough_inner_nm"]),
                                                              "bem_rough_outer_nm": 1.25*float(cfg["bem_rough_outer_nm"])}),
                ("exact flat references (USE_FLAT_CACHE = False)", {"use_flat_cache": False})]
    if m.name == "first_order_real_space":
        out += [("charge cells FIRST_ORDER_CELL_NM / 2", {"first_order_cell_nm": 0.5*float(cfg["first_order_cell_nm"])}),
                ("Gauss points FIRST_ORDER_GAUSS = 8", {"first_order_gauss": 8})]
    if m.order == 0:
        out.append(("charge grid KERNEL_N x 2 (half the step)", {"kernel_n": 2*int(cfg["kernel_n"])-1}))
    elif m.whole_scan:
        out.append(("FFT grid FIRST_ORDER_FFT_DELTA / 2", {"first_order_fft_delta": 0.5*float(cfg["first_order_fft_delta"])}))
    if m.order == 2:
        half = float(base_rows[0].get("second_order_half_nm", np.nan))
        if np.isfinite(half):
            out.append((f"window SECOND_ORDER_HALF_NM {half:g} -> {1.5*half:g}", {"second_order_half_nm": 1.5*half}))
        if int(cfg["second_order_heights"]) < 7:
            out.append(("SECOND_ORDER_HEIGHTS = 7", {"second_order_heights": 7}))
        out.append(("window step SECOND_ORDER_DELTA_NM / 2", {"second_order_delta_nm": 0.5*float(cfg["second_order_delta_nm"])}))
        if cfg.get("second_order_coarse_nm") is not None:
            out.append(("whole window at the window step (SECOND_ORDER_COARSE_NM = None)", {"second_order_coarse_nm": None}))
    if m.order is not None:
        out.append(("expansion: full BEM at the same points", {"solution_method": "full_bem"}))
    return out


def _run(P, cfg, out, label, log):
    t0 = time.perf_counter()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rows, _ = run_full_bem_points(P, dict(cfg, resume=False, save_png=False, show_plots=False), out)
        remove_checkpoints(out)                 # RESUME = False: never reused
        err = None
    except Exception as e:                      # a refinement that the inputs do not allow
        rows, err = None, f"{type(e).__name__}: {e}"
    log.write(f"===== {label}\n{buf.getvalue()}\n")
    return rows, err, time.perf_counter()-t0


def run(C, n_points=5, task="image"):
    cfg = C.settings()
    P = sample_points(cfg, n_points, task)
    root = output_folder(cfg, "convergence")
    modes = ("AM", "FM") if str(cfg["kpfm_mode"]).upper() == "BOTH" else (str(cfg["kpfm_mode"]).upper(),)
    qs = [q for q in QUANTITIES if not q[0].startswith("V_") or q[0][2:] in modes]
    print(f"Convergence check of {C.CONFIG_FILE or 'the default configuration'}: SOLUTION_METHOD = "
          f"{cfg['solution_method']}, {len(P)} points of the {task}")
    for p in P:
        print(f"  ({p[0]:.1f}, {p[1]:.1f}) nm")
    with open(root/"convergence.log", "w", encoding="utf-8") as log:
        base, err, t = _run(P, cfg, root/"base", "base", log)
        if err:
            raise SystemExit(f"the configuration itself fails at these points: {err}")
        print(f"base configuration: {t:.0f} s")
        B = {k: np.array([r[k] for r in base], float) for _, a, b, _, _ in qs for k in (a, b)}
        scale = {q: float(np.nanmax(np.abs(B[a]-B[b]))) for q, a, b, _, _ in qs}
        vq = [q for q in qs if q[3]]                            # V_AM, V_FM: also V_B and V_rough
        vscale = {q: float(np.nanmax(np.abs(B[a]))) for q, a, b, _, _ in vq}
        table = []
        for label, over in variants(cfg, base):
            rows, err, t = _run(P, dict(cfg, **over), root/f"variant_{len(table)}", label, log)
            entry = {"setting": label, "overrides": over, "seconds": t, "error": err}
            if rows is not None:
                R = {k: np.array([r[k] for r in rows], float) for _, a, b, _, _ in qs for k in (a, b)}
                for q, a, b, f, unit in qs:
                    d = float(np.nanmax(np.abs((R[a]-R[b])-(B[a]-B[b]))))
                    entry[q] = 100*d/scale[q] if scale[q] > 0 else np.nan
                    if f:
                        entry[q+"_B_mV"] = float(np.nanmax(np.abs(R[b]-B[b])))*f
                        entry[q+"_rough_mV"] = float(np.nanmax(np.abs(R[a]-B[a])))*f
            table.append(entry)
            print(f"  {label}: {t:.0f} s" + (f"  (not possible: {err})" if err else ""), flush=True)
    names = [q[0] for q in qs]
    w = max(len(e["setting"]) for e in table)+2
    if get_method(cfg["solution_method"]).order == 0:
        print("\nZero order: no roughness effect (V_rough = V_B); the row 'expansion' gives the change of\n"
              "V_KPFM that the topography makes (full BEM).")
    else:
        print("\nA. Roughness effect V_rough - V_B: largest change at these points, in % of max|V_rough - V_B|")
        print(f"  {'setting':{w}s}" + "".join(f"{n:>9s}" for n in names))
        for e in table:
            print(f"  {e['setting']:{w}s}" + ("  not possible" if e["error"] else "".join(f"{e[n]:8.3f}%" for n in names)))
        print("  max|V_rough - V_B|: " + ", ".join(
            f"{q} {scale[q]*f:.4f} {u}" if f else f"{q} {scale[q]:.3e}" for q, a, b, f, u in qs))
    print("\nB. V_KPFM itself: largest change of V_B and of V_rough, in mV (and in % of max|V_rough|)")
    print(f"  {'setting':{w}s}" + "".join(f"{q[0]+' V_B':>22s}{q[0]+' V_rough':>22s}" for q in vq))
    for e in table:
        if e["error"]:
            print(f"  {e['setting']:{w}s}  not possible: {e['error'][:70]}")
            continue
        cells = ""
        for q in vq:
            for k in ("_B_mV", "_rough_mV"):
                v = e[q[0]+k]
                cells += f"{v:12.4f} ({100*v/(vscale[q[0]]*q[3]):6.3f}%)"
        print(f"  {e['setting']:{w}s}" + cells)
    print("  max|V_rough|: " + ", ".join(f"{q[0]} {vscale[q[0]]*q[3]:.3f} mV" for q in vq))
    print("\nNot measured here (see the manual, 'Accuracy and how to check it'): charge and topography outside\n"
          "the rasters (OUTSIDE_RASTER = \"model\" gives error bars), noise of the measured topography, and\n"
          "the real tip (cone angle, cone length, cantilever): in AM it can change V_KPFM by tens of percent,\n"
          "in FM by about 1 %.")
    (root/"convergence.json").write_text(json.dumps({"points_nm": P.tolist(), "scale": scale, "variants": table},
                                                    indent=2, default=str))
    print("Saved:", root)
