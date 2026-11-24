# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Full (non-perturbative) boundary-element KPFM scans on rough dielectric films.

For every tip position the program returns V_B (flat film at the nominal height
<h> = 0, tip at the gap) and V_rough (the rough sample at constant gap: tip at
h(r_s) + gap), and the matching C, C', C''.  V_rough = V_B + [V_A(h_p) - V_A(0)]
+ DeltaV_pair, with V_A an internal local-flat reference (axisymmetric solver) and
DeltaV_pair the rough-minus-local-flat difference on a curved pixel quadtree."""

from pathlib import Path
import os
import numpy as np
from kpfm_bem.bem import sample_mesh as pm

from kpfm_bem.sample.charge import _block_charges, apply_grid_kernel_projection, charge_context, pixel_charge_projection
from kpfm_bem.methods import get_method
from kpfm_bem.bem.flat_cache import _cache_compatible_strict, _height_inside_cache, apply_flat_cache_projection, evaluate_flat_cache, evaluate_flat_capacitance_cache, load_flat_cache
from kpfm_bem.config.options import _kernel_grid_from_cfg, _physics, _requested_modes, sample_radius_nm, solution_method
from kpfm_bem.bem.solver import solve_am_fm_joint_lu
from kpfm_bem.run.state import _WORKER
from kpfm_bem.sample.topography import build_topography_context, topography_raster_nm


def _flat_solve_quadtree(kw, hp_m, physics, modes):
    """Local-flat solve on the quadtree of kw (same blocks as the rough solve)."""
    smp = pm.build_pixel_sample(surface=None, **dict(kw, hp=hp_m))
    sol = solve_am_fm_joint_lu(smp, physics, modes=modes)
    w = {m: sol[m]["K_row"]/smp["surface_areas"] for m in modes}
    C = {"C_F": float(sol[modes[0]]["C"]), "Cprime_F_per_m": float(sol[modes[0]]["Cprime"]),
         "Csecond_F_per_m2": float(sol["FM"]["Csecond"]) if "FM" in modes else np.nan}
    return smp["blocks"], w, C


def _relative_layout(blocks, tip_xy):
    rel = np.array(blocks, float)
    rel[:, 0] -= tip_xy[0]; rel[:, 1] -= tip_xy[1]
    return rel


def _flat_quadtree(kw, smp_r, physics, cfg, modes):
    """Local-flat quadtree reference, cached per tip offset inside the pixel.

    The flat solution on the quadtree depends only on the tip's offset inside
    its pixel and on h_p.  The second time an offset occurs, the flat solve is
    done at FLAT_CACHE_OFFSETS_NM and fitted with the flat-cache polynomial
    degree; later points with that offset only evaluate the polynomial.  Scans
    on pixel centres (measured images) therefore pay the flat solve once per
    worker.  Heights outside the offset range are solved directly.
    """
    hp_nm = float(kw["hp"])*1e9
    offs = np.asarray(cfg["flat_cache_offsets_nm"], float)
    if not bool(cfg.get("pixel_flat_quadtree_cache", True)):     # internal switch (tests)
        _, w, C = _flat_solve_quadtree(kw, kw["hp"], physics, modes)
        return {"source": "direct", "w": w, "C": C}
    store = _WORKER.setdefault("flat_quadtree", {})
    key = (tuple(np.round(np.asarray(smp_r["tip_offset"], float), 9)), tuple(modes),
           round(float(physics.get("tip_h_apex_rel", -1.0)), 12), round(float(kw.get("ell_nm") or 0.0), 9))
    ent = store.pop(key, {"seen": 0, "poly": None})
    store[key] = ent                                       # LRU order
    while len(store) > 16:
        store.pop(next(iter(store)))
    inside = float(offs.min()) <= hp_nm <= float(offs.max())
    blocks = smp_r["blocks"]
    if inside and ent["poly"] is None and ent["seen"] >= 1:
        W = {m: [] for m in modes}; Cs = []
        for h in offs:
            b, w, C = _flat_solve_quadtree(kw, h*1e-9, physics, modes)
            if b.shape != blocks.shape or not np.array_equal(b, blocks):
                raise RuntimeError("flat quadtree layout differs from the rough one")
            for m in modes:
                W[m].append(w[m])
            Cs.append([C["C_F"], C["Cprime_F_per_m"], C["Csecond_F_per_m2"]])
        deg = int(cfg["flat_cache_poly_degree"])
        ent["poly"] = {"rel": _relative_layout(blocks, kw["tip_xy"]),
                       "w": {m: np.polynomial.polynomial.polyfit(offs, np.asarray(W[m]), deg) for m in modes},
                       "C": np.polynomial.polynomial.polyfit(offs, np.asarray(Cs), deg)}
    ent["seen"] += 1
    poly = ent["poly"]
    rel = _relative_layout(blocks, kw["tip_xy"]) if poly is not None else None
    if inside and poly is not None and poly["rel"].shape == rel.shape \
            and np.allclose(poly["rel"], rel, rtol=0.0, atol=1e-6*float(kw["pixel"])):
        pw = hp_nm**np.arange(poly["C"].shape[0])
        C = pw@poly["C"]
        return {"source": "cached_polynomial",
                "w": {m: pw@poly["w"][m] for m in modes},
                "w0": {m: poly["w"][m][0] for m in modes},          # the same film at h = 0 (the lift)
                "C": {"C_F": float(C[0]), "Cprime_F_per_m": float(C[1]), "Csecond_F_per_m2": float(C[2])}}
    _, w, C = _flat_solve_quadtree(kw, kw["hp"], physics, modes)
    return {"source": "direct", "w": w, "C": C}


def _flat_reference_exact(hp_m, cfg, physics, modes, projection, need_kernel):
    """Flat film at height hp (tip at hp + gap), axisymmetric solve (outside the cache)."""
    from kpfm_bem.bem import axisymmetric as bs
    sysm, sol = bs.flat_solution(physics, hp_m*1e9)
    K = {m: bs.kernel_grid(sysm, sol, m, _WORKER["xk"], _WORKER["yk"]) for m in modes}
    V = {m: apply_grid_kernel_projection(K[m], projection) for m in modes}
    C = {"C_F": float(sol["C"]), "Cprime_F_per_m": float(sol["Cprime"]),
         "Csecond_F_per_m2": float(sol["Csecond"]) if "FM" in modes else np.nan}
    return V, (K if need_kernel else {}), C


def _nominal_flat(cfg, physics, modes, projection, need_kernel):
    """V_B: flat film at the nominal height 0, exact axisymmetric solve (kernels kept per worker
    and per gap, so a scan pays it once)."""
    key = ("nominal_flat", float(physics["gap_nm"]))
    if key not in _WORKER:
        from kpfm_bem.bem import axisymmetric as bs
        sysm, sol = bs.flat_solution(physics, 0.0)
        _WORKER[key] = ({m: bs.kernel_grid(sysm, sol, m, _WORKER["xk"], _WORKER["yk"]) for m in ("AM", "FM")},
                        {"C_F": float(sol["C"]), "Cprime_F_per_m": float(sol["Cprime"]),
                         "Csecond_F_per_m2": float(sol["Csecond"])})
    K, C = _WORKER[key]
    V = {m: apply_grid_kernel_projection(K[m], projection) for m in modes}
    return V, ({m: K[m] for m in modes} if need_kernel else {}), C


def _flat_reference(hp_nm, cfg, physics, modes, projection, need_kernel):
    """(V, K, C) of the local flat film at height hp (internal reference): cache when
    inside its range, else exact."""
    cache = _WORKER["cache"]
    if cache is not None and _height_inside_cache(cache, hp_nm):
        V = {m: apply_flat_cache_projection(cache, hp_nm, m, projection) for m in modes}
        K = {m: evaluate_flat_cache(cache, hp_nm, m) for m in modes} if need_kernel else {}
        return V, K, evaluate_flat_capacitance_cache(cache, hp_nm), "flat_cache_bor"
    if cache is not None and str(cfg.get("flat_cache_out_of_range_policy", "exact_fallback")).lower() == "error":
        offs = np.asarray(cache["offsets_nm"], float)
        raise ValueError(f"local height {hp_nm:g} nm is outside flat-cache range [{offs.min():g}, {offs.max():g}] nm")
    V, K, C = _flat_reference_exact(hp_nm*1e-9, cfg, physics, modes, projection, need_kernel)
    return V, K, C, "exact_flat_bor"


def _init_worker(cfg):
    blas_threads = max(1, int(cfg.get("blas_threads_per_worker", 1)))
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(blas_threads)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=blas_threads)
    except Exception:
        pass
    from kpfm_bem.bem import panels as bem
    bem.set_numba_bem(True, threads=max(1, int(cfg["numba_threads_per_worker"])))
    bem.set_near_quadrature(False)
    topo = build_topography_context(cfg)
    xk, yk = _kernel_grid_from_cfg(cfg)
    cache = None
    if bool(cfg["use_flat_cache"]):
        cache = load_flat_cache(Path(cfg["flat_cache_path"]))
        ok, why = _cache_compatible_strict(cache, cfg)
        if not ok:
            raise ValueError("Flat cache mismatch inside worker: "+why)
    _WORKER.clear()
    _WORKER.update({"cfg": cfg, "topo": topo, "charge": charge_context(cfg), "cache": cache,
                    "xk": xk, "yk": yk, "physics": _physics(cfg),
                    "pixel": _init_pixel_worker(cfg, topo)})
    method = get_method(solution_method(cfg))
    _WORKER["far"] = cfg.get("_far_tables")
    if method.init_worker:
        method.function("init_worker")(cfg)


def _init_pixel_worker(cfg, topo):
    xs, ys, H = topography_raster_nm(topo)
    xo, yo, _ = topography_raster_nm(topo, extend=False)
    pix = float(xs[1]-xs[0])
    return {"spline": pm.spline_surface(xs*1e-9, ys*1e-9, H*1e-9), "pixel_nm": pix,
            "origin_m": (float(xs[0]-0.5*pix)*1e-9, float(ys[0]-0.5*pix)*1e-9),
            "extent_nm": (float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1])),
            "raster_extent_nm": (float(xo[0]), float(xo[-1]), float(yo[0]), float(yo[-1]))}


def point_delta(px_nm, py_nm, hp_m, physics, cfg, modes, save_kernel=False):
    """DeltaV_pair of the full BEM (the point solver of SOLUTION_METHOD = "full_bem")."""
    return pixel_deltaV(px_nm, py_nm, hp_m, physics, cfg, modes,
                        *((_WORKER["xk"], _WORKER["yk"]) if save_kernel else (None, None)))


def pixel_deltaV(px_nm, py_nm, hp_m, physics, cfg, modes, xk_nm=None, yk_nm=None):
    """DeltaV_pair = V(rough) - V(local flat at h_p) on the curved pixel quadtree.

    Rough surface: the bicubic spline of the topography within BEM_ROUGH_INNER_NM
    of the tip, brought smoothly to the nominal height 0 at BEM_ROUGH_OUTER_NM
    (real, macroscopically flat sample); tip at h_p + gap.  Local flat: plane at
    h_p, same tip.  Both share the quadtree and the tip mesh, so that their
    discretization errors cancel under the tip (where the geometries agree);
    far from the tip the pair resolves the step h_p -> 0 of the rough surface."""
    P = _WORKER["pixel"]
    x0, x1, y0, y1 = P["extent_nm"]
    margin = float(cfg["bem_rough_outer_nm"])
    avail = min(px_nm-x0, x1-px_nm, py_nm-y0, y1-py_nm)
    if avail < margin-1e-9:
        raise ValueError(f"the pixel sample mesh needs {margin:g} nm of topography around the tip; "
                         f"only {avail:g} nm are available at ({px_nm:g},{py_nm:g}) nm")
    R = float(physics["tip_radius_nm"])*1e-9; gap = float(physics["gap_nm"])*1e-9
    z0 = float(cfg["thickness_nm"])*1e-9
    # size field and tip apex from the ROUGH surface's minimum tip-sample distance
    ell, dmin = pm.scaled_ell(P["spline"], (px_nm*1e-9, py_nm*1e-9), hp_m, R, gap,
                              float(cfg["bem_rough_inner_nm"])*1e-9, margin*1e-9, z0, P["pixel_nm"]*1e-9,
                              target=0.0)
    rin = float(cfg["bem_rough_inner_nm"])
    # blocks grow faster (0.8 dist) only beyond BEM_ROUGH_OUTER_NM, where the surface is the
    # mean plane; within it the PIXEL_KAPPA rule holds (a faster growth over 150-300 nm, as
    # before, gave errors of ~0.7 % of V on rough surfaces with charge everywhere)
    opts = pm.scaled_mesh_options(P["pixel_nm"], ell*1e9, float(cfg["pixel_kappa"]),
                                  float(cfg["pixel_max_block_nm"]), sample_radius_nm(cfg),
                                  far_radius_nm=margin, kappa_far=0.8,
                                  far_max_block_nm=float(cfg.get("pixel_far_max_block_nm", 2048.0)))
    physics = dict(physics, tip_h_apex_rel=min(float(physics.get("tip_h_apex_gap", 0.25))*dmin, 0.25*R)/R,
                   tip_far_growth=(300e-9, 0.5, 1.6), far_rule=6.0)
    kw = dict(base_thickness=z0, eps_r=float(cfg["epsilon_r"]),
              tip_xy=(px_nm*1e-9, py_nm*1e-9), hp=0.0, pixel=P["pixel_nm"]*1e-9,
              origin=P["origin_m"], rough_inner=rin*1e-9, rough_outer=margin*1e-9, **opts)
    smp_r = pm.build_pixel_sample(surface=P["spline"], **kw)          # tip at h(r_s) + gap
    sol_r = solve_am_fm_joint_lu(smp_r, physics, modes=modes)
    kw_flat = dict(kw, hp=hp_m)                                          # local flat plane, same tip
    flat = _flat_quadtree(kw_flat, smp_r, physics, cfg, modes)
    blocks = smp_r["blocks"]
    Q = _block_charges(_WORKER["charge"], blocks, smp_r["block_origin"])
    out = {"n_blocks": int(len(blocks)), "dV": {}, "dK": {}, "flat_quadtree": flat["source"]}
    dws = {m: sol_r[m]["K_row"]/smp_r["surface_areas"]-flat["w"][m] for m in modes}
    if _WORKER.get("far") is not None and abs(float(physics["gap_nm"])-float(cfg["gap_nm"])) < 1e-12:
        # a charge raster wider than the kernel grid: the lift of the charge that the pair covers and the
        # grid does not (sample/far.py), from the local flat film at h_p minus that at 0, same quadtree
        from kpfm_bem.sample.far import far_lift
        hw = float(cfg["kernel_half_width_nm"]); dk = 2.0*hw/(int(cfg["kernel_n"])-1)
        w0 = flat.get("w0") or _flat_solve_quadtree(dict(kw, hp=0.0), 0.0, physics, modes)[1]
        lift = {m: flat["w"][m]-w0[m] for m in modes}
        out["far_lift"] = far_lift(blocks, (px_nm*1e-9, py_nm*1e-9), Q, lift, (hw+0.5*dk)*1e-9)
    for m in modes:
        dw = dws[m]
        out["dV"][m] = float(np.dot(dw, Q))
        if xk_nm is not None:
            X, Y = np.meshgrid(np.asarray(xk_nm, float), np.asarray(yk_nm, float))
            j = pm.locate(blocks, np.column_stack([(px_nm+X.ravel())*1e-9, (py_nm+Y.ravel())*1e-9]),
                          smp_r["block_origin"])
            pixA = (float(xk_nm[1]-xk_nm[0])*1e-9)*(float(yk_nm[1]-yk_nm[0])*1e-9)
            out["dK"][m] = (np.where(j >= 0, dw[np.maximum(j, 0)], 0.0)*pixA).reshape(X.shape)
    base_r = sol_r[modes[0]]
    out["dC"] = {"C_F": float(base_r["C"])-flat["C"]["C_F"],
                 "Cprime_F_per_m": float(base_r["Cprime"])-flat["C"]["Cprime_F_per_m"],
                 "Csecond_F_per_m2": (float(sol_r["FM"]["Csecond"])-flat["C"]["Csecond_F_per_m2"]
                                      if "FM" in modes else np.nan)}
    return out


CAP_KEYS = (("C", "F"), ("Cprime", "F_per_m"), ("Csecond", "F_per_m2"))


def solve_pixel_point(px, py, physics, cfg, save_kernel=False):
    """V_B and V_rough (and C, C', C'') at one tip position (the core of a scan point)."""
    modes = _requested_modes(cfg)
    hp_m = float(_WORKER["pixel"]["spline"].h(px*1e-9, py*1e-9))
    hp_nm = hp_m*1e9
    projection = pixel_charge_projection(_WORKER["charge"], px, py, _WORKER["xk"], _WORKER["yk"])
    method = get_method(solution_method(cfg))
    res = method.function()(px, py, hp_m, physics, cfg, modes, save_kernel)
    VB, KB, CB = _nominal_flat(cfg, physics, modes, projection, save_kernel)
    nominal = method.order is not None and str(cfg.get("first_order_reference", "local")).lower() == "nominal"
    if nominal:
        # everything linear about the flat film at 0: V_A(h_p) - V_A(0) -> h_p dV_A/dh
        F = _WORKER["fo"]; dVA = F["lift"].KA_sum(F["cells"], (px*1e-9, py*1e-9)); Ct = F["lift"].Cfollow
        VA = {m: VB[m]+hp_m*dVA[m] for m in modes}; VA0, KA, KA0 = VB, KB, KB; source = "linear"
        CA = {k: CB[k]+hp_m*Ct[i] for i, (k, _) in enumerate((("C_F", 0), ("Cprime_F_per_m", 1), ("Csecond_F_per_m2", 2)))}
        CA0 = CB
    else:
        VA, KA, CA, source = _flat_reference(hp_nm, cfg, physics, modes, projection, save_kernel)
    # V_rough = V_B + [V_A(h_p) - V_A(0)] + DeltaV_pair: the local-flat family enters only
    # through a difference, so a flat sample gives V_rough = V_B exactly and the error of the
    # cache polynomial largely cancels
    if nominal:
        pass
    elif source == "flat_cache_bor":
        VA0, KA0, CA0, _ = _flat_reference(0.0, cfg, physics, modes, projection, save_kernel)
    else:
        VA0, KA0, CA0 = VB, KB, CB
    out = {"x_nm": float(px), "y_nm": float(py), "h_nm": float(hp_nm), "valid": True,
           "method": method.name if not nominal else method.name+"_nominal", "flat_source": source, "flat_quadtree": res["flat_quadtree"], "mesh_faces": res["n_blocks"]}
    arrays = {}
    for m in ("AM", "FM"):
        if m in modes:
            out[f"VB_{m}_V"] = float(VB[m]+cfg["v_cpd_v"])
            out[f"Vrough_{m}_V"] = float(VB[m]+(VA[m]-VA0[m])+res["dV"][m]+cfg["v_cpd_v"])
            if save_kernel:
                arrays[f"{m}_KB"] = np.asarray(KB[m], float).astype(np.float32)
                arrays[f"{m}_Krough"] = (np.asarray(KB[m], float)+np.asarray(KA[m], float)
                                         - np.asarray(KA0[m], float)+res["dK"][m]).astype(np.float32)
        else:
            out[f"VB_{m}_V"] = np.nan; out[f"Vrough_{m}_V"] = np.nan
    for m, v in (res.get("far_lift") or {}).items():
        out[f"far_lift_{m}_V"] = v
    for base, unit in CAP_KEYS:
        key = f"{base}_{unit}"
        out[f"{base}_B_{unit}"] = float(CB[key])
        out[f"{base}_rough_{unit}"] = float(CB[key])+(float(CA[key])-float(CA0[key]))+float(res["dC"][key])
    return out, arrays
