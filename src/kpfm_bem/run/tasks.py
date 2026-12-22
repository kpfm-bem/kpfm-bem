# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Tasks: scans of points (images, profiles) and vertical spectroscopy with any solution method,
worker pools, checkpoints, the outside-raster terms and the run summary."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import numpy as np

from kpfm_bem.sample.charge import charge_context
from kpfm_bem.bem.flat_cache import _prepare_flat_cache, resolve_flat_cache_offsets
from kpfm_bem.methods.full_bem import CAP_KEYS, _init_pixel_worker, _init_worker, solve_pixel_point
from kpfm_bem.config.options import SOLVER_VERSION, _physics, _requested_modes, config_dict, input_file_hashes, run_signature, sample_radius_nm, solution_method
from kpfm_bem.methods import get_method
from kpfm_bem.runtime import _SPAWN, fit_workers_to_cores, init_worker, sigterm_as_exit, stop_pool, worker_thread_env
from kpfm_bem.run.state import _WORKER
from kpfm_bem.sample.surfaces import get_surface
from kpfm_bem.sample.topography import build_topography_context, topography_raster_nm


def _nan_point(idx, px, py, t0, signature, err):
    out = {"idx": int(idx), "x_nm": float(px), "y_nm": float(py), "h_nm": np.nan, "valid": False, "method": "",
           "runtime_s": float(time.perf_counter()-t0), "signature": signature, "cached": False, "error": repr(err)}
    for m in ("AM", "FM"):
        out[f"VB_{m}_V"] = np.nan; out[f"Vrough_{m}_V"] = np.nan
    for base, unit in CAP_KEYS:
        out[f"{base}_B_{unit}"] = np.nan; out[f"{base}_rough_{unit}"] = np.nan
    return out


KERNEL_KEYS = tuple(f"{m}_{k}" for m in ("AM", "FM") for k in ("KB", "Krough"))


def kernel_checkpoint(checkpoint):
    """The file of the saved kernels of a point (or gap) during a run, next to its checkpoint:
    checkpoints/kernel_point_000012.npz for checkpoints/point_000012.npz."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name("kernel_"+checkpoint.name)


def _save_point(checkpoint, out, arrays):
    """The checkpoint of a point (scalars only) and, if requested, its kernels in a separate file;
    the kernels first, so that a checkpoint asking for kernels always has them."""
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if arrays:
        keep = ("idx", "x_nm", "y_nm", "gap_nm", "signature")
        np.savez_compressed(kernel_checkpoint(checkpoint), **{k: out[k] for k in keep if k in out}, **arrays)
    np.savez_compressed(checkpoint, **out)


def _load_checkpoint(checkpoint, signature, save_kernel, modes, same):
    z = np.load(checkpoint, allow_pickle=False)
    if str(z["signature"].item()) != signature or not same(z):
        return None
    if save_kernel:
        kfile = kernel_checkpoint(checkpoint)
        if not kfile.exists():
            return None
        k = np.load(kfile, allow_pickle=False)
        if (str(k["signature"].item()) != signature or not same(k)
                or not all(f"{m}_{n}" in k.files for m in modes for n in ("KB", "Krough"))):
            return None
    out = {k: z[k].item() if np.ndim(z[k]) == 0 else z[k] for k in z.files if k not in KERNEL_KEYS}
    out["cached"] = True
    return out


def _solve_point(task):
    idx, px, py, checkpoint, save_kernel, signature = task
    cfg = _WORKER["cfg"]
    checkpoint = Path(checkpoint)
    if bool(cfg["resume"]) and checkpoint.exists():
        try:
            same = lambda z: ("x_nm" in z.files and abs(float(z["x_nm"])-float(px)) < 1e-12
                              and abs(float(z["y_nm"])-float(py)) < 1e-12)
            out = _load_checkpoint(checkpoint, signature, save_kernel, _requested_modes(cfg), same)
            if out is not None:
                return out
        except Exception:
            pass
    t0 = time.perf_counter()
    try:
        out, arrays = solve_pixel_point(px, py, _WORKER["physics"], cfg, save_kernel)
    except Exception as e:
        if str(cfg["invalid_point_policy"]).lower() != "nan":
            raise
        out, arrays = _nan_point(idx, px, py, t0, signature, e), {}
    out = {"idx": int(idx), **{k: v for k, v in out.items() if k != "idx"},
           "runtime_s": float(time.perf_counter()-t0), "signature": signature, "cached": False}
    _save_point(checkpoint, out, arrays)
    return out


def _run_tasks(tasks, cfg, solver, init, initargs, label):
    cfg = fit_workers_to_cores(cfg, warn=False)       # every entry point warns once already
    n = len(tasks); results = []; done = 0; t0 = time.perf_counter()
    nworkers = max(1, int(cfg["n_workers"]))

    def report(r):
        if done % max(1, int(cfg["progress_every"])) == 0 or done == n:
            eta = (time.perf_counter()-t0)/done*(n-done)
            print(f"[{done:4d}/{n}] {label} {int(r['idx']):4d}  runtime={float(r['runtime_s']):.2f}s  "
                  f"ETA~{eta/60:.1f} min", flush=True)
    if nworkers == 1:
        # no process creation: safe after the flat cache was built in this process
        init(*initargs)
        for task in tasks:
            r = solver(task); results.append(r); done += 1; report(r)
    else:
        # the workers start at the first submit: inside worker_thread_env, so that they inherit it
        with worker_thread_env(cfg):
            ex = ProcessPoolExecutor(mp_context=_SPAWN, max_workers=nworkers, initializer=init_worker,
                                     initargs=(init, initargs))
            try:
                futs = {ex.submit(solver, t): t[0] for t in tasks}
            except BaseException:
                stop_pool(ex)
                raise
        try:
            for fut in as_completed(futs):
                r = fut.result(); results.append(r); done += 1; report(r)
        except BaseException as e:
            # interruption (Ctrl+C, SIGTERM) or a failed point: stop the workers now (leaving the
            # with-block of an executor waits for every pending point)
            stop_pool(ex)
            if not isinstance(e, Exception):
                print(f"\ninterrupted: {done} of {n} {label}s computed and saved; RESUME = True continues the run",
                      flush=True)
            raise
        ex.shutdown(wait=True)
    results.sort(key=lambda r: int(r["idx"]))
    return results, time.perf_counter()-t0


def _print_run_header(cfg, n, est_s):
    print(f"Tip geometry: {cfg['tip_geometry']}")
    print(f"Sample mesh: pixel quadtree on the bicubic spline, block size <= kappa*sqrt(l^2+r^2), "
          f"l = sqrt(2 R d_min), kappa {cfg['pixel_kappa']:g}; rough surface -> mean surface h = 0 beyond "
          f"{cfg['bem_rough_inner_nm']:g}-{cfg['bem_rough_outer_nm']:g} nm")
    print(f"KPFM mode: {cfg.get('kpfm_mode', 'BOTH')}")
    print(f"Workers x Numba threads x BLAS threads: {cfg['n_workers']} x {cfg['numba_threads_per_worker']} x "
          f"{cfg.get('blas_threads_per_worker', 1)}")
    print(f"Rough time estimate: {est_s/60:.1f} min ({est_s/3600:.2f} h)")


def _second_order_window(results):
    """Second-order window of a run for the run summary (None: other methods); warns at the end of the
    calculation, where it is seen, if the window stopped before reaching the tolerance."""
    r = next((r for r in results if "second_order_window_status" in r), None)
    if r is None:
        return None
    w = {"half_nm": r["second_order_half_nm"], "status": r["second_order_window_status"],
         "estimated_error": r["second_order_window_error"], "tolerance": r["second_order_window_tolerance"]}
    if w["status"] not in ("within_tolerance", "fixed"):
        err = "no estimate" if w["estimated_error"] is None else f"estimated error {100*w['estimated_error']:.3g}% of the effect"
        print(f"WARNING: second-order window +-{w['half_nm']:.0f} nm stopped by {w['status']} before reaching the "
              f"tolerance ({err}, tolerance {100*w['tolerance']:.3g}%)", flush=True)
    return w


def run_full_bem_points(points, cfg, output_dir, save_kernel_indices=()):
    """V_B and V_rough (and C, C', C'') at every lateral tip position."""
    with sigterm_as_exit():
        return _run_full_bem_points(points, cfg, output_dir, save_kernel_indices)


def _run_full_bem_points(points, cfg, output_dir, save_kernel_indices=()):
    cfg = fit_workers_to_cores(cfg)
    if get_method(solution_method(cfg)).order != 0:              # zero order: no local flat references
        cfg = _prepare_flat_cache(resolve_flat_cache_offsets(cfg, points))
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    ck = out/"checkpoints"; ck.mkdir(exist_ok=True)
    signature = run_signature(cfg)
    save_set = {int(v) for v in save_kernel_indices}
    method = get_method(solution_method(cfg))
    if save_set and not method.kernels:
        raise ValueError(f"SOLUTION_METHOD = {method.name!r} does not provide kernels (SAVE_KERNEL_INDICES)")
    if method.whole_scan:
        topo = build_topography_context(cfg)
        P = _init_pixel_worker(cfg, topo)
        nb_threads = max(1, int(cfg.get("numba_threads_per_worker", 1)))*max(1, int(cfg.get("n_workers", 1)))
        from kpfm_bem.bem.solver import prepare_bem_fast
        prepare_bem_fast(numba_threads=nb_threads)          # compiled kernels, no adaptive near quadrature
        # the whole scan runs in this process: its BLAS threads too are limited to N_WORKERS x threads
        # per worker, like Numba (above) and scipy.fft (in the methods); on a PC the extra BLAS threads
        # gave no speed (8 cores: 52.5 s with 8, 52.0 s with 4) and kept other programs waiting
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=nb_threads):
            results, wall = method.function()(points, cfg, _physics(cfg), P["spline"], P["pixel_nm"], P["origin_m"],
                                              charge_context(cfg))
        for r in results:
            r["signature"] = signature
        _apply_outside(results, cfg, points)
        meta = {"wall_time_s": float(wall), "signature": signature}
        window = _second_order_window(results)
        if window is not None:
            meta["second_order_window"] = window
        return results, meta
    # points without the topography they need (a list of points given directly; the image and
    # the profile were already reduced with INVALID_POINT_POLICY = "valid"): NaN
    from kpfm_bem.run.preflight import points_with_topography
    ok, need = points_with_topography(cfg, points)
    if not ok.all():
        print(f"WARNING: {int((~ok).sum())} of {len(ok)} scan points lack {need}: recorded as NaN", flush=True)
    tasks = [(i, float(px), float(py), str(ck/f"point_{i:06d}.npz"), i in save_set, signature)
             for i, (px, py) in enumerate(points) if ok[i]]
    tables = _far_tables(cfg)
    if tables is not None:
        cfg = dict(cfg, _far_tables=tables)              # to the workers (after the signature)
    print(f"Full BEM points: {len(tasks)}")
    _print_run_header(cfg, len(tasks), len(tasks)*float(cfg["estimated_effective_seconds_per_point"]))
    results, wall = _run_tasks(tasks, cfg, _solve_point, _init_worker, (cfg,), "point") if tasks else ([], 0.0)
    results += [_nan_point(i, px, py, time.perf_counter(), signature, ValueError(f"lacks {need}"))
                for i, (px, py) in enumerate(points) if not ok[i]]
    results.sort(key=lambda r: int(r["idx"]))
    _apply_outside(results, cfg, points)
    return results, {"wall_time_s": float(wall), "signature": signature}


def _far_tables(cfg):
    """Radial table of the flat kernel for the raster charge beyond the kernel grid (src/kpfm_bem/sample/far.py);
    None when the charge is not a raster or the method does not use the grid."""
    from kpfm_bem.sample.charge import get_charge_type
    from kpfm_bem.sample.far import FarTables
    method = get_method(solution_method(cfg))
    if not (method.kernel_grid_charge and get_charge_type(cfg["charge_type"]).RASTER):
        return None
    return FarTables(_physics(cfg))


def _apply_outside(results, cfg, points):
    """Charge rasters, any OUTSIDE_RASTER: for the methods on the kernel grid of the full BEM, the
    raster charge beyond that grid, added to V_B and V_rough with the flat kernel (and the lift
    inside the sample domain, src/kpfm_bem/sample/far.py and outside.py).  OUTSIDE_RASTER =
    "model" also gives the uncertainties of the unknown charge and topography outside the
    rasters; the tip itself must be over the raster."""
    from kpfm_bem.sample.charge import get_charge_type
    model = str(cfg.get("outside_raster", "unknown")).lower() == "model"
    ch = charge_context(cfg)
    if not model and not get_charge_type(ch["kind"]).RASTER:
        return                                       # an analytic charge is defined everywhere
    from kpfm_bem.sample import outside as oso
    from kpfm_bem.methods import first_order as fo
    topo = build_topography_context(cfg); P = _init_pixel_worker(cfg, topo)
    physics = _physics(cfg)
    x0, x1, y0, y1 = P["raster_extent_nm"]
    pts = np.asarray(points, float).reshape(-1, 2)
    over = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    if get_method(solution_method(cfg)).order == 0:
        over[:] = True                               # the zero order does not use the topography
    ok = np.array([bool(r.get("valid", True)) for r in results]) & over
    if not over.all():
        print(f"WARNING: {int((~over).sum())} scan points are outside the topography raster: recorded as NaN",
              flush=True)
        for i in np.where(~over)[0]:
            r = results[i]; r["valid"] = False
            for k, v in list(r.items()):
                if isinstance(v, float) and k not in ("x_nm", "y_nm", "runtime_s"):
                    r[k] = np.nan
    vi = np.where(ok)[0]
    if not len(vi):
        return
    modes = [m for m in ("AM", "FM") if f"VB_{m}_V" in results[vi[0]] and np.isfinite(results[vi[0]][f"VB_{m}_V"])]
    hp = np.array([results[i]["h_nm"] for i in vi])
    V0 = {m: np.array([results[i][f"VB_{m}_V"]-cfg["v_cpd_v"] for i in vi]) for m in modes}
    raster = None; TF = None
    if model and topo["kind"] == "raster":
        raster = topography_raster_nm(topo, extend=False)
        rout = float(cfg["bem_rough_outer_nm"])
        P2 = pts[vi]
        if np.any((P2[:, 0]-rout < x0) | (P2[:, 0]+rout > x1) | (P2[:, 1]-rout < y0) | (P2[:, 1]+rout > y1)):
            from kpfm_bem.bem.solver import prepare_bem_fast
            prepare_bem_fast(numba_threads=max(1, int(cfg.get("n_workers", 1)))*max(1, int(cfg.get("numba_threads_per_worker", 1))))
            TF = fo.TipFrame(cfg, physics, P["pixel_nm"], P["origin_m"])
    grid = get_method(solution_method(cfg)).kernel_grid_charge
    tables = (cfg.get("_far_tables") or _far_tables(cfg)) if grid else None
    far = None
    if grid and all(f"far_lift_{m}_V" in results[i] for i in vi for m in modes):
        far = {m: np.array([results[i][f"far_lift_{m}_V"] for i in vi]) for m in modes}
    T = oso.outside_terms(pts[vi], hp, cfg, physics, ch, P["raster_extent_nm"], topo_raster=raster, tip_frame=TF,
                          V0={m: V0.get(m, np.zeros(len(vi))) for m in ("AM", "FM")},
                          full_bem=grid, uncertainties=model, tables=tables, far=far)
    for j, i in enumerate(vi):
        r = results[i]
        for m in modes:
            r[f"VB_{m}_V"] += float(T[f"dVB_{m}"][j]); r[f"Vrough_{m}_V"] += float(T[f"dVrough_{m}"][j])
            r[f"dVB_outside_{m}_V"] = float(T[f"dVB_{m}"][j]); r[f"dVrough_outside_{m}_V"] = float(T[f"dVrough_{m}"][j])
            if model:
                r[f"uV_charge_{m}_V"] = float(T[f"uq_{m}"][j]); r[f"uV_topo_{m}_V"] = float(T[f"uh_{m}"][j])
                r[f"uV_charge_effect_{m}_V"] = float(T[f"uqe_{m}"][j])


def _init_spectroscopy_worker(cfg, px_nm, py_nm):
    _init_worker(cfg)
    _WORKER.update({"px_nm": float(px_nm), "py_nm": float(py_nm)})


def _solve_spectroscopy_gap(task):
    """V_B and V_rough at one gap; flat references solved exactly (axisymmetric) at that gap."""
    idx, gap_nm, checkpoint, save_kernel, signature = task
    cfg = _WORKER["cfg"]; checkpoint = Path(checkpoint)
    px = _WORKER["px_nm"]; py = _WORKER["py_nm"]
    if bool(cfg["resume"]) and checkpoint.exists():
        try:
            same = lambda z: ("gap_nm" in z.files and abs(float(z["gap_nm"])-float(gap_nm)) < 1e-12
                              and abs(float(z["x_nm"])-px) < 1e-12 and abs(float(z["y_nm"])-py) < 1e-12)
            out = _load_checkpoint(checkpoint, signature, save_kernel, _requested_modes(cfg), same)
            if out is not None:
                return out
        except Exception:
            pass
    t0 = time.perf_counter()
    physics = dict(_WORKER["physics"], gap_nm=float(gap_nm))
    cache = _WORKER["cache"]; _WORKER["cache"] = None          # the cache holds the nominal gap only
    try:
        out, arrays = solve_pixel_point(px, py, physics, cfg, save_kernel)
    finally:
        _WORKER["cache"] = cache
    out = {"idx": int(idx), "gap_nm": float(gap_nm), **out, "runtime_s": float(time.perf_counter()-t0),
           "signature": signature, "cached": False}
    _save_point(checkpoint, out, arrays)
    return out


def run_full_bem_vertical_spectroscopy(gaps_nm, px_nm, py_nm, cfg, output_dir, save_kernel_indices=()):
    """V_B and V_rough (and C, C', C'') versus the gap at one lateral position.

    At every gap the pixel quadtree pair is solved and both flat references
    (nominal plane and local plane) come from an exact axisymmetric solve."""
    if not get_method(solution_method(cfg)).spectroscopy:
        raise NotImplementedError("vertical spectroscopy is only available with SOLUTION_METHOD = 'full_bem'")
    cfg = fit_workers_to_cores(cfg)
    gaps = np.asarray(gaps_nm, float).ravel()
    if gaps.size < 1 or not np.all(np.isfinite(gaps)) or np.any(gaps <= 0):
        raise ValueError("gaps_nm must contain positive finite values")
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    ck = out/"checkpoints"; ck.mkdir(exist_ok=True)
    # every gap has its own tip mesh and quadtree: no flat caches, all flat solves exact
    cfg = dict(resolve_flat_cache_offsets(cfg, np.array([[float(px_nm), float(py_nm)]])),
               use_flat_cache=False, flat_cache_path=None, pixel_flat_quadtree_cache=False,
               spectroscopy_x_nm=float(px_nm), spectroscopy_y_nm=float(py_nm),
               spectroscopy_gaps_nm=[float(v) for v in gaps])
    signature = run_signature(cfg)
    save_set = {int(v) for v in save_kernel_indices}
    tasks = [(i, float(g), str(ck/f"gap_{i:06d}.npz"), i in save_set, signature) for i, g in enumerate(gaps)]
    print(f"Full BEM vertical spectroscopy points: {len(tasks)}")
    print(f"Fixed position: x={float(px_nm):g} nm, y={float(py_nm):g} nm; gaps {gaps[0]:g} -> {gaps[-1]:g} nm")
    est = len(tasks)*float(cfg.get("spectroscopy_estimated_seconds_per_point", 3.0))
    _print_run_header(cfg, len(tasks), est)
    results, wall = _run_tasks(tasks, cfg, _solve_spectroscopy_gap, _init_spectroscopy_worker,
                               (cfg, float(px_nm), float(py_nm)), "gap")
    return results, {"wall_time_s": float(wall), "signature": signature}


def finish_run(output_dir, cfg, results, save_kernel_indices=()):
    """End of a finished run, after its results were written: the kernels of SAVE_KERNEL_INDICES
    gathered in one file, kernels.npz, then the checkpoints deleted.  An interrupted run never
    gets here, so its checkpoints stay for RESUME.  Returns the path of kernels.npz, or None."""
    out = Path(output_dir); ck = out/"checkpoints"
    path = None
    want = {int(v) for v in save_kernel_indices}
    if want and ck.is_dir():
        files = []
        for r in results:
            i = int(r["idx"])
            if i not in want:
                continue
            stem = f"gap_{i:06d}" if "gap_nm" in r else f"point_{i:06d}"
            f = ck/f"kernel_{stem}.npz"
            if f.exists() and str(np.load(f, allow_pickle=False)["signature"].item()) == str(r["signature"]):
                files.append(f)
            else:
                print(f"WARNING: no kernels for index {i} (an invalid point)", flush=True)
        if files:
            path = _gather_kernels(files, cfg, out/"kernels.npz")
    remove_checkpoints(out)
    return path


def _gather_kernels(files, cfg, path):
    """kernels.npz: arrays (n, KERNEL_N, KERNEL_N) indexed like idx, on the grid xk_nm, yk_nm
    measured from the tip position (x_nm, y_nm) of each point."""
    from kpfm_bem.config.options import _kernel_grid_from_cfg
    first = np.load(files[0], allow_pickle=False)
    xk, yk = _kernel_grid_from_cfg(cfg)
    data = {"xk_nm": xk, "yk_nm": yk}
    for key in ("idx", "x_nm", "y_nm", "gap_nm"):
        if key in first.files:
            data[key] = np.array([np.load(f, allow_pickle=False)[key].item() for f in files])
    for key in KERNEL_KEYS:                        # in memory: 4 x n x KERNEL_N^2 float32
        if key in first.files:
            data[key] = np.stack([np.load(f, allow_pickle=False)[key] for f in files])
    data["signature"] = first["signature"]
    np.savez_compressed(path, **data)
    with np.load(path, allow_pickle=False) as z:  # written whole before the checkpoints go
        assert all(z[k].shape == np.shape(v) for k, v in data.items())
    return path


def remove_checkpoints(output_dir):
    """Delete the checkpoints of a run (point_*, gap_* and kernel_* files) and the folder if empty."""
    ck = Path(output_dir)/"checkpoints"
    if not ck.is_dir():
        return
    for pattern in ("point_*.npz", "gap_*.npz", "kernel_*.npz"):
        for f in ck.glob(pattern):
            f.unlink()
    if not any(ck.iterdir()):
        ck.rmdir()


def run_summary(C, meta, **extra):
    """run_summary.json content: physics, mesh, inputs and run metadata."""
    return {**meta, **extra, "solver_version": SOLVER_VERSION,
            "input_file_sha256": input_file_hashes(config_dict(C)),
            "kpfm_mode": getattr(C, "KPFM_MODE", "BOTH"),
            "runtime_profile": getattr(C, "RUNTIME_PROFILE_NAME", "manual"),
            "outputs": "VB = flat film of uniform thickness (h = 0, tip at the gap); "
                       "Vrough = rough sample at constant gap (tip at h(r_s) + gap)",
            "physics": {"thickness_nm": C.THICKNESS_NM, "epsilon_r": C.EPSILON_R,
                        "tip_radius_nm": C.TIP_RADIUS_NM, "gap_nm": C.GAP_NM, "tip_geometry": C.TIP_GEOMETRY,
                        "cone_half_angle_deg": C.CONE_HALF_ANGLE_DEG, "cone_length_nm": C.CONE_LENGTH_NM},
            "bem": {"sample_radius_nm": sample_radius_nm(config_dict(C)), "rough_inner_nm": C.BEM_ROUGH_INNER_NM,
                    "rough_outer_nm": C.BEM_ROUGH_OUTER_NM, "pixel_kappa": C.PIXEL_KAPPA,
                    "pixel_max_block_nm": C.PIXEL_MAX_BLOCK_NM, "workers": C.N_WORKERS,
                    "numba_threads_per_worker": C.NUMBA_THREADS_PER_WORKER,
                    "blas_threads_per_worker": getattr(C, "BLAS_THREADS_PER_WORKER", 1)},
            "topography": {"source": C.TOPOGRAPHY_SOURCE, "surface_type": C.SURFACE_TYPE,
                           "file": str(C.TOPOGRAPHY_FILE) if C.TOPOGRAPHY_FILE is not None else None,
                           "amplitude_nm": C.SURFACE_AMPLITUDE_NM, "wavelength_nm": C.SURFACE_WAVELENGTH_NM,
                           "mean_surface": ("mean of the raster (removed)" if C.TOPOGRAPHY_SOURCE == "file"
                                             or not get_surface(C.SURFACE_TYPE).ANALYTIC else "h = 0 of the analytic surface")},
            "charge": {"type": C.CHARGE_TYPE, "x_nm": C.CHARGE_X_NM, "y_nm": C.CHARGE_Y_NM,
                       "sigma0_C_m2": C.SIGMA0_C_M2, "point_q_e": C.POINT_Q_E,
                       "radius_nm": C.CHARGE_RADIUS_NM, "scale_nm": C.CHARGE_SCALE_NM,
                       "file": str(C.CHARGE_FILE) if C.CHARGE_FILE is not None else None}}


OUTPUT_SCALARS = ("h_nm", "VB_AM_V", "Vrough_AM_V", "VB_FM_V", "Vrough_FM_V",
                  "C_B_F", "C_rough_F", "Cprime_B_F_per_m", "Cprime_rough_F_per_m",
                  "Csecond_B_F_per_m2", "Csecond_rough_F_per_m2", "runtime_s", "mesh_faces",
                  # perturbative methods: exact flat part at h_p, first and second order in h - h_p
                  "dVA_AM_V", "dV1_AM_V", "dV2_AM_V", "dVA_FM_V", "dV1_FM_V", "dV2_FM_V",
                  "dCA_F", "dC1_F", "dC2_F", "dCprimeA_F_per_m", "dCprime1_F_per_m", "dCprime2_F_per_m",
                  "dCsecondA_F_per_m2", "dCsecond1_F_per_m2", "dCsecond2_F_per_m2",
                  # OUTSIDE_RASTER = "model": outside-charge correction (included) and uncertainties
                  "dVB_outside_AM_V", "dVrough_outside_AM_V", "uV_charge_AM_V", "uV_topo_AM_V",
                  "dVB_outside_FM_V", "dVrough_outside_FM_V", "uV_charge_FM_V", "uV_topo_FM_V",
                  "uV_charge_effect_AM_V", "uV_charge_effect_FM_V",
                  # second order with 5 or 7 heights: (these stencils) - (the next smaller: inner 3 or 5 heights)
                  "dV2_AM_stencil_check_V", "dV2_FM_stencil_check_V", "dCprime2_stencil_check_F_per_m",
                  "dCsecond2_stencil_check_F_per_m2")
