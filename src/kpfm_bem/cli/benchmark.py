# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""kpfm-bem benchmark: full-BEM throughput for the worker counts BENCHMARK_WORKER_COUNTS (median of
BENCHMARK_REPEATS runs on a BENCHMARK_GRID_NX x BENCHMARK_GRID_NY grid); the physics is unchanged."""
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from kpfm_bem.run.preflight import preflight_full_bem_points
from kpfm_bem.run.tasks import remove_checkpoints, run_full_bem_points


def _points(cfg):
    x = np.linspace(-90.0, 90.0, int(cfg["benchmark_grid_nx"]))
    y = np.linspace(-60.0, 60.0, int(cfg["benchmark_grid_ny"]))
    return np.asarray([(xx, yy) for yy in y for xx in x], float)


def _clean(path):
    p = Path(path)
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _order(rep, counts):
    counts = list(counts)
    if rep % 3 == 0:
        return counts
    if rep % 3 == 1:
        return list(reversed(counts))
    if len(counts) <= 2:
        return counts[1:]+counts[:1]
    out = []; lo = 0; hi = len(counts)-1; toggle = True       # deterministic interleaving of low/high counts
    while lo <= hi:
        if toggle:
            out.append(counts[lo]); lo += 1
        else:
            out.append(counts[hi]); hi -= 1
        toggle = not toggle
    return out


def _run(cfg0, points, outdir, workers):
    cfg = dict(cfg0, n_workers=int(workers), solution_method="full_bem", resume=False, save_png=False,
               show_plots=False, progress_every=999999)
    t0 = time.perf_counter()
    results, meta = run_full_bem_points(points, cfg, outdir)
    ext = time.perf_counter()-t0
    remove_checkpoints(outdir)
    rt = np.asarray([float(r["runtime_s"]) for r in results], float)
    wall = float(meta["wall_time_s"])
    return {"workers": int(workers), "numba_threads_per_worker": int(cfg["numba_threads_per_worker"]),
            "blas_threads_per_worker": int(cfg["blas_threads_per_worker"]), "n_points": int(len(points)),
            "wall_time_s": wall, "external_wall_time_s": float(ext), "throughput_points_s": float(len(points)/wall),
            "mean_point_runtime_s": float(np.mean(rt)), "median_point_runtime_s": float(np.median(rt)),
            "p90_point_runtime_s": float(np.percentile(rt, 90)),
            "orchestration_plus_imbalance_s": float(wall-np.sum(rt)/max(1, int(workers)))}


def run(C):
    cfg = C.settings()
    counts = tuple(int(v) for v in cfg["benchmark_worker_counts"])
    if not counts or min(counts) < 1 or len(set(counts)) != len(counts):
        raise ValueError("BENCHMARK_WORKER_COUNTS must contain unique positive integers")
    points = _points(cfg)
    root = Path(cfg["output_dir"])/"benchmark_runtime"
    root.mkdir(parents=True, exist_ok=True)
    preflight_full_bem_points(points, dict(cfg, n_workers=counts[0]), label="runtime benchmark", output_dir=root)
    print("="*92)
    print("kpfm-bem -- runtime worker sweep (full BEM)")
    print("="*92)
    print("KPFM mode:", cfg["kpfm_mode"])
    print("Worker counts:", counts)
    print("Numba threads/worker:", cfg["numba_threads_per_worker"], " BLAS threads/worker:", cfg["blas_threads_per_worker"])
    print("Points:", len(points), " Repeats:", cfg["benchmark_repeats"])
    rows = []
    for rep in range(int(cfg["benchmark_repeats"])):
        order = _order(rep, counts)
        print("\nREPEAT", rep+1, "order:", " -> ".join(map(str, order)))
        for w in order:
            out = _clean(root/f"repeat_{rep+1}_w{w}")
            gc.collect()
            row = _run(cfg, points, out, w); row["repeat"] = rep+1; rows.append(row)
            print(f"  {w} worker(s): wall={row['wall_time_s']:.3f}s  throughput={row['throughput_points_s']:.3f} "
                  f"points/s  mean point={row['mean_point_runtime_s']:.3f}s")
    runs = pd.DataFrame(rows)
    runs.to_csv(root/"runtime_runs.csv", index=False)
    summary = []
    for w, g in runs.groupby("workers", sort=True):
        summary.append({"workers": int(w), "repeats": len(g), "n_points": int(g["n_points"].iloc[0]),
                        "median_wall_s": float(g["wall_time_s"].median()),
                        "median_throughput_points_s": float(g["throughput_points_s"].median()),
                        "median_mean_point_runtime_s": float(g["mean_point_runtime_s"].median()),
                        "median_orchestration_plus_imbalance_s": float(g["orchestration_plus_imbalance_s"].median())})
    s = pd.DataFrame(summary).sort_values("workers").reset_index(drop=True)
    base = s.iloc[0]
    s["throughput_speedup_vs_lowest_worker_count"] = s["median_throughput_points_s"]/float(base["median_throughput_points_s"])
    s["per_point_contention_vs_lowest_worker_count"] = s["median_mean_point_runtime_s"]/float(base["median_mean_point_runtime_s"])
    rank = s.sort_values("median_throughput_points_s", ascending=False).reset_index(drop=True)
    rank.insert(0, "rank", np.arange(1, len(rank)+1))
    s.to_csv(root/"runtime_summary.csv", index=False)
    rank.to_csv(root/"runtime_ranking.csv", index=False)
    print("\nSUMMARY")
    print(s.to_string(index=False, float_format="{:.3f}".format))
    best = rank.iloc[0]
    print("\nBEST MEASURED LAYOUT")
    print(f"  N_WORKERS = {int(best['workers'])} (NUMBA_THREADS_PER_WORKER = {cfg['numba_threads_per_worker']}, "
          f"BLAS_THREADS_PER_WORKER = {cfg['blas_threads_per_worker']})")
    print(f"  median throughput = {best['median_throughput_points_s']:.3f} points/s")
    payload = {"kpfm_mode": cfg["kpfm_mode"], "worker_counts": list(counts),
               "numba_threads_per_worker": int(cfg["numba_threads_per_worker"]),
               "blas_threads_per_worker": int(cfg["blas_threads_per_worker"]),
               "best": best.to_dict(), "summary": s.to_dict(orient="records")}
    (root/"runtime_summary.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("Saved:", root)
