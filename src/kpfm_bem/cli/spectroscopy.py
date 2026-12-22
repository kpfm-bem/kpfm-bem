# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""kpfm-bem spectroscopy: V_B and V_rough (and C, C', C'') versus the gap at one position (full BEM)."""
import json

import numpy as np
import pandas as pd

from kpfm_bem.cli.scan import output_folder, requested_plot_modes, save_figure, spectroscopy_gaps
from kpfm_bem.run.preflight import preflight_spectroscopy
from kpfm_bem.run.tasks import finish_run, run_full_bem_vertical_spectroscopy, run_summary


def _curve(cfg, out, x, ys, labels, ylabel, title, filename):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for y, label in zip(ys, labels):
        ax.plot(x, y, label=label)
    ax.set_xlabel("tip-surface gap under the tip (nm)"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(True, alpha=.3)
    if len(labels) > 1:
        ax.legend()
    save_figure(fig, cfg, out, filename)


def run(C):
    cfg = C.settings()
    gaps = spectroscopy_gaps(cfg)
    px = float(cfg["spectroscopy_x_nm"]); py = float(cfg["spectroscopy_y_nm"])
    out = output_folder(cfg, cfg["spectroscopy_run_name"])
    preflight_spectroscopy(gaps, px, py, cfg, output_dir=out)
    save_idx = cfg["spectroscopy_save_kernel_indices"] if cfg["save_point_kernels"] else ()
    results, meta = run_full_bem_vertical_spectroscopy(gaps, px, py, cfg, out, save_kernel_indices=save_idx)
    df = pd.DataFrame(results)
    if cfg["save_csv"]:
        df.to_csv(out/"spectroscopy.csv", index=False)
    np.savez_compressed(out/"spectroscopy.npz", **{col: df[col].to_numpy() for col in df.columns if df[col].dtype != object})
    summary = run_summary(C, meta, n_points=len(df), fixed_position_nm=[px, py],
                          gap_start_nm=float(gaps[0]), gap_end_nm=float(gaps[-1]),
                          gap_min_nm=float(np.min(gaps)), gap_max_nm=float(np.max(gaps)),
                          gap_spacing=str(cfg["spectroscopy_spacing"]),
                          local_h_nm=float(df["h_nm"].iloc[0]) if len(df) else None)
    (out/"run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out/"config_used.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    if cfg["save_png"] or cfg["show_plots"]:
        x = df["gap_nm"].to_numpy(float)
        modes = requested_plot_modes(cfg)
        for mode in modes:
            _curve(cfg, out, x, [1e3*df[f"VB_{mode}_V"], 1e3*df[f"Vrough_{mode}_V"]], ["V_B (flat sample)", "V_rough"],
                   "V_KPFM (mV)", f"Full BEM {mode} vertical spectroscopy", f"spectroscopy_{mode}.png")
            _curve(cfg, out, x, [1e3*(df[f"Vrough_{mode}_V"]-df[f"VB_{mode}_V"])], ["V_rough - V_B"],
                   "V_rough - V_B (mV)", f"Effect of the roughness, {mode}", f"spectroscopy_roughness_{mode}.png")
        caps = [("C", "F", 1e18, "C (aF)"), ("Cprime", "F_per_m", 1e9, "dC/dz_t (aF/nm)")]
        if "FM" in modes:
            caps.append(("Csecond", "F_per_m2", 1.0, "d²C/dz_t² (aF/nm²)"))
        for base, unit, scale, ylabel in caps:
            _curve(cfg, out, x, [scale*df[f"{base}_B_{unit}"], scale*df[f"{base}_rough_{unit}"]], ["flat sample", "rough"],
                   ylabel, f"Vertical spectroscopy: {base}", f"spectroscopy_{base}.png")
    kernels = finish_run(out, cfg, results, save_idx)
    print("Full BEM vertical spectroscopy finished")
    print("Results:", out)
    if kernels:
        print("Kernels:", kernels)
    print(f"Wall time: {meta['wall_time_s']:.1f} s")
