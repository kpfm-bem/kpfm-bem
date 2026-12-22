# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""kpfm-bem profile: V_B and V_rough (and C, C', C'') along a line or a path."""
import json

import numpy as np
import pandas as pd

from kpfm_bem.cli.scan import METHOD_LABEL, output_folder, profile_points, requested_plot_modes, save_figure
from kpfm_bem.methods import get_method
from kpfm_bem.run.preflight import preflight_full_bem_points
from kpfm_bem.run.tasks import finish_run, run_full_bem_points, run_summary


def run(C):
    cfg = C.settings()
    pts, s, p0, p1 = profile_points(cfg)
    out = output_folder(cfg, cfg["profile_run_name"])
    preflight_full_bem_points(pts, cfg, label="profile", output_dir=out)
    save_idx = cfg["save_kernel_indices"] if cfg["save_point_kernels"] else ()
    results, meta = run_full_bem_points(pts, cfg, out, save_kernel_indices=save_idx)
    df = pd.DataFrame(results)
    df.insert(1, "s_nm", s)
    if cfg["save_csv"]:
        df.to_csv(out/"profile.csv", index=False)
    np.savez_compressed(out/"profile.npz", **{c: df[c].to_numpy() for c in df.columns if df[c].dtype != object})
    (out/"run_summary.json").write_text(json.dumps(run_summary(
        C, meta, n_points=len(df), profile_start_nm=p0.tolist(), profile_end_nm=p1.tolist(),
        computed_from_nm=pts[0].tolist(), computed_to_nm=pts[-1].tolist()), indent=2), encoding="utf-8")
    (out/"config_used.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    label = METHOD_LABEL.get(cfg["solution_method"], cfg["solution_method"])
    flat_only = get_method(cfg["solution_method"]).order == 0     # V_B only
    if cfg["save_png"] or cfg["show_plots"]:
        import matplotlib.pyplot as plt
        modes = requested_plot_modes(cfg)
        for mode in modes:
            if flat_only:
                fig, ax = plt.subplots(figsize=(7.4, 4.8))
                ax.plot(s, 1e3*df[f"VB_{mode}_V"])
                ax.set_xlabel("distance along profile (nm)"); ax.set_ylabel("V_KPFM (mV)")
                ax.set_title(f"{label} {mode} profile — {cfg['tip_geometry']}"); ax.grid(True, alpha=.3)
                save_figure(fig, cfg, out, f"profile_VB_{mode}.png")
                continue
            fig, ax = plt.subplots(figsize=(7.4, 4.8))
            ax.plot(s, 1e3*df[f"VB_{mode}_V"], label="V_B (flat sample)")
            ax.plot(s, 1e3*df[f"Vrough_{mode}_V"], label="V_rough")
            ax.set_xlabel("distance along profile (nm)"); ax.set_ylabel("V_KPFM (mV)")
            ax.set_title(f"{label} {mode} profile — {cfg['tip_geometry']}")
            ax.legend(); ax.grid(True, alpha=.3)
            save_figure(fig, cfg, out, f"profile_{mode}.png")
            fig, ax = plt.subplots(figsize=(7.4, 4.8))
            ax.plot(s, 1e3*(df[f"Vrough_{mode}_V"]-df[f"VB_{mode}_V"]))
            ax.set_xlabel("distance along profile (nm)"); ax.set_ylabel("V_rough - V_B (mV)")
            ax.set_title(f"Effect of the roughness, {mode}"); ax.grid(True, alpha=.3)
            save_figure(fig, cfg, out, f"profile_roughness_{mode}.png")
        caps = [("C", "F", 1e18, "C (aF)"), ("Cprime", "F_per_m", 1e9, "dC/dz_t (aF/nm)")]
        if "FM" in modes:
            caps.append(("Csecond", "F_per_m2", 1.0, "d²C/dz_t² (aF/nm²)"))
        for base, unit, scale, ylabel in ([] if flat_only else caps):
            fig, ax = plt.subplots(figsize=(7.4, 4.8))
            ax.plot(s, scale*df[f"{base}_B_{unit}"], label="flat sample")
            ax.plot(s, scale*df[f"{base}_rough_{unit}"], label="rough")
            ax.set_xlabel("distance along profile (nm)"); ax.set_ylabel(ylabel)
            ax.set_title(f"Capacitance observable: {base}"); ax.legend(); ax.grid(True, alpha=.3)
            save_figure(fig, cfg, out, f"profile_capacitance_{base}.png")
    if (cfg["save_png"] or cfg["show_plots"]) and not flat_only:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.4, 4.0))
        ax.plot(s, df["h_nm"])
        ax.set_xlabel("distance along profile (nm)"); ax.set_ylabel("h (nm)")
        ax.set_title("Topography below the tip (mean plane = 0)"); ax.grid(True, alpha=.3)
        save_figure(fig, cfg, out, "profile_topography.png")
    kernels = finish_run(out, cfg, results, save_idx)
    print(f"{label} profile finished")
    print("Results:", out)
    if kernels:
        print("Kernels:", kernels)
    print(f"Wall time: {meta['wall_time_s']:.1f} s")
