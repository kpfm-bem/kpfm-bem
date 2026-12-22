# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""kpfm-bem image: V_B and V_rough (and C, C', C'') on a regular grid of tip positions."""
import json

import numpy as np
import pandas as pd

from kpfm_bem.methods import get_method
from kpfm_bem.cli.scan import METHOD_LABEL, image_axes, output_folder, requested_image_axes, requested_plot_modes, save_figure
from kpfm_bem.run.preflight import preflight_full_bem_points
from kpfm_bem.run.tasks import OUTPUT_SCALARS, finish_run, run_full_bem_points, run_summary


def _image(cfg, arr, extent, title, label, out, name):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(arr, origin="lower", extent=extent, aspect="auto")
    ax.set_xlabel("x (nm)"); ax.set_ylabel("y (nm)"); ax.set_title(title)
    fig.colorbar(im, ax=ax, label=label)
    save_figure(fig, cfg, out, name)


def run(C):
    cfg = C.settings()
    x, y, pts = image_axes(cfg)
    out = output_folder(cfg, cfg["image_run_name"])
    preflight_full_bem_points(pts, cfg, label="image", output_dir=out)
    save_idx = cfg["save_kernel_indices"] if cfg["save_point_kernels"] else ()
    results, meta = run_full_bem_points(pts, cfg, out, save_kernel_indices=save_idx)
    df = pd.DataFrame(results)
    df["iy"] = np.repeat(np.arange(len(y)), len(x))
    df["ix"] = np.tile(np.arange(len(x)), len(y))
    if cfg["save_csv"]:
        df.to_csv(out/"image_long.csv", index=False)
    arrays = {"x_nm": x, "y_nm": y}
    for col in OUTPUT_SCALARS:
        if col in df.columns:
            arrays[col] = df[col].to_numpy(float).reshape(len(y), len(x))
    arrays["valid"] = df["valid"].to_numpy(bool).reshape(len(y), len(x))
    if "second_order_window" in meta:
        arrays["second_order_window_status"] = np.array(meta["second_order_window"]["status"])
    np.savez_compressed(out/"image.npz", **arrays)
    xr, yr = requested_image_axes(cfg)
    extra = {} if (len(xr), len(yr)) == (len(x), len(y)) else {"requested_image": {
        "nx": len(xr), "ny": len(yr), "x_range_nm": [float(xr[0]), float(xr[-1])], "y_range_nm": [float(yr[0]), float(yr[-1])],
        "note": 'reduced to the pixels with the topography they need (INVALID_POINT_POLICY = "valid")'}}
    (out/"run_summary.json").write_text(json.dumps(run_summary(
        C, meta, nx=len(x), ny=len(y), n_points=len(df), x_range_nm=[float(x[0]), float(x[-1])],
        y_range_nm=[float(y[0]), float(y[-1])], **extra), indent=2), encoding="utf-8")
    (out/"config_used.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    label = METHOD_LABEL.get(cfg["solution_method"], cfg["solution_method"])
    if (cfg["save_png"] or cfg["show_plots"]) and get_method(cfg["solution_method"]).order == 0:
        # flat film only: V_B (the capacitances are constants, there is no roughness effect)
        for mode in requested_plot_modes(cfg):
            _image(cfg, 1e3*arrays[f"VB_{mode}_V"], [x[0], x[-1], y[0], y[-1]],
                   f"{label} {mode} V_KPFM — {cfg['tip_geometry']}", "mV", out, f"image_VB_{mode}.png")
    elif cfg["save_png"] or cfg["show_plots"]:
        extent = [x[0], x[-1], y[0], y[-1]]
        modes = requested_plot_modes(cfg)
        for mode in modes:
            _image(cfg, 1e3*arrays[f"Vrough_{mode}_V"], extent, f"{label} {mode} V_KPFM — {cfg['tip_geometry']}", "mV",
                   out, f"image_Vrough_{mode}.png")
            _image(cfg, 1e3*(arrays[f"Vrough_{mode}_V"]-arrays[f"VB_{mode}_V"]), extent,
                   f"Effect of the roughness, {mode} (V_rough - V_B)", "mV", out, f"image_roughness_{mode}.png")
        caps = [("C_rough_F", 1e18, "C rough (aF)"), ("Cprime_rough_F_per_m", 1e9, "dC/dz_t rough (aF/nm)")]
        if "FM" in modes:
            caps.append(("Csecond_rough_F_per_m2", 1.0, "d²C/dz_t² rough (aF/nm²)"))
        for keyc, scale, lab in caps:
            _image(cfg, scale*arrays[keyc], extent, lab, lab, out, f"image_{keyc}.png")
        _image(cfg, arrays["h_nm"], extent, "Topography at the scan positions (mean plane = 0)", "nm",
               out, "image_topography.png")
        for mode in modes:
            if f"dV2_{mode}_V" in arrays:
                _image(cfg, 1e3*arrays[f"dV2_{mode}_V"], extent, f"Second-order correction, {mode}", "mV",
                       out, f"image_second_order_{mode}.png")
    if "dV2_AM_V" in arrays:
        print("Size of the second-order correction (max |second order| / max |V_rough - V_B|; an indicator, not"
              " an error bound: a large value means that the expansion is not reliable):")
        for q, tot, b in (("V_AM", "Vrough_AM_V", "VB_AM_V"), ("V_FM", "Vrough_FM_V", "VB_FM_V"),
                          ("C'", "Cprime_rough_F_per_m", "Cprime_B_F_per_m"),
                          ("C''", "Csecond_rough_F_per_m2", "Csecond_B_F_per_m2")):
            part = {"V_AM": "dV2_AM_V", "V_FM": "dV2_FM_V", "C'": "dCprime2_F_per_m", "C''": "dCsecond2_F_per_m2"}[q]
            if part in arrays and tot in arrays:
                s = np.nanmax(np.abs(arrays[tot]-arrays[b]))
                print(f"  {q:5s}: {100*np.nanmax(np.abs(arrays[part]))/s:6.2f}%")
        w = meta["second_order_window"]
        print(f"  window: +-{w['half_nm']:.0f} nm ({w['status']})")
    kernels = finish_run(out, cfg, results, save_idx)
    print(f"{label} image finished")
    print("Results:", out)
    if kernels:
        print("Kernels:", kernels)
    print(f"Wall time: {meta['wall_time_s']:.1f} s")
