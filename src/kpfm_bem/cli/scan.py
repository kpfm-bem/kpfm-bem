# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Scan positions of the configured profile, image and vertical spectroscopy."""
from pathlib import Path

import numpy as np
import pandas as pd

METHOD_LABEL = {"full_bem": "Full BEM", "zero_order_fft": "Flat film (zero order, FFT)", "first_order_fft": "First order (FFT)",
                "first_order_real_space": "First order (real space)", "second_order_fft": "Second order (FFT)"}


def output_folder(cfg, run_name):
    out = Path(cfg["output_dir"])/str(run_name)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _reduce_to_valid(cfg):
    """INVALID_POINT_POLICY = "valid": the scan is reduced to the points that have the
    topography they need (src/kpfm_bem/run/preflight.py: points_with_topography)."""
    return str(cfg.get("invalid_point_policy", "valid")).lower() == "valid"


def _no_valid_point(task, need):
    return ValueError(f"no {task} point has {need}: move the scan inside the topography raster or use "
                      'OUTSIDE_RASTER = "model", which continues the raster beyond its edges')


def profile_points(cfg, warn=True):
    """Points (n, 2) nm, arc length s (nm), start and end of the requested profile.  With
    INVALID_POINT_POLICY = "valid", only the points that have the topography they need."""
    if cfg["profile_path_file"] is not None:
        path_df = pd.read_csv(cfg["profile_path_file"])
        if not {"x_nm", "y_nm"}.issubset(path_df.columns):
            raise ValueError("PROFILE_PATH_FILE must contain x_nm,y_nm columns")
        pts = path_df[["x_nm", "y_nm"]].to_numpy(float)
        s = np.r_[0.0, np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))]
        p0, p1 = pts[0], pts[-1]
    else:
        p0 = np.asarray(cfg["profile_start_nm"], float); p1 = np.asarray(cfg["profile_end_nm"], float)
        u = np.linspace(0.0, 1.0, int(cfg["profile_n_points"]))
        pts = p0[None, :]+u[:, None]*(p1-p0)[None, :]
        s = u*float(np.linalg.norm(p1-p0))
    if _reduce_to_valid(cfg):
        from kpfm_bem.run.preflight import points_with_topography
        ok, need = points_with_topography(cfg, pts)
        if not ok.any():
            raise _no_valid_point("profile", need)
        if not ok.all():
            if warn:
                print(f"WARNING: profile reduced to the {int(ok.sum())} of {len(pts)} points that have {need}; "
                      'INVALID_POINT_POLICY = "nan" keeps the requested profile with NaN there', flush=True)
            pts, s = pts[ok], s[ok]
    return pts, s, p0, p1


def requested_image_axes(cfg):
    x = np.linspace(float(cfg["image_x_min_nm"]), float(cfg["image_x_max_nm"]), int(cfg["image_nx"]))
    y = np.linspace(float(cfg["image_y_min_nm"]), float(cfg["image_y_max_nm"]), int(cfg["image_ny"]))
    return x, y


def image_axes(cfg, warn=True):
    """Axes and points (ny*nx, 2) nm of the image.  With INVALID_POINT_POLICY = "valid", the
    rectangle of pixels that have the topography they need (the condition is separable in x
    and y): the pixels keep their positions, the rows and columns at the edges are removed."""
    x, y = requested_image_axes(cfg)
    X, Y = np.meshgrid(x, y)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    if not _reduce_to_valid(cfg):
        return x, y, pts
    from kpfm_bem.run.preflight import points_with_topography
    ok, need = points_with_topography(cfg, pts)
    if ok.all():
        return x, y, pts
    if not ok.any():
        raise _no_valid_point("image", need)
    ok = ok.reshape(len(y), len(x)); xs, ys = x[ok.any(0)], y[ok.any(1)]
    if warn:
        print(f"WARNING: image reduced to the pixels that have {need}: x {xs[0]:g} .. {xs[-1]:g} nm, "
              f"y {ys[0]:g} .. {ys[-1]:g} nm ({len(xs)} x {len(ys)} of {len(x)} x {len(y)} pixels); "
              'INVALID_POINT_POLICY = "nan" keeps the requested image with NaN there', flush=True)
    X, Y = np.meshgrid(xs, ys)
    return xs, ys, np.column_stack([X.ravel(), Y.ravel()])


def spectroscopy_gaps(cfg):
    if cfg["spectroscopy_gap_file"] is not None:
        df = pd.read_csv(cfg["spectroscopy_gap_file"])
        if "gap_nm" not in df.columns:
            raise ValueError("SPECTROSCOPY_GAP_FILE must contain a gap_nm column")
        gaps = df["gap_nm"].to_numpy(float)
    else:
        n = int(cfg["spectroscopy_n_points"])
        if n < 1:
            raise ValueError("SPECTROSCOPY_N_POINTS must be >= 1")
        g0 = float(cfg["spectroscopy_gap_start_nm"]); g1 = float(cfg["spectroscopy_gap_end_nm"])
        spacing = str(cfg["spectroscopy_spacing"]).lower()
        if spacing == "linear":
            gaps = np.linspace(g0, g1, n)
        elif spacing == "log":
            if g0 <= 0 or g1 <= 0:
                raise ValueError("Log spectroscopy spacing requires positive gaps")
            gaps = np.geomspace(g0, g1, n)
        else:
            raise ValueError("SPECTROSCOPY_SPACING must be 'linear' or 'log'")
    if not np.all(np.isfinite(gaps)) or np.any(gaps <= 0):
        raise ValueError("All spectroscopy gaps must be finite and > 0")
    return np.asarray(gaps, float)


def requested_plot_modes(cfg):
    key = str(cfg["kpfm_mode"]).upper()
    return ("AM", "FM") if key == "BOTH" else (key,)


def save_figure(fig, cfg, out, name):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    if cfg["save_png"]:
        fig.savefig(out/name, dpi=180)
    if cfg["show_plots"]:
        plt.show()
    plt.close(fig)
