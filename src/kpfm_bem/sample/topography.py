# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Topography: raster files, analytic surfaces, the bicubic spline context and its raster."""

from pathlib import Path
import numpy as np
from kpfm_bem.sample.surfaces import get_surface, surface_params


def _load_2d(path, npz_key=None):
    p = Path(path)
    s = p.suffix.lower()
    if s == ".npy":
        a = np.load(p, allow_pickle=False)
    elif s == ".npz":
        z = np.load(p, allow_pickle=False)
        if npz_key is not None:
            a = z[npz_key]
        elif len(z.files) == 1:
            a = z[z.files[0]]
        elif "topography_nm" in z.files:
            a = z["topography_nm"]
        elif "rho_projected_C_m2" in z.files:
            a = z["rho_projected_C_m2"]
        else:
            raise ValueError(f"{p.name} contains several arrays; set the NPZ key.")
    elif s in (".csv", ".txt", ".dat"):
        a = np.loadtxt(p, delimiter="," if s == ".csv" else None)
    else:
        raise ValueError(f"Unsupported file type: {s}")
    a = np.asarray(a, float)
    if a.ndim != 2 or not np.all(np.isfinite(a)):
        raise ValueError(f"Expected a finite 2D array in {p}")
    return a


def analytic_height_nm(kind, x_nm, y_nm, A, scale, wavelength, center_x_nm=0.0,
                       center_y_nm=0.0, components=None):
    """Height (nm) of the analytic synthetic surface `kind` (kpfm_bem.sample.surfaces) at (x, y) nm."""
    srf = get_surface(kind)
    if not srf.ANALYTIC:
        raise ValueError(f"Surface {kind!r} is not analytic")
    return srf.height(x_nm, y_nm, {"amplitude_nm": A, "scale_nm": scale, "wavelength_nm": wavelength,
                                   "center_x_nm": center_x_nm, "center_y_nm": center_y_nm,
                                   "components": components})


def build_topography_context(cfg):
    source = str(cfg["topography_source"]).lower()
    if source == "synthetic" and get_surface(cfg["surface_type"]).ANALYTIC:
        return {"kind": "analytic", "cfg": cfg}

    if source == "file":
        h = _load_2d(cfg["topography_file"], cfg.get("topography_npz_key"))
        h *= float(cfg["topography_height_scale"])
    elif source == "synthetic":
        h = get_surface(cfg["surface_type"]).raster((int(cfg["topography_ny"]), int(cfg["topography_nx"])),
                                                    float(cfg["lx_nm"]), float(cfg["ly_nm"]), surface_params(cfg))
    else:
        raise ValueError("TOPOGRAPHY_SOURCE must be synthetic or file")

    return {"kind": "raster", "h_nm": np.asarray(h, float), "cfg": cfg}


def topography_raster_nm(topo, extend=None):
    """Pixel centres xs, ys and heights H[ny, nx] (nm) relative to the nominal plane.

    The nominal surface of the film (thickness t, the flat reference V_B, and the
    height the rough surface is brought to far from the tip) is h = 0, the mean
    height of the (macroscopically flat) sample far away.  A raster (file or
    gaussian_random) is a finite field of view, so its mean is the best estimate of
    that plane and is removed.  An analytic surface describes an infinite sample whose
    far plane is its own h = 0 (an isolated bump has <h> -> 0 over the infinite
    plane), so it is used as defined.  Analytic surfaces are sampled on
    TOPOGRAPHY_NX x TOPOGRAPHY_NY pixels over LX x LY, exactly like a measured image."""
    cfg = topo["cfg"]
    lx = float(cfg["lx_nm"]); ly = float(cfg["ly_nm"])
    if extend is None:
        extend = str(cfg.get("outside_raster", "unknown")).lower() == "model"
    if topo["kind"] == "raster":
        H = np.asarray(topo["h_nm"], float)
        ny, nx = H.shape
    else:
        nx = int(cfg["topography_nx"]); ny = int(cfg["topography_ny"])
        H = None
    xs = (np.arange(nx)+0.5)*lx/nx-lx/2
    ys = (np.arange(ny)+0.5)*ly/ny-ly/2
    # OUTSIDE_RASTER = "model": BEM_ROUGH_OUTER_NM (plus a few pixels) of extra topography around
    # the raster, so that points near its edges can be computed; a measured raster is continued by
    # reflection (its uncertainty is estimated by src/kpfm_bem/sample/outside.py), an analytic surface is sampled
    npad = int(np.ceil(float(cfg["bem_rough_outer_nm"])/(lx/nx)))+4 if extend else 0
    if npad and H is None:
        xs = (np.arange(-npad, nx+npad)+0.5)*lx/nx-lx/2; ys = (np.arange(-npad, ny+npad)+0.5)*ly/ny-ly/2
    if H is None:
        X, Y = np.meshgrid(xs, ys)
        H = np.asarray(analytic_height_nm(
            cfg["surface_type"], X, Y, cfg["surface_amplitude_nm"], cfg["surface_scale_nm"],
            cfg["surface_wavelength_nm"], cfg.get("surface_center_x_nm", 0.0),
            cfg.get("surface_center_y_nm", 0.0), cfg.get("surface_components"),
        ), float)
    if topo["kind"] == "raster":
        H = H-float(np.mean(H))
        if npad:
            H = np.pad(H, npad, mode="reflect")
            xs = (np.arange(-npad, nx+npad)+0.5)*lx/nx-lx/2; ys = (np.arange(-npad, ny+npad)+0.5)*ly/ny-ly/2
    dx = lx/nx; dy = ly/ny
    if abs(dx-dy) > 1e-9*max(dx, dy):
        raise ValueError(f"the pixel sample mesh needs square pixels (dx={dx:g}, dy={dy:g} nm)")
    return xs, ys, H
