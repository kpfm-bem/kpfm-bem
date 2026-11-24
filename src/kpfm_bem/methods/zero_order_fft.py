# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Zero order in the topography: the flat film only (SOLUTION_METHOD = "zero_order_fft").

V_B at every scan point is the correlation of the charge with the axisymmetric flat-film kernel
(tip at GAP_NM over the nominal plane h = 0), the same kernel and charge sampling as the V_B of
the full BEM, on a square of half width KERNEL_HALF_WIDTH_NM around the tip.  All points are
computed at once by FFT on a lattice of nodes; the topography is not used, so V_rough = V_B and the
capacitances are those of the flat film.

The lattice step is at most the kernel-grid step (2 KERNEL_HALF_WIDTH_NM / (KERNEL_N - 1)).  When the
scan points lie on a regular grid (images, straight profiles) the lattice contains them; otherwise
the result is interpolated (cubic) from the lattice nodes.  A point charge is evaluated point by
point as the full BEM does (bilinear weights on the four kernel-grid nodes around it).
"""
import time

import numpy as np

NM = 1e-9


def _axis(v, dk):
    """Lattice step along one axis and whether the coordinates v (nm) are all lattice nodes."""
    u = np.unique(np.round(v, 9))
    if len(u) < 2:
        return dk, True
    s = float(np.min(np.diff(u)))
    k = (u-u[0])/s
    if s > 1e-6 and np.allclose(k, np.round(k), rtol=0.0, atol=1e-6):
        return s/np.ceil(s/dk-1e-9), True
    return dk, False


def _charge_grid(charge_ctx, gx, gy):
    """Projected density (C/m^2) on the lattice gx x gy (nm), sampled as the kernel grid of the
    full BEM samples it."""
    from kpfm_bem.sample.charge import charge_grid_density
    X, Y = np.meshgrid(gx, gy)
    return charge_grid_density(charge_ctx, X, Y, gx-gx[0], gy-gy[0])


def _point_charge(pts, cfg, sysm, sol, modes):
    """V_B of a point charge at every scan point, as the full BEM computes it."""
    from kpfm_bem.config.options import _kernel_grid_from_cfg
    from kpfm_bem.sample.charge.base import QE
    from kpfm_bem.sample.charge.point import _grid_bilinear_point_projection
    xk, yk = _kernel_grid_from_cfg(cfg)
    pixA = (float(xk[1]-xk[0])*NM)*(float(yk[1]-yk[0])*NM)
    V = {m: np.zeros(len(pts)) for m in modes}
    for i, (x, y) in enumerate(pts):
        idx, rho = _grid_bilinear_point_projection(xk, yk, float(cfg["charge_x_nm"])-x, float(cfg["charge_y_nm"])-y,
                                                   float(cfg["point_q_e"])*QE)
        if len(idx):
            r = np.hypot(xk[idx % len(xk)], yk[idx//len(xk)])*NM
            for m in modes:
                V[m][i] = float(np.dot(sysm.density(sol, m, r)*pixA, rho))
    return V


def run_image(points_nm, cfg, physics, spline, pixel_nm, origin_m, charge_ctx, verbose=True):
    """V_B (= V_rough) and the flat-film C, C', C'' at the scan points (nm)."""
    import scipy.fft
    from scipy.interpolate import RegularGridInterpolator
    from kpfm_bem.bem import axisymmetric as bs
    from kpfm_bem.config.options import _requested_modes
    from kpfm_bem.methods.first_order_fft import corr
    from kpfm_bem.sample.charge import get_charge_type
    t0 = time.perf_counter()
    pts = np.asarray(points_nm, float).reshape(-1, 2)
    modes = _requested_modes(cfg)
    sysm, sol = bs.flat_solution(physics, 0.0)
    point = get_charge_type(charge_ctx["kind"]).POINT
    W = float(cfg["kernel_half_width_nm"]); dk = 2.0*W/(int(cfg["kernel_n"])-1)
    dx, on_x = _axis(pts[:, 0], dk); dy, on_y = _axis(pts[:, 1], dk)
    on = on_x and on_y
    mg = 0 if on else 2                                     # room for the cubic interpolation
    x0 = pts[:, 0].min()-mg*dx; y0 = pts[:, 1].min()-mg*dy
    nx = int(np.round((pts[:, 0].max()-x0)/dx))+1+mg; ny = int(np.round((pts[:, 1].max()-y0)/dy))+1+mg
    xs = x0+np.arange(nx)*dx; ys = y0+np.arange(ny)*dy
    Kx = int(np.round(W/dx)); Ky = int(np.round(W/dy))
    xk = np.arange(-Kx, Kx+1)*dx; yk = np.arange(-Ky, Ky+1)*dy
    nthr = max(1, int(cfg.get("n_workers", 1)))*max(1, int(cfg.get("numba_threads_per_worker", 1)))
    grid = {}
    if point:
        on = True; Vp = _point_charge(pts, cfg, sysm, sol, modes)
    else:
        q = _charge_grid(charge_ctx, x0+np.arange(-Kx, nx+Kx)*dx, y0+np.arange(-Ky, ny+Ky)*dy)
        with scipy.fft.set_workers(nthr):
            for m in ("AM", "FM"):
                grid[m] = corr(q, bs.kernel_grid(sysm, sol, m, xk, yk)) if m in modes else np.full((ny, nx), np.nan)
    caps = {"C_F": float(sol["C"]), "Cprime_F_per_m": float(sol["Cprime"]),
            "Csecond_F_per_m2": float(sol["Csecond"]) if "FM" in modes else np.nan}
    if not on:                                              # all points at once, per mode
        offl = {m: RegularGridInterpolator((ys, xs), grid[m], method="cubic")(pts[:, ::-1]) for m in grid}
    wall = time.perf_counter()-t0
    if verbose and point:
        print(f"zero order: {len(pts)} points, point charge, {wall:.1f} s", flush=True)
    elif verbose:
        print(f"zero order: {len(pts)} points on a {nx} x {ny} lattice, step {dx:.4g} x {dy:.4g} nm"
              + ("" if on else " (interpolated)") + f", charge grid {q.shape[1]} x {q.shape[0]}, {wall:.1f} s",
              flush=True)
    out = []
    for i, (x, y) in enumerate(pts):
        r = {"idx": i, "x_nm": float(x), "y_nm": float(y), "h_nm": 0.0, "valid": True, "method": "zero_order_fft",
             "flat_source": "zero_order_fft", "flat_quadtree": "none", "mesh_faces": 0,
             "runtime_s": wall/len(pts), "signature": "", "cached": False}
        for m in ("AM", "FM"):
            if point:
                v = Vp[m][i] if m in modes else np.nan
            elif on:
                v = grid[m][int(round((y-y0)/dy)), int(round((x-x0)/dx))]
            else:
                v = offl[m][i]
            r[f"VB_{m}_V"] = r[f"Vrough_{m}_V"] = float(v)+(float(cfg["v_cpd_v"]) if m in modes else 0.0)
        for k, v in caps.items():
            base, unit = k.split("_", 1)
            r[f"{base}_B_{unit}"] = r[f"{base}_rough_{unit}"] = v
        out.append(r)
    return out, wall
