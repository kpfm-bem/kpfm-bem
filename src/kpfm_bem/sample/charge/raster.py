# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Charge raster CHARGE_FILE (projected density in C/m^2, .npy/.npz/.csv/.txt/.dat) covering
CHARGE_FILE_LX_NM x CHARGE_FILE_LY_NM centred on the origin.  Every pixel stands for its whole
cell: bilinear between pixel centres, constant (the edge values) over the outer half pixel, so the
charge covers the full field of view; outside it the charge is zero (see OUTSIDE_RASTER for the
uncertainties)."""
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from kpfm_bem.sample.charge.base import ChargeType, register
from kpfm_bem.sample.topography import _load_2d


def _hat_integral(xi, dx, a, b, lo, hi):
    """Integral over [a, b] of the hat function of node xi (half width dx), restricted to [lo, hi]."""
    a = max(a, lo, xi-dx); b = min(b, hi, xi+dx)
    if b <= a:
        return 0.0
    def F(x):                                   # antiderivative of 1 - |x - xi|/dx
        u = x-xi
        return u-u*abs(u)/(2.0*dx)
    return F(b)-F(a)


def _overlap(a, b, lo, hi):
    return max(0.0, min(b, hi)-max(a, lo))


def _raster_block_charges_py(rho, x0, y0, dx, dy, cx, cy, half):
    """Exact integral of the raster density (bilinear between the pixel centres x0 + i dx,
    y0 + j dy, constant over the outer half pixel, zero outside the field of view) over the
    squares (cx, cy, half); all lengths in nm."""
    ny, nx = rho.shape
    xhi = x0+(nx-1)*dx; yhi = y0+(ny-1)*dy
    out = np.zeros(len(cx))
    for b in range(len(cx)):
        xa = cx[b]-half[b]; xb = cx[b]+half[b]; ya = cy[b]-half[b]; yb = cy[b]+half[b]
        i0 = max(0, int(np.floor((xa-x0)/dx))); i1 = min(nx-1, int(np.ceil((xb-x0)/dx)))
        j0 = max(0, int(np.floor((ya-y0)/dy))); j1 = min(ny-1, int(np.ceil((yb-y0)/dy)))
        if i1 < i0 or j1 < j0:
            continue
        ax = np.empty(i1-i0+1); ay = np.empty(j1-j0+1)
        for i in range(i0, i1+1):
            ax[i-i0] = _hat_integral(x0+i*dx, dx, xa, xb, x0, xhi)
        for j in range(j0, j1+1):
            ay[j-j0] = _hat_integral(y0+j*dy, dy, ya, yb, y0, yhi)
        # the outer half pixels carry the edge values
        if i0 == 0:
            ax[0] += _overlap(xa, xb, x0-0.5*dx, x0)
        if i1 == nx-1:
            ax[nx-1-i0] += _overlap(xa, xb, xhi, xhi+0.5*dx)
        if j0 == 0:
            ay[0] += _overlap(ya, yb, y0-0.5*dy, y0)
        if j1 == ny-1:
            ay[ny-1-j0] += _overlap(ya, yb, yhi, yhi+0.5*dy)
        acc = 0.0
        for j in range(j0, j1+1):
            r = 0.0
            for i in range(i0, i1+1):
                r += rho[j, i]*ax[i-i0]
            acc += r*ay[j-j0]
        out[b] = acc
    return out


try:
    import numba as _nb
    _hat_integral = _nb.njit(cache=True)(_hat_integral)
    _overlap = _nb.njit(cache=True)(_overlap)
    _raster_block_charges = _nb.njit(cache=True)(_raster_block_charges_py)
except Exception:                               # pragma: no cover
    _raster_block_charges = _raster_block_charges_py


@register
class Raster(ChargeType):
    NAME = "file"
    DESCRIPTION = "charge raster CHARGE_FILE (C/m^2) of size CHARGE_FILE_LX_NM x CHARGE_FILE_LY_NM"
    USES = ("charge_file", "charge_file_npz_key", "charge_file_lx_nm", "charge_file_ly_nm")
    RASTER = True

    def validate(self, cfg):
        f = cfg.get("charge_file")
        return [] if f and Path(f).exists() else [f"charge file does not exist: {f}"]

    def context(self, cfg):
        rho = _load_2d(cfg["charge_file"], cfg.get("charge_file_npz_key"))
        ny, nx = rho.shape
        dx = float(cfg["charge_file_lx_nm"])/nx
        dy = float(cfg["charge_file_ly_nm"])/ny
        if abs(dx-dy) > 1e-9*max(dx, dy):
            raise ValueError(f"the charge raster needs square pixels (dx={dx:g}, dy={dy:g} nm): set "
                             "CHARGE_FILE_LX_NM / CHARGE_FILE_LY_NM in proportion to its shape")
        x = (np.arange(nx)+0.5)*dx - float(cfg["charge_file_lx_nm"])/2
        y = (np.arange(ny)+0.5)*dy - float(cfg["charge_file_ly_nm"])/2
        interp = RegularGridInterpolator((y, x), rho, bounds_error=False, fill_value=0.0)
        return {"kind": "file", "cfg": cfg, "interp": interp}

    def density(self, ctx, Xg, Yg):
        it = ctx["interp"]; ys, xs = it.grid
        X = np.asarray(Xg, float); Y = np.asarray(Yg, float)
        hx = 0.5*(xs[1]-xs[0]); hy = 0.5*(ys[1]-ys[0])
        inside = (X >= xs[0]-hx) & (X <= xs[-1]+hx) & (Y >= ys[0]-hy) & (Y <= ys[-1]+hy)
        pts = np.column_stack([np.clip(Y, ys[0], ys[-1]).ravel(), np.clip(X, xs[0], xs[-1]).ravel()])
        return np.where(inside, np.asarray(it(pts), float).reshape(X.shape), 0.0)

    def block_charges(self, ctx, blocks, origin_m):
        # exact integral of the bilinear interpolant over each block (a Gauss rule would alias a
        # charge with structure finer than the large far blocks: 9% of the roughness effect with
        # a 20 nm correlated charge, 256 nm blocks)
        it = ctx["interp"]; ys, xs = it.grid
        rho = np.ascontiguousarray(it.values, float)
        b = np.asarray(blocks, float)
        dx = float(xs[1]-xs[0]); dy = float(ys[1]-ys[0])
        cx = np.ascontiguousarray(b[:, 0]*1e9); cy = np.ascontiguousarray(b[:, 1]*1e9); half = np.ascontiguousarray(b[:, 2]*1e9)
        return _raster_block_charges(rho, float(xs[0]), float(ys[0]), dx, dy, cx, cy, half)*1e-18
