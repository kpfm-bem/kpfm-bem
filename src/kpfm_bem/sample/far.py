# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Charge far from the tip in the full BEM and the zero order.

The full BEM writes V_rough = V_B + [V_A(h_p) - V_A(0)] + DeltaV_pair.  V_B and the lift
V_A(h_p) - V_A(0) act on the charge of the kernel grid (+-KERNEL_HALF_WIDTH_NM), the pair (rough
minus local flat) on the charge of the sample domain (BEM_SAMPLE_RADIUS_NM, which contains the
grid).  For a charge raster wider than the grid:

  * the raster charge beyond the grid enters V_B and V_rough with the flat kernel K_B
    (outside.py, by correlation of the raster with K_B);
  * inside the domain V_rough also gets the lift of that charge, on the blocks of the pair (the
    part of every block outside the grid): there the kernel of the rough sample is exact;
  * beyond the domain the kernel of the rough sample is taken as K_B.

The last step neglects how the topography under the tip changes its far kernel (a fraction of a
percent of K_B).  For a charge of zero mean on scales well below the domain radius the error
cancels between charges of both signs: with a Gaussian random charge (correlation length
60-400 nm) it is below 1-3 % of the topography effect V_rough - V_B (sphere, domain 2.4 um; cone,
domain 10-40 um).  A domain that reaches all the raster charge needs no far kernel
(options.sample_radius_nm).  A uniform charge does not cancel, and a uniform charge outside the raster is
not supported (the raster check of the run warns when the charge has a large mean).

FarTables holds the radial table of K_B (axisymmetric solver), continued beyond it with the
1/r^3 decay of the screened far kernel.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

NM = 1e-9
EPS0 = 8.8541878128e-12
MODES = ("AM", "FM")


class FarTables:
    """Radial table (per unit area: dV = K sigma dA) of the flat kernel K_B used far from the tip."""

    def __init__(self, physics, rmax_nm=30000.0):
        from kpfm_bem.bem import axisymmetric as bs
        self.a = np.concatenate([[0.0], np.geomspace(0.25, rmax_nm, 600)])*NM
        r = np.maximum(self.a, 0.25*NM)
        self.plane = float(physics["thickness_nm"])*NM/(EPS0*float(physics["epsilon_r"]))   # sum rule
        sysm, sol = bs.flat_solution(physics, 0.0)
        self.KB = {m: sysm.density(sol, m, r) for m in MODES}

    def radial(self, values):
        """values(r) on the table, continued with 1/r^3 beyond it."""
        v = np.asarray(values, float); sp = CubicSpline(self.a, v); a1 = float(self.a[-1]); v1 = float(v[-1])

        def fun(r):
            r = np.asarray(r, float)
            return np.where(r <= a1, sp(np.minimum(r, a1)), v1*(a1/np.maximum(r, a1))**3)
        return fun


def far_lift(blocks, tip_xy, charges, lift, half_m):
    """Per mode, the lift (local flat film at h_p minus flat film at 0, tip at the gap, per unit area)
    of the charge on the blocks of the pair that lies outside the kernel grid (V): sum over the blocks
    of Q lift (fraction of the block outside the grid).  blocks: (centre x, y, half size) in m;
    charges: Q of every block (C); half_m: half side of the kernel grid."""
    x = blocks[:, 0]-tip_xy[0]; y = blocks[:, 1]-tip_xy[1]; hb = blocks[:, 2]
    ox = np.clip(np.minimum(x+hb, half_m)-np.maximum(x-hb, -half_m), 0.0, None)
    oy = np.clip(np.minimum(y+hb, half_m)-np.maximum(y-hb, -half_m), 0.0, None)
    wout = 1.0-ox*oy/(2.0*hb)**2
    Q = np.asarray(charges, float)
    return {m: float(np.sum(Q*np.asarray(lift[m], float)*wout)) for m in lift}


# ----------------------------------------------------------------------------- kernels on a raster grid

def region_kernel(fun, K, d, region=None, near_cells=24, sub=8, edge_sub=16):
    """Mean over every cell of a raster of step d (offsets |ix|, |iy| <= K from the tip) of
    fun(r) region(x, y): region is the indicator of a region of the offsets (None: 1 everywhere), e.g.
    outside_square, the outside of the kernel grid; region(x, y, h) is the fraction of the squares of
    half size h centred on (x, y) inside it.  The kernel is sampled at
    the cell centre far from the tip, on sub x sub points within near_cells of it, at most 0.5 nm
    apart in the cells next to the centre (the peak of the kernel), and on edge_sub x edge_sub
    points in the cells that the boundary of the region crosses."""
    j = np.arange(-K, K+1)*d
    X, Y = np.meshgrid(j, j)
    out = fun(np.hypot(X, Y))
    n = min(K, int(near_cells))
    g = ((np.arange(sub)+0.5)/sub-0.5)*d
    sx, sy = np.meshgrid(g, g)
    c = np.arange(-n, n+1)*d
    rc = np.hypot((c[None, :, None, None]+sx[None, None]), (c[:, None, None, None]+sy[None, None]))
    out[K-n:K+n+1, K-n:K+n+1] = fun(rc.ravel()).reshape(rc.shape).mean((2, 3))
    fine = int(min(400, np.ceil(d/(0.5*NM))))
    if fine > sub:
        m = min(K, 2)
        gf = ((np.arange(fine)+0.5)/fine-0.5)*d
        fx, fy = np.meshgrid(gf, gf)
        for iy in range(-m, m+1):
            for ix in range(-m, m+1):
                out[K+iy, K+ix] = float(np.mean(fun(np.hypot(ix*d+fx, iy*d+fy).ravel())))
    if region is None:
        return out
    # cells cut by the boundary: the four corners do not have the same weight
    h = 0.5*d
    corners = np.stack([region(X+a, Y+b) for a in (-h, h) for b in (-h, h)])
    cut = np.ptp(corners, axis=0) > 0
    out = out*region(X, Y)
    if np.any(cut):
        ge = ((np.arange(edge_sub)+0.5)/edge_sub-0.5)*d
        ex, ey = np.meshgrid(ge, ge)
        xs = X[cut][:, None, None]+ex[None]; ys = Y[cut][:, None, None]+ey[None]
        # every sample stands for a sub-cell, weighted by its exact fraction in the region (a point
        # value would move the boundary by up to half a sub-cell)
        out[cut] = (fun(np.hypot(xs, ys))*region(xs, ys, 0.5*d/edge_sub)).mean((1, 2))
    return out


def outside_square(half_m):
    """Region outside the square |x|, |y| <= half_m: region(x, y) is its indicator at the points, and
    region(x, y, h) the fraction of the squares of half size h centred on them that lies in it."""
    def region(x, y, h=0.0):
        if h <= 0.0:
            return ((np.abs(x) > half_m) | (np.abs(y) > half_m)).astype(float)
        ox = np.clip(np.minimum(x+h, half_m)-np.maximum(x-h, -half_m), 0.0, None)
        oy = np.clip(np.minimum(y+h, half_m)-np.maximum(y-h, -half_m), 0.0, None)
        return 1.0-ox*oy/(2.0*h)**2
    return region
