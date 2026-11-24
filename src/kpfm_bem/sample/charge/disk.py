# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Uniform disk of density SIGMA0_C_M2 and radius CHARGE_RADIUS_NM at (CHARGE_X_NM, CHARGE_Y_NM).

On a regular grid (the kernel grid of V_B and V_A, the lattice of zero_order_fft) the disk is
integrated with a polar rule centred on the disk, Gauss-Legendre in the radius and the trapezoidal
rule in the angle, so that its edge is exact.  The charge of every quadrature point is spread onto
the 4 x 4 nearest grid nodes with cubic Lagrange weights: the sum over the nodes of kernel x node
charge is then the polar rule applied to the kernel interpolated (cubically) between the nodes.
A covered fraction per pixel with the kernel at the pixel centre (the earlier sampling) made an
error of first order in the grid step at the edge, up to 0.1 % of V_B there with a 2 nm grid.
DISK_SUBPIXEL sets the number of quadrature points per grid step along the radius and along the
edge."""
import numpy as np

from kpfm_bem.sample.charge.base import ChargeType, register


def _lagrange4(t):
    """Cubic Lagrange weights of the nodes -1, 0, 1, 2 at 0 <= t < 1 (shape (..., 4))."""
    return np.stack([-t*(t-1)*(t-2)/6, (t+1)*(t-1)*(t-2)/2, -(t+1)*t*(t-2)/2, (t+1)*t*(t-1)/6], -1)


def disk_on_grid(x0, y0, radius, sigma0, gx0, gy0, dx, dy, nx, ny, per_step=1):
    """Disk on the grid of nodes (gx0 + i dx, gy0 + j dy), i < nx, j < ny (nm): flat node indices
    j nx + i and the density (C/m^2) to multiply by the node area, from the polar rule (see the
    module docstring).  Quadrature points within two nodes of the grid border are dropped."""
    n = max(1, int(per_step)); h = min(abs(dx), abs(dy))
    nr = max(4, int(np.ceil(n*radius/h))); nt = 4*max(8, int(np.ceil(n*2*np.pi*radius/h/4)))
    g, w = np.polynomial.legendre.leggauss(nr)
    rho = 0.5*radius*(g+1.0); wr = 0.5*radius*w*rho*(2*np.pi/nt)        # area weights (nm^2)
    th = 2*np.pi*(np.arange(nt)+0.5)/nt
    X = (x0+rho[:, None]*np.cos(th)[None]).ravel(); Y = (y0+rho[:, None]*np.sin(th)[None]).ravel()
    q = np.repeat(wr, nt)/(dx*dy)                                        # fraction of a node area
    fx = (X-gx0)/dx; fy = (Y-gy0)/dy
    i = np.floor(fx).astype(np.int64); j = np.floor(fy).astype(np.int64)
    ok = (i >= 1) & (i <= nx-3) & (j >= 1) & (j <= ny-3)
    i, j, q, fx, fy = i[ok], j[ok], q[ok], fx[ok], fy[ok]
    wx = _lagrange4(fx-i); wy = _lagrange4(fy-j)
    idx = []; val = []
    for a in range(4):
        for b in range(4):
            idx.append((j-1+a)*nx+(i-1+b)); val.append(q*wy[:, a]*wx[:, b])
    idx = np.concatenate(idx); val = np.concatenate(val)
    u, inv = np.unique(idx, return_inverse=True)
    return u, float(sigma0)*np.bincount(inv, weights=val, minlength=len(u))


def _disk_args(cfg):
    return (float(cfg["charge_x_nm"]), float(cfg["charge_y_nm"]), float(cfg["charge_radius_nm"]),
            float(cfg["sigma0_C_m2"]))


@register
class Disk(ChargeType):
    NAME = "disk"
    DESCRIPTION = "uniform disk of density SIGMA0_C_M2 and radius CHARGE_RADIUS_NM"
    USES = ("charge_x_nm", "charge_y_nm", "sigma0_C_m2", "charge_radius_nm", "disk_subpixel")

    def density(self, ctx, Xg, Yg):
        x0, y0, R, s0 = _disk_args(ctx["cfg"])
        return s0*(((Xg-x0)**2+(Yg-y0)**2) <= R**2)

    def grid_density(self, ctx, Xg, Yg, xk, yk):
        """The disk on the regular grid of the points Xg, Yg (a meshgrid), by the polar rule."""
        Xg = np.asarray(Xg, float); Yg = np.asarray(Yg, float); ny, nx = Xg.shape
        dx = float(Xg[0, 1]-Xg[0, 0]) if nx > 1 else float(xk[1]-xk[0])
        dy = float(Yg[1, 0]-Yg[0, 0]) if ny > 1 else float(yk[1]-yk[0])
        idx, rho = disk_on_grid(*_disk_args(ctx["cfg"]), float(Xg[0, 0]), float(Yg[0, 0]), dx, dy, nx, ny,
                                int(ctx["cfg"]["disk_subpixel"]))
        out = np.zeros(nx*ny); out[idx] = rho
        return out.reshape(ny, nx)

    def projection(self, ctx, px_nm, py_nm, xk, yk, pixA):
        xk = np.asarray(xk, float); yk = np.asarray(yk, float)
        idx, rho = disk_on_grid(*_disk_args(ctx["cfg"]), float(px_nm)+xk[0], float(py_nm)+yk[0],
                                float(xk[1]-xk[0]), float(yk[1]-yk[0]), len(xk), len(yk),
                                int(ctx["cfg"]["disk_subpixel"]))
        keep = rho != 0.0
        return {"sparse": True, "idx": idx[keep].astype(np.int64), "rho": rho[keep], "pixel_area_m2": pixA}

    def cell_extent_nm(self, cfg):
        return float(cfg["charge_radius_nm"])
