# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Point charge POINT_Q_E (elementary charges) at (CHARGE_X_NM, CHARGE_Y_NM).  Full BEM only."""
import numpy as np

from kpfm_bem.bem import sample_mesh as pm
from kpfm_bem.sample.charge.base import QE, ChargeType, register


def _grid_bilinear_point_projection(xk, yk, x_nm, y_nm, Q_C):
    """Exact adjoint of RegularGridInterpolator for one point charge.

    Returns the same four-node bilinear weights as the sequence
    raster-kernel -> RegularGridInterpolator, but as a sparse projected charge
    vector.  This therefore removes work, not resolution.
    """
    x=np.asarray(xk,float); y=np.asarray(yk,float)
    xx=float(x_nm); yy=float(y_nm)
    if xx < x[0] or xx > x[-1] or yy < y[0] or yy > y[-1]:
        return np.empty(0,np.int64), np.empty(0,float)

    ix=int(np.searchsorted(x,xx,side="right")-1)
    iy=int(np.searchsorted(y,yy,side="right")-1)
    if ix >= len(x)-1:
        ix=len(x)-2; fx=1.0
    else:
        fx=(xx-x[ix])/(x[ix+1]-x[ix])
    if iy >= len(y)-1:
        iy=len(y)-2; fy=1.0
    else:
        fy=(yy-y[iy])/(y[iy+1]-y[iy])

    nodes=np.asarray([
        iy*len(x)+ix,
        iy*len(x)+(ix+1),
        (iy+1)*len(x)+ix,
        (iy+1)*len(x)+(ix+1),
    ],dtype=np.int64)
    weights=np.asarray([
        (1.0-fx)*(1.0-fy),
        fx*(1.0-fy),
        (1.0-fx)*fy,
        fx*fy,
    ],float)
    keep=weights != 0.0
    pixA=(float(x[1]-x[0])*1e-9)*(float(y[1]-y[0])*1e-9)
    rho=float(Q_C)*weights[keep]/pixA
    return nodes[keep],rho


@register
class Point(ChargeType):
    NAME = "point"
    DESCRIPTION = "point charge POINT_Q_E e at (CHARGE_X_NM, CHARGE_Y_NM)"
    USES = ("charge_x_nm", "charge_y_nm", "point_q_e")
    POINT = True

    def grid_density(self, ctx, Xg, Yg, xk, yk):
        return None

    def projection(self, ctx, px_nm, py_nm, xk, yk, pixA):
        cfg = ctx["cfg"]
        offx=float(cfg["charge_x_nm"])-float(px_nm)
        offy=float(cfg["charge_y_nm"])-float(py_nm)
        idx,rho=_grid_bilinear_point_projection(
            xk,yk,offx,offy,float(cfg["point_q_e"])*QE
        )
        return {"sparse":True,"idx":idx,"rho":rho,"pixel_area_m2":pixA}

    def block_charges(self, ctx, blocks, origin_m):
        cfg = ctx["cfg"]
        Q = np.zeros(len(blocks))
        j = pm.locate(blocks, [[float(cfg["charge_x_nm"])*1e-9, float(cfg["charge_y_nm"])*1e-9]], origin_m)[0]
        if j >= 0:
            Q[j] = float(cfg["point_q_e"])*QE
        return Q

    def cell_extent_nm(self, cfg):
        raise NotImplementedError("first order: point charges are not supported (use a small disk)")
