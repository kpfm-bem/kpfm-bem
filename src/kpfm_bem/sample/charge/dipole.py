# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Two Gaussians of opposite sign (+ at +x) separated by DIPOLE_SEPARATION_NM along x, each of
width CHARGE_SCALE_NM and peak SIGMA0_C_M2, centred on (CHARGE_X_NM, CHARGE_Y_NM)."""
import numpy as np

from kpfm_bem.sample.charge.base import _GAUSS_SUPPORT, ChargeType, register


@register
class Dipole(ChargeType):
    NAME = "dipole"
    DESCRIPTION = "+/- Gaussian pair separated by DIPOLE_SEPARATION_NM along x"
    USES = ("charge_x_nm", "charge_y_nm", "sigma0_C_m2", "charge_scale_nm", "dipole_separation_nm")

    def density(self, ctx, Xg, Yg):
        cfg = ctx["cfg"]
        x0 = float(cfg["charge_x_nm"]); y0 = float(cfg["charge_y_nm"])
        s0 = float(cfg["sigma0_C_m2"])
        a = 0.5*float(cfg["dipole_separation_nm"]); sc = float(cfg["charge_scale_nm"])
        return s0*(np.exp(-0.5*((Xg-x0-a)**2+(Yg-y0)**2)/sc**2)
                   - np.exp(-0.5*((Xg-x0+a)**2+(Yg-y0)**2)/sc**2))

    def support(self, cfg):
        return 0.5*float(cfg["dipole_separation_nm"]), _GAUSS_SUPPORT*float(cfg["charge_scale_nm"])

    def cell_extent_nm(self, cfg):
        return 0.5*float(cfg.get("dipole_separation_nm", 0.0))+6*float(cfg["charge_scale_nm"])
