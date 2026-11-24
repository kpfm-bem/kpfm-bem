# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Gaussian density SIGMA0_C_M2 exp(-r^2/2 s^2), s = CHARGE_SCALE_NM, at (CHARGE_X_NM, CHARGE_Y_NM)."""
import numpy as np

from kpfm_bem.sample.charge.base import _GAUSS_SUPPORT, ChargeType, register


@register
class Gaussian(ChargeType):
    NAME = "gaussian"
    DESCRIPTION = "Gaussian density SIGMA0_C_M2 exp(-r^2/2 s^2), s = CHARGE_SCALE_NM"
    USES = ("charge_x_nm", "charge_y_nm", "sigma0_C_m2", "charge_scale_nm")

    def density(self, ctx, Xg, Yg):
        cfg = ctx["cfg"]
        x0 = float(cfg["charge_x_nm"]); y0 = float(cfg["charge_y_nm"])
        s0 = float(cfg["sigma0_C_m2"])
        return s0*np.exp(-0.5*((Xg-x0)**2+(Yg-y0)**2)/float(cfg["charge_scale_nm"])**2)

    def support(self, cfg):
        return 0.0, _GAUSS_SUPPORT*float(cfg["charge_scale_nm"])

    def cell_extent_nm(self, cfg):
        return 6*float(cfg["charge_scale_nm"])
