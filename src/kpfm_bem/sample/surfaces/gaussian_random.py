# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Gaussian random surface: white noise filtered by a Gaussian of width SURFACE_SCALE_NM, zero mean
and rms SURFACE_AMPLITUDE_NM, on the TOPOGRAPHY_NX x TOPOGRAPHY_NY raster (RANDOM_SEED)."""
import numpy as np

from kpfm_bem.sample.surfaces.base import Surface, register


@register
class GaussianRandom(Surface):
    NAME = "gaussian_random"
    DESCRIPTION = "Gaussian random raster of correlation length s and rms A"
    ANALYTIC = False
    USES = ("amplitude_nm", "scale_nm", "seed")

    def raster(self, shape, lx_nm, ly_nm, p):
        from scipy.ndimage import gaussian_filter
        ny, nx = shape
        dx = float(lx_nm)/nx
        dy = float(ly_nm)/ny
        rng = np.random.default_rng(int(p["seed"]))
        z = rng.normal(size=shape)
        sig = max(float(p["scale_nm"])/max(dx, dy), 0.5)
        z = gaussian_filter(z, sig, mode='reflect')
        z -= z.mean()
        z /= z.std() + 1e-300
        return float(p["amplitude_nm"])*z
