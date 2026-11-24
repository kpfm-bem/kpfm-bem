# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Simple analytic surfaces: flat, Gaussian bumps and valleys, sinusoids, ridges and trenches."""
import numpy as np

from kpfm_bem.sample.surfaces.base import CenteredSurface, register


@register
class Flat(CenteredSurface):
    NAME = "flat"
    DESCRIPTION = "h = 0"
    USES = ()

    def shape_fn(self, xs, ys, A, s, lam, shape):
        return np.zeros(shape, float)


@register
class GaussianBump(CenteredSurface):
    NAME = "gaussian_bump"
    DESCRIPTION = "A exp(-r^2/2 s^2) about the centre"
    USES = CenteredSurface.USES+("scale_nm",)

    def shape_fn(self, xs, ys, A, s, lam, shape):
        return A*np.exp(-0.5*(xs*xs+ys*ys)/s**2)


@register
class GaussianValley(CenteredSurface):
    NAME = "gaussian_valley"
    DESCRIPTION = "-A exp(-r^2/2 s^2) about the centre"
    USES = CenteredSurface.USES+("scale_nm",)

    def shape_fn(self, xs, ys, A, s, lam, shape):
        return -A*np.exp(-0.5*(xs*xs+ys*ys)/s**2)


@register
class Sine1D(CenteredSurface):
    NAME = "sine1d"
    DESCRIPTION = "A cos(2 pi x/lambda)"
    USES = CenteredSurface.USES+("wavelength_nm",)

    def shape_fn(self, xs, ys, A, s, lam, shape):
        return A*np.cos(2*np.pi*xs/lam) + np.zeros(shape, float)


@register
class Sine2D(CenteredSurface):
    NAME = "sine2d"
    DESCRIPTION = "A cos(2 pi x/lambda) cos(2 pi y/lambda)"
    USES = CenteredSurface.USES+("wavelength_nm",)

    def shape_fn(self, xs, ys, A, s, lam, shape):
        return A*np.cos(2*np.pi*xs/lam)*np.cos(2*np.pi*ys/lam)


@register
class Ridge(CenteredSurface):
    NAME = "ridge"
    DESCRIPTION = "A exp(-x^2/2 s^2), along y"
    USES = CenteredSurface.USES+("scale_nm",)

    def shape_fn(self, xs, ys, A, s, lam, shape):
        return A*np.exp(-0.5*(xs/s)**2) + np.zeros(shape, float)


@register
class Trench(CenteredSurface):
    NAME = "trench"
    DESCRIPTION = "-A exp(-x^2/2 s^2), along y"
    USES = CenteredSurface.USES+("scale_nm",)

    def shape_fn(self, xs, ys, A, s, lam, shape):
        return -A*np.exp(-0.5*(xs/s)**2) + np.zeros(shape, float)


@register
class DoubleBump(CenteredSurface):
    NAME = "double_bump"
    DESCRIPTION = "two Gaussian bumps at (-70, 0) and (90, 30) nm from the centre (heights A, 0.8 A)"
    USES = CenteredSurface.USES+("scale_nm",)

    def shape_fn(self, xs, ys, A, s, lam, shape):
        z = A*np.exp(-0.5*(((xs+70.0)**2)+ys*ys)/s**2)
        z += 0.8*A*np.exp(-0.5*(((xs-90.0)**2)+(ys-30.0)**2)/(0.8*s)**2)
        return z
