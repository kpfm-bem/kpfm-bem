# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Synthetic topographies (TOPOGRAPHY_SOURCE = "synthetic", SURFACE_TYPE).

A surface type is a subclass of Surface decorated with @register.  Analytic surfaces implement
height(x, y, p): the height (nm) at arbitrary points (nm), used directly by the solvers as an
infinite sample whose far plane is its h = 0.  Raster surfaces (ANALYTIC = False) implement
raster(shape, lx_nm, ly_nm, p) and are then treated like a measured image (mean removed).
p holds the common parameters, from the SURFACE_* settings:
    amplitude_nm, scale_nm, wavelength_nm, center_x_nm, center_y_nm, seed, components.
USES lists the ones a surface reads (for the documentation and the configuration templates).

To add a surface: a registered subclass in a module of this package, imported in __init__.py.
"""
import numpy as np

_REGISTRY = {}


class Surface:
    NAME = None
    ALIASES = ()
    DESCRIPTION = ""
    ANALYTIC = True
    USES = ()

    def height(self, x, y, p):
        raise NotImplementedError

    def raster(self, shape, lx_nm, ly_nm, p):
        raise NotImplementedError


class CenteredSurface(Surface):
    """Analytic surface of the shifted coordinates xs = x - center_x_nm, ys = y - center_y_nm."""
    USES = ("amplitude_nm", "center_x_nm", "center_y_nm")

    def height(self, x, y, p):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        A = float(p["amplitude_nm"]); s = float(p["scale_nm"]); lam = float(p["wavelength_nm"])
        shape = np.broadcast(x, y).shape
        return self.shape_fn(x-float(p["center_x_nm"]), y-float(p["center_y_nm"]), A, s, lam, shape)

    def shape_fn(self, xs, ys, A, s, lam, shape):
        raise NotImplementedError


def register(cls):
    srf = cls()
    for name in (srf.NAME,)+tuple(srf.ALIASES):
        if name in _REGISTRY:
            raise ValueError(f"surface {name!r} registered twice")
        _REGISTRY[name] = srf
    return cls


def available_surfaces():
    return tuple(sorted(k for k, v in _REGISTRY.items() if v.NAME == k))


def get_surface(name):
    name = str(name).lower()
    if name not in _REGISTRY:
        raise ValueError(f"unknown SURFACE_TYPE {name!r}; available: {', '.join(available_surfaces())}")
    return _REGISTRY[name]


def surface_params(cfg):
    """Common parameters p of the synthetic surfaces from the configuration."""
    return {"amplitude_nm": cfg["surface_amplitude_nm"], "scale_nm": cfg["surface_scale_nm"],
            "wavelength_nm": cfg["surface_wavelength_nm"], "center_x_nm": cfg.get("surface_center_x_nm", 0.0),
            "center_y_nm": cfg.get("surface_center_y_nm", 0.0), "seed": cfg.get("random_seed", 3),
            "components": cfg.get("surface_components")}
