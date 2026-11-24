# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Synthetic topographies (SURFACE_TYPE); see base.py for how to add one."""
from kpfm_bem.sample.surfaces.base import (CenteredSurface, Surface, available_surfaces, get_surface,
                                           register, surface_params)
from kpfm_bem.sample.surfaces import analytic, composite, gaussian_random    # noqa: F401  (register)

__all__ = ["CenteredSurface", "Surface", "available_surfaces", "get_surface", "register", "surface_params"]
