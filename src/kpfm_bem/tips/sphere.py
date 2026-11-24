# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Spherical tip of radius TIP_RADIUS_NM."""
import numpy as np

from kpfm_bem.tips.base import Profile, TipGeometry, register, sphere_segment


@register
class Sphere(TipGeometry):
    NAME = "sphere"
    DESCRIPTION = "curved sphere, size-field ring mesh (apex panels = 0.25 x minimum tip-sample distance)"

    def profile(self, radius_m, params):
        R = radius_m
        return Profile([(0.0, np.pi*R, "sphere", sphere_segment(R))],
                       [("sphere", R, R, 0.0, 2.0*R)], top_closed=True)
