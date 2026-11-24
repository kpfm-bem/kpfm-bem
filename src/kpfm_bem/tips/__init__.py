# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Tip geometries (bodies of revolution).  TIP_GEOMETRY selects a registered type; see base.py for
how to add one."""
from kpfm_bem.tips.base import (Profile, TipGeometry, available_tips, get_tip, register, resolve_tip,
                                tip_profile)
from kpfm_bem.tips import sphere, sphere_cone          # noqa: F401  (register the built-in tips)

__all__ = ["Profile", "TipGeometry", "available_tips", "get_tip", "register", "resolve_tip", "tip_profile"]
