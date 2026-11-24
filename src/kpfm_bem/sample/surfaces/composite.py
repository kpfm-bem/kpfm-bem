# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Sum of analytic surfaces (SURFACE_TYPE = "composite"), each a dict of SURFACE_COMPONENTS such as
{"type": "gaussian_bump", "amplitude_nm": 3.0, "scale_nm": 15.0, "center_x_nm": 0.0, "center_y_nm": 0.0};
missing parameters are taken from the SURFACE_* settings."""
import numpy as np

from kpfm_bem.sample.surfaces.base import Surface, get_surface, register


@register
class Composite(Surface):
    NAME = "composite"
    ALIASES = ("sum",)
    DESCRIPTION = "sum of the analytic SURFACE_COMPONENTS"
    USES = ("components",)

    def height(self, x, y, p):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        comps = list(p.get("components") or [])
        if not comps:
            raise ValueError("Composite surface requires SURFACE_COMPONENTS")
        z = np.zeros(np.broadcast(x, y).shape, float)
        for comp in comps:
            srf = get_surface(comp.get("type", comp.get("kind", "flat")))
            if not srf.ANALYTIC:
                raise ValueError(f"Surface {srf.NAME!r} is not analytic")
            q = {k: comp.get(k, float(p[k])) for k in ("amplitude_nm", "scale_nm", "wavelength_nm",
                                                        "center_x_nm", "center_y_nm")}
            q["components"] = None
            z += srf.height(x, y, q)
        return z
