# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Spherical apex of radius TIP_RADIUS_NM, tangent cone of half-angle CONE_HALF_ANGLE_DEG and vertical
length CONE_LENGTH_NM above the tangency point, and a top closure CONE_TOP:
    "round" (default): spherical cap tangent to the cone, no edge anywhere;
    "lid"            : flat disk (its edge is a kink).
The cone length matters: FM converges with it (V_FM changes ~8% from 150 nm to 20 um, <0.04%
beyond 10 um for R = 15 nm); AM keeps changing (long range: cone and cantilever).
"""
import numpy as np

from kpfm_bem.tips.base import Profile, TipGeometry, register, sphere_segment


@register
class SphereCone(TipGeometry):
    NAME = "sphere_cone"
    DESCRIPTION = "curved sphere+cone with rounded top, size-field ring mesh"
    OPTIONS = {"cone_half_angle_deg": 15.0, "cone_length_nm": 10000.0, "cone_top": "round"}
    OPTION_DOCS = {"cone_half_angle_deg": "half-angle of the cone (degrees)",
                   "cone_length_nm": "vertical length of the cone above the apex sphere (nm); FM needs ~5-10 um",
                   "cone_top": '"round" (cap tangent to the cone) or "lid" (flat disk)'}
    ADVANCED = ("cone_top",)
    ALIASES = {"sphere_cone_lid": {"cone_top": "lid"}}

    def validate(self, cfg):
        err = []
        if float(self.option(cfg, "cone_length_nm")) <= 0:
            err.append("CONE_LENGTH_NM must be > 0 for sphere_cone")
        if not (0 < float(self.option(cfg, "cone_half_angle_deg")) < 89):
            err.append("CONE_HALF_ANGLE_DEG must lie between 0 and 89 degrees")
        if str(self.option(cfg, "cone_top")) not in ("round", "lid"):
            err.append("CONE_TOP must be 'round' or 'lid'")
        return err

    def auto_sample_radius_nm(self, cfg):
        # beyond the quadtree the surface stays at the local height h_p, and the cone's AM
        # response to that disk decays slowly (10 um cone, 3 nm bump: AM 0.22% at 1200 nm,
        # 0.025% at 4800 nm, <0.01% at 9600 nm)
        return max(1200.0, float(self.option(cfg, "cone_length_nm")))

    def axisymmetric_domain_radius_nm(self, params, default_nm):
        # the interface must extend well beyond the cone height
        return max(float(default_nm), 5.0*float(self.option(params, "cone_length_nm")))

    def profile(self, radius_m, params):
        R = radius_m
        th = np.deg2rad(float(self.option(params, "cone_half_angle_deg")))
        cone_length = float(self.option(params, "cone_length_nm"))*1e-9
        top = str(self.option(params, "cone_top"))
        phi_j = 0.5*np.pi-th
        s_j = R*phi_j
        r_j, z_j = R*np.sin(phi_j), R-R*np.cos(phi_j)
        slant = cone_length/np.cos(th)
        r_top = r_j+cone_length*np.tan(th)
        z_top = z_j+cone_length
        cone = lambda u: (r_j+u*np.sin(th), z_j+u*np.cos(th), (r_j+u*np.sin(th))/np.cos(th))
        segs = [(0.0, s_j, "sphere", sphere_segment(R)), (s_j, s_j+slant, "cone", cone)]
        surfs = [("sphere", R, R, 0.0, z_j), ("cone", r_j, z_j, float(np.tan(th)), z_j, z_top)]
        meta = {"join_radius": r_j, "join_z": z_j, "top_radius": r_top, "top_z": z_top}
        if top == "lid":
            lid = lambda u: (r_top-u, z_top, np.inf)
            segs.append((s_j+slant, s_j+slant+r_top, "lid", lid)); surfs.append(("plane", z_top))
            return Profile(segs, surfs, top_closed=True, kinks=(s_j+slant,), meta=meta)
        # spherical cap tangent to the cone at the top (radius r_top/cos(theta), centre on the axis)
        rc = r_top/np.cos(th)
        zc = z_top+rc*np.sin(th)
        a0 = 0.5*np.pi+th                        # polar angle (from +z) of the tangency point
        cap = lambda u: (rc*np.sin(a0-u/rc), zc+rc*np.cos(a0-u/rc), rc)
        s0 = s_j+slant
        segs.append((s0, s0+rc*a0, "cap", cap)); surfs.append(("sphere", zc, rc, z_top, zc+rc))
        meta.update({"cap_radius": rc, "cap_center_z": zc})
        return Profile(segs, surfs, top_closed=True, meta=meta)
