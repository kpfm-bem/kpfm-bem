# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Tip geometries: conducting bodies of revolution described by a piecewise meridian profile.

A tip type is a subclass of TipGeometry decorated with @register.  It declares its own
configuration options (OPTIONS: config key -> default), checks them (validate) and builds the
meridian profile from the apex upwards: analytic segments, each one an arc of a circle centred
on the axis (part of a sphere) or a straight line (part of a cone, a cylinder or a flat disk).
Everything else is derived from the profile and needs no change for a new tip:
    bem/tip_mesh.py      the size-field triangle mesh of the surface of revolution;
    bem/curved.py        the exact-surface quadrature (projection of every panel onto its segment);
    bem/axisymmetric.py  the meridian of the axisymmetric flat-film solver.
Profile corners (kinks) are refined by both meshes: the charge density is singular there.

To add a tip: write tips/<name>.py with a registered subclass and import it in tips/__init__.py.
"""
import numpy as np

_REGISTRY = {}
_ALIASES = {}


class Profile:
    """Meridian profile r(s), z(s) by arc length s from the apex (z = 0 at the apex, +z up).

    segments : [(s0, s1, kind, fn)], fn(u) -> (r, z, rho) at u = s - s0, with rho the azimuthal
               principal radius of curvature (r/cos of the slope; inf on a flat disk); fn must
               accept scalars and numpy arrays of u (the axisymmetric solver evaluates arrays);
    surfaces : one analytic surface per segment, for the exact-surface quadrature:
               ("sphere", z_centre, radius, z_lo, z_hi)          circle centred on the axis,
               ("cone", r_ref, z_ref, tan_half_angle, z_lo, z_hi)  r = r_ref + (z - z_ref) tan,
               ("plane", z)                                      flat disk (panels are exact);
    top_closed : the profile ends on the axis (pole or disk centre);
    kinks      : arc lengths of the corners of the profile;
    meta       : geometric data reported with the mesh (lengths in m, z from the apex)."""

    def __init__(self, segments, surfaces, top_closed, kinks=(), meta=None):
        if len(segments) != len(surfaces):
            raise ValueError("one surface per profile segment")
        self.segments = segments
        self.surfaces = surfaces
        self.kinks = tuple(kinks)
        self.L = segments[-1][1]
        self.top_closed = top_closed
        self.meta = dict(meta or {})

    def shifted_surfaces(self, dz):
        """The segment surfaces translated by dz along the axis (apex at z = dz)."""
        out = []
        for srf in self.surfaces:
            if srf[0] == "sphere":
                out.append(("sphere", srf[1]+dz, srf[2], srf[3]+dz, srf[4]+dz))
            elif srf[0] == "cone":
                out.append(("cone", srf[1], srf[2]+dz, srf[3], srf[4]+dz, srf[5]+dz))
            else:
                out.append(("plane", srf[1]+dz))
        return out

    def at(self, s):
        for s0, s1, kind, fn in self.segments:
            if s <= s1+1e-15*self.L:
                return fn(min(max(s, s0), s1)-s0)+(kind,)
        s0, s1, kind, fn = self.segments[-1]
        return fn(s1-s0)+(kind,)


class TipGeometry:
    """Base class of the tip types.  Subclasses set NAME, DESCRIPTION, OPTIONS (config keys in
    lower case -> default values, in the config units nm and degrees) and ALIASES (other names
    -> option overrides), and implement profile()."""
    NAME = None
    DESCRIPTION = ""
    OPTIONS = {}
    OPTION_DOCS = {}            # config key -> one-line documentation (configuration templates)
    ADVANCED = ()               # options shown only in the advanced template
    ALIASES = {}

    def option(self, params, key):
        v = params.get(key)
        return self.OPTIONS[key] if v is None else v

    def validate(self, cfg):
        """Error messages for invalid options (empty list when valid)."""
        return []

    def profile(self, radius_m, params):
        """Profile of a tip of apex radius radius_m (m); params: dict with the options."""
        raise NotImplementedError

    def auto_sample_radius_nm(self, cfg):
        """Radius of the sample quadtree for BEM_SAMPLE_RADIUS_NM = "auto"."""
        return 1200.0

    def axisymmetric_domain_radius_nm(self, params, default_nm):
        """Radius of the film interface of the axisymmetric flat-film solver."""
        return default_nm


def register(cls):
    tip = cls()
    if tip.NAME in _REGISTRY:
        raise ValueError(f"tip geometry {tip.NAME!r} registered twice")
    _REGISTRY[tip.NAME] = tip
    for alias, over in tip.ALIASES.items():
        _ALIASES[alias] = (tip.NAME, dict(over))
    return cls


def available_tips():
    return tuple(sorted(_REGISTRY))


def resolve_tip(name, params=None):
    """(tip, params) for a tip name or alias; an alias adds its option overrides to params."""
    name = str(name)
    params = dict(params or {})
    if name in _ALIASES:
        base, over = _ALIASES[name]
        params.update(over)
        name = base
    if name not in _REGISTRY:
        raise ValueError(f"unknown TIP_GEOMETRY {name!r}; available: {', '.join(available_tips())}")
    return _REGISTRY[name], params


def get_tip(name):
    return resolve_tip(name)[0]


def tip_profile(name, radius_m, params):
    tip, params = resolve_tip(name, params)
    return tip.profile(float(radius_m), params)


def sphere_segment(R):
    """Spherical apex segment of radius R from the apex (z = 0) up to polar angle s/R."""
    return lambda u: (R*np.sin(u/R), R-R*np.cos(u/R), R)
