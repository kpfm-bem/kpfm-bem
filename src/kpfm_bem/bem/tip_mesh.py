# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Size-field-driven triangular meshes for axisymmetric probes.

The probe surface is a body of revolution described by its meridian profile
(r(s), z(s)), parametrized by arc length s from the apex (z = 0 at the apex,
+z upwards); the profiles of the tip types are in src/kpfm_bem/tips/.

Element size follows the size field
    h(s) = min(h_apex + kappa * s,  beta * rho(s),  h_edge + kappa * |s - s_e|)
with rho the local principal radius of curvature in the azimuthal direction
(R on the sphere, r/cos(theta) on the cone, infinite on the lid).  The linear
growth makes the number of rings grow only logarithmically with probe length;
the curvature cap keeps the panels small enough relative to the local
curvature; the last term refines towards every kink s_e of the profile (e.g.
the cone/lid edge), where the conductor charge density is singular.  Rings are spaced by (sqrt(3)/2) h and carry n_phi = 2 pi r / h
vertices, alternate rings are rotated by half a step, and consecutive rings
are stitched by angular advancing, giving nearly equilateral triangles.
Profile junctions (sphere/cone, cone/lid) always carry a ring, so every
triangle lies on a single analytic surface (needed by the curved quadrature).
All vertices lie exactly on the surface.
"""
import numpy as np

_C = np.sqrt(3.0)/2.0


def _size(profile, s, h_apex, kappa, beta, h_edge=None):
    r, z, rho, kind = profile.at(s)
    s_cap = getattr(profile, "s_cap", 0.0)
    fg = getattr(profile, "far_growth", None)
    if fg is not None and z > fg[0]:
        # far from the sample (z above fg[0]): faster growth and looser
        # curvature cap; there the probe charge hardly depends on the
        # sample roughness (same in both solves of a DeltaV pair)
        kappa, beta = max(kappa, fg[1]), max(beta, fg[2])
    h = min(h_apex+kappa*max(0.0, s-s_cap), beta*rho)
    gc = getattr(profile, "gap_cap", None)
    if gc is not None:
        # never larger than a fraction of the local probe-sample separation
        # d + z(s) (z measured from the apex): keeps the probe panels facing
        # the sample resolved at small gaps, where z(s) ~ s^2/2R grows slowly
        h = min(h, gc[0]*(gc[1]+z))
    if h_edge is not None:
        for se in profile.kinks:
            h = min(h, h_edge+kappa*abs(s-se))
    return h


def _ring_positions(profile, h_apex, kappa, beta, h_edge=None):
    """Arc-length positions of rings (excluding apex and closing pole)."""
    pos = []
    for k, (s0, s1, kind, fn) in enumerate(profile.segments):
        last = k == len(profile.segments)-1
        steps = []
        s = s0
        while True:
            h = _size(profile, s, h_apex, kappa, beta, h_edge)
            h = _size(profile, min(s+0.5*_C*h, s1), h_apex, kappa, beta, h_edge)   # midpoint estimate
            ds = _C*h
            if s+ds >= s1:
                break
            steps.append(ds)
            s += ds
        rem = s1-(s0+sum(steps))
        if steps and rem < 0.5*steps[-1]:
            comb = steps.pop()+rem
            steps.extend([0.5*comb, 0.5*comb])
        else:
            steps.append(rem)
        cum = s0+np.cumsum(steps)
        cum[-1] = s1
        pos.extend(cum.tolist())
    if profile.top_closed:
        pos = pos[:-1]                # the last position is the closing pole/lid centre
    return np.asarray(pos)


def _stitch_by_angle(faces, lower, upper, ph_l, ph_u):
    """Conforming triangulation between two rings with arbitrary phases."""
    na, nb = len(lower), len(upper)
    A = ph_l+2*np.pi*np.arange(na+1)/na
    k0 = int(np.round((ph_l-ph_u)*nb/(2*np.pi)))
    B = ph_u+2*np.pi*(np.arange(nb+1)+k0)/nb
    i = j = 0
    while i < na or j < nb:
        adv_lower = (j >= nb) or (i < na and A[i+1] <= B[j+1])
        if adv_lower:
            faces.append([lower[i % na], lower[(i+1) % na], upper[(j+k0) % nb]])
            i += 1
        else:
            faces.append([lower[i % na], upper[(j+1+k0) % nb], upper[(j+k0) % nb]])
            j += 1


def revolution_mesh(profile, h_apex, kappa=0.25, beta=0.6, nphi_min=6, h_edge=None, s_cap=0.0,
                    gap_cap=None, far_growth=None):
    """Vertices (apex at origin, +z up) and faces with outward orientation.

    s_cap: arc length from the apex over which the size is held at h_apex
    (uniformly resolved apex cap, for non-axisymmetric fields over rough
    surfaces where the closest approach is displaced from the pole)."""
    profile.s_cap = float(s_cap)
    profile.gap_cap = gap_cap
    profile.far_growth = far_growth
    s_rings = _ring_positions(profile, h_apex, kappa, beta, h_edge)
    verts = [[0.0, 0.0, 0.0]]
    vs = [0.0]
    faces = []
    rings, phases = [], []
    for k, s in enumerate(s_rings):
        r, z, rho, kind = profile.at(s)
        h = _size(profile, s, h_apex, kappa, beta, h_edge)
        n = max(nphi_min, int(np.round(2*np.pi*r/h)))
        ph = (0.5*2*np.pi/n) if (k % 2) else 0.0
        ids = list(range(len(verts), len(verts)+n))
        ang = ph+2*np.pi*np.arange(n)/n
        verts.extend(np.column_stack([r*np.cos(ang), r*np.sin(ang), np.full(n, z)]).tolist())
        vs.extend([s]*n)
        rings.append(ids); phases.append(ph)
    first = rings[0]
    for a in range(len(first)):
        faces.append([0, first[(a+1) % len(first)], first[a]])
    for a in range(len(rings)-1):
        _stitch_by_angle(faces, rings[a], rings[a+1], phases[a], phases[a+1])
    if profile.top_closed:
        r_end, z_end, _, _ = profile.at(profile.L)
        top = len(verts)
        verts.append([0.0, 0.0, z_end]); vs.append(profile.L)
        last = rings[-1]
        for a in range(len(last)):
            faces.append([last[a], last[(a+1) % len(last)], top])
    v = np.asarray(verts); f = np.asarray(faces, int); vs = np.asarray(vs)

    # outward orientation from the meridian normal (z'(s), -r'(s)) at the face's mean s
    tri = v[f]
    cr = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    c = tri.mean(axis=1)
    sm = vs[f].mean(axis=1)
    out = np.empty_like(c)
    for idx, s in enumerate(sm):
        ds = 1e-6*profile.L
        r0, z0, _, _ = profile.at(max(s-ds, 0.0)); r1, z1, _, _ = profile.at(min(s+ds, profile.L))
        dr, dz = r1-r0, z1-z0
        rho = np.hypot(c[idx, 0], c[idx, 1])
        er = c[idx, :2]/rho if rho > 0 else np.zeros(2)
        out[idx] = [dz*er[0], dz*er[1], -dr]
    bad = np.einsum("ij,ij->i", cr, out) < 0
    f[bad] = f[bad][:, [0, 2, 1]]
    meta = {"mesh_type": "revolution", "n_faces": int(len(f)), "n_rings": int(len(rings)),
            "h_apex": float(h_apex), "kappa": float(kappa), "beta": float(beta),
            "h_edge": (None if h_edge is None else float(h_edge)), "s_cap": float(s_cap)}
    meta.update(getattr(profile, "meta", {}))
    return v, f, meta


def revolution_tip_mesh(profile, radius, gap, interface_z, h_apex_rel, kappa, beta,
                        h_edge_rel=None, cap_deg=0.0, gap_cap=None, far_growth=None):
    """Positioned probe mesh (SI units) of a tip profile (kpfm_bem.tips): apex at interface_z + gap."""
    R = float(radius)
    prof = profile
    s_cap = R*np.deg2rad(float(cap_deg))
    if len(prof.segments) > 1:
        s_cap = min(s_cap, prof.segments[0][1])          # cap limited to the apex segment
    v, f, meta = revolution_mesh(prof, h_apex_rel*R, kappa, beta,
                                 h_edge=(None if h_edge_rel is None else h_edge_rel*R), s_cap=s_cap,
                                 gap_cap=gap_cap, far_growth=far_growth)
    shift = float(interface_z)+float(gap)
    v = v+np.array([0.0, 0.0, shift])
    for k in ("join_z", "top_z", "cap_center_z"):
        if k in meta:
            meta[k] += shift
    return v, f, meta
