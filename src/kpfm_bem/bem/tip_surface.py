# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Tip mesh for a given tip-sample distance and its curved (exact-surface) quadrature operands."""

import numpy as np
from kpfm_bem.bem import panels as bem
from kpfm_bem.bem import curved as curved_tip
from kpfm_bem.bem import tip_mesh as revolution_tip
from kpfm_bem.tips import get_tip, tip_profile


def _tip_mesh_state(sample, physics, tip_dz_m):
    """Moving conductor mesh at one vertical shift, with exact-surface quadrature.

    The tip (any type of kpfm_bem.tips) is meshed by the
    size-field revolution generator (src/kpfm_bem/bem/tip_mesh.py).  The flat triangles only parametrize the true surface:
    quadrature points, weights, collocation points and panel areas are those
    of the curved panels (src/kpfm_bem/bem/curved.py).  The curved geometry is identical
    at every scan point up to a vertical translation, so it is built once with
    the interface at z=0 and translated.
    """
    geometry=physics.get("tip_geometry","sphere")
    R=float(physics["tip_radius_nm"])*1e-9
    gap=float(physics["gap_nm"])*1e-9
    z_plane=float(sample["z_plane"])
    hfn=sample["height_fn"]
    # "tip_surface_h" (optional): height of the surface under the tip, which sets
    # the tip position independently of the sample geometry (the flat
    # reference of the pair lies at the mean height 0 while the tip stays at
    # h_p + gap, with exactly the same, translated, tip mesh as the rough solve)
    if sample.get("tip_surface_h") is not None:
        local_h=float(sample["tip_surface_h"])
    else:
        local_h=float(np.asarray(hfn(np.asarray(0.0),np.asarray(0.0))))
    local_surface_z=z_plane+float(sample["base_thickness"])+local_h

    get_tip(geometry)                          # unknown geometry: stop with the available ones
    # apex size scales with the minimum tip-sample distance at the NOMINAL
    # tip position (the stencil states share one mesh), capped at 0.25 R
    if "tip_h_apex_rel" in physics:
        h_apex_rel=float(physics["tip_h_apex_rel"])
    else:
        dmin=_min_tip_surface_distance(sample,R,gap,local_surface_z)
        # Round d_min DOWN to a geometric ladder (2**(1/16) ~ 4.4% steps
        # below the gap): the apex is never coarser than the rule asks,
        # and a scan reuses a handful of cached curved tip geometries
        # instead of rebuilding one per point (~0.2 s each).
        dmin=gap*2.0**(np.floor(16.0*np.log2(dmin/gap)+1e-9)/16.0)
        h_apex_rel=min(float(physics.get("tip_h_apex_gap",0.25))*dmin,0.25*R)/R
    tv,tf,meta=revolution_tip.revolution_tip_mesh(
        tip_profile(geometry,R,physics),R,gap+float(tip_dz_m),local_surface_z,
        h_apex_rel=h_apex_rel,
        kappa=float(physics.get("tip_kappa",0.25)),
        beta=float(physics.get("tip_beta",0.8)),
        gap_cap=_tip_gap_cap(physics,h_apex_rel,R),
        far_growth=physics.get("tip_far_growth"),
    )

    ttri,tc,ta,_tn=bem.triangle_geometry(tv,tf)
    p_ref=physics
    if meta.get("mesh_type")=="revolution":
        p_ref=dict(physics,tip_h_apex_rel=float(meta["h_apex"])/R)
    key=_curved_tip_key(p_ref,geometry,R,gap+float(tip_dz_m))
    ref=_CURVED_TIP_CACHE.pop(key,None)        # LRU: re-inserted as most recent
    if ref is None:
        ref=_build_curved_tip_reference(p_ref,geometry,R,gap+float(tip_dz_m))
        if len(_CURVED_TIP_CACHE)>=32:
            _CURVED_TIP_CACHE.pop(next(iter(_CURVED_TIP_CACHE)))
    _CURVED_TIP_CACHE[key]=ref
    dz=np.array([0.0,0.0,local_surface_z])
    if ref["triangles"].shape!=ttri.shape or not np.allclose(ref["triangles"]+dz,ttri,rtol=0,atol=1e-15):
        raise RuntimeError("cached curved-tip geometry does not match the tip mesh")
    geom=dict(ref)
    geom.update({"qp":ref["qp"]+dz,"x":ref["x"]+dz,"triangles":ttri})
    return {
        "tip_triangles":ttri,
        "tip_centroids":geom["x"],
        "tip_areas":geom["areas"],
        "tip_curved":geom,
        "n_tip":int(len(tf)),
        "local_surface_z":local_surface_z,
        "mesh_meta":meta,
    }


_CURVED_TIP_CACHE={}


def _tip_gap_cap(physics, h_apex_rel, R):
    """(fraction, d_min) for revolution_tip's local-separation size cap; d_min is
    the (rounded) minimum tip-sample distance the apex size was derived from."""
    frac=physics.get("tip_gap_frac",0.5)
    if frac is None:
        return None
    dmin=float(h_apex_rel)*float(R)/float(physics.get("tip_h_apex_gap",0.25))
    return (float(frac),dmin)


def _min_tip_surface_distance(sample, R, gap, local_surface_z):
    """Minimum distance between the nominal spherical apex and the sample.

    Uses the sample mesh vertices within 2R laterally of the tip axis; on a
    flat sample it equals the gap.  Over rough surfaces the closest approach
    can be lateral and smaller than the vertical gap.
    """
    v=sample.get("surface_vertices")
    if v is None:
        return float(gap)
    v=np.asarray(v,float)
    near=np.hypot(v[:,0],v[:,1])<=2.0*R
    if not np.any(near):
        return float(gap)
    c=np.array([0.0,0.0,local_surface_z+gap+R])
    d=np.linalg.norm(v[near]-c,axis=1)-R
    return float(max(min(float(d.min()),float(gap)),1e-3*R))


def _curved_tip_key(physics,geometry,R,gap_m):
    keys=("tip_h_apex_rel","tip_kappa","tip_beta","tip_gap_frac","tip_far_growth")+tuple(sorted(get_tip(geometry).OPTIONS))
    return (geometry,float(R),float(gap_m))+tuple(str(physics.get(k)) for k in keys)


def _build_curved_tip_reference(physics,geometry,R,gap_m):
    """Curved tip geometry with the dielectric interface at z=0."""
    hrel=float(physics["tip_h_apex_rel"])
    prof=tip_profile(geometry,R,physics)
    tv,tf,meta=revolution_tip.revolution_tip_mesh(
        prof,R,gap_m,0.0,h_apex_rel=hrel,
        kappa=float(physics.get("tip_kappa",0.25)),beta=float(physics.get("tip_beta",0.8)),
        gap_cap=_tip_gap_cap(physics,hrel,R),far_growth=physics.get("tip_far_growth"))
    return curved_tip.curved_tip_geometry(tv,tf,prof.shifted_surfaces(gap_m),scale=R)


def _curved_tip_operands(sample, st):
    """Prepared curved-tip quadrature data shared by the assembly paths."""
    geom=st["tip_curved"]
    z_plane=float(sample["z_plane"])
    qpt=np.ascontiguousarray(geom["qp"],dtype=np.float64)
    return {
        "x":np.ascontiguousarray(geom["x"],dtype=np.float64),
        "qpt":qpt,
        "qpti":np.ascontiguousarray(bem.reflect_in_plane(qpt,z_plane),dtype=np.float64),
        "wt4":np.ascontiguousarray(geom["wq"]/(4.0*np.pi),dtype=np.float64),
        "self_free":np.ascontiguousarray(geom["self_free"],dtype=np.float64),
        "near":(geom["near_rows"],geom["near_cols"],geom["near_dS"]),
    }
