# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Radial (ring) sample mesh of a flat or rough film, used as the fine reference mesh of the
validation against exact solutions (kpfm-bem validate exact)."""

from dataclasses import dataclass, asdict
import numpy as np
from kpfm_bem.bem import panels as bem


@dataclass(frozen=True)
class RadialMeshSettings:
    # Physical sample disk used by the electrostatic solve.
    sample_radius_nm: float = 1200.0

    # Roughness is untouched inside rough_inner_nm and is smoothly converted
    # to the local flat plane between rough_inner_nm and rough_outer_nm.
    rough_inner_nm: float = 150.0
    rough_outer_nm: float = 300.0

    # High-resolution core, r < rough_inner_nm.
    # Radial spacing is graded: very fine below the tip, then grows smoothly
    # to a moderate far-core spacing. Tangential resolution is controlled
    # independently so reducing the central radial step does NOT explode Nphi.
    inner_dr_min_nm: float = 2.0
    inner_dr_max_nm: float = 10.0
    inner_dr_growth: float = 1.30
    inner_tangential_nm: float = 12.0
    inner_nphi_max: int = 64

    # Taper annulus, rough_inner_nm <= r < rough_outer_nm.
    # It may be coarser because the perturbation is being driven smoothly to 0.
    taper_dr_nm: float = 30.0
    taper_azimuth_factor: float = 1.20
    taper_nphi_max: int = 36

    # Mesh outside the taper region (surface is exactly flat here).
    outer_dr_start_nm: float = 60.0
    outer_dr_max_nm: float = 200.0
    outer_growth: float = 1.50
    outer_azimuth_factor: float = 1.50
    outer_nphi_max: int = 16

    nphi_min: int = 8
    nphi_multiple: int = 4

    # Optional central refinement.  All zeros give the L0 production
    # schedule.  Higher mesh levels are created
    # by adaptive_level_settings() and only refine the central rough region.
    fine_core_radius_nm: float = 0.0
    fine_dr_min_nm: float = 1.0
    fine_dr_max_nm: float = 4.0
    fine_dr_growth: float = 1.20
    fine_tangential_nm: float = 4.0
    fine_nphi_max: int = 128
    ultra_core_radius_nm: float = 0.0
    ultra_dr_min_nm: float = 0.5
    ultra_dr_max_nm: float = 1.5
    ultra_dr_growth: float = 1.15
    ultra_tangential_nm: float = 2.0
    ultra_nphi_max: int = 128

    # Experimental raster policy.  The default never invents roughness outside
    # the image: the complete rough_outer circle must lie inside the AFM frame.
    raster_edge_policy: str = "require_margin"

    def validate(self):
        if not (0 < self.rough_inner_nm < self.rough_outer_nm < self.sample_radius_nm):
            raise ValueError(
                "Need 0 < rough_inner_nm < rough_outer_nm < sample_radius_nm"
            )
        for v in [self.inner_dr_min_nm, self.inner_dr_max_nm, self.inner_tangential_nm,
                  self.taper_dr_nm, self.outer_dr_start_nm, self.outer_dr_max_nm]:
            if v <= 0:
                raise ValueError("Mesh spacings must be positive")
        if self.inner_dr_max_nm < self.inner_dr_min_nm:
            raise ValueError("inner_dr_max_nm must be >= inner_dr_min_nm")
        if self.inner_dr_growth < 1:
            raise ValueError("inner_dr_growth must be >= 1")
        if self.outer_growth < 1:
            raise ValueError("outer_growth must be >= 1")
        if not (0 <= self.fine_core_radius_nm <= self.rough_inner_nm):
            raise ValueError("fine_core_radius_nm outside allowed range")
        if not (0 <= self.ultra_core_radius_nm <= self.fine_core_radius_nm):
            raise ValueError("ultra_core_radius_nm outside allowed range")
        for v in [self.fine_dr_min_nm, self.fine_dr_max_nm, self.fine_tangential_nm,
                  self.ultra_dr_min_nm, self.ultra_dr_max_nm, self.ultra_tangential_nm]:
            if v <= 0:
                raise ValueError("adaptive mesh spacings must be positive")
        if self.fine_dr_max_nm < self.fine_dr_min_nm or self.ultra_dr_max_nm < self.ultra_dr_min_nm:
            raise ValueError("adaptive dr_max must be >= dr_min")
        if self.fine_dr_growth < 1 or self.ultra_dr_growth < 1:
            raise ValueError("adaptive mesh growth factors must be >= 1")
        return self

    def to_dict(self):
        return asdict(self)


DEFAULT_RADIAL_SETTINGS = RadialMeshSettings()


def _stitch_rings(faces, lower, upper):
    """Conforming zipper triangulation between concentric rings."""
    na = len(lower)
    nb = len(upper)
    i = 0
    j = 0
    eps = 1e-12

    while i < na or j < nb:
        ai = (i+1)/na if i < na else np.inf
        bj = (j+1)/nb if j < nb else np.inf

        a0 = lower[i % na]
        b0 = upper[j % nb]

        if abs(ai-bj) < eps:
            a1 = lower[(i+1) % na]
            b1 = upper[(j+1) % nb]
            faces.append([a0,a1,b1])
            faces.append([a0,b1,b0])
            i += 1
            j += 1
        elif ai < bj:
            a1 = lower[(i+1) % na]
            faces.append([a0,a1,b0])
            i += 1
        else:
            b1 = upper[(j+1) % nb]
            faces.append([a0,b1,b0])
            j += 1


def _round_multiple(x, multiple=4, minimum=8, maximum=40):
    n = int(np.rint(float(x)/multiple)*multiple)
    return int(np.clip(max(n, minimum), minimum, maximum))


def _balanced_graded_intervals(total_m, dmin_m, dmax_m, growth):
    """Graded positive intervals that sum exactly to ``total_m``.

    The step grows geometrically from dmin to dmax. If the final remainder
    would create a very thin annulus, the last interval and the remainder are
    split evenly. This avoids sliver rings without sacrificing the fine apex
    resolution.
    """
    L=float(total_m); dmin=float(dmin_m); dmax=float(dmax_m); q=float(growth)
    if L <= 0 or dmin <= 0 or dmax <= 0 or dmax < dmin or q < 1:
        raise ValueError("invalid graded-interval parameters")
    out=[]; used=0.0; d=dmin
    while used + d < L - 1e-18:
        out.append(d); used += d; d=min(d*q,dmax)
    rem=L-used
    if out and rem < 0.55*out[-1]:
        combo=out.pop()+rem
        out.extend([0.5*combo,0.5*combo])
    elif rem > 1e-18:
        out.append(rem)
    # enforce exact endpoint against accumulated floating-point error
    if out:
        out[-1] += L-sum(out)
    return out


def _ring_schedule(settings: RadialMeshSettings):
    s=settings.validate()
    R=float(s.sample_radius_nm)*1e-9
    rough_inner=float(s.rough_inner_nm)*1e-9
    rough_outer=float(s.rough_outer_nm)*1e-9

    rings=[]
    r=0.0

    # L0 production schedule (MESH_MODE="fixed").
    if float(s.fine_core_radius_nm) <= 0.0 and float(s.ultra_core_radius_nm) <= 0.0:
        inner_steps=_balanced_graded_intervals(
            rough_inner,
            float(s.inner_dr_min_nm)*1e-9,
            float(s.inner_dr_max_nm)*1e-9,
            float(s.inner_dr_growth),
        )
        target_inner=max(float(s.inner_tangential_nm)*1e-9,1e-18)
        for d in inner_steps:
            r2=r+d
            nphi=_round_multiple(
                2*np.pi*r2/target_inner,
                multiple=int(s.nphi_multiple),
                minimum=int(s.nphi_min),
                maximum=int(s.inner_nphi_max),
            )
            rings.append((r2,d,nphi))
            r=r2
    else:
        # Central refinement family.  Refinement is local to
        # the rough inner region; taper and far field keep the L0
        # schedule.  ultra_core is retained for forward compatibility although
        # the current sphere L0-L3 family uses only fine_core.
        fine_radius=min(float(s.fine_core_radius_nm)*1e-9,rough_inner)
        ultra_radius=min(float(s.ultra_core_radius_nm)*1e-9,fine_radius)
        if ultra_radius > 1e-18:
            for d in _balanced_graded_intervals(
                ultra_radius,float(s.ultra_dr_min_nm)*1e-9,
                float(s.ultra_dr_max_nm)*1e-9,float(s.ultra_dr_growth)):
                r2=r+d
                nphi=_round_multiple(
                    2*np.pi*r2/max(float(s.ultra_tangential_nm)*1e-9,1e-18),
                    multiple=int(s.nphi_multiple),minimum=int(s.nphi_min),
                    maximum=int(s.ultra_nphi_max))
                rings.append((r2,d,nphi)); r=r2
        remaining=max(fine_radius-r,0.0)
        if remaining > 1e-18:
            for d in _balanced_graded_intervals(
                remaining,float(s.fine_dr_min_nm)*1e-9,
                float(s.fine_dr_max_nm)*1e-9,float(s.fine_dr_growth)):
                r2=r+d
                nphi=_round_multiple(
                    2*np.pi*r2/max(float(s.fine_tangential_nm)*1e-9,1e-18),
                    multiple=int(s.nphi_multiple),minimum=int(s.nphi_min),
                    maximum=int(s.fine_nphi_max))
                rings.append((r2,d,nphi)); r=r2
        remaining=max(rough_inner-r,0.0)
        if remaining > 1e-18:
            for d in _balanced_graded_intervals(
                remaining,float(s.inner_dr_min_nm)*1e-9,
                float(s.inner_dr_max_nm)*1e-9,float(s.inner_dr_growth)):
                r2=r+d
                nphi=_round_multiple(
                    2*np.pi*r2/max(float(s.inner_tangential_nm)*1e-9,1e-18),
                    multiple=int(s.nphi_multiple),minimum=int(s.nphi_min),
                    maximum=int(s.inner_nphi_max))
                rings.append((r2,d,nphi)); r=r2

    # Smooth taper annulus.
    taper_dr=float(s.taper_dr_nm)*1e-9
    target_taper=max(taper_dr*float(s.taper_azimuth_factor),1e-18)
    while r < rough_outer-1e-18:
        d=min(taper_dr,R-r)
        r2=r+d
        nphi=_round_multiple(
            2*np.pi*r2/target_taper,
            multiple=int(s.nphi_multiple),minimum=int(s.nphi_min),
            maximum=int(s.taper_nphi_max))
        rings.append((r2,d,nphi)); r=r2

    # Coarse flat far field (refining it does not change V).
    dr=float(s.outer_dr_start_nm)*1e-9
    drmax=float(s.outer_dr_max_nm)*1e-9
    while r < R-1e-18:
        d=min(dr,R-r)
        r2=r+d
        target=max(d*float(s.outer_azimuth_factor),1e-18)
        nphi=_round_multiple(
            2*np.pi*r2/target,
            multiple=int(s.nphi_multiple),minimum=int(s.nphi_min),
            maximum=int(s.outer_nphi_max))
        rings.append((r2,d,nphi)); r=r2
        dr=min(dr*float(s.outer_growth),drmax)
    return rings


# Sphere refinement policy of the validated fixed-vs-adaptive benchmark.  This changes only the sample mesh.
_ADAPTIVE_SPHERE_LEVEL_FACTORS=(0.50,1.0/3.0,0.25)


_ADAPTIVE_MIN_TANGENTIAL_NM=2.5


_ADAPTIVE_MIN_DR_MAX_NM=2.0


_ADAPTIVE_MIN_DR_MIN_NM=0.75


_ADAPTIVE_FINE_DR_GROWTH=1.18


_ADAPTIVE_FINE_NPHI_HARD_MAX=256


def adaptive_level_settings(base: RadialMeshSettings, level: int, tip_radius_nm: float):
    """Return the validated sphere sample mesh level.

    L0 is exactly ``base`` with no central refinement.  L1-L3 refine only the
    central sample region.  For the stable default geometry the family is
    2488/3512/4512/6072 faces and 36/48/54/60 rings.
    """
    from dataclasses import replace
    level=int(level)
    if level < 0 or level > 3:
        raise ValueError("adaptive mesh level must be 0..3")
    if level == 0:
        return replace(base,fine_core_radius_nm=0.0,ultra_core_radius_nm=0.0)
    radius_nm=min(float(base.rough_inner_nm),4.0*float(tip_radius_nm))
    fac=float(_ADAPTIVE_SPHERE_LEVEL_FACTORS[level-1])
    tang=max(_ADAPTIVE_MIN_TANGENTIAL_NM,float(base.inner_tangential_nm)*fac)
    drmax=max(_ADAPTIVE_MIN_DR_MAX_NM,0.75*tang)
    drmin=max(_ADAPTIVE_MIN_DR_MIN_NM,0.20*tang)
    mult=max(int(base.nphi_multiple),1)
    nneed=int(np.ceil(2*np.pi*radius_nm/max(tang,1e-12)))
    nneed=int(np.ceil(nneed/mult)*mult)
    ncap=min(_ADAPTIVE_FINE_NPHI_HARD_MAX,max(int(base.inner_nphi_max),nneed))
    return replace(
        base,
        fine_core_radius_nm=radius_nm,
        fine_dr_min_nm=drmin,
        fine_dr_max_nm=drmax,
        fine_dr_growth=_ADAPTIVE_FINE_DR_GROWTH,
        fine_tangential_nm=tang,
        fine_nphi_max=ncap,
        ultra_core_radius_nm=0.0,
    )


def radial_surface_mesh(base_z, height_fn, settings: RadialMeshSettings, rings=None):
    """Conforming radial graph mesh with separate inner/outer resolution
    (or an explicit ring schedule, e.g. from scaled_ring_schedule)."""
    ringspec=_ring_schedule(settings) if rings is None else rings
    xy=[(0.0,0.0)]
    rings=[]
    ring_meta=[]

    for r,dr,nphi in ringspec:
        angles=2*np.pi*np.arange(nphi)/nphi
        ring=[]
        for a in angles:
            ring.append(len(xy))
            xy.append((r*np.cos(a),r*np.sin(a)))
        rings.append(ring)
        ring_meta.append((float(r),int(nphi),float(dr)))

    xy=np.asarray(xy,float)
    h=np.asarray(height_fn(xy[:,0],xy[:,1]),float)
    if h.shape != (len(xy),):
        h=np.broadcast_to(h,(len(xy),)).astype(float)
    vertices=np.column_stack([xy[:,0],xy[:,1],float(base_z)+h])

    faces=[]
    first=rings[0]
    for j in range(len(first)):
        faces.append([0,first[j],first[(j+1)%len(first)]])
    for lower,upper in zip(rings[:-1],rings[1:]):
        _stitch_rings(faces,lower,upper)
    faces=np.asarray(faces,int)

    tri,cent,area,normals=bem.triangle_geometry(vertices,faces)
    flip=normals[:,2] < 0
    if np.any(flip):
        faces[flip]=faces[flip][:,[0,2,1]]

    meta={
        "mesh_type":"local_roughness_radial",
        "n_vertices":int(len(vertices)),
        "n_faces":int(len(faces)),
        "n_rings":int(len(rings)),
        "ring_meta":ring_meta,
        **settings.to_dict(),
    }
    return vertices,faces,meta


def build_radial_sample(base_thickness, eps_r, height_fn,
                    settings=DEFAULT_RADIAL_SETTINGS, z_plane=0.0, rings=None):
    """Build a BEM cache with the piecewise radial mesh."""
    settings=settings.validate()
    eps1=bem.EPS0
    eps2=float(eps_r)*bem.EPS0
    lam=bem.dielectric_lambda(eps1,eps2)

    sv,sf,meta=radial_surface_mesh(
        z_plane+float(base_thickness),height_fn,settings,rings=rings
    )
    stri,sc,sa,sn=bem.triangle_geometry(sv,sf)
    S_ss,K_ss=bem.build_single_and_normal_blocks(
        sc,sn,stri,sa,z_plane,
        singular_same_mesh=True,same_surface=True
    )
    A_ss=np.eye(len(sf))+2.0*lam*K_ss

    return {
        "base_thickness":float(base_thickness),
        "eps_r":float(eps_r),
        "height_fn":height_fn,
        "patch_length":2*float(settings.sample_radius_nm)*1e-9,
        "patch_n":None,
        "z_plane":float(z_plane),
        "lambda":lam,
        "surface_vertices":sv,
        "surface_faces":sf,
        "surface_triangles":stri,
        "surface_centroids":sc,
        "surface_areas":sa,
        "surface_normals":sn,
        "K_ss":K_ss,
        "S_ss":S_ss,
        "A_ss":A_ss,
        "sample_mesh_meta":meta,
    }


def make_local_flat_height(h_p_m):
    hp=float(h_p_m)
    def fn(xm,ym):
        return np.zeros(np.broadcast(np.asarray(xm),np.asarray(ym)).shape)+hp
    return fn
