#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Panel geometry, quadrature and singular integrals of the 3D BEM (Numba-accelerated).

Triangle geometry and degree-5 Dunavant quadrature, the single-layer and normal-derivative
blocks with the grounded-plane image (G_D(r, r') = G(r, r') - G(r, r'^*), G = 1/(4 pi r)),
their compiled versions (src/kpfm_bem/bem/panels_accel.py), the optional adaptive near-panel quadrature, the
dielectric jump factor lambda = (eps2 - eps1)/(eps2 + eps1) and the exact sphere-plane
capacitance series used by the tests.
"""

from __future__ import annotations
import numpy as np

EPS0 = 8.8541878128e-12


# ----------------------------------------------------------------------
# Green functions
# ----------------------------------------------------------------------


def reflect_in_plane(points: np.ndarray, z_plane: float = 0.0) -> np.ndarray:
    """Mirror points through z=z_plane."""
    p = np.array(points, dtype=float, copy=True)
    p[..., 2] = 2.0 * z_plane - p[..., 2]
    return p


# ----------------------------------------------------------------------
# Sphere triangular mesh (icosphere)
# ----------------------------------------------------------------------


def triangle_geometry(vertices, faces):
    tri = vertices[faces]
    centroids = tri.mean(axis=1)
    cr = np.cross(tri[:,1] - tri[:,0], tri[:,2] - tri[:,0])
    areas = 0.5 * np.linalg.norm(cr, axis=1)
    normals = cr / np.linalg.norm(cr, axis=1)[:, None]
    return tri, centroids, areas, normals


# 7-point Dunavant degree-5 quadrature on a triangle.
# Weights are normalized to sum to one, so panel_area * sum(w*f)
# approximates the surface integral.
_BARY = np.array([
    [1/3, 1/3, 1/3],
    [0.059715871789770, 0.470142064105115, 0.470142064105115],
    [0.470142064105115, 0.059715871789770, 0.470142064105115],
    [0.470142064105115, 0.470142064105115, 0.059715871789770],
    [0.797426985353087, 0.101286507323456, 0.101286507323456],
    [0.101286507323456, 0.797426985353087, 0.101286507323456],
    [0.101286507323456, 0.101286507323456, 0.797426985353087],
], dtype=float)
_WTRI = np.array([
    0.225000000000000,
    0.132394152788506, 0.132394152788506, 0.132394152788506,
    0.125939180544827, 0.125939180544827, 0.125939180544827,
], dtype=float)


# ----------------------------------------------------------------------
# Constant-element collocation BEM: conducting sphere + grounded plane
# ----------------------------------------------------------------------


def sphere_plane_capacitance_exact(radius, gap, eps=EPS0,
                                   tol=1e-15, max_terms=100000):
    """
    Exact sphere-grounded-plane capacitance:
      C = 4*pi*eps*R*sinh(alpha) sum_{n>=1} 1/sinh(n alpha)
      cosh(alpha) = 1 + d/R
    """
    alpha = np.arccosh(1.0 + gap/radius)
    s = 0.0
    for n in range(1, max_terms + 1):
        x = n * alpha
        # Stable large-x asymptotic, avoiding overflow in sinh.
        term = 2.0*np.exp(-x) if x > 40 else 1.0/np.sinh(x)
        s += term
        if term < tol:
            break
    return 4*np.pi*eps*radius*np.sinh(alpha)*s


# ----------------------------------------------------------------------
# Planar dielectric interface mesh and coupled reduced BEM
# ----------------------------------------------------------------------


def triangle_quadrature_points(triangles: np.ndarray):
    """Return degree-5 Dunavant quadrature points (ntri,nq,3)."""
    return np.einsum("qa,nad->nqd", _BARY, triangles)


# ----------------------------------------------------------------------
# Analytic finite-film checks
# ----------------------------------------------------------------------

def dielectric_lambda(eps1, eps2):
    return (eps2 - eps1) / (eps2 + eps1)


# ----------------------------------------------------------------------
# Multi-position AM scan, locality and reduced-basis analysis (v0.5)
# ----------------------------------------------------------------------


# ==========================================================================
# v0.8 near-singular adaptive quadrature override
# ==========================================================================

# Save the original vectorized degree-5 implementations for A/B comparisons.
# Pure-NumPy degree-5 blocks: the fallback of the compiled versions (set_numba_bem(False)).
def self_integral_green_free_at_centroid(triangle, order=24):
    """
    Integral over a triangle of 1/(4*pi*|r-r0|), with r0 the centroid.

    The triangle is split into three subtriangles having r0 as a vertex.
    A Duffy radial transform cancels the 1/r singularity analytically.
    Only a smooth 1-D Gauss-Legendre quadrature remains.
    """
    p = triangle.mean(axis=0)
    gx, gw = np.polynomial.legendre.leggauss(order)
    v = 0.5 * (gx + 1.0)
    w = 0.5 * gw

    value = 0.0
    for a, b in ((triangle[0], triangle[1]),
                 (triangle[1], triangle[2]),
                 (triangle[2], triangle[0])):
        A = a - p
        B = b - p
        jac_prefactor = np.linalg.norm(np.cross(A, B))
        direction = (1-v)[:,None] * A + v[:,None] * B
        value += (jac_prefactor / (4*np.pi)
                  * np.sum(w / np.linalg.norm(direction, axis=1)))
    return value


def _build_single_layer_block_numpy_degree5(obs_points: np.ndarray,
                             src_triangles: np.ndarray,
                             src_areas: np.ndarray,
                             z_plane: float = 0.0,
                             singular_same_mesh: bool = False,
                             self_quad_order: int = 24):
    """Build S_ij = int_{panel j} G_D(obs_i,r') dS'."""
    obs_points = np.asarray(obs_points, float)
    qp = triangle_quadrature_points(src_triangles)
    qp_img = reflect_in_plane(qp, z_plane)
    m = len(obs_points)
    n = len(src_triangles)
    S = np.empty((m, n), float)

    self_free = None
    if singular_same_mesh:
        if m != n:
            raise ValueError("singular_same_mesh requires same number of obs/panels")
        self_free = np.array([
            self_integral_green_free_at_centroid(t, self_quad_order)
            for t in src_triangles
        ])

    for i, obs in enumerate(obs_points):
        rd = np.linalg.norm(qp - obs, axis=2)
        ri = np.linalg.norm(qp_img - obs, axis=2)
        if singular_same_mesh:
            rd[i, :] = 1.0
        vals = (1.0/(4*np.pi))*(1.0/rd - 1.0/ri)
        row = src_areas * np.sum(vals * _WTRI[None, :], axis=1)
        if singular_same_mesh:
            image_vals = 1.0/(4*np.pi*np.linalg.norm(qp_img[i] - obs, axis=1))
            row[i] = self_free[i] - src_areas[i]*np.dot(_WTRI, image_vals)
        S[i] = row
    return S


def _build_normal_derivative_block_numpy_degree5(obs_points: np.ndarray,
                                  obs_normals: np.ndarray,
                                  src_triangles: np.ndarray,
                                  src_areas: np.ndarray,
                                  z_plane: float = 0.0,
                                  same_surface: bool = False,
                                  include_image: bool = True):
    r"""Build D'_ij = int n_obs . grad_obs G(obs_i,r') dS'.

    If include_image=True, G is the Dirichlet Green function
        G_D = G_free - G_image
    for a grounded plane at z=z_plane.

    For same_surface=True the principal-value free-space self-panel term
    is set *explicitly* to zero.  With constant flat triangles and
    centroid collocation this is exact for the panel itself:
        n_i . (r_i-r') = 0  on panel i.
    The +/- 1/2 jump of the normal derivative of the single-layer
    potential is NOT part of this matrix; it is kept analytically in the
    dielectric equation.  Neighboring panels carry the curvature effect.

    This is the correct constant-element collocation interpretation for an
    arbitrary piecewise-planar rough graph surface.
    """
    obs_points = np.asarray(obs_points, float)
    obs_normals = np.asarray(obs_normals, float)
    qp = triangle_quadrature_points(src_triangles)
    qp_img = reflect_in_plane(qp, z_plane) if include_image else None
    m = len(obs_points)
    n = len(src_triangles)
    if same_surface and m != n:
        raise ValueError("same_surface=True requires one collocation point per source panel")
    D = np.empty((m, n), float)

    for i, (obs, normal) in enumerate(zip(obs_points, obs_normals)):
        rvec = obs[None,None,:] - qp
        rd = np.linalg.norm(rvec, axis=2)

        if same_surface:
            # The Dunavant rule contains the panel centroid, so the self row
            # includes one formal 0/0 point.  The whole free-space self-panel
            # PV contribution is exactly zero for a flat constant panel.
            rd[i, :] = 1.0

        # grad_obs G_free = -(obs-src)/(4*pi*R^3)
        gd = -np.einsum("nqd,d->nq", rvec, normal)/(4*np.pi*rd**3)

        if same_surface:
            # Principal-value free-space self panel.  Set it explicitly
            # instead of relying on cancellation of the numerator.
            gd[i, :] = 0.0

        if include_image:
            rimg = obs[None,None,:] - qp_img
            ri = np.linalg.norm(rimg, axis=2)
            gi = -np.einsum("nqd,d->nq", rimg, normal)/(4*np.pi*ri**3)
            vals = gd - gi
        else:
            vals = gd

        D[i] = src_areas * np.sum(vals * _WTRI[None,:], axis=1)

    return D

# Optional compiled assembly.  This changes only where the degree-5 loops run,
# not the quadrature or BEM equations.  Disable with
# KPFM_BEM_NUMBA=0 for reproducibility checks.
import os as _os
try:
    from kpfm_bem.bem import panels_accel as _bem_accel
    _NUMBA_DEGREE5_AVAILABLE = bool(_bem_accel.available())
except Exception:
    _bem_accel = None
    _NUMBA_DEGREE5_AVAILABLE = False

_USE_NUMBA_DEGREE5 = (
    _NUMBA_DEGREE5_AVAILABLE and
    _os.environ.get("KPFM_BEM_NUMBA", "1").strip().lower()
    not in ("0", "false", "no", "off")
)

# Fused sample-only assembly. This changes only loop organization; the BEM
# equations and quadrature are identical to the separate S_ss and D'_ss path.
_USE_FUSED_SAMPLE_ASSEMBLY = True


# Reciprocal-distance form of the fused sample-only kernel (algebraically
# equivalent).  The direct kernel remains available for regression tests.
def set_reciprocal_sample_kernel(enabled=True):
    if _bem_accel is None:
        return False
    return bool(_bem_accel.set_reciprocal_sample_kernel(enabled))

def reciprocal_sample_kernel_enabled():
    if _bem_accel is None:
        return False
    return bool(_bem_accel.reciprocal_sample_kernel_enabled())

# Reciprocal-distance form of the analytic moving-tip derivative kernels.
def set_reciprocal_tip_derivative_kernel(enabled=True):
    if _bem_accel is None:
        return False
    return bool(_bem_accel.set_reciprocal_tip_derivative_kernel(enabled))

def reciprocal_tip_derivative_kernel_enabled():
    if _bem_accel is None:
        return False
    return bool(_bem_accel.reciprocal_tip_derivative_kernel_enabled())

def set_numba_bem(enabled=True, threads=None):
    """Enable/disable compiled degree-5 BEM assembly at runtime."""
    global _USE_NUMBA_DEGREE5
    _USE_NUMBA_DEGREE5 = bool(enabled) and _NUMBA_DEGREE5_AVAILABLE
    if _USE_NUMBA_DEGREE5 and threads is not None:
        _bem_accel.set_num_threads(int(threads))
    return {
        "available": _NUMBA_DEGREE5_AVAILABLE,
        "enabled": _USE_NUMBA_DEGREE5,
        "threads": (_bem_accel.set_num_threads(None)
                    if _NUMBA_DEGREE5_AVAILABLE else 1),
    }


def _build_single_layer_block_fast_degree5(
        obs_points, src_triangles, src_areas, z_plane=0.0,
        singular_same_mesh=False, self_quad_order=24):
    if not _USE_NUMBA_DEGREE5:
        return _build_single_layer_block_numpy_degree5(
            obs_points, src_triangles, src_areas, z_plane,
            singular_same_mesh, self_quad_order
        )
    obs_points=np.asarray(obs_points,float)
    src_triangles=np.asarray(src_triangles,float)
    src_areas=np.asarray(src_areas,float)
    qp=triangle_quadrature_points(src_triangles)
    qp_img=reflect_in_plane(qp,z_plane)
    self_free=None
    if singular_same_mesh:
        if len(obs_points) != len(src_triangles):
            raise ValueError(
                "singular_same_mesh requires same number of obs/panels"
            )
        self_free=_bem_accel.self_free_all(src_triangles,self_quad_order)
    return _bem_accel.single_layer_from_qp(
        obs_points,qp,qp_img,src_areas,_WTRI,
        singular_same_mesh=singular_same_mesh,self_free=self_free
    )

def build_single_and_normal_blocks(obs_points: np.ndarray,
                                   obs_normals: np.ndarray,
                                   src_triangles: np.ndarray,
                                   src_areas: np.ndarray,
                                   z_plane: float = 0.0,
                                   singular_same_mesh: bool = False,
                                   same_surface: bool = False,
                                   self_quad_order: int = 24):
    """Build sample S and D' together when the validated fast path permits.

    If fusion is disabled, Numba is disabled, or adaptive near-singular
    quadrature is enabled, this falls back to the original separate builders.
    """
    if (not _USE_FUSED_SAMPLE_ASSEMBLY) or (not _USE_NUMBA_DEGREE5) or _NEAR_QUAD["enabled"]:
        S = build_single_layer_block(
            obs_points, src_triangles, src_areas, z_plane,
            singular_same_mesh=singular_same_mesh,
            self_quad_order=self_quad_order,
        )
        D = build_normal_derivative_block(
            obs_points, obs_normals, src_triangles, src_areas, z_plane,
            same_surface=same_surface, include_image=True,
        )
        return S, D

    obs_points=np.asarray(obs_points,float)
    obs_normals=np.asarray(obs_normals,float)
    src_triangles=np.asarray(src_triangles,float)
    src_areas=np.asarray(src_areas,float)
    if same_surface and len(obs_points) != len(src_triangles):
        raise ValueError(
            "same_surface=True requires one collocation point per source panel"
        )
    if singular_same_mesh and len(obs_points) != len(src_triangles):
        raise ValueError(
            "singular_same_mesh requires same number of obs/panels"
        )
    qp=triangle_quadrature_points(src_triangles)
    qp_img=reflect_in_plane(qp,z_plane)
    self_free=None
    if singular_same_mesh:
        self_free=_bem_accel.self_free_all(src_triangles,self_quad_order)
    return _bem_accel.single_and_normal_from_qp(
        obs_points,obs_normals,qp,qp_img,src_areas,_WTRI,
        singular_same_mesh=singular_same_mesh,
        same_surface=same_surface,self_free=self_free
    )


def analytic_z_derivatives_available():
    return bool(_USE_NUMBA_DEGREE5 and (not _NEAR_QUAD["enabled"]))


def _build_normal_derivative_block_fast_degree5(
        obs_points, obs_normals, src_triangles, src_areas,
        z_plane=0.0, same_surface=False, include_image=True):
    if not _USE_NUMBA_DEGREE5:
        return _build_normal_derivative_block_numpy_degree5(
            obs_points, obs_normals, src_triangles, src_areas,
            z_plane, same_surface, include_image
        )
    obs_points=np.asarray(obs_points,float)
    obs_normals=np.asarray(obs_normals,float)
    src_triangles=np.asarray(src_triangles,float)
    src_areas=np.asarray(src_areas,float)
    if same_surface and len(obs_points) != len(src_triangles):
        raise ValueError(
            "same_surface=True requires one collocation point per source panel"
        )
    qp=triangle_quadrature_points(src_triangles)
    qp_img=(reflect_in_plane(qp,z_plane) if include_image
            else np.zeros_like(qp))
    return _bem_accel.normal_derivative_from_qp(
        obs_points,obs_normals,qp,qp_img,src_areas,_WTRI,
        same_surface=same_surface,include_image=include_image
    )

_build_single_layer_block_degree5 = _build_single_layer_block_fast_degree5
_build_normal_derivative_block_degree5 = _build_normal_derivative_block_fast_degree5

_NEAR_QUAD = {
    "enabled": True,
    "eta": 2.5,
    "max_depth": 6,
}

def set_near_quadrature(enabled=True, eta=2.5, max_depth=6):
    """Configure adaptive near-singular triangle quadrature globally."""
    _NEAR_QUAD["enabled"] = bool(enabled)
    _NEAR_QUAD["eta"] = float(eta)
    _NEAR_QUAD["max_depth"] = int(max_depth)


def _triangle_area(tri):
    return 0.5*np.linalg.norm(np.cross(tri[1]-tri[0], tri[2]-tri[0]))


def _triangle_center_radius(tri):
    c = np.mean(tri, axis=0)
    r = np.max(np.linalg.norm(tri-c, axis=1))
    return c, r


def _subdivide_triangle4(tri):
    """Split one triangle into four geometrically conforming children."""
    a, b, c = tri
    ab = 0.5*(a+b)
    bc = 0.5*(b+c)
    ca = 0.5*(c+a)
    return (
        np.array([a, ab, ca]),
        np.array([ab, b, bc]),
        np.array([ca, bc, c]),
        np.array([ab, bc, ca]),
    )


def _panel_is_near(obs, tri, eta):
    """Conservative bounding-sphere proximity test.

    Let a panel lie inside a sphere of radius r about its centroid c.
    The lower bound on the observer-to-panel distance is max(|obs-c|-r,0).
    Refine whenever that lower bound is less than eta*r.
    """
    c, r = _triangle_center_radius(tri)
    if r == 0.0:
        return False
    lower = max(np.linalg.norm(obs-c)-r, 0.0)
    return (lower/r) < eta


def _quad_single_layer_panel(obs, tri, z_plane=0.0):
    """Degree-5 Dunavant integral of G_D over one nonsingular triangle."""
    area = _triangle_area(tri)
    qp = np.einsum("qa,ad->qd", _BARY, tri)
    qpi = reflect_in_plane(qp, z_plane)
    rd = np.linalg.norm(qp-obs[None,:], axis=1)
    ri = np.linalg.norm(qpi-obs[None,:], axis=1)
    vals = (1.0/(4*np.pi))*(1.0/rd - 1.0/ri)
    return area*np.dot(_WTRI, vals)


def _quad_normal_panel(obs, normal, tri, z_plane=0.0, include_image=True):
    """Degree-5 Dunavant integral n_obs.grad_obs G_D over one panel."""
    area = _triangle_area(tri)
    qp = np.einsum("qa,ad->qd", _BARY, tri)
    r = obs[None,:]-qp
    rr = np.linalg.norm(r, axis=1)
    vals = -np.einsum("qd,d->q", r, normal)/(4*np.pi*rr**3)

    if include_image:
        qpi = reflect_in_plane(qp, z_plane)
        ri = obs[None,:]-qpi
        rri = np.linalg.norm(ri, axis=1)
        vi = -np.einsum("qd,d->q", ri, normal)/(4*np.pi*rri**3)
        vals = vals - vi
    return area*np.dot(_WTRI, vals)


def _adaptive_panel_integral(obs, tri, kernel, eta=2.5, max_depth=6,
                             depth=0):
    """Recursively integrate a near-singular, but nonsingular, panel.

    `kernel(obs, tri)` must return the integral over one triangle using the
    base Dunavant rule.  Only geometrically near children continue to refine.
    """
    if depth >= max_depth or not _panel_is_near(obs, tri, eta):
        return kernel(obs, tri)
    return sum(
        _adaptive_panel_integral(
            obs, child, kernel, eta, max_depth, depth+1
        )
        for child in _subdivide_triangle4(tri)
    )


def build_single_layer_block(obs_points: np.ndarray,
                             src_triangles: np.ndarray,
                             src_areas: np.ndarray,
                             z_plane: float = 0.0,
                             singular_same_mesh: bool = False,
                             self_quad_order: int = 24):
    """Adaptive version of S_ij = int_panel_j G_D(obs_i,r') dS'.

    Far interactions use the original vectorized degree-5 Dunavant rule.
    Only geometrically near nonsingular pairs are recomputed adaptively.
    The singular same-panel free-space contribution retains the exact
    Duffy treatment used in earlier validated versions.
    """
    # Start from the fast degree-5 matrix, including exact self panels.
    S = _build_single_layer_block_degree5(
        obs_points, src_triangles, src_areas, z_plane,
        singular_same_mesh, self_quad_order
    )
    if not _NEAR_QUAD["enabled"]:
        return S

    obs_points = np.asarray(obs_points, float)
    tri_cent = np.mean(src_triangles, axis=1)
    tri_rad = np.max(
        np.linalg.norm(src_triangles-tri_cent[:,None,:], axis=2), axis=1
    )
    eta = _NEAR_QUAD["eta"]
    max_depth = _NEAR_QUAD["max_depth"]

    for i, obs in enumerate(obs_points):
        dc = np.linalg.norm(tri_cent-obs[None,:], axis=1)
        lower = np.maximum(dc-tri_rad, 0.0)
        near = np.where(lower < eta*tri_rad)[0]
        for j in near:
            if singular_same_mesh and i == j:
                continue
            tri = src_triangles[j]
            kernel = lambda o, t: _quad_single_layer_panel(o, t, z_plane)
            S[i,j] = _adaptive_panel_integral(
                obs, tri, kernel, eta=eta, max_depth=max_depth
            )
    return S


def build_normal_derivative_block(obs_points: np.ndarray,
                                  obs_normals: np.ndarray,
                                  src_triangles: np.ndarray,
                                  src_areas: np.ndarray,
                                  z_plane: float = 0.0,
                                  same_surface: bool = False,
                                  include_image: bool = True):
    r"""Adaptive version of D'_ij = int n_obs.grad_obs G_D dS'.

    The free-space principal-value same-panel term remains exactly zero for
    constant triangular panels with centroid collocation.  The +/-1/2 jump
    remains external to K', exactly as in v0.3-v0.7.
    """
    D = _build_normal_derivative_block_degree5(
        obs_points, obs_normals, src_triangles, src_areas,
        z_plane, same_surface, include_image
    )
    if not _NEAR_QUAD["enabled"]:
        return D

    obs_points = np.asarray(obs_points, float)
    obs_normals = np.asarray(obs_normals, float)
    tri_cent = np.mean(src_triangles, axis=1)
    tri_rad = np.max(
        np.linalg.norm(src_triangles-tri_cent[:,None,:], axis=2), axis=1
    )
    eta = _NEAR_QUAD["eta"]
    max_depth = _NEAR_QUAD["max_depth"]

    for i, (obs, normal) in enumerate(zip(obs_points, obs_normals)):
        dc = np.linalg.norm(tri_cent-obs[None,:], axis=1)
        lower = np.maximum(dc-tri_rad, 0.0)
        near = np.where(lower < eta*tri_rad)[0]
        for j in near:
            if same_surface and i == j:
                # Preserve the earlier exact PV convention for the free part.
                # The image self contribution is smooth and the degree-5 rule
                # is already more than adequate for our present t >= O(10 nm).
                continue
            tri = src_triangles[j]
            kernel = lambda o, t: _quad_normal_panel(
                o, normal, t, z_plane, include_image
            )
            D[i,j] = _adaptive_panel_integral(
                obs, tri, kernel, eta=eta, max_depth=max_depth
            )
    return D


