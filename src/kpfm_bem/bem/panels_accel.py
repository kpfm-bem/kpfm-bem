# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Optional Numba acceleration for dense degree-5 BEM panel assembly.

The routines here reproduce the existing Dunavant degree-5 matrix assembly
of bem/panels.py.  They do not change the quadrature or electrostatic
model; they only move the O(N_obs*N_panel*N_q) loops out of Python and into
compiled parallel loops.

If Numba is unavailable, callers should fall back to the NumPy implementation.
"""

from __future__ import annotations

import os
import numpy as np

try:
    import numba as _nb
    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _nb = None
    NUMBA_AVAILABLE = False

_FOUR_PI = 4.0*np.pi

if NUMBA_AVAILABLE:

    @_nb.njit(cache=True, parallel=True, fastmath=False, nogil=True)
    def _self_free_kernel(triangles, vnodes, vweights):
        n = triangles.shape[0]
        nv = vnodes.shape[0]
        out = np.empty(n, dtype=np.float64)
        for i in _nb.prange(n):
            # panel centroid
            px = (triangles[i,0,0]+triangles[i,1,0]+triangles[i,2,0])/3.0
            py = (triangles[i,0,1]+triangles[i,1,1]+triangles[i,2,1])/3.0
            pz = (triangles[i,0,2]+triangles[i,1,2]+triangles[i,2,2])/3.0
            val = 0.0
            for edge in range(3):
                ia = edge
                ib = (edge+1)%3
                ax = triangles[i,ia,0]-px
                ay = triangles[i,ia,1]-py
                az = triangles[i,ia,2]-pz
                bx = triangles[i,ib,0]-px
                by = triangles[i,ib,1]-py
                bz = triangles[i,ib,2]-pz
                cx = ay*bz-az*by
                cy = az*bx-ax*bz
                cz = ax*by-ay*bx
                jac = (cx*cx+cy*cy+cz*cz)**0.5
                acc = 0.0
                for q in range(nv):
                    vv = vnodes[q]
                    dx = (1.0-vv)*ax + vv*bx
                    dy = (1.0-vv)*ay + vv*by
                    dz = (1.0-vv)*az + vv*bz
                    rr = (dx*dx+dy*dy+dz*dz)**0.5
                    acc += vweights[q]/rr
                val += jac*acc/_FOUR_PI
            out[i] = val
        return out


    @_nb.njit(cache=True, parallel=True, fastmath=False, nogil=True)
    def _single_layer_kernel(obs, qp, qp_img, areas, weights,
                             singular_same_mesh, self_free):
        m = obs.shape[0]
        n = qp.shape[0]
        nq = qp.shape[1]
        out = np.empty((m, n), dtype=np.float64)

        for i in _nb.prange(m):
            ox = obs[i, 0]
            oy = obs[i, 1]
            oz = obs[i, 2]
            for j in range(n):
                acc = 0.0
                if singular_same_mesh and i == j:
                    # Exact Duffy free-space self integral is supplied from
                    # Python; only the regular image term is quadratured.
                    img_acc = 0.0
                    for q in range(nq):
                        dx = ox - qp_img[j, q, 0]
                        dy = oy - qp_img[j, q, 1]
                        dz = oz - qp_img[j, q, 2]
                        ri = (dx*dx + dy*dy + dz*dz)**0.5
                        img_acc += weights[q] / (_FOUR_PI*ri)
                    out[i, j] = self_free[j] - areas[j]*img_acc
                else:
                    for q in range(nq):
                        dx = ox - qp[j, q, 0]
                        dy = oy - qp[j, q, 1]
                        dz = oz - qp[j, q, 2]
                        rd = (dx*dx + dy*dy + dz*dz)**0.5

                        dxi = ox - qp_img[j, q, 0]
                        dyi = oy - qp_img[j, q, 1]
                        dzi = oz - qp_img[j, q, 2]
                        ri = (dxi*dxi + dyi*dyi + dzi*dzi)**0.5

                        acc += weights[q]*(1.0/rd - 1.0/ri)/_FOUR_PI
                    out[i, j] = areas[j]*acc
        return out


    @_nb.njit(cache=True, parallel=True, fastmath=False, nogil=True)
    def _single_and_normal_kernel_direct(obs, normals, qp, qp_img, areas, weights,
                                  singular_same_mesh, same_surface, self_free):
        """Assemble Dirichlet single-layer and normal-derivative blocks together.

        Algebraically identical to calling the separate degree-5 kernels.
        Common source quadrature distances are evaluated only once.
        """
        m = obs.shape[0]
        n = qp.shape[0]
        nq = qp.shape[1]
        S = np.empty((m, n), dtype=np.float64)
        D = np.empty((m, n), dtype=np.float64)

        for i in _nb.prange(m):
            ox = obs[i, 0]
            oy = obs[i, 1]
            oz = obs[i, 2]
            nx = normals[i, 0]
            ny = normals[i, 1]
            nz = normals[i, 2]
            for j in range(n):
                s_acc = 0.0
                s_img_acc = 0.0
                d_free_acc = 0.0
                d_img_acc = 0.0
                diag_s = singular_same_mesh and i == j
                diag_d = same_surface and i == j

                for q in range(nq):
                    # Direct-space distance is unnecessary for the exact
                    # single-layer self panel and PV normal self term.
                    if not (diag_s and diag_d):
                        dx = ox - qp[j, q, 0]
                        dy = oy - qp[j, q, 1]
                        dz = oz - qp[j, q, 2]
                        r2 = dx*dx + dy*dy + dz*dz
                        rd = r2**0.5
                        if not diag_s:
                            s_acc += weights[q] / (_FOUR_PI*rd)
                        if not diag_d:
                            r3 = r2*rd
                            dot = dx*nx + dy*ny + dz*nz
                            d_free_acc += weights[q]*(-dot)/(_FOUR_PI*r3)
                    elif not diag_s:
                        dx = ox - qp[j, q, 0]
                        dy = oy - qp[j, q, 1]
                        dz = oz - qp[j, q, 2]
                        r2 = dx*dx + dy*dy + dz*dz
                        rd = r2**0.5
                        s_acc += weights[q] / (_FOUR_PI*rd)

                    # Grounded-plane image term is always regular and shared.
                    dxi = ox - qp_img[j, q, 0]
                    dyi = oy - qp_img[j, q, 1]
                    dzi = oz - qp_img[j, q, 2]
                    r2i = dxi*dxi + dyi*dyi + dzi*dzi
                    ri = r2i**0.5
                    s_img_acc += weights[q] / (_FOUR_PI*ri)
                    r3i = r2i*ri
                    doti = dxi*nx + dyi*ny + dzi*nz
                    d_img_acc += weights[q]*(-doti)/(_FOUR_PI*r3i)

                if diag_s:
                    S[i, j] = self_free[j] - areas[j]*s_img_acc
                else:
                    S[i, j] = areas[j]*(s_acc - s_img_acc)
                D[i, j] = areas[j]*(d_free_acc - d_img_acc)

        return S, D

    @_nb.njit(cache=True, parallel=True, fastmath=False, nogil=True)
    def _single_and_normal_kernel_reciprocal(obs, normals, qp, qp_img, areas, weights4pi,
                                      singular_same_mesh, same_surface, self_free):
        """Reciprocal-distance form of _single_and_normal_kernel_direct.

        Physics, degree-5 quadrature and self-panel treatment are unchanged.
        Only algebraic organization changes: weights/(4*pi) are supplied once,
        and reciprocal distances are reused for 1/r and 1/r^3 terms.
        fastmath remains disabled.
        """
        m = obs.shape[0]
        n = qp.shape[0]
        nq = qp.shape[1]
        S = np.empty((m, n), dtype=np.float64)
        D = np.empty((m, n), dtype=np.float64)

        for i in _nb.prange(m):
            ox = obs[i, 0]
            oy = obs[i, 1]
            oz = obs[i, 2]
            nx = normals[i, 0]
            ny = normals[i, 1]
            nz = normals[i, 2]
            for j in range(n):
                s_acc = 0.0
                s_img_acc = 0.0
                d_free_acc = 0.0
                d_img_acc = 0.0
                diag_s = singular_same_mesh and i == j
                diag_d = same_surface and i == j

                for q in range(nq):
                    w = weights4pi[q]
                    if not (diag_s and diag_d):
                        dx = ox - qp[j, q, 0]
                        dy = oy - qp[j, q, 1]
                        dz = oz - qp[j, q, 2]
                        r2 = dx*dx + dy*dy + dz*dz
                        inv_r = 1.0 / np.sqrt(r2)
                        if not diag_s:
                            s_acc += w * inv_r
                        if not diag_d:
                            dot = dx*nx + dy*ny + dz*nz
                            d_free_acc += w * (-dot) * inv_r * inv_r * inv_r
                    elif not diag_s:
                        dx = ox - qp[j, q, 0]
                        dy = oy - qp[j, q, 1]
                        dz = oz - qp[j, q, 2]
                        r2 = dx*dx + dy*dy + dz*dz
                        s_acc += w / np.sqrt(r2)

                    dxi = ox - qp_img[j, q, 0]
                    dyi = oy - qp_img[j, q, 1]
                    dzi = oz - qp_img[j, q, 2]
                    r2i = dxi*dxi + dyi*dyi + dzi*dzi
                    inv_ri = 1.0 / np.sqrt(r2i)
                    s_img_acc += w * inv_ri
                    doti = dxi*nx + dyi*ny + dzi*nz
                    d_img_acc += w * (-doti) * inv_ri * inv_ri * inv_ri

                if diag_s:
                    S[i, j] = self_free[j] - areas[j]*s_img_acc
                else:
                    S[i, j] = areas[j]*(s_acc - s_img_acc)
                D[i, j] = areas[j]*(d_free_acc - d_img_acc)

        return S, D

    @_nb.njit(cache=True, parallel=True, fastmath=False, nogil=True)
    def _normal_derivative_kernel(obs, normals, qp, qp_img, areas, weights,
                                  same_surface, include_image):
        m = obs.shape[0]
        n = qp.shape[0]
        nq = qp.shape[1]
        out = np.empty((m, n), dtype=np.float64)

        for i in _nb.prange(m):
            ox = obs[i, 0]
            oy = obs[i, 1]
            oz = obs[i, 2]
            nx = normals[i, 0]
            ny = normals[i, 1]
            nz = normals[i, 2]
            for j in range(n):
                free_acc = 0.0
                img_acc = 0.0

                # Principal-value free-space same-panel contribution is
                # exactly zero for the constant flat triangle panel.
                skip_free = same_surface and i == j

                for q in range(nq):
                    if not skip_free:
                        dx = ox - qp[j, q, 0]
                        dy = oy - qp[j, q, 1]
                        dz = oz - qp[j, q, 2]
                        r2 = dx*dx + dy*dy + dz*dz
                        r3 = r2*(r2**0.5)
                        dot = dx*nx + dy*ny + dz*nz
                        free_acc += weights[q]*(-dot)/(_FOUR_PI*r3)

                    if include_image:
                        dx = ox - qp_img[j, q, 0]
                        dy = oy - qp_img[j, q, 1]
                        dz = oz - qp_img[j, q, 2]
                        r2 = dx*dx + dy*dy + dz*dz
                        r3 = r2*(r2**0.5)
                        dot = dx*nx + dy*ny + dz*nz
                        img_acc += weights[q]*(-dot)/(_FOUR_PI*r3)

                # D'_D = D'_free - D'_image
                out[i, j] = areas[j]*(free_acc - img_acc)
        return out


    # Reciprocal-distance form of the analytic-Z moving-tip
    # kernels. Physics, Dunavant degree-5 quadrature and self-panel treatment
    # are unchanged; only algebraic organization changes. fastmath=False.
    @_nb.njit(cache=True, parallel=True, fastmath=False, nogil=True)
    def _single_layer_zderivs_kernel_reciprocal(obs, qp, qp_img, areas, weights4pi,
                                           alpha_direct, alpha_image,
                                           singular_same_mesh, self_free):
        m = obs.shape[0]; n = qp.shape[0]; nq = qp.shape[1]
        S0=np.empty((m,n),np.float64); S1=np.empty((m,n),np.float64); S2=np.empty((m,n),np.float64)
        ad=alpha_direct; ai=alpha_image; ad2=ad*ad; ai2=ai*ai
        for i in _nb.prange(m):
            ox=obs[i,0]; oy=obs[i,1]; oz=obs[i,2]
            for j in range(n):
                v0d=0.0; v0i=0.0; v1d=0.0; v1i=0.0; v2d=0.0; v2i=0.0
                diag=singular_same_mesh and i==j
                for q in range(nq):
                    w=weights4pi[q]
                    if not diag:
                        dx=ox-qp[j,q,0]; dy=oy-qp[j,q,1]; dz=oz-qp[j,q,2]
                        r2=dx*dx+dy*dy+dz*dz
                        invr=1.0/np.sqrt(r2)
                        invr2=invr*invr; invr3=invr*invr2; invr5=invr3*invr2
                        v0d += w*invr
                        if ad != 0.0:
                            v1d += w*(-ad*dz*invr3)
                            v2d += w*(ad2*(3.0*dz*dz-r2)*invr5)
                    dxi=ox-qp_img[j,q,0]; dyi=oy-qp_img[j,q,1]; dzi=oz-qp_img[j,q,2]
                    r2i=dxi*dxi+dyi*dyi+dzi*dzi
                    invri=1.0/np.sqrt(r2i)
                    invri2=invri*invri; invri3=invri*invri2; invri5=invri3*invri2
                    v0i += w*invri
                    if ai != 0.0:
                        v1i += w*(-ai*dzi*invri3)
                        v2i += w*(ai2*(3.0*dzi*dzi-r2i)*invri5)
                if diag:
                    S0[i,j]=self_free[j]-areas[j]*v0i
                    S1[i,j]=-areas[j]*v1i
                    S2[i,j]=-areas[j]*v2i
                else:
                    S0[i,j]=areas[j]*(v0d-v0i)
                    S1[i,j]=areas[j]*(v1d-v1i)
                    S2[i,j]=areas[j]*(v2d-v2i)
        return S0,S1,S2


    # Curved-geometry variants: identical algebra to the reciprocal kernels, but each
    # source quadrature point carries its own weight wq4pi[j,q] (curved area
    # element times Dunavant weight divided by 4*pi) instead of
    # areas[j]*weights4pi[q].  Used for exact-surface (curved) tip panels.
    @_nb.njit(cache=True, parallel=True, fastmath=False, nogil=True)
    def _single_layer_zderivs_kernel_w(obs, qp, qp_img, wq4pi,
                                       alpha_direct, alpha_image,
                                       singular_same_mesh, self_free):
        m = obs.shape[0]; n = qp.shape[0]; nq = qp.shape[1]
        S0=np.empty((m,n),np.float64); S1=np.empty((m,n),np.float64); S2=np.empty((m,n),np.float64)
        ad=alpha_direct; ai=alpha_image; ad2=ad*ad; ai2=ai*ai
        for i in _nb.prange(m):
            ox=obs[i,0]; oy=obs[i,1]; oz=obs[i,2]
            for j in range(n):
                v0d=0.0; v0i=0.0; v1d=0.0; v1i=0.0; v2d=0.0; v2i=0.0
                diag=singular_same_mesh and i==j
                for q in range(nq):
                    w=wq4pi[j,q]
                    if not diag:
                        dx=ox-qp[j,q,0]; dy=oy-qp[j,q,1]; dz=oz-qp[j,q,2]
                        r2=dx*dx+dy*dy+dz*dz
                        invr=1.0/np.sqrt(r2)
                        invr2=invr*invr; invr3=invr*invr2; invr5=invr3*invr2
                        v0d += w*invr
                        if ad != 0.0:
                            v1d += w*(-ad*dz*invr3)
                            v2d += w*(ad2*(3.0*dz*dz-r2)*invr5)
                    dxi=ox-qp_img[j,q,0]; dyi=oy-qp_img[j,q,1]; dzi=oz-qp_img[j,q,2]
                    r2i=dxi*dxi+dyi*dyi+dzi*dzi
                    invri=1.0/np.sqrt(r2i)
                    invri2=invri*invri; invri3=invri*invri2; invri5=invri3*invri2
                    v0i += w*invri
                    if ai != 0.0:
                        v1i += w*(-ai*dzi*invri3)
                        v2i += w*(ai2*(3.0*dzi*dzi-r2i)*invri5)
                if diag:
                    S0[i,j]=self_free[j]-v0i
                    S1[i,j]=-v1i
                    S2[i,j]=-v2i
                else:
                    S0[i,j]=v0d-v0i
                    S1[i,j]=v1d-v1i
                    S2[i,j]=v2d-v2i
        return S0,S1,S2


    @_nb.njit(cache=True, parallel=True, fastmath=False, nogil=True)
    def _normal_derivative_zderivs_kernel_w(obs, normals, qp, qp_img, wq4pi,
                                            alpha_direct, alpha_image,
                                            same_surface, include_image):
        m=obs.shape[0]; n=qp.shape[0]; nq=qp.shape[1]
        D0=np.empty((m,n),np.float64); D1=np.empty((m,n),np.float64); D2=np.empty((m,n),np.float64)
        ad=alpha_direct; ai=alpha_image; ad2=ad*ad; ai2=ai*ai
        for i in _nb.prange(m):
            ox=obs[i,0]; oy=obs[i,1]; oz=obs[i,2]
            nx=normals[i,0]; ny=normals[i,1]; nz=normals[i,2]
            for j in range(n):
                h0d=0.0; h0i=0.0; h1d=0.0; h1i=0.0; h2d=0.0; h2i=0.0
                skip_free=same_surface and i==j
                for q in range(nq):
                    w=wq4pi[j,q]
                    if not skip_free:
                        dx=ox-qp[j,q,0]; dy=oy-qp[j,q,1]; dz=oz-qp[j,q,2]
                        r2=dx*dx+dy*dy+dz*dz
                        invr=1.0/np.sqrt(r2)
                        invr2=invr*invr; invr3=invr*invr2; invr5=invr3*invr2; invr7=invr5*invr2
                        dot=dx*nx+dy*ny+dz*nz
                        h0d += w*(-dot*invr3)
                        if ad != 0.0:
                            h1d += w*(-ad*(nz*invr3-3.0*dot*dz*invr5))
                            h2d += w*(ad2*(6.0*nz*dz*invr5+3.0*dot*invr5-15.0*dot*dz*dz*invr7))
                    if include_image:
                        dx=ox-qp_img[j,q,0]; dy=oy-qp_img[j,q,1]; dz=oz-qp_img[j,q,2]
                        r2=dx*dx+dy*dy+dz*dz
                        invr=1.0/np.sqrt(r2)
                        invr2=invr*invr; invr3=invr*invr2; invr5=invr3*invr2; invr7=invr5*invr2
                        dot=dx*nx+dy*ny+dz*nz
                        h0i += w*(-dot*invr3)
                        if ai != 0.0:
                            h1i += w*(-ai*(nz*invr3-3.0*dot*dz*invr5))
                            h2i += w*(ai2*(6.0*nz*dz*invr5+3.0*dot*invr5-15.0*dot*dz*dz*invr7))
                D0[i,j]=h0d-h0i
                D1[i,j]=h1d-h1i
                D2[i,j]=h2d-h2i
        return D0,D1,D2


if NUMBA_AVAILABLE:
    @_nb.njit(cache=True, parallel=True, fastmath=False, nogil=True)
    def _single_layer_zderivs_kernel_wf(obs, qp, qp_img, wq4pi, cen, cen_img, wsum, size, far,
                                        alpha_direct, alpha_image, singular_same_mesh, self_free):
        """_single_layer_zderivs_kernel_w with a one-point rule (weighted centroid,
        total weight) for every direct or image source panel farther than
        far * size from the observer."""
        m = obs.shape[0]; n = qp.shape[0]; nq = qp.shape[1]
        S0=np.empty((m,n),np.float64); S1=np.empty((m,n),np.float64); S2=np.empty((m,n),np.float64)
        ad=alpha_direct; ai=alpha_image; ad2=ad*ad; ai2=ai*ai
        for i in _nb.prange(m):
            ox=obs[i,0]; oy=obs[i,1]; oz=obs[i,2]
            for j in range(n):
                v0d=0.0; v0i=0.0; v1d=0.0; v1i=0.0; v2d=0.0; v2i=0.0
                diag=singular_same_mesh and i==j
                lim2=(far*size[j])**2
                if not diag:
                    dx=ox-cen[j,0]; dy=oy-cen[j,1]; dz=oz-cen[j,2]
                    r2=dx*dx+dy*dy+dz*dz
                    if r2 > lim2:
                        invr=1.0/np.sqrt(r2); invr2=invr*invr; invr3=invr*invr2; invr5=invr3*invr2
                        w=wsum[j]
                        v0d=w*invr
                        if ad != 0.0:
                            v1d=w*(-ad*dz*invr3); v2d=w*(ad2*(3.0*dz*dz-r2)*invr5)
                    else:
                        for q in range(nq):
                            w=wq4pi[j,q]
                            dx=ox-qp[j,q,0]; dy=oy-qp[j,q,1]; dz=oz-qp[j,q,2]
                            r2=dx*dx+dy*dy+dz*dz
                            invr=1.0/np.sqrt(r2); invr2=invr*invr; invr3=invr*invr2; invr5=invr3*invr2
                            v0d += w*invr
                            if ad != 0.0:
                                v1d += w*(-ad*dz*invr3); v2d += w*(ad2*(3.0*dz*dz-r2)*invr5)
                dxi=ox-cen_img[j,0]; dyi=oy-cen_img[j,1]; dzi=oz-cen_img[j,2]
                r2i=dxi*dxi+dyi*dyi+dzi*dzi
                if r2i > lim2:
                    invri=1.0/np.sqrt(r2i); invri2=invri*invri; invri3=invri*invri2; invri5=invri3*invri2
                    w=wsum[j]
                    v0i=w*invri
                    if ai != 0.0:
                        v1i=w*(-ai*dzi*invri3); v2i=w*(ai2*(3.0*dzi*dzi-r2i)*invri5)
                else:
                    for q in range(nq):
                        w=wq4pi[j,q]
                        dxi=ox-qp_img[j,q,0]; dyi=oy-qp_img[j,q,1]; dzi=oz-qp_img[j,q,2]
                        r2i=dxi*dxi+dyi*dyi+dzi*dzi
                        invri=1.0/np.sqrt(r2i); invri2=invri*invri; invri3=invri*invri2; invri5=invri3*invri2
                        v0i += w*invri
                        if ai != 0.0:
                            v1i += w*(-ai*dzi*invri3); v2i += w*(ai2*(3.0*dzi*dzi-r2i)*invri5)
                if diag:
                    S0[i,j]=self_free[j]-v0i; S1[i,j]=-v1i; S2[i,j]=-v2i
                else:
                    S0[i,j]=v0d-v0i; S1[i,j]=v1d-v1i; S2[i,j]=v2d-v2i
        return S0,S1,S2

    @_nb.njit(cache=True, nogil=True, inline="always")
    def _nd_terms(dx, dy, dz, nx, ny, nz, w, a, a2):
        r2=dx*dx+dy*dy+dz*dz
        invr=1.0/np.sqrt(r2); invr2=invr*invr; invr3=invr*invr2; invr5=invr3*invr2; invr7=invr5*invr2
        dot=dx*nx+dy*ny+dz*nz
        h0=w*(-dot*invr3); h1=0.0; h2=0.0
        if a != 0.0:
            h1=w*(-a*(nz*invr3-3.0*dot*dz*invr5))
            h2=w*(a2*(6.0*nz*dz*invr5+3.0*dot*invr5-15.0*dot*dz*dz*invr7))
        return h0, h1, h2

    @_nb.njit(cache=True, parallel=True, fastmath=False, nogil=True)
    def _normal_derivative_zderivs_kernel_wf(obs, normals, qp, qp_img, wq4pi, cen, cen_img, wsum, size, far,
                                             alpha_direct, alpha_image, same_surface, include_image):
        """_normal_derivative_zderivs_kernel_w with the one-point far rule."""
        m=obs.shape[0]; n=qp.shape[0]; nq=qp.shape[1]
        D0=np.empty((m,n),np.float64); D1=np.empty((m,n),np.float64); D2=np.empty((m,n),np.float64)
        ad=alpha_direct; ai=alpha_image; ad2=ad*ad; ai2=ai*ai
        for i in _nb.prange(m):
            ox=obs[i,0]; oy=obs[i,1]; oz=obs[i,2]
            nx=normals[i,0]; ny=normals[i,1]; nz=normals[i,2]
            for j in range(n):
                h0d=0.0; h0i=0.0; h1d=0.0; h1i=0.0; h2d=0.0; h2i=0.0
                lim2=(far*size[j])**2
                if not (same_surface and i==j):
                    dx=ox-cen[j,0]; dy=oy-cen[j,1]; dz=oz-cen[j,2]
                    if dx*dx+dy*dy+dz*dz > lim2:
                        h0d,h1d,h2d=_nd_terms(dx,dy,dz,nx,ny,nz,wsum[j],ad,ad2)
                    else:
                        for q in range(nq):
                            a0,a1,a2=_nd_terms(ox-qp[j,q,0],oy-qp[j,q,1],oz-qp[j,q,2],nx,ny,nz,wq4pi[j,q],ad,ad2)
                            h0d+=a0; h1d+=a1; h2d+=a2
                if include_image:
                    dx=ox-cen_img[j,0]; dy=oy-cen_img[j,1]; dz=oz-cen_img[j,2]
                    if dx*dx+dy*dy+dz*dz > lim2:
                        h0i,h1i,h2i=_nd_terms(dx,dy,dz,nx,ny,nz,wsum[j],ai,ai2)
                    else:
                        for q in range(nq):
                            a0,a1,a2=_nd_terms(ox-qp_img[j,q,0],oy-qp_img[j,q,1],oz-qp_img[j,q,2],nx,ny,nz,wq4pi[j,q],ai,ai2)
                            h0i+=a0; h1i+=a1; h2i+=a2
                D0[i,j]=h0d-h0i; D1[i,j]=h1d-h1i; D2[i,j]=h2d-h2i
        return D0,D1,D2


def _far_data(qp, qp_img, wq4pi):
    """Weighted centroids (direct, image), total weights and panel sizes."""
    wsum = wq4pi.sum(axis=1)
    cen = np.einsum("nq,nqd->nd", wq4pi, qp)/wsum[:, None]
    cen_img = np.einsum("nq,nqd->nd", wq4pi, qp_img)/wsum[:, None]
    size = 2.5*np.max(np.linalg.norm(qp-cen[:, None, :], axis=2), axis=1)
    return (np.ascontiguousarray(cen), np.ascontiguousarray(cen_img),
            np.ascontiguousarray(wsum), np.ascontiguousarray(size))


def available() -> bool:
    return bool(NUMBA_AVAILABLE)


def set_num_threads(n: int | None = None) -> int:
    """Set Numba threads and return the active count.

    If ``n`` is None, respect KPFM_BEM_NUMBA_THREADS when present, otherwise
    keep Numba's current default.
    """
    if not NUMBA_AVAILABLE:
        return 1
    if n is None:
        env = os.environ.get("KPFM_BEM_NUMBA_THREADS")
        if env:
            n = int(env)
    if n is not None:
        n = max(1, int(n))
        # Numba may be initialized with a smaller maximum thread pool than
        # os.cpu_count() in containers or managed environments.
        n = min(n, int(_nb.config.NUMBA_NUM_THREADS))
        _nb.set_num_threads(n)
    return int(_nb.get_num_threads())


def self_free_all(src_triangles, order=24):
    if not NUMBA_AVAILABLE:
        raise RuntimeError("Numba is not available")
    gx, gw = np.polynomial.legendre.leggauss(int(order))
    v = np.ascontiguousarray(0.5*(gx+1.0), dtype=np.float64)
    w = np.ascontiguousarray(0.5*gw, dtype=np.float64)
    tri = np.ascontiguousarray(src_triangles, dtype=np.float64)
    return _self_free_kernel(tri, v, w)


def single_layer_from_qp(obs_points, qp, qp_img, src_areas, weights,
                         singular_same_mesh=False, self_free=None):
    if not NUMBA_AVAILABLE:
        raise RuntimeError("Numba is not available")
    obs = np.ascontiguousarray(obs_points, dtype=np.float64)
    qp = np.ascontiguousarray(qp, dtype=np.float64)
    qpi = np.ascontiguousarray(qp_img, dtype=np.float64)
    areas = np.ascontiguousarray(src_areas, dtype=np.float64)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    if self_free is None:
        self_free = np.zeros(len(areas), dtype=np.float64)
    else:
        self_free = np.ascontiguousarray(self_free, dtype=np.float64)
    return _single_layer_kernel(
        obs, qp, qpi, areas, weights,
        bool(singular_same_mesh), self_free
    )


_USE_RECIPROCAL_SAMPLE_KERNEL = True
_USE_RECIPROCAL_TIP_DERIVATIVES = True

def set_reciprocal_tip_derivative_kernel(enabled=True):
    global _USE_RECIPROCAL_TIP_DERIVATIVES
    _USE_RECIPROCAL_TIP_DERIVATIVES = bool(enabled)
    return _USE_RECIPROCAL_TIP_DERIVATIVES

def reciprocal_tip_derivative_kernel_enabled():
    return bool(_USE_RECIPROCAL_TIP_DERIVATIVES)

def set_reciprocal_sample_kernel(enabled=True):
    global _USE_RECIPROCAL_SAMPLE_KERNEL
    _USE_RECIPROCAL_SAMPLE_KERNEL = bool(enabled)
    return _USE_RECIPROCAL_SAMPLE_KERNEL

def reciprocal_sample_kernel_enabled():
    return bool(_USE_RECIPROCAL_SAMPLE_KERNEL)

def single_and_normal_from_qp(obs_points, obs_normals, qp, qp_img,
                              src_areas, weights, singular_same_mesh=False,
                              same_surface=False, self_free=None):
    """Fused degree-5 assembly of S and D' with identical quadrature."""
    if not NUMBA_AVAILABLE:
        raise RuntimeError("Numba is not available")
    obs = np.ascontiguousarray(obs_points, dtype=np.float64)
    normals = np.ascontiguousarray(obs_normals, dtype=np.float64)
    qp = np.ascontiguousarray(qp, dtype=np.float64)
    qpi = np.ascontiguousarray(qp_img, dtype=np.float64)
    areas = np.ascontiguousarray(src_areas, dtype=np.float64)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    if self_free is None:
        self_free = np.zeros(len(areas), dtype=np.float64)
    else:
        self_free = np.ascontiguousarray(self_free, dtype=np.float64)
    if _USE_RECIPROCAL_SAMPLE_KERNEL:
        weights4pi = np.ascontiguousarray(weights / _FOUR_PI, dtype=np.float64)
        return _single_and_normal_kernel_reciprocal(
            obs, normals, qp, qpi, areas, weights4pi,
            bool(singular_same_mesh), bool(same_surface), self_free
        )
    return _single_and_normal_kernel_direct(
        obs, normals, qp, qpi, areas, weights,
        bool(singular_same_mesh), bool(same_surface), self_free
    )


def normal_derivative_from_qp(obs_points, obs_normals, qp, qp_img,
                              src_areas, weights, same_surface=False,
                              include_image=True):
    if not NUMBA_AVAILABLE:
        raise RuntimeError("Numba is not available")
    obs = np.ascontiguousarray(obs_points, dtype=np.float64)
    normals = np.ascontiguousarray(obs_normals, dtype=np.float64)
    qp = np.ascontiguousarray(qp, dtype=np.float64)
    qpi = np.ascontiguousarray(qp_img, dtype=np.float64)
    areas = np.ascontiguousarray(src_areas, dtype=np.float64)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    return _normal_derivative_kernel(
        obs, normals, qp, qpi, areas, weights,
        bool(same_surface), bool(include_image)
    )


def single_layer_zderivs_reciprocal_from_qp(obs_points, qp, qp_img, src_areas, weights4pi,
                                               alpha_direct, alpha_image,
                                               singular_same_mesh=False, self_free=None):
    """Reciprocal-distance analytic derivatives from prepared quadrature."""
    if not NUMBA_AVAILABLE:
        raise RuntimeError("Numba is not available")
    obs=np.ascontiguousarray(obs_points,dtype=np.float64)
    qp=np.ascontiguousarray(qp,dtype=np.float64)
    qpi=np.ascontiguousarray(qp_img,dtype=np.float64)
    areas=np.ascontiguousarray(src_areas,dtype=np.float64)
    weights4pi=np.ascontiguousarray(weights4pi,dtype=np.float64)
    if self_free is None:
        self_free=np.zeros(len(areas),dtype=np.float64)
    else:
        self_free=np.ascontiguousarray(self_free,dtype=np.float64)
    return _single_layer_zderivs_kernel_reciprocal(
        obs,qp,qpi,areas,weights4pi,float(alpha_direct),float(alpha_image),
        bool(singular_same_mesh),self_free)


def single_layer_zderivs_weighted(obs_points, qp, qp_img, wq4pi, alpha_direct, alpha_image,
                                  singular_same_mesh=False, self_free=None, far=0.0):
    """Analytic z-derivatives of the single layer with per-point weights wq4pi[j,q].

    far > 0: one-point rule for source panels (and images) farther than
    far * panel size from the observer."""
    if not NUMBA_AVAILABLE:
        raise RuntimeError("Numba is not available")
    n = qp.shape[0]
    self_free = (np.zeros(n) if self_free is None else self_free)
    if far > 0.0:
        qp = np.ascontiguousarray(qp, dtype=np.float64); qp_img = np.ascontiguousarray(qp_img, dtype=np.float64)
        wq4pi = np.ascontiguousarray(wq4pi, dtype=np.float64)
        cen, cen_img, wsum, size = _far_data(qp, qp_img, wq4pi)
        return _single_layer_zderivs_kernel_wf(
            np.ascontiguousarray(obs_points, dtype=np.float64), qp, qp_img, wq4pi, cen, cen_img, wsum, size,
            float(far), float(alpha_direct), float(alpha_image), bool(singular_same_mesh),
            np.ascontiguousarray(self_free, dtype=np.float64))
    return _single_layer_zderivs_kernel_w(
        np.ascontiguousarray(obs_points, dtype=np.float64),
        np.ascontiguousarray(qp, dtype=np.float64),
        np.ascontiguousarray(qp_img, dtype=np.float64),
        np.ascontiguousarray(wq4pi, dtype=np.float64),
        float(alpha_direct), float(alpha_image), bool(singular_same_mesh),
        np.ascontiguousarray(self_free, dtype=np.float64))


def normal_derivative_zderivs_weighted(obs_points, obs_normals, qp, qp_img, wq4pi,
                                       alpha_direct, alpha_image,
                                       same_surface=False, include_image=True, far=0.0):
    """Analytic z-derivatives of the normal-derivative block with per-point weights
    (far > 0: one-point rule for source panels farther than far * size)."""
    if not NUMBA_AVAILABLE:
        raise RuntimeError("Numba is not available")
    if far > 0.0:
        qp = np.ascontiguousarray(qp, dtype=np.float64); qp_img = np.ascontiguousarray(qp_img, dtype=np.float64)
        wq4pi = np.ascontiguousarray(wq4pi, dtype=np.float64)
        cen, cen_img, wsum, size = _far_data(qp, qp_img, wq4pi)
        return _normal_derivative_zderivs_kernel_wf(
            np.ascontiguousarray(obs_points, dtype=np.float64),
            np.ascontiguousarray(obs_normals, dtype=np.float64), qp, qp_img, wq4pi,
            cen, cen_img, wsum, size, float(far),
            float(alpha_direct), float(alpha_image), bool(same_surface), bool(include_image))
    return _normal_derivative_zderivs_kernel_w(
        np.ascontiguousarray(obs_points, dtype=np.float64),
        np.ascontiguousarray(obs_normals, dtype=np.float64),
        np.ascontiguousarray(qp, dtype=np.float64),
        np.ascontiguousarray(qp_img, dtype=np.float64),
        np.ascontiguousarray(wq4pi, dtype=np.float64),
        float(alpha_direct), float(alpha_image), bool(same_surface), bool(include_image))

