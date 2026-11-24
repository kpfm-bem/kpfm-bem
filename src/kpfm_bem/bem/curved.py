# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Exact-surface (curved) quadrature geometry for the conducting tip.

The tip mesh is the flat-triangle size-field revolution mesh
(src/kpfm_bem/bem/tip_mesh.py).  Each flat triangle is used only as a
parametric domain: its Dunavant quadrature points are mapped onto the exact
tip surface by a projection P, with weights w_q * |dP e1 x dP e2| / 2 so the
integral is taken over the true curved panel.  The collocation point is the
image of the flat centroid, which lies on the true surface.

Surfaces
--------
Every segment of the tip profile (src/kpfm_bem/tips/) is an analytic surface of revolution:
sphere centred on the axis (central projection), cone (horizontal radial projection at fixed
z onto rho = r_ref + (z - z_ref) tan th) or flat disk (identity).  A panel belongs to the first
segment whose surface carries its three vertices within the segment's height range.

Flat panels on a convex conductor converge only like O(h^2) in C and O(h) in
the near-field kernels; mapping the quadrature to the exact surface removes the
faceting error (sphere-plane test: C' error -5.3% -> -0.02% at 320 faces).
"""
import numpy as np

from kpfm_bem.bem import panels as bem

_FD_STEP = 1e-5     # finite-difference step in barycentric units for dP


def _sphere_projector(center, R):
    c = np.asarray(center, float)

    def P(p):
        d = p - c
        return c + R*d/np.linalg.norm(d, axis=-1)[..., None]
    return P


def _cone_projector(r_join, z_join, tan_th):
    def P(p):
        rho = np.hypot(p[..., 0], p[..., 1])
        target = r_join + (p[..., 2]-z_join)*tan_th
        s = target/np.maximum(rho, 1e-300)
        out = p.copy()
        out[..., 0] *= s
        out[..., 1] *= s
        return out
    return P


def _mapped_panels(tri, P, bary=None, w=None):
    """Quadrature points, weights (incl. area, excl. 1/4pi) and collocation."""
    bary = bem._BARY if bary is None else bary     # (nq,3)
    w = bem._WTRI if w is None else w              # (nq,), sum = 1
    e1 = tri[:, 1]-tri[:, 0]
    e2 = tri[:, 2]-tri[:, 0]
    flat_q = np.einsum("qa,nad->nqd", bary, tri)
    h = _FD_STEP
    d1 = (P(flat_q+h*e1[:, None, :])-P(flat_q-h*e1[:, None, :]))/(2*h)
    d2 = (P(flat_q+h*e2[:, None, :])-P(flat_q-h*e2[:, None, :]))/(2*h)
    jac = np.linalg.norm(np.cross(d1, d2), axis=2)        # = 2 * local area factor
    wq = 0.5*w[None, :]*jac
    qp = P(flat_q)
    x = P(tri.mean(axis=1))
    return qp, wq, x


def _child_rule(levels=2):
    """Dunavant-7 on the 4**levels uniform children of the reference triangle,
    as barycentric points and weights (summing to one)."""
    t = np.eye(3)[None]
    for _ in range(levels):
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab, bc, ca = (a+b)/2, (b+c)/2, (c+a)/2
        t = np.concatenate([np.stack(x, 1) for x in ([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca])])
    bary = np.einsum("qa,cab->cqb", bem._BARY, t).reshape(-1, 3)
    w = (np.full(len(t), 1.0/len(t))[:, None]*bem._WTRI[None, :]).reshape(-1)
    return bary, w


def _curved_self(tri, P, n_gauss=24, chunk=1024):
    """Free-space self integral of 1/(4 pi r) over the CURVED panel about its
    on-surface collocation point x = P(flat centroid).

    Polar (Duffy) coordinates on the parametric triangle around the flat
    centroid c: y(s,v) = P(c + s*((1-v) a + v b - c)), integrated with the true
    Jacobian |dy/ds x dy/dv|; the 1/r singularity is cancelled by the Jacobian
    (~ s).  The previous flat-subtriangle Duffy rule had an O(h) relative error
    that partially cancelled the near-field quadrature error (plateau of
    ~0.02-0.07% in C', C'' on the exact sphere-plane test).
    """
    g, gw = np.polynomial.legendre.leggauss(int(n_gauss))
    s = 0.5*(g+1.0); ws = 0.5*gw
    out = np.zeros(len(tri))
    h = 1e-6
    for i0 in range(0, len(tri), chunk):
        T = tri[i0:i0+chunk]
        c = T.mean(axis=1)
        x = P(c)
        acc = np.zeros(len(T))
        for e in range(3):
            A = T[:, e]-c; B = T[:, (e+1) % 3]-c
            dv = (1-s)[None, :, None]*A[:, None, :]+s[None, :, None]*B[:, None, :]   # (n,nv,3)
            p = c[:, None, None, :]+s[None, None, :, None]*dv[:, :, None, :]          # (n,nv,ns,3)
            y = P(p)
            dyds = (P(p+h*dv[:, :, None, :])-P(p-h*dv[:, :, None, :]))/(2*h)
            BA = (B-A)[:, None, None, :]*s[None, None, :, None]
            dydv = (P(p+h*BA)-P(p-h*BA))/(2*h)
            jac = np.linalg.norm(np.cross(dyds, dydv), axis=3)
            r = np.linalg.norm(x[:, None, None, :]-y, axis=3)
            acc += np.einsum("v,s,nvs->n", ws, ws, jac/r)
        out[i0:i0+chunk] = acc/(4*np.pi)
    return out


def _near_correction(tri, x, kind, projectors, qp, wq, eta=2.0, levels=2):
    """Direct (free-space) near-field correction for tip-tip pairs.

    For panel pairs whose flat centroids are closer than eta*(diam_i+diam_j),
    the 7-point rule on the curved source panel is replaced by the same rule on
    its 4**levels children (mapped to the exact surface).  Returns sparse
    (rows, cols, dS) with dS = (refined - 7-point)/(4 pi), to be added to the
    direct single-layer block.  The grounded-plane image part is far from the
    tip and needs no correction; the direct tip-tip part does not depend on the
    tip height, so z-derivative blocks are unaffected.
    """
    from scipy.spatial import cKDTree
    cflat = tri.mean(axis=1)
    diam = np.max(np.linalg.norm(tri-cflat[:, None, :], axis=2), axis=1)
    pairs = cKDTree(cflat).query_pairs(2.0*eta*float(diam.max()), output_type="ndarray")
    if len(pairs) == 0:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    pairs = np.concatenate([pairs, pairs[:, ::-1]])
    i, j = pairs[:, 0], pairs[:, 1]
    keep = np.linalg.norm(cflat[i]-cflat[j], axis=1) < eta*(diam[i]+diam[j])
    i, j = i[keep], j[keep]
    bary, w = _child_rule(levels)
    rqp = np.empty((len(tri), len(w), 3)); rwq = np.empty((len(tri), len(w)))
    for k, P in projectors.items():
        m = kind == k
        if np.any(m):
            rqp[m], rwq[m], _ = _mapped_panels(tri[m], P, bary, w)
    dS = np.empty(len(i))
    for a in range(0, len(i), 4096):
        ii, jj = i[a:a+4096], j[a:a+4096]
        ref = np.sum(rwq[jj]/np.linalg.norm(x[ii][:, None, :]-rqp[jj], axis=2), axis=1)
        std = np.sum(wq[jj]/np.linalg.norm(x[ii][:, None, :]-qp[jj], axis=2), axis=1)
        dS[a:a+4096] = (ref-std)/(4*np.pi)
    return i, j, dS


def curved_tip_geometry(vertices, faces, surfaces, scale, tol=1e-6):
    """Return exact-surface quadrature data for a tip mesh.

    Parameters
    ----------
    vertices, faces : flat tip mesh (SI units).
    surfaces        : the analytic surfaces of the profile segments, positioned like the mesh
                      (kpfm_bem.tips.base.Profile.surfaces with z shifted to the mesh frame).
    scale           : length scale of the vertex classification (the apex radius).
    tol             : relative tolerance used to classify vertices.

    Returns dict with
        qp      (n,nq,3) quadrature points on the exact surface
        wq      (n,nq)   weights including the curved area element (no 1/4pi)
        x       (n,3)    collocation points on the exact surface
        areas   (n,)     curved panel areas = wq.sum(1)
        triangles (n,3,3) the flat parametric triangles (vertices on surface)
        kind    (n,)     index of the segment surface of every panel (-1: flat)
        self_free (n,)   curved-panel singular self integral of 1/(4 pi r)
        near_rows, near_cols, near_dS : sparse direct near-field correction
    """
    v = np.asarray(vertices, float)
    f = np.asarray(faces, int)
    tri = v[f]
    n = len(f)
    eps = tol*float(scale)
    rho = np.hypot(v[:, 0], v[:, 1])
    kind = np.full(n, -1, dtype=np.int8)
    projectors = {-1: lambda p: p}
    for k, srf in enumerate(surfaces):
        if srf[0] == "plane":
            continue                                    # flat panels are exact
        if srf[0] == "sphere":
            _, zc, a, zlo, zhi = srf
            c = np.array([0.0, 0.0, float(zc)])
            on = np.abs(np.linalg.norm(v-c, axis=1)-float(a)) <= eps
            projectors[k] = _sphere_projector(c, float(a))
        elif srf[0] == "cone":
            _, r0, z0, tt, zlo, zhi = srf
            on = np.abs(rho-(float(r0)+(v[:, 2]-float(z0))*float(tt))) <= eps
            projectors[k] = _cone_projector(float(r0), float(z0), float(tt))
        else:
            raise ValueError(f"unsupported tip surface {srf[0]!r}")
        on &= (v[:, 2] >= float(zlo)-eps) & (v[:, 2] <= float(zhi)+eps)
        kind[np.all(on[f], axis=1) & (kind < 0)] = k
    if np.any(kind < 0) and not any(srf[0] == "plane" for srf in surfaces):
        raise ValueError("tip mesh has panels off the profile surfaces")

    nq = len(bem._WTRI)
    qp = np.empty((n, nq, 3))
    wq = np.empty((n, nq))
    x = np.empty((n, 3))
    self_free = np.empty(n)
    for k, P in projectors.items():
        m = kind == k
        if np.any(m):
            qp[m], wq[m], x[m] = _mapped_panels(tri[m], P)
            self_free[m] = _curved_self(tri[m], P)
    rows, cols, dS = _near_correction(tri, x, kind, projectors, qp, wq)
    return {"qp": qp, "wq": wq, "x": x, "areas": wq.sum(axis=1),
            "triangles": tri, "kind": kind, "self_free": self_free,
            "near_rows": rows, "near_cols": cols, "near_dS": dS}
