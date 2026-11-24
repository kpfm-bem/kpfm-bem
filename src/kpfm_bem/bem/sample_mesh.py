# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Pixel-aligned quadtree sample mesh on a bicubic-spline surface.

The measured topography is a regular raster.  The sample interface is the
graph z = z0 + h_eff(x, y), where h is the interpolating bicubic spline of
the raster (scipy RectBivariateSpline, s=0), stored as one bicubic polynomial
per raster cell so it can be evaluated inside Numba, and h_eff brings it
smoothly (cosine) to a target height between rough_inner and rough_outer: the
nominal plane 0 for the rough sample of a scan, or hp in the studies.

Panels are square blocks of 2**k x 2**k pixels aligned with the raster grid
(k < 0 subdivides pixels).  Blocks shrink towards the tip:
    refine while  size > h0 + kappa * max(0, dist(block, tip axis) - core).
Neighbouring blocks of different size do not share vertices; this is
harmless because every panel is integrated on the exact (spline) surface and
the unknowns are constant per panel.

Per panel:
  * collocation point and normal on the surface at the block centre;
  * n x n Gauss points projected on the surface, weights include the
    surface Jacobian J = sqrt(1 + |grad h|^2);
  * self terms (free-space S and adjoint double layer K') by polar
    integration around the collocation point on the curved panel;
  * near pairs: the source panel is integrated on m x m children.
Only K'_ss is needed by the adjoint solver (A_ss = I + 2 lambda K'_ss); it is
written directly into the system matrix (sample["A_ss_fill_T"]).
"""
import numpy as np
import numba as nb
from scipy.interpolate import RectBivariateSpline

from kpfm_bem.bem import panels as bem

_M = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [-3, 3, -2, -1], [2, -2, 1, 1]], float)


# ----------------------------------------------------------------------------
# Surface: bicubic spline (piecewise polynomial per raster cell) + taper
# ----------------------------------------------------------------------------

_SPLINE_MEMO = {}


def spline_surface(xs, ys, H):
    """SplineSurface of a raster, reused when the same raster is asked for again in this process
    (the preflight, the flat-cache heights and the solver all need it; ~5 s for 1000^2 pixels)."""
    import hashlib
    arrs = [np.ascontiguousarray(a, float) for a in (xs, ys, H)]
    key = hashlib.sha1(b"".join(a.tobytes() for a in arrs)+str(arrs[2].shape).encode()).hexdigest()
    if key not in _SPLINE_MEMO:
        _SPLINE_MEMO.clear()                       # one raster at a time (the coefficients are large)
        _SPLINE_MEMO[key] = SplineSurface(*arrs)
    return _SPLINE_MEMO[key]


class SplineSurface:
    """Interpolating bicubic spline of a raster, evaluable in Numba.

    xs, ys: pixel-centre coordinates (m, ascending, equidistant); H[ny, nx] (m).
    """

    def __init__(self, xs, ys, H):
        xs = np.asarray(xs, float); ys = np.asarray(ys, float); H = np.asarray(H, float)
        spl = RectBivariateSpline(ys, xs, H, kx=3, ky=3, s=0)
        Y, X = np.meshgrid(ys, xs, indexing="ij")
        f = H
        fx = spl.ev(Y, X, dy=1)          # RectBivariateSpline(ys, xs): dx->y, dy->x
        fy = spl.ev(Y, X, dx=1)
        fxy = spl.ev(Y, X, dx=1, dy=1)
        dx = xs[1]-xs[0]; dy = ys[1]-ys[0]
        ny, nx = H.shape
        coef = np.empty((ny-1, nx-1, 4, 4))
        F = np.empty((ny-1, nx-1, 4, 4))
        # F[u-index, v-index]: rows (f(0,.), f(1,.), fu(0,.), fu(1,.)), cols (v=0, v=1, fv(0), fv(1))
        sl = [(slice(0, -1), slice(0, -1)), (slice(0, -1), slice(1, None)),
              (slice(1, None), slice(0, -1)), (slice(1, None), slice(1, None))]
        (a00, a10, a01, a11) = sl        # (y index, x index): a10 = x+1
        for r, (dxi, val, ux) in enumerate(((0, f, 1.0), (1, f, 1.0), (0, fx, dx), (1, fx, dx))):
            src0 = a00 if dxi == 0 else a10
            src1 = a01 if dxi == 0 else a11
            F[..., r, 0] = val[src0]*ux
            F[..., r, 1] = val[src1]*ux
            dval = fy if r < 2 else fxy
            F[..., r, 2] = dval[src0]*ux*dy
            F[..., r, 3] = dval[src1]*ux*dy
        coef[:] = np.einsum("ab,yxbc,dc->yxad", _M, F, _M)
        self.coef = np.ascontiguousarray(coef)
        self.x0 = float(xs[0]); self.y0 = float(ys[0])
        self.dx = float(dx); self.dy = float(dy)
        self.xs = xs; self.ys = ys
        self.spline = spl

    def params(self, tip_xy, hp, rin, rout, z0):
        """Float parameter vector for the Numba evaluator (taper about tip_xy).

        hp is the height the surface is brought to between rin and rout and
        beyond (0, the mean plane of a macroscopically flat sample)."""
        ny, nx = self.coef.shape[:2]
        return np.array([self.x0, self.y0, self.dx, self.dy, nx, ny,
                         tip_xy[0], tip_xy[1], hp, rin, rout, z0, 1.0], float)

    def h(self, x, y):
        return self.spline.ev(np.asarray(y), np.asarray(x))


def flat_params(tip_xy, hp, z0):
    """Parameter vector of a flat surface z = z0 + hp (no raster needed)."""
    return np.array([0, 0, 1, 1, 0, 0, tip_xy[0], tip_xy[1], hp, 0, 0, z0, 0.0], float)


@nb.njit(cache=True, nogil=True)
def _raw(coef, sp, x, y):
    """Spline h, h_x, h_y at raster coordinates (x, y)."""
    u = (x-sp[0])/sp[2]; v = (y-sp[1])/sp[3]
    nx = int(sp[4]); ny = int(sp[5])          # numbers of cells
    if u < 0.0 or v < 0.0 or u > nx or v > ny:
        return np.nan, np.nan, np.nan
    i = min(int(np.floor(u)), nx-1); j = min(int(np.floor(v)), ny-1)
    u -= i; v -= j
    c = coef[j, i]
    pu = (1.0, u, u*u, u*u*u); du = (0.0, 1.0, 2*u, 3*u*u)
    pv = (1.0, v, v*v, v*v*v); dv = (0.0, 1.0, 2*v, 3*v*v)
    h = 0.0; hu = 0.0; hv = 0.0
    for a in range(4):
        for b in range(4):
            h += c[a, b]*pu[a]*pv[b]
            hu += c[a, b]*du[a]*pv[b]
            hv += c[a, b]*pu[a]*dv[b]
    return h, hu/sp[2], hv/sp[3]


@nb.njit(cache=True, nogil=True)
def surf(coef, sp, x, y):
    """Interface z and gradient at raster coordinates: z0 + hp + w(r)(h - hp)."""
    hp = sp[8]; z0 = sp[11]
    if sp[12] == 0.0:
        return z0+hp, 0.0, 0.0
    rx = x-sp[6]; ry = y-sp[7]
    r = np.sqrt(rx*rx+ry*ry)
    rin = sp[9]; rout = sp[10]
    if r >= rout:
        return z0+hp, 0.0, 0.0
    h, hx, hy = _raw(coef, sp, x, y)
    if r <= rin:
        return z0+h, hx, hy
    t = (r-rin)/(rout-rin)
    w = 0.5*(1.0+np.cos(np.pi*t))
    dw = -0.5*np.pi*np.sin(np.pi*t)/(rout-rin)
    d = h-hp
    return z0+hp+w*d, w*hx+d*dw*rx/r, w*hy+d*dw*ry/r


# ----------------------------------------------------------------------------
# Quadtree of pixel blocks
# ----------------------------------------------------------------------------

def quadtree_blocks(tip_xy, pixel, origin, h0, kappa, domain_radius, kmax, kmin=0, core=0.0, ell=None,
                    gap_cap=None, far=None, cap=None, near_cap=None):
    """Pixel-aligned blocks (cx, cy, half, level) around tip_xy (raster coords).

    Size rule: with ell (the dimensionless rule, default for scans) a block is
    split while  size > kappa * sqrt(ell^2 + dist^2),  ell = sqrt(2 R d_min);
    without ell the older rule  size > h0 + kappa * max(0, dist - core).
    gap_cap = (c, d_min, R) additionally limits the size to c * g(dist),
    g = d_min + dist^2/(2R) the local tip-sample gap of a sphere, so that the
    blocks under the apex stay small compared with the tip-sample distance.
    far = ((r_1, kappa_1), (r_2, kappa_2), ...): beyond r_k blocks may grow as
    kappa_k * dist (taper and far zones, where the surface is smooth and the
    blocks weigh little: refining them changes V by < 0.007%).
    cap = (r_cap, size_cap): blocks closer than r_cap are at most size_cap
    (e.g. one pixel, to resolve pixel-scale topography everywhere in the rough
    region; used by the linear-response study).
    near_cap = (r_near, size_near): the same limit for the largest blocks, so that the
    root level may be coarser than size_near beyond r_near (a wide flat far zone).

    origin: raster coordinate of a pixel EDGE (x0 - dx/2, y0 - dy/2); block of
    level k with index (I, J) covers [origin + I s, origin + (I+1) s), s = pixel 2**k.
    Square pixels are assumed.
    """
    tx, ty = float(tip_xy[0]), float(tip_xy[1])
    ox, oy = float(origin[0]), float(origin[1])
    s = pixel*2.0**kmax
    i0 = int(np.floor((tx-domain_radius-ox)/s)); i1 = int(np.ceil((tx+domain_radius-ox)/s))
    j0 = int(np.floor((ty-domain_radius-oy)/s)); j1 = int(np.ceil((ty+domain_radius-oy)/s))
    stack = [(kmax, I, J) for I in range(i0, i1) for J in range(j0, j1)]
    out = []
    while stack:
        k, I, J = stack.pop()
        s = pixel*2.0**k
        xa = ox+I*s; ya = oy+J*s
        cx = xa+0.5*s; cy = ya+0.5*s
        if k == kmax and np.hypot(cx-tx, cy-ty) > domain_radius:
            continue
        ddx = max(xa-tx, 0.0, tx-(xa+s)); ddy = max(ya-ty, 0.0, ty-(ya+s))
        dist = np.hypot(ddx, ddy)
        limit = (kappa*np.sqrt(ell*ell+dist*dist)) if ell is not None else (h0+kappa*max(dist-core, 0.0))
        if gap_cap is not None:
            limit = min(limit, gap_cap[0]*(gap_cap[1]+dist*dist/(2.0*gap_cap[2])))
        if far is not None:
            for r_f, k_f in far:
                if dist > r_f:
                    limit = max(limit, k_f*dist)
        if cap is not None and dist < cap[0]:
            limit = min(limit, cap[1])
        if near_cap is not None and dist < near_cap[0]:
            limit = min(limit, near_cap[1])
        if k > kmin and s > limit:
            for a in (0, 1):
                for b in (0, 1):
                    stack.append((k-1, 2*I+a, 2*J+b))
        else:
            out.append((cx, cy, 0.5*s, k))
    out.sort(key=lambda b: np.hypot(b[0]-tx, b[1]-ty))
    return np.array(out, float)


# ----------------------------------------------------------------------------
# Panel geometry (Numba)
# ----------------------------------------------------------------------------

def _gauss(n):
    g, w = np.polynomial.legendre.leggauss(n)
    return np.ascontiguousarray(g), np.ascontiguousarray(w)


def _child_gauss(n, m):
    """Tensor rule on m x m children of [-1,1]^2, n x n Gauss each (points, weights)."""
    g, w = np.polynomial.legendre.leggauss(n)
    pts = []; wts = []
    for a in range(m):
        for b in range(m):
            for p in range(n):
                for q in range(n):
                    pts.append((-1+(2*a+1+g[p])/m, -1+(2*b+1+g[q])/m))
                    wts.append(w[p]*w[q]/(m*m))
    return np.ascontiguousarray(pts, float), np.ascontiguousarray(wts, float)


@nb.njit(cache=True, parallel=True, nogil=True)
def _panel_rules(coef, sp, blocks, rule_uv, rule_w, shift):
    """Projected points and Jacobian weights of a tensor rule on every block."""
    n = blocks.shape[0]; nq = rule_uv.shape[0]
    qp = np.empty((n, nq, 3)); wq = np.empty((n, nq))
    for j in nb.prange(n):
        cx = blocks[j, 0]; cy = blocks[j, 1]; a = blocks[j, 2]
        for q in range(nq):
            x = cx+a*rule_uv[q, 0]; y = cy+a*rule_uv[q, 1]
            z, zx, zy = surf(coef, sp, x, y)
            qp[j, q, 0] = x-shift[0]; qp[j, q, 1] = y-shift[1]; qp[j, q, 2] = z
            wq[j, q] = rule_w[q]*a*a*np.sqrt(1.0+zx*zx+zy*zy)
    return qp, wq


@nb.njit(cache=True, parallel=True, nogil=True)
def _collocation_and_self(coef, sp, blocks, shift, g, w):
    """Collocation points, normals and polar self terms (free-space S, K') per block."""
    n = blocks.shape[0]; ng = g.shape[0]
    x = np.empty((n, 3)); nrm = np.empty((n, 3)); sS = np.empty(n); sK = np.empty(n)
    for j in nb.prange(n):
        cx = blocks[j, 0]; cy = blocks[j, 1]; a = blocks[j, 2]
        zc, zx, zy = surf(coef, sp, cx, cy)
        J = np.sqrt(1.0+zx*zx+zy*zy)
        nx = -zx/J; ny = -zy/J; nz = 1.0/J
        x[j, 0] = cx-shift[0]; x[j, 1] = cy-shift[1]; x[j, 2] = zc
        nrm[j, 0] = nx; nrm[j, 1] = ny; nrm[j, 2] = nz
        accS = 0.0; accK = 0.0
        # four triangles (centre, corner e, corner e+1); polar angle over each edge
        for e in range(4):
            th0 = -0.25*np.pi+0.5*np.pi*e
            for p in range(ng):
                th = th0+0.25*np.pi*(g[p]+1.0)
                wt = 0.25*np.pi*w[p]
                c = np.cos(th); s = np.sin(th)
                # distance to the edge of the square along (c, s)
                rho_e = a/max(abs(c), abs(s))
                for q in range(ng):
                    rho = 0.5*rho_e*(g[q]+1.0)
                    wr = 0.5*rho_e*w[q]
                    px = cx+rho*c; py = cy+rho*s
                    z, gx, gy = surf(coef, sp, px, py)
                    dx = rho*c; dy = rho*s; dz = z-zc
                    r2 = dx*dx+dy*dy+dz*dz
                    r = np.sqrt(r2)
                    jac = np.sqrt(1.0+gx*gx+gy*gy)*rho*wr*wt
                    accS += jac/r
                    accK += jac*(dx*nx+dy*ny+dz*nz)/(r2*r)
        sS[j] = accS/(4.0*np.pi); sK[j] = accK/(4.0*np.pi)
    return x, nrm, sS, sK


# relative tolerance of the quadrature-rule thresholds (see _kp_pair)
TIE = 1.0+1e-6


@nb.njit(cache=True, nogil=True, inline="always")
def _kp_pair(i, j, x, nrm, half, area, qp, wq, rqp, rwq, sK, z_plane, eta, far):
    """K'_ss[i, j] times 4 pi (direct + grounded-plane image).

    Source panel j seen from collocation point i, for the direct part and for
    its image separately (distance d to the panel centre, side s_j):
        i == j (direct)  -> polar self term sK;
        d < eta * s_j    -> refined rule (children);
        d < far * s_j    -> n x n Gauss rule;
        otherwise        -> one point (panel centre on the surface, true area).
    far <= 0 disables the one-point rule.  The thresholds carry a relative
    tolerance TIE: on the pixel quadtree many pairs sit EXACTLY at a
    threshold (e.g. 12 nm = 6 x 2 nm), and without it a roundoff-level change
    of the heights switches the rule and V jumps by ~1e-5 (fatal for
    derivatives with respect to the topography).
    """
    nq = qp.shape[1]; nr = rqp.shape[1]
    ox = x[i, 0]; oy = x[i, 1]; oz = x[i, 2]
    nx = nrm[i, 0]; ny = nrm[i, 1]; nz = nrm[i, 2]
    side = 2.0*half[j]
    cx = x[j, 0]; cy = x[j, 1]; cz = x[j, 2]
    dd = np.sqrt((ox-cx)**2+(oy-cy)**2+(oz-cz)**2)
    acc = 0.0
    if i == j:
        acc = sK[j]*4.0*np.pi
    elif dd < eta*side*TIE:
        for q in range(nr):
            dx = rqp[j, q, 0]-ox; dy = rqp[j, q, 1]-oy; dz = rqp[j, q, 2]-oz
            r2 = dx*dx+dy*dy+dz*dz
            acc += rwq[j, q]*(dx*nx+dy*ny+dz*nz)/(r2*np.sqrt(r2))
    elif far <= 0.0 or dd < far*side*TIE:
        for q in range(nq):
            dx = qp[j, q, 0]-ox; dy = qp[j, q, 1]-oy; dz = qp[j, q, 2]-oz
            r2 = dx*dx+dy*dy+dz*dz
            acc += wq[j, q]*(dx*nx+dy*ny+dz*nz)/(r2*np.sqrt(r2))
    else:
        dx = cx-ox; dy = cy-oy; dz = cz-oz
        acc += area[j]*(dx*nx+dy*ny+dz*nz)/(dd*dd*dd)
    czi = 2.0*z_plane-cz
    di = np.sqrt((ox-cx)**2+(oy-cy)**2+(oz-czi)**2)
    if di < eta*side*TIE:
        for q in range(nr):
            dx = rqp[j, q, 0]-ox; dy = rqp[j, q, 1]-oy; dz = 2*z_plane-rqp[j, q, 2]-oz
            r2 = dx*dx+dy*dy+dz*dz
            acc -= rwq[j, q]*(dx*nx+dy*ny+dz*nz)/(r2*np.sqrt(r2))
    elif far <= 0.0 or di < far*side*TIE:
        for q in range(nq):
            dx = qp[j, q, 0]-ox; dy = qp[j, q, 1]-oy; dz = 2*z_plane-qp[j, q, 2]-oz
            r2 = dx*dx+dy*dy+dz*dz
            acc -= wq[j, q]*(dx*nx+dy*ny+dz*nz)/(r2*np.sqrt(r2))
    else:
        dx = cx-ox; dy = cy-oy; dz = czi-oz
        acc -= area[j]*(dx*nx+dy*ny+dz*nz)/(di*di*di)
    return acc


@nb.njit(cache=True, parallel=True, nogil=True)
def _fill_ass_T(outT, scale, x, nrm, half, area, qp, wq, rqp, rwq, sK, z_plane, eta, far):
    """outT[j, i] = delta_ij + scale * K'_ss[i, j]: the TRANSPOSE of A_ss written
    in place (outT is a C-ordered block of A0^T, i.e. of the Fortran-ordered A0
    that LAPACK factorizes without copying).  Loops over source panels."""
    n = x.shape[0]
    s4 = scale/(4.0*np.pi)
    for j in nb.prange(n):
        for i in range(n):
            v = s4*_kp_pair(i, j, x, nrm, half, area, qp, wq, rqp, rwq, sK, z_plane, eta, far)
            outT[j, i] = v+1.0 if i == j else v


# ----------------------------------------------------------------------------
# Sample builder compatible with full_bem.solve_am_fm_joint_lu
# ----------------------------------------------------------------------------

DEFAULTS = dict(kappa=0.25, h0_nm=2.0, core_nm=0.0, ell_nm=None, gap_cap=None, far_growth=None, kmin=0, kmax=7, domain_radius_nm=1200.0,
                n_gauss=3, near_children=4, eta=2.0, n_polar=6, far=6.0)


def build_pixel_sample(base_thickness, eps_r, surface, tip_xy, hp, pixel,
                       origin, rough_inner, rough_outer, z_plane=0.0, tip_h=None, **opts):
    """Sample cache on the pixel quadtree.  All lengths in metres.

    surface: SplineSurface (brought to the height hp beyond rough_inner/outer) or
    None (flat plane z0 + hp).  tip_h: height of the surface under the tip that
    positions the tip (default: the sample's own height there).  tip_xy and origin
    are raster coordinates; the returned geometry is in the BEM frame (tip axis at
    x = y = 0).
    """
    o = dict(DEFAULTS); o.update(opts)
    z0 = z_plane+float(base_thickness)
    lam = bem.dielectric_lambda(bem.EPS0, float(eps_r)*bem.EPS0)
    # Align the quadtree on the tip's pixel (shifted by whole pixels from the
    # raster origin): blocks stay unions of pixels and the layout relative to
    # the tip depends only on the tip's offset inside its pixel.
    kmax = int(o["kmax"])
    cx = origin[0]+np.floor((tip_xy[0]-origin[0])/pixel)*pixel
    cy = origin[1]+np.floor((tip_xy[1]-origin[1])/pixel)*pixel
    half_top = (2.0**(kmax-1) if kmax > 0 else 0.0)*pixel
    origin = (cx-half_top, cy-half_top)
    ell = None if o.get("ell_nm") is None else float(o["ell_nm"])*1e-9
    blocks = quadtree_blocks(tip_xy, pixel, origin, o["h0_nm"]*1e-9, o["kappa"],
                             o["domain_radius_nm"]*1e-9, int(o["kmax"]), int(o["kmin"]),
                             o["core_nm"]*1e-9, ell=ell, gap_cap=o.get("gap_cap"), far=o.get("far_growth"),
                             cap=None if o.get("cap_nm") is None else (o["cap_nm"][0]*1e-9, o["cap_nm"][1]*1e-9),
                             near_cap=None if o.get("near_cap_nm") is None
                             else (o["near_cap_nm"][0]*1e-9, o["near_cap_nm"][1]*1e-9))
    # canonical order (integer block-centre coordinates relative to the tip
    # pixel): identical layouts give identical arrays, whatever the rounding
    unit = pixel*2.0**(int(o["kmin"])-1)
    iq = np.rint((blocks[:, 0]-cx)/unit).astype(np.int64)
    jq = np.rint((blocks[:, 1]-cy)/unit).astype(np.int64)
    blocks = blocks[np.lexsort((jq, iq, iq*iq+jq*jq))]
    if surface is None:
        coef = np.zeros((1, 1, 4, 4)); sp = flat_params(tip_xy, hp, z0)
    else:
        coef = surface.coef; sp = surface.params(tip_xy, hp, rough_inner, rough_outer, z0)
    shift = np.array([tip_xy[0], tip_xy[1]], float)
    uv, w = _child_gauss(int(o["n_gauss"]), 1)
    ruv, rw = _child_gauss(int(o["n_gauss"]), int(o["near_children"]))
    qp, wq = _panel_rules(coef, sp, blocks, uv, w, shift)
    rqp, rwq = _panel_rules(coef, sp, blocks, ruv, rw, shift)
    area = rwq.sum(axis=1)
    wq *= (area/wq.sum(axis=1))[:, None]
    g, gw = _gauss(int(o["n_polar"]))
    x, nrm, sS, sK = _collocation_and_self(coef, sp, blocks, shift, g, gw)
    if not np.all(np.isfinite(qp)) or not np.all(np.isfinite(rqp)):
        raise ValueError("pixel mesh queries the spline outside the raster")
    kargs = (x, nrm, np.ascontiguousarray(blocks[:, 2]), area, qp, wq, rqp, rwq, sK,
             float(z_plane), float(o["eta"]), float(o["far"]))

    def fill_A_ss_T(outT):
        """Write A_ss^T = (I + 2 lambda K'_ss)^T into the C-ordered block outT."""
        _fill_ass_T(outT, 2.0*lam, *kargs)

    def refined_rule(idx, m):
        """m x m children of n x n Gauss on blocks idx (weights rescaled to the block areas)."""
        idx = np.asarray(idx, int)
        cuv, cw = _child_gauss(int(o["n_gauss"]), int(m))
        q, wgt = _panel_rules(coef, sp, np.ascontiguousarray(blocks[idx]), cuv, cw, shift)
        wgt *= (area[idx]/wgt.sum(axis=1))[:, None]
        return q, wgt

    def height_fn(xm, ym):
        xm = np.asarray(xm, float)+shift[0]; ym = np.asarray(ym, float)+shift[1]
        xb, yb = np.broadcast_arrays(xm, ym)
        out = np.array([surf(coef, sp, float(a), float(b))[0]-z0
                        for a, b in zip(xb.ravel(), yb.ravel())])
        return out.reshape(xb.shape)

    return {
        "base_thickness": float(base_thickness), "eps_r": float(eps_r),
        "height_fn": height_fn, "z_plane": float(z_plane), "lambda": lam,
        "surface_faces": np.zeros((len(blocks), 0), int),
        "surface_vertices": qp.reshape(-1, 3),
        "surface_centroids": x, "surface_areas": area, "surface_normals": nrm,
        "surface_qp": qp, "surface_wq": wq, "S_self": sS,
        "K_ss": None, "S_ss": None, "A_ss": None, "A_ss_fill_T": fill_A_ss_T,
        "kprime_args": kargs, "refined_rule": refined_rule,
        "blocks": blocks, "block_origin": origin, "tip_surface_h": tip_h,
        "tip_offset": ((tip_xy[0]-cx)/pixel, (tip_xy[1]-cy)/pixel),
        "sample_mesh_meta": {"mesh_type": "pixel_quadtree", "n_faces": int(len(blocks)),
                             "levels": np.bincount((blocks[:, 3]-blocks[:, 3].min()).astype(int)).tolist(),
                             **o},
    }


def panel_average(sample, fn):
    """Exact-quadrature integral of fn(x, y) [BEM frame, m] over each panel / area."""
    qp = sample["surface_qp"]; wq = sample["surface_wq"]
    vals = fn(qp[..., 0], qp[..., 1])
    return np.sum(vals*wq, axis=1)/np.sum(wq, axis=1)


# ----------------------------------------------------------------------------
# Charge projection onto blocks and kernel lookup
# ----------------------------------------------------------------------------

def block_sampling(blocks, shift, n=3, m=4):
    """Projected-area sampling of every block: points (N, M, 2) in the raster
    frame and weights (N, M) that sum to the projected block area s**2."""
    uv, w = _child_gauss(n, m)
    cx = blocks[:, 0][:, None]; cy = blocks[:, 1][:, None]; a = blocks[:, 2][:, None]
    pts = np.stack([cx+a*uv[None, :, 0], cy+a*uv[None, :, 1]], axis=-1)
    return pts, w[None, :]*a*a


def locate(blocks, xy, origin):
    """Index of the block containing each raster-frame point (-1 outside)."""
    xy = np.atleast_2d(np.asarray(xy, float))-np.asarray(origin, float)[None, :]
    out = np.full(len(xy), -1, int)
    lev = blocks[:, 3]
    for k in np.unique(lev):
        sel = np.flatnonzero(lev == k)
        s = 2.0*blocks[sel[0], 2]
        ox = blocks[sel, 0]-blocks[sel, 2]-origin[0]; oy = blocks[sel, 1]-blocks[sel, 2]-origin[1]
        table = {(int(np.rint(x/s)), int(np.rint(y/s))): j for x, y, j in zip(ox, oy, sel)}
        I = np.floor(xy[:, 0]/s+1e-12).astype(int); J = np.floor(xy[:, 1]/s+1e-12).astype(int)
        for p, key in enumerate(zip(I, J)):
            j = table.get(key)
            if j is not None:
                out[p] = j
    return out


@nb.njit(cache=True, nogil=True)
def _min_sphere_distance(coef, sp, cx, cy, cz, R, half, step):
    """min |P - c| - R over surface points P on a grid of +-half around (cx, cy)."""
    n = int(np.ceil(half/step))
    best = 1e300
    for a in range(-n, n+1):
        for b in range(-n, n+1):
            x = cx+a*step; y = cy+b*step
            if (a*step)**2+(b*step)**2 > half*half:
                continue
            z, zx, zy = surf(coef, sp, x, y)
            d = np.sqrt((x-cx)**2+(y-cy)**2+(z-cz)**2)-R
            if d < best:
                best = d
    return best


def scaled_ell(surface, tip_xy, hp, R, gap, rough_inner, rough_outer, z0, pixel, target=0.0):
    """l = sqrt(2 R d_min) with d_min the minimum distance between the spherical
    apex (tip at hp + gap) and the tapered spline surface (brought to the height
    `target` far from the tip), rounded down to the 2**(1/16) ladder below the gap
    (as for the tip mesh), so that scans reuse few layouts."""
    if surface is None:
        dmin = gap
    else:
        sp = surface.params(tip_xy, target, rough_inner, rough_outer, z0)
        step = min(0.25*pixel, 0.1*np.sqrt(2*R*gap))
        dmin = _min_sphere_distance(surface.coef, sp, float(tip_xy[0]), float(tip_xy[1]),
                                    z0+hp+gap+R, R, min(2.0*R, rough_inner), step)
        dmin = float(min(max(dmin, 1e-3*gap), gap))
    dmin = gap*2.0**(np.floor(16.0*np.log2(dmin/gap)+1e-9)/16.0)
    return float(np.sqrt(2.0*R*dmin)), float(dmin)


def scaled_mesh_options(pixel_nm, ell_nm, kappa, max_block_nm, domain_radius_nm,
                        gap_frac=None, dmin_nm=None, R_nm=None, far_radius_nm=None, kappa_far=None,
                        far_max_block_nm=None, near_radius_nm=1200.0):
    """Quadtree options for the dimensionless rule (sub-pixel blocks if needed).

    gap_frac: optional cap  size <= gap_frac * (d_min + r^2/2R).
    far_max_block_nm: when the domain extends beyond near_radius_nm, blocks may grow up to
    this size there (max_block_nm still holds within near_radius_nm)."""
    smallest = kappa*ell_nm
    cap = None
    if gap_frac is not None:
        smallest = min(smallest, gap_frac*dmin_nm)
        cap = (float(gap_frac), float(dmin_nm)*1e-9, float(R_nm)*1e-9)
    kmin = min(0, int(np.floor(np.log2(smallest/pixel_nm))))
    near_cap = None
    if far_max_block_nm is not None and float(domain_radius_nm) > float(near_radius_nm) \
            and float(far_max_block_nm) > float(max_block_nm):
        near_cap = (float(near_radius_nm), float(max_block_nm))
        max_block_nm = float(far_max_block_nm)
    kmax = max(kmin, int(np.floor(np.log2(max_block_nm/pixel_nm)+1e-9)))
    if kappa_far is None:
        far = None
    elif np.ndim(kappa_far) == 0:
        far = ((float(far_radius_nm)*1e-9, float(kappa_far)),)
    else:
        far = tuple((float(r)*1e-9, float(k)) for r, k in zip(far_radius_nm, kappa_far))
    return dict(kappa=float(kappa), ell_nm=float(ell_nm), kmin=kmin, kmax=kmax,
                domain_radius_nm=float(domain_radius_nm), gap_cap=cap, far_growth=far, near_cap_nm=near_cap)


