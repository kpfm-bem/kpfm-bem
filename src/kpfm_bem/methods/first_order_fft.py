# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""First-order KPFM image by FFT correlations.

Same physics and the same tip frame as src/kpfm_bem/methods/first_order.py (validated in real space); here
every term is a correlation over all tip positions r_s at once, on a regular grid of step
Delta (default half a topography pixel).  With q = sigma Delta^2 (cell charges), hd = h Delta^2,
D_i the stencil of the i-th derivative in the tip height and X^(i) = sum_k D_ik X_k:

  W^(i)(r_s) = -[ e0(eps-1) ( S^(i) + T^(i) ) + ff Loc^(i) ] + h_p(r_s) Pc^(i)
    S^(i)   = sum_c (hd E_sigma) (r_s+u) . (w Fct^(i))(u)          film field of the charge
    Loc^(i) = sum (q h)(r_s+u) (w F_z^(i))(u)                       local (bound charge) term
    T^(i)   = sum_t sum_ab binom Q_t^(a) H_t^(b),  a + b = i         charges induced on the tip
       Q_t^(a) = sum q(r_s+u) G_t^(a)(u),  H_t^(b) = sum hd(r_s+u)(w N_t^(b))(u) - h_p c_t^(b)
    Pc^(i)  = sum q(r_s+u) P^(i)(|u|)                                the -h_p part of eta
  dC^(i) = sum hd (w K_C^(i)) - h_p IKC^(i)
  V0^(i) = sum q(r_s+u) phi_1^(i)(|u|)                              flat potential (reciprocity)
  dV_AM = W^(1)/(h C') - V0_AM dC^(1)/(h C'),  dV_FM = W^(2)/(h^2 C'') - V0_FM dC^(2)/(h^2 C'')

G_t (panel density induced per unit bound charge at offset u) comes from the adjoint of the
flat system; N_t = E_t . Fct with E_t the field of panel t; P, phi_1, K_C and the constants
c_t, IKC are integrated once over the sample domain (as in the full BEM pair).  phi_1(a) is the
flat signal of a unit charge at distance a by reciprocity in the same discrete flat system as C',
C'' and the tip field: -(potential of the charge at the tip collocation points) . Z^T (tip areas),
as the real-space version computes it.  The plane potential of the 1 V tip over the analytic film
is not consistent with that system when C'' depends on the sample domain (a 10 um cone: 2.3%
between 1200 nm and 10 um), and the large, nearly cancelling dC terms then amplified the
difference (8% of the roughness effect in FM).
"""
from __future__ import annotations

import time
import numpy as np
import numba as nb
from scipy.signal import fftconvolve
from scipy.linalg import lu_solve
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline

from kpfm_bem.methods.first_order import NM, EPS0, K4, DS, taper, _deep_images_field

D0 = np.array([0, 0, 0, 1.0, 0, 0, 0])
DI = {0: D0, 1: DS[1], 2: DS[2]}


# ----------------------------------------------------------------------------- Numba kernels

@nb.njit(parallel=True, cache=True)
def _panel_N(qp, wq, zI, c0, cxy, cz, depth, cn, U, Fct):
    """N[t, j] = E_t(U_j) . Fct_j: field on the plane of a unit density on panel t (its
    quadrature points, mirror image c0, deep images aggregated at the panel centroid).
    1/(4 pi eps0) omitted."""
    nt = qp.shape[0]; nq = qp.shape[1]; nu = U.shape[0]; ni = depth.shape[0]
    out = np.zeros((nt, nu))
    for t in nb.prange(nt):
        Qt = 0.0
        for a in range(nq):
            Qt += wq[t, a]
        for j in range(nu):
            ex = 0.0; ey = 0.0; ez = 0.0
            for a in range(nq):
                dx = U[j, 0]-qp[t, a, 0]; dy = U[j, 1]-qp[t, a, 1]; hs = qp[t, a, 2]-zI
                r2 = dx*dx+dy*dy+hs*hs; f = wq[t, a]/(r2*np.sqrt(r2))
                ex += f*dx*(1.0+c0); ey += f*dy*(1.0+c0); ez += f*hs*(c0-1.0)
            dx = U[j, 0]-cxy[t, 0]; dy = U[j, 1]-cxy[t, 1]; r2p = dx*dx+dy*dy
            for k in range(ni):
                d = cz[t]+depth[k]; r2 = r2p+d*d; f = Qt*cn[k]/(r2*np.sqrt(r2))
                ex += f*dx; ey += f*dy; ez += f*d
            out[t, j] = ex*Fct[j, 0]+ey*Fct[j, 1]+ez*Fct[j, 2]
    return out


@nb.njit(parallel=True, cache=True)
def _colloc_potential(xc, U, zI, ff, depth, cn):
    """Phi[j, i]: potential at collocation point x_i (3D, tip frame) of a unit charge bound to
    the interface at the plane point U_j.  1/(4 pi eps0) omitted."""
    nu = U.shape[0]; nt = xc.shape[0]; ni = depth.shape[0]
    out = np.zeros((nu, nt))
    for j in nb.prange(nu):
        for i in range(nt):
            dx = xc[i, 0]-U[j, 0]; dy = xc[i, 1]-U[j, 1]; hz = xc[i, 2]-zI; r2p = dx*dx+dy*dy
            s = ff/np.sqrt(r2p+hz*hz)
            for k in range(ni):
                d = hz+depth[k]; s += cn[k]/np.sqrt(r2p+d*d)
            out[j, i] = s
    return out


# ----------------------------------------------------------------------------- helpers

def _offsets(K, delta):
    j = np.arange(-K, K+1)*delta
    X, Y = np.meshgrid(j, j)                                  # [iy, ix]
    return np.column_stack([X.ravel(), Y.ravel()])


def _polar(rmin, rmax, nang=96, center=(0.0, 0.0)):
    """Polar rule on rmin < r < rmax around center: points, weights, radial offsets (dx, dy)."""
    edges = [rmin]
    r = max(rmin, 1e-10)
    while edges[-1] < rmax:
        edges.append(min(rmax, max(edges[-1]*1.5, edges[-1]+0.5*NM)))
    g, w = np.polynomial.legendre.leggauss(8)
    rr = np.concatenate([0.5*(a+b)+0.5*(b-a)*g for a, b in zip(edges[:-1], edges[1:])])
    wr = np.concatenate([0.5*(b-a)*w for a, b in zip(edges[:-1], edges[1:])])
    th = 2*np.pi*np.arange(nang)/nang
    R, T = np.meshgrid(rr, th, indexing="ij")
    dx = (R*np.cos(T)).ravel(); dy = (R*np.sin(T)).ravel()
    pts = np.column_stack([center[0]+dx, center[1]+dy])
    return pts, np.outer(wr*rr, np.full(nang, 2*np.pi/nang)).ravel(), dx, dy


def corr(A, B):
    """C[s] = sum_u A[s+u] B[u] over the kernel B (odd, centred): 'valid' part."""
    return fftconvolve(A, B[::-1, ::-1], mode="valid")


def box_conv(qB, b0, tshape, make):
    """R[t] = sum_j qB[j] F(t - b0 - j) at the targets t (0 <= t < tshape, node units) of the
    sources qB, whose node [0, 0] is at b0 relative to target [0, 0]: a linear convolution over
    the source box only (the zeros around the charge are not transformed).  make(K) returns F
    on the square of offsets |iy|, |ix| <= K (centred)."""
    nby, nbx = qB.shape; ny, nx = tshape
    vy0 = -b0[0]-(nby-1); vy1 = ny-1-b0[0]; vx0 = -b0[1]-(nbx-1); vx1 = nx-1-b0[1]
    K = int(max(abs(vy0), abs(vy1), abs(vx0), abs(vx1)))
    F = make(K)[K+vy0:K+vy1+1, K+vx0:K+vx1+1]
    return fftconvolve(qB, F, mode="full")[nby-1:nby-1+ny, nbx-1:nbx-1+nx]


# ----------------------------------------------------------------------------- kernels of the tip frame

class FFTKernels:
    """Grid kernels of the tip frame TF (first_order.TipFrame) for grid step delta (m).
    K_lin: radius of the w-weighted kernels (rough zone); K_tip: radius of the tip-panel
    channels (their products decay as 1/rho^6)."""

    def __init__(self, TF, delta_m, K_tip_nm=150.0, verbose=False):
        t0 = time.perf_counter()
        self.TF = TF; self.delta = d = float(delta_m)
        f = TF.film; eps = f.eps; e0 = EPS0
        self.R = TF.mesh_opts["domain_radius_nm"]*NM
        self.Klin, self.Ktip = self.sizes(TF.cfg, d, K_tip_nm)
        U = _offsets(self.Klin, d); n = 2*self.Klin+1
        w = taper(TF, np.hypot(U[:, 0], U[:, 1]))
        Fk = [TF.F(k, U) for k in range(7)]
        self.wF = {}; self.wKC = {}
        for i in (0, 1, 2):
            Fi = sum(DI[i][k]*Fk[k] for k in range(7))
            self.wF[i] = [(w*Fi[:, c]).reshape(n, n) for c in range(3)]
            KC = sum(DI[i][k]*e0*(eps-1)*(Fk[k][:, 0]**2+Fk[k][:, 1]**2+Fk[k][:, 2]**2/eps) for k in range(7))
            self.wKC[i] = (w*KC).reshape(n, n)
        # IKC^(i): K_C integrated over the domain (axisymmetric tables)
        rr = np.linspace(0, self.R, 200001)
        self.IKC = {}
        for i in (0, 1, 2):
            kc = sum(DI[i][k]*e0*(eps-1)*(TF.F_r[k](rr)**2+TF.F_z[k](rr)**2/eps) for k in range(7))
            self.IKC[i] = float(trapezoid(2*np.pi*rr*kc, rr))
        self._radial_tables()
        self._tip_channels()
        if verbose:
            print(f"FFT kernels: K_lin {n}x{n}, K_tip {2*self.Ktip+1}^2, {TF.sys[3]['nt']} panels, "
                  f"{time.perf_counter()-t0:.1f} s", flush=True)

    @staticmethod
    def sizes(cfg, delta_m, K_tip_nm=150.0):
        """Half widths in nodes of the topography kernel (BEM_ROUGH_OUTER_NM) and of the tip kernel."""
        return (int(np.ceil(float(cfg["bem_rough_outer_nm"])*NM/delta_m)), int(np.ceil(K_tip_nm*NM/delta_m)))

    # ---- radial functions of |r_q - r_s|: P (the -h_p part) and phi_1 (flat signal)
    def _radial_tables(self):
        TF = self.TF; f = TF.film; eps = f.eps; e0 = EPS0; R = self.R
        a = np.concatenate([np.linspace(0, 30, 61), np.geomspace(31, max(32.0, 3.0*R/NM), 120)])*NM
        self.a = a
        P = np.zeros((7, len(a))); Phi = np.zeros((7, len(a)))
        # The integrand E_charge . F has two peaks: the field of the charge (1/rho^2 at the charge) and the
        # tip field F (within tens of nm of the axis).  Near the axis one polar rule centred on the charge
        # resolves both.  Farther away its angular step at the axis, a 2 pi/96, misses the peak of F (39 nm
        # at a = 600 nm, 200 nm at 3 um: errors of 1 %, 15 % of the signal of a charge at 1.5, 3 um), so the
        # integral is split smoothly: a disc around the charge with the rule centred on it, the rest with a
        # rule centred on the axis.
        a_split = 30.0*NM
        tip_rule = _polar(0.0, R, nang=128)
        for j, aj in enumerate(a):
            if aj <= a_split:
                pts, wts, dx, dy = _polar(0.0, R+aj, nang=96, center=(aj, 0.0))
                parts = [(pts, wts, dx, dy)]
            else:
                rc = 0.5*aj
                cutoff = lambda rho: 1.0-np.clip((rho-0.5*rc)/(0.5*rc), 0.0, 1.0)**2*(3.0-2.0*np.clip((rho-0.5*rc)/(0.5*rc), 0.0, 1.0))
                pts, wts, dx, dy = _polar(0.0, rc, nang=96, center=(aj, 0.0))
                p2, w2, _, _ = tip_rule
                dx2 = p2[:, 0]-aj; dy2 = p2[:, 1]
                parts = [(pts, wts*cutoff(np.hypot(dx, dy)), dx, dy), (p2, w2*(1.0-cutoff(np.hypot(dx2, dy2))), dx2, dy2)]
            for pts, wts, dx, dy in parts:
                inside = (np.hypot(pts[:, 0], pts[:, 1]) < R) & (wts != 0.0)
                pts, wts, dx, dy = pts[inside], wts[inside], dx[inside], dy[inside]
                rho = np.hypot(dx, dy); r3 = np.maximum(rho, 1e-30)**3
                Ed = f.ff*K4*np.stack([dx/r3, dy/r3], 1)
                Ei = _deep_images_field(np.array([[aj, 0.0]]), np.array([1.0]), np.zeros(1), np.ascontiguousarray(pts),
                                        f.depth, f.cn)*K4
                for k in range(7):
                    F = TF.F(k, pts)
                    integ = Ed[:, 0]*F[:, 0]+Ed[:, 1]*F[:, 1]+Ei[:, 0]*F[:, 0]+Ei[:, 1]*F[:, 1]+Ei[:, 2]*F[:, 2]/eps
                    P[k, j] += e0*(eps-1)*np.sum(wts*integ)
            if aj < R:
                for k in range(7):
                    P[k, j] += f.ff*TF.F(k, np.array([[aj, 0.0]]))[0, 2]
        # flat signal of a unit bound charge at distance a, by reciprocity in the discrete flat system
        from kpfm_bem.methods.second_order_fft import tip_Z
        U = np.ascontiguousarray(np.column_stack([a, np.zeros_like(a)]))
        for k, (s, Z) in enumerate(zip(TF.sys, tip_Z(TF))):
            Phi[k] = -_colloc_potential(np.ascontiguousarray(s["xc"]), U, TF.zI, f.ff, f.depth, f.cn)@(Z.T@s["area"])*K4
        self.P = {i: CubicSpline(a, sum(DI[i][k]*P[k] for k in range(7))) for i in (1, 2)}
        self.Phi1 = {i: CubicSpline(a, sum(DI[i][k]*Phi[k] for k in range(7))) for i in (1, 2)}
        self.a_max = a[-1]

    def radial_kernel(self, tab, K):
        U = _offsets(K, self.delta); r = np.hypot(U[:, 0], U[:, 1]); n = 2*K+1
        v = np.where(r <= self.a_max, tab(np.minimum(r, self.a_max)), 0.0)
        return v.reshape(n, n)

    # ---- tip-panel channels w N_t^(b) and constants c_t^(b) (the induced densities: induced_on_scan)
    def _tip_channels(self):
        TF = self.TF; f = TF.film; eps = f.eps; d = self.delta
        U = np.ascontiguousarray(_offsets(self.Ktip, d)); n = 2*self.Ktip+1
        w = taper(TF, np.hypot(U[:, 0], U[:, 1]))
        nt = TF.sys[3]["nt"]
        N = {b: np.zeros((nt, len(U))) for b in (0, 1, 2)}
        c = {b: np.zeros(nt) for b in (0, 1, 2)}
        Pp, Pw, _, _ = _polar(self.Ktip*d, self.R, nang=128)       # annulus for the constants
        Pp = np.ascontiguousarray(Pp)
        for k, s in enumerate(TF.sys):
            qp = np.ascontiguousarray(s["qp"]); wq = np.ascontiguousarray(s["wq"])
            cxy = np.ascontiguousarray(s["xc"][:, :2]); cz = s["xc"][:, 2]-TF.zI
            Fct = TF.F(k, U)*np.array([1, 1, 1/eps]); Fct_far = TF.F(k, Pp)*np.array([1, 1, 1/eps])
            Nk = _panel_N(qp, wq, TF.zI, -f.beta, cxy, cz, f.depth, f.cn, U, np.ascontiguousarray(Fct))*K4
            Nf = _panel_N(qp, wq, TF.zI, -f.beta, cxy, cz, f.depth, f.cn, Pp, np.ascontiguousarray(Fct_far))*K4
            inner = np.hypot(U[:, 0], U[:, 1]) < self.Ktip*d
            ck = (Nk[:, inner].sum(1))*d*d+Nf@Pw
            for a in (0, 1, 2):
                if DI[a][k] != 0:
                    N[a] += DI[a][k]*Nk; c[a] += DI[a][k]*ck
        self.wN = {b: (N[b]*w[None, :]).reshape(nt, n, n) for b in N}
        self.c = c; self.nt = nt


# ----------------------------------------------------------------------------- one image

def charge_box(qgrid):
    """(rows, cols) slices of the bounding box of the non-zero cell charges (None: no charge)."""
    nz = np.argwhere(qgrid != 0)
    if not len(nz):
        return None
    return slice(nz[:, 0].min(), nz[:, 0].max()+1), slice(nz[:, 1].min(), nz[:, 1].max()+1)


def radial_on_scan(KR, qgrid, origin, scan_shape, tab):
    """sum_u q(r_s + u) tab(|u|) at the scan nodes, over the charge box only."""
    box = charge_box(qgrid)
    if box is None:
        return np.zeros(scan_shape)
    by, bx = box
    return box_conv(qgrid[by, bx], (by.start-origin[0], bx.start-origin[1]), scan_shape,
                    lambda K: KR.radial_kernel(tab, K))


def first_order_image(KR, hgrid, qgrid, scan_shape, origin, sub=(slice(None), slice(None))):
    """First-order pair on the scan nodes.

    hgrid, qgrid: topography (m) and cell charges (C) on the master grid of step delta; the
    scan nodes are master nodes [oy + iy, ox + ix] for iy < scan_shape[0], ix < scan_shape[1],
    origin = (oy, ox), with at least max(K_lin, K_tip) master nodes around them; the master grid
    also contains all the charge.  sub = (rows, cols) slices of the scan nodes where the result
    is wanted (the scan points when they are a sub-lattice of the grid): the correlations are
    computed on the whole grid, the node-wise terms (the tip term) only there.
    Returns dict of arrays (the shape of the sub-lattice): dV AM, FM and dC C, Cprime, Csecond,
    plus h_p."""
    TF = KR.TF; f = TF.film; eps = f.eps; e0 = EPS0; d = KR.delta
    ny, nx = scan_shape; My, Mx = origin
    def crop(A, K):
        return A[My-K:My+ny+K, Mx-K:Mx+nx+K]
    hp = hgrid[My:My+ny, Mx:Mx+nx][sub]
    hd = hgrid*d*d
    Kl = KR.Klin
    # film field of the charge where it multiplies the topography (cells: exact in-plane field,
    # deep images), from the charge box only
    Edx, Edy, Eix, Eiy, Eiz = KR.charge_field(qgrid, (My-Kl, Mx-Kl), (ny+2*Kl, nx+2*Kl))
    hk = crop(hd, Kl)
    S = {}; Loc = {}; KC = {}
    for i in (1, 2):
        Fx, Fy, Fz = KR.wF[i]
        S[i] = (corr(hk*(Edx+Eix), Fx)+corr(hk*(Edy+Eiy), Fy)+corr(hk*Eiz, Fz/eps))[sub]
        Loc[i] = corr(crop(qgrid*hgrid, Kl), Fz)[sub]
    for i in (0, 1, 2):
        KC[i] = corr(hk, KR.wKC[i])[sub]-hp*KR.IKC[i]
    Pc = {i: radial_on_scan(KR, qgrid, origin, scan_shape, KR.P[i])[sub] for i in (1, 2)}
    V0 = {i: radial_on_scan(KR, qgrid, origin, scan_shape, KR.Phi1[i])[sub] for i in (1, 2)}
    # tip term: densities induced on the tip by the charge (full range: the potential of a charge
    # over the grounded film decays only as 1/rho out to rho ~ t, so a charge spread over the
    # sample needs the far part), times the topography channels
    Kt = KR.Ktip; hc = crop(hd, Kt)
    Qa = induced_on_scan(KR, qgrid, scan_shape, origin, sub)
    T = {1: np.zeros(hp.shape), 2: np.zeros(hp.shape)}
    # the correlations of the topography with the panel channels: one transform of hc, the
    # kernels in chunks (scipy.signal.fftconvolve would transform hc again for every panel)
    import scipy.fft as sfft
    n = 2*Kt+1; shape = (sfft.next_fast_len(hc.shape[0]+n-1, real=True), sfft.next_fast_len(hc.shape[1]+n-1, real=True))
    Hh = sfft.rfft2(hc, shape); ch = 16
    for t0 in range(0, KR.nt, ch):
        t1 = min(KR.nt, t0+ch)
        Hb = [sfft.irfft2(Hh[None]*sfft.rfft2(KR.wN[b][t0:t1, ::-1, ::-1], shape), shape)[:, n-1:n-1+ny, n-1:n-1+nx][:, sub[0], sub[1]]
              - hp[None]*KR.c[b][t0:t1, None, None] for b in (0, 1, 2)]
        for j, t in enumerate(range(t0, t1)):
            Q = [Qa[a][t] for a in (0, 1, 2)]; H = [Hb[b][j] for b in (0, 1, 2)]
            T[1] += Q[0]*H[1]+Q[1]*H[0]
            T[2] += Q[0]*H[2]+2*Q[1]*H[1]+Q[2]*H[0]
    W = {i: -(e0*(eps-1)*(S[i]+T[i])+f.ff*Loc[i])+hp*Pc[i] for i in (1, 2)}
    h = TF.h; Cp, Cpp = TF.Cj[1], TF.Cj[2]
    vam = V0[1]/h/Cp; vfm = V0[2]/h**2/Cpp
    out = {"AM": W[1]/h/Cp-vam*(KC[1]/h)/Cp, "FM": W[2]/h**2/Cpp-vfm*(KC[2]/h**2)/Cpp,
           "C": KC[0], "Cprime": KC[1]/h, "Csecond": KC[2]/h**2, "hp": hp, "V0_AM": vam, "V0_FM": vfm}
    return out


def induced_on_scan(KR, qgrid, scan_shape, origin, sub=(slice(None), slice(None))):
    """Q^(a)_t at the scan nodes: sum_k DI[a][k] (panel density induced by the charge at height k),
    from second_order_fft.InducedOnGrid on the bounding box of the charge and the scan."""
    from kpfm_bem.methods import second_order_fft as so2
    ny, nx = scan_shape; My, Mx = origin
    nz = np.argwhere(qgrid != 0)
    y0 = min(My, nz[:, 0].min()) if len(nz) else My; y1 = max(My+ny, nz[:, 0].max()+1) if len(nz) else My+ny
    x0 = min(Mx, nz[:, 1].min()) if len(nz) else Mx; x1 = max(Mx+nx, nz[:, 1].max()+1) if len(nz) else Mx+nx
    q = qgrid[y0:y1, x0:x1]
    K = max(q.shape)
    if getattr(KR, "_ind_K", -1) < K:
        KR._ind = so2.InducedOnGrid(KR.TF, so2.tip_Z(KR.TF), KR.delta, K, combos=[DI[a] for a in (0, 1, 2)])
        KR._ind_K = K
    iy = np.arange(ny)[sub[0]]; ix = np.arange(nx)[sub[1]]
    IY, IX = np.meshgrid(iy+My-y0, ix+Mx-x0, indexing="ij")
    sc = KR._ind(q, IY.ravel(), IX.ravel())                                 # (3, nodes, nt)
    return {a: sc[a].T.reshape(-1, len(iy), len(ix)) for a in (0, 1, 2)}


def _cell_field_kernels(K, delta, ff, film):
    """In-plane field of a uniform delta-cell (exact, PV at the cell) and the deep-image field
    of a point charge, at grid offsets |ix|, |iy| <= K.  Per unit charge (C)."""
    from kpfm_bem.methods.first_order import _cells_inplane_field
    U = np.ascontiguousarray(_offsets(K, delta)); n = 2*K+1
    hx = np.array([0.5*delta]); sig = np.array([1.0/delta**2])
    Ed = _cells_inplane_field(np.zeros(1), np.zeros(1), hx, hx, sig, U, 1e9)*K4*ff
    # near cells: field averaged over the observation cell (8x8 Gauss), so that the midpoint
    # rule on the smooth factor h F is second order across the logarithmic edge singularity
    Kn = 4; g, w = np.polynomial.legendre.leggauss(8); ww = np.outer(w, w).ravel()/4.0
    gx, gy = np.meshgrid(0.5*delta*g, 0.5*delta*g); sub = np.column_stack([gx.ravel(), gy.ravel()])
    near = np.where((np.abs(U[:, 0]) <= Kn*delta*1.0001) & (np.abs(U[:, 1]) <= Kn*delta*1.0001))[0]
    obs = np.ascontiguousarray((U[near][:, None, :]+sub[None, :, :]).reshape(-1, 2))
    En = _cells_inplane_field(np.zeros(1), np.zeros(1), hx, hx, sig, obs, 1e9).reshape(len(near), len(ww), 2)
    Ed[near] = np.einsum("nsc,s->nc", En, ww)*K4*ff
    Ei = _deep_images_field(np.zeros((1, 2)), np.ones(1), np.zeros(1), U, film.depth, film.cn)*K4
    return [Ed[:, 0].reshape(n, n), Ed[:, 1].reshape(n, n)], [Ei[:, c].reshape(n, n) for c in range(3)]


def charge_field_on(KR, qgrid, t0, tshape):
    """Film field (Edx, Edy, Eix, Eiy, Eiz) of the cell charges qgrid at the master nodes
    t0 + [0, tshape) (convolution over the charge box)."""
    box = charge_box(qgrid)
    if box is None:
        return tuple(np.zeros(tshape) for _ in range(5))
    by, bx = box; qB = qgrid[by, bx]; b0 = (by.start-t0[0], bx.start-t0[1])
    def make(c):
        def f(K):
            if getattr(KR, "_cf_K", -1) < K:
                KR._cf = _cell_field_kernels(K, KR.delta, KR.TF.film.ff, KR.TF.film); KR._cf_K = K
            (Kdx, Kdy), Ki = KR._cf
            A = (Kdx, Kdy, *Ki)[c]; Kc = KR._cf_K
            return A[Kc-K:Kc+K+1, Kc-K:Kc+K+1]
        return f
    return tuple(box_conv(qB, b0, tshape, make(c)) for c in range(5))


FFTKernels.charge_field = charge_field_on


# ----------------------------------------------------------------------------- package driver

def flat_kernels(KR, physics, offsets_nm, degree):
    """Axisymmetric flat-film densities on the radial grid of KR (V/C per unit area times the
    cell area, i.e. per cell charge): V_B (h = 0) and the polynomial in h of V_A(h) (tip at
    h + d0), with C, C', C'' the same way.  Exact solver, as the full BEM references."""
    from kpfm_bem.bem import axisymmetric as bs
    offs = np.asarray(offsets_nm, float)
    dens = {m: [] for m in ("AM", "FM")}; caps = []
    for o in offs:
        sysm, sol = bs.flat_solution(physics, float(o))
        for m in ("AM", "FM"):
            dens[m].append(sysm.density(sol, m, np.maximum(KR.a, 0.25*NM)))
        caps.append([sol["C"], sol["Cprime"], sol["Csecond"]])
    V = np.vander(offs*NM, degree+1, increasing=True)                    # h in m
    pinv = np.linalg.pinv(V)
    KR.flatA = {m: [CubicSpline(KR.a, c) for c in pinv@np.array(dens[m])] for m in ("AM", "FM")}
    KR.capA = pinv@np.array(caps)                                         # [power, (C, C', C'')]
    sysm, sol = bs.flat_solution(physics, 0.0)
    KR.flatB = {m: CubicSpline(KR.a, sysm.density(sol, m, np.maximum(KR.a, 0.25*NM))) for m in ("AM", "FM")}
    KR.capB = np.array([sol["C"], sol["Cprime"], sol["Csecond"]])


def _scan_lattice(pts, d_nom):
    """(d, (sy, sx)) when the points lie on a regular lattice whose steps are integer multiples
    sy, sx of a grid step d close to d_nom (at most 15% larger), else None."""
    steps = []
    for c in (0, 1):
        u = np.unique(np.round(pts[:, c], 9))
        if len(u) < 2:
            steps.append(None); continue
        s = float(np.min(np.diff(u)))
        if s <= 1e-6 or not np.allclose((u-u[0])/s, np.round((u-u[0])/s), rtol=0.0, atol=1e-6):
            return None
        steps.append(s)
    known = [s for s in steps if s is not None]
    if not known:
        return None
    n = max(1, int(round(known[0]/d_nom)))
    if known[0]/n > 1.15*d_nom:
        n += 1
    d = known[0]/n
    mult = []
    for s in steps:
        m = 1 if s is None else s/d
        if abs(m-round(m)) > 1e-6 or round(m) < 1:
            return None
        mult.append(int(round(m)))
    return d, (mult[1], mult[0])


def run_image(points_nm, cfg, physics, spline, pixel_nm, origin_m, charge_ctx, verbose=True):
    """First order by FFT at arbitrary scan points (nm): computed on the grid nodes covering
    them (step FIRST_ORDER_FFT_DELTA x pixel) and interpolated when they are not nodes.
    SOLUTION_METHOD = "second_order_fft": plus the second order at the points themselves
    (src/kpfm_bem/methods/second_order_fft.py).  Returns a list of result dicts with the columns of the full BEM."""
    from kpfm_bem.methods import first_order as fo
    from kpfm_bem.sample.charge import charge_density_at
    t0 = time.perf_counter()
    pts = np.asarray(points_nm, float).reshape(-1, 2)
    # same rule as the full BEM: the rough zone (BEM_ROUGH_OUTER_NM) around every point must lie
    # inside the topography raster (outside it the spline would repeat the edge values)
    rout = float(cfg["bem_rough_outer_nm"]); xr = spline.xs/NM; yr = spline.ys/NM; eps = 1e-6
    valid = ((pts[:, 0]-rout >= xr[0]-eps) & (pts[:, 0]+rout <= xr[-1]+eps)
             & (pts[:, 1]-rout >= yr[0]-eps) & (pts[:, 1]+rout <= yr[-1]+eps))
    if not valid.all():
        msg = (f"{int((~valid).sum())} of {len(pts)} scan points are closer than BEM_ROUGH_OUTER_NM = {rout:g} nm "
               f"to the edge of the topography raster (x {xr[0]:.1f} .. {xr[-1]:.1f} nm, y {yr[0]:.1f} .. {yr[-1]:.1f} nm)")
        print("WARNING: "+msg+": recorded as NaN", flush=True)
    d = float(cfg.get("first_order_fft_delta", 0.5))*pixel_nm
    xc0 = origin_m[0]/NM+0.5*pixel_nm; yc0 = origin_m[1]/NM+0.5*pixel_nm        # a pixel centre
    from kpfm_bem.config.options import solution_method
    second = solution_method(cfg) == "second_order_fft"
    # margin of nodes around the points (room for the cubic interpolation; second order: also for
    # its interpolation stencils)
    mg = 3+(int(np.ceil(2.5*float(cfg.get("second_order_delta_nm", 2.0))/d)) if second else 0)
    # points on a regular lattice (images, straight profiles along an axis): a grid step that
    # divides the lattice steps (within 15% of FIRST_ORDER_FFT_DELTA x pixel), nodes through
    # the points; the node-wise terms are then evaluated at the points only, and nothing is
    # interpolated
    lat = None if second else _scan_lattice(pts, d)
    if lat is not None:
        d, stride = lat; mg = 0
        xc0 = float(pts[:, 0].min()); yc0 = float(pts[:, 1].min())
    TF = fo.TipFrame(cfg, physics, pixel_nm, origin_m)
    Klin, Ktip = FFTKernels.sizes(cfg, d*NM)
    ix0 = int(np.floor((pts[:, 0].min()-xc0)/d))-mg; ix1 = int(np.ceil((pts[:, 0].max()-xc0)/d))+mg
    iy0 = int(np.floor((pts[:, 1].min()-yc0)/d))-mg; iy1 = int(np.ceil((pts[:, 1].max()-yc0)/d))+mg
    # at least 4 nodes per axis for the cubic interpolation (a line of points, a single point)
    ix0 -= max(0, 4-(ix1-ix0+1))//2+max(0, 4-(ix1-ix0+1)) % 2; ix1 = max(ix1, ix0+3)
    iy0 -= max(0, 4-(iy1-iy0+1))//2+max(0, 4-(iy1-iy0+1)) % 2; iy1 = max(iy1, iy0+3)
    xs = xc0+np.arange(ix0, ix1+1)*d; ys = yc0+np.arange(iy0, iy1+1)*d
    nx, ny = len(xs), len(ys)
    if lat is not None:
        fy = int(round((pts[:, 1].min()-ys[0])/d)); fx = int(round((pts[:, 0].min()-xs[0])/d))
        Ly = int(round((pts[:, 1].max()-pts[:, 1].min())/d)); Lx = int(round((pts[:, 0].max()-pts[:, 0].min())/d))
        sub = (slice(fy, fy+Ly+1, stride[0]), slice(fx, fx+Lx+1, stride[1]))
    else:
        sub = (slice(None), slice(None))
    # charge extent (cells with non-negligible density) on a coarse probe
    cells = fo.charge_cells(charge_ctx, cfg, cell_nm=max(d, 1.0))
    cx = cells["xy"][:, 0]/NM; cy = cells["xy"][:, 1]/NM
    # master grid: the scan nodes with max(K_lin, K_tip) nodes around them (topography terms)
    # and the box of the charge (node units relative to scan node [0, 0]); the long-range charge
    # terms are convolutions from the charge box, so no margin of the size of the charge reach
    Mn = max(Klin, Ktip); cm = int(np.ceil(max(d, 1.0)/d))+1
    if len(cx):
        cbx = (int(np.floor((cx.min()-xs[0])/d))-cm, int(np.ceil((cx.max()-xs[0])/d))+cm)
        cby = (int(np.floor((cy.min()-ys[0])/d))-cm, int(np.ceil((cy.max()-ys[0])/d))+cm)
    else:
        cbx = cby = (0, 0)
    lox = min(-Mn, cbx[0]); hix = max(nx-1+Mn, cbx[1]); loy = min(-Mn, cby[0]); hiy = max(ny-1+Mn, cby[1])
    origin = (-loy, -lox)
    gx = xs[0]+np.arange(lox, hix+1)*d; gy = ys[0]+np.arange(loy, hiy+1)*d
    # memory, before the kernels and the grids: ~700 bytes per master node, 1.5 times the estimate of the
    # induced-charge kernels (second_order_fft.InducedOnGrid: its construction plus what stays alive) and
    # ~1 kB per node of the scan box with its margin (topography terms).  Measured peaks: tutorial case
    # (21 x 21 points, 901^2 nodes) 2.95 / 6.4 GB for sphere / cone, estimated 3.6 / 7.4 GB; realistic case
    # (256^2 points, 1125^2 nodes) 4.2 / 8.2 GB, estimated 4.5 / 8.4 GB; 17-point profile on 2 / 8 um
    # charge rasters (2 nm grid, cone) 6 / 43 GB, about 6.2 / 58 GB by this formula
    from kpfm_bem.methods.second_order_fft import InducedOnGrid
    from kpfm_bem.runtime import check_memory
    Kf, lev, _ = InducedOnGrid.levels_for(d*NM, max(len(gx), len(gy)))
    by_charge = cbx[0] < -Mn or cbx[1] > nx-1+Mn or cby[0] < -Mn or cby[1] > ny-1+Mn
    if by_charge:
        what = (f"the FFT grids ({len(gx)} x {len(gy)} nodes of {d:g} nm, set by the extent of the charge, "
                f"{cx.max()-cx.min():.0f} x {cy.max()-cy.min():.0f} nm)")
        advice = ("Crop the charge raster around the scan (CHARGE_FILE, CHARGE_FILE_LX_NM / CHARGE_FILE_LY_NM), "
                  "free memory, or use SOLUTION_METHOD = \"full_bem\", whose memory does not depend on the charge "
                  "extent (user manual, section 8).")
    else:
        what = (f"the FFT grids ({len(gx)} x {len(gy)} nodes of {d:g} nm: the scan, "
                f"{xs[-1]-xs[0]:.0f} x {ys[-1]-ys[0]:.0f} nm, and BEM_ROUGH_OUTER_NM = {Klin*d:.0f} nm around it)")
        advice = ("Free memory (close other programs), scan a smaller area, or use SOLUTION_METHOD = \"full_bem\", "
                  "whose memory does not depend on the scan size (user manual, section 8).")
    n_scan = (nx+2*Mn)*(ny+2*Mn)
    check_memory(700.0*len(gx)*len(gy)+1.5*InducedOnGrid.bytes_needed(TF.sys[3]["nt"], 3, Kf, lev)+1000.0*n_scan,
                 what, advice)
    KR = FFTKernels(TF, d*NM, verbose=verbose)
    flat_kernels(KR, physics, cfg["flat_cache_offsets_nm"], int(cfg["flat_cache_poly_degree"]))
    h = np.zeros((len(gy), len(gx))); q = np.zeros_like(h)
    lim = KR.Klin*d+d
    jx = np.where((gx >= xs[0]-lim) & (gx <= xs[-1]+lim))[0]; jy = np.where((gy >= ys[0]-lim) & (gy <= ys[-1]+lim))[0]
    Xn, Yn = np.meshgrid(gx[jx], gy[jy])
    h[jy[0]:jy[-1]+1, jx[0]:jx[-1]+1] = spline.h(Xn*NM, Yn*NM)
    if len(cx):                                                           # cell averages of sigma
        kx = slice(cbx[0]-lox, cbx[1]-lox+1); ky = slice(cby[0]-loy, cby[1]-loy+1)
        X, Y = np.meshgrid(gx[kx], gy[ky])
        o = ((np.arange(8)+0.5)/8-0.5)*d
        q[ky, kx] = sum(charge_density_at(charge_ctx, X+a, Y+b) for a in o for b in o)/64.0*(d*NM)**2
    t_setup = time.perf_counter()-t0
    import scipy.fft
    nthr = max(1, int(cfg.get("n_workers", 1)))*max(1, int(cfg.get("numba_threads_per_worker", 1)))
    with scipy.fft.set_workers(max(1, nthr)):
        R = first_order_image(KR, h, q, (ny, nx), origin, sub)
    t_img = time.perf_counter()-t0-t_setup
    # flat references by correlation with the axisymmetric densities
    def radial(tab):
        return radial_on_scan(KR, q, origin, (ny, nx), tab)[sub]
    with scipy.fft.set_workers(max(1, nthr)):
        VB = {m: radial(KR.flatB[m]) for m in ("AM", "FM")}
        VAc = {m: [radial(c) for c in KR.flatA[m]] for m in ("AM", "FM")}
    hp = R["hp"]
    pw = [hp**p for p in range(len(KR.capA))]
    nominal = str(cfg.get("first_order_reference", "local")).lower() == "nominal"
    if second and nominal:
        raise ValueError('SOLUTION_METHOD = "second_order_fft" requires FIRST_ORDER_REFERENCE = "local"')
    if nominal:
        # d V_A / d h at 0 (tip following the plane): least-squares slope over +-1 nm, as in
        # the real-space engine (first_order.LiftResponse)
        LR = fo.LiftResponse(physics)
        KAc = {m: radial(lambda r, m=m: LR.KA[m](np.maximum(r, LR.a[0]))) for m in ("AM", "FM")}
        KR.capA = KR.capA.copy(); KR.capA[1] = LR.Cfollow
    res_grid = {}
    for m in ("AM", "FM"):
        if nominal:
            dVA = hp*KAc[m]
        else:
            dVA = sum(pw[p]*VAc[m][p] for p in range(1, len(pw)))
        res_grid[f"VB_{m}_V"] = VB[m]+cfg["v_cpd_v"]
        res_grid[f"Vrough_{m}_V"] = VB[m]+dVA+R[m]+cfg["v_cpd_v"]
        res_grid[f"dVA_{m}_V"] = dVA; res_grid[f"dV1_{m}_V"] = R[m]
    for j, (base, unit) in enumerate((("C", "F"), ("Cprime", "F_per_m"), ("Csecond", "F_per_m2"))):
        dCA = hp*KR.capA[1, j] if nominal else sum(pw[p]*KR.capA[p, j] for p in range(1, len(pw)))
        res_grid[f"{base}_B_{unit}"] = np.full(hp.shape, KR.capB[j])
        res_grid[f"{base}_rough_{unit}"] = KR.capB[j]+dCA+R[{0: "C", 1: "Cprime", 2: "Csecond"}[j]]
        res_grid[f"d{base}A_{unit}"] = np.broadcast_to(dCA, hp.shape).copy()
        res_grid[f"d{base}1_{unit}"] = R[{0: "C", 1: "Cprime", 2: "Csecond"}[j]]
    res_grid["h_nm"] = hp/NM
    if second:
        for k in ("AM", "FM", "Cprime", "Csecond", "V0_AM", "V0_FM"):
            res_grid["_fo_"+k] = R[k]
    wall = time.perf_counter()-t0
    out = []
    xs = xs[sub[1]]; ys = ys[sub[0]]                                          # the nodes of the results
    dx = d*(sub[1].step or 1); dy = d*(sub[0].step or 1)
    onx = np.isclose((pts[:, 0]-xs[0])/dx, np.round((pts[:, 0]-xs[0])/dx)); ony = np.isclose((pts[:, 1]-ys[0])/dy, np.round((pts[:, 1]-ys[0])/dy))
    from scipy.ndimage import map_coordinates
    def cubic(v):
        """Cubic-spline interpolation of the node values v at points (y, x) in nm, all at once
        (RegularGridInterpolator refits the spline over the whole grid at every call: ~18 s per
        column on a 1000^2 grid, or ~3 ms per column and point when called point by point)."""
        return lambda YX: map_coordinates(v, [(YX[:, 0]-ys[0])/dy, (YX[:, 1]-xs[0])/dx], order=3, mode="mirror")
    interp = {k: cubic(v) for k, v in res_grid.items()}
    node = onx & ony; jy = np.round((pts[:, 1]-ys[0])/dy).astype(int); jx = np.round((pts[:, 0]-xs[0])/dx).astype(int)
    cols = {}
    for k, it in interp.items():
        v = np.empty(len(pts))
        v[node] = res_grid[k][jy[node], jx[node]]
        if not node.all():
            v[~node] = it(pts[~node][:, ::-1])
        cols[k] = v
    wall = time.perf_counter()-t0
    for i, (x, y) in enumerate(pts):
        r = {"idx": i, "x_nm": float(x), "y_nm": float(y), "valid": True, "method": "first_order_fft"+("_nominal" if nominal else ""),
             "flat_source": "fft_bor", "flat_quadtree": "first_order_fft", "mesh_faces": 0,
             "runtime_s": wall/len(pts), "signature": "", "cached": False}
        for k, v in cols.items():
            r[k] = float(v[i])
        out.append(r)
    if second:
        from kpfm_bem.methods import second_order_fft as so2
        t2 = time.perf_counter()
        fo1 = {k: np.array([r.pop("_fo_"+k) for r in out]) for k in ("AM", "FM", "Cprime", "Csecond", "V0_AM", "V0_FM")}
        vi = np.where(valid)[0]; fo1 = {k: v[vi] for k, v in fo1.items()}; out_v = [out[i] for i in vi]
        delta2 = float(cfg.get("second_order_delta_nm", 2.0))
        nh = int(cfg.get("second_order_heights", 5))
        P2 = pts[vi]; d2, groups = so2._lattice(P2*NM, delta2*NM)
        stencil = len(groups) > max(4, len(P2)//16)
        if stencil:
            # points off any common lattice (profiles, scattered points): second order on the
            # nodes of a lattice of step ~delta2 around them, cubic interpolation to the points
            P2, Wst, Jst = so2.cubic_stencils(pts[vi], delta2)
            fo1 = {k: interp["_fo_"+k](P2[:, ::-1]) for k in fo1}
            if verbose:
                print(f"second order: points off a common lattice, computed on {len(P2)} lattice nodes "
                      f"and interpolated (cubic)", flush=True)
        half = cfg.get("second_order_half_nm", "auto"); cache = {}
        window = {"status": "fixed", "estimated_error": None, "tolerance": None}   # SECOND_ORDER_HALF_NM given
        coarse = cfg.get("second_order_coarse_nm", 4.0)
        two = None if coarse is None else (float(coarse), float(cfg.get("second_order_fine_half_nm", 75.0)))
        with scipy.fft.set_workers(max(1, nthr)):
            if str(half).lower() == "auto":
                pairs = {"AM": ("Vrough_AM_V", "VB_AM_V"), "FM": ("Vrough_FM_V", "VB_FM_V"), "C": ("C_rough_F", "C_B_F"),
                         "Cprime": ("Cprime_rough_F_per_m", "Cprime_B_F_per_m"),
                         "Csecond": ("Csecond_rough_F_per_m2", "Csecond_B_F_per_m2")}
                scale = {q: max(abs(r[a]-r[b]) for r in out_v) for q, (a, b) in pairs.items()}
                half, window = so2.auto_window(P2, cfg, TF, spline, charge_ctx, delta2, fo1, scale, heights=nh,
                                          tol=float(cfg.get("second_order_window_tol", 1e-3)),
                                          cache=cache, verbose=verbose, two_step=two)
            C2, U2, _, d2 = so2.second_order_points(P2, cfg, TF, spline, charge_ctx, delta2, float(half),
                                                    verbose=verbose, cache=cache, heights=nh, two_step=two)
        X2 = so2.corrections(TF, C2, U2, fo1, nh, check=True)
        if stencil:
            X2 = {q: (Wst*v[Jst]).sum(1) for q, v in X2.items()}
        cols = {"AM": ("Vrough_AM_V", "dV2_AM_V"), "FM": ("Vrough_FM_V", "dV2_FM_V"), "C": ("C_rough_F", "dC2_F"),
                "Cprime": ("Cprime_rough_F_per_m", "dCprime2_F_per_m"),
                "Csecond": ("Csecond_rough_F_per_m2", "dCsecond2_F_per_m2")}
        chk = {"AM": "dV2_AM_stencil_check_V", "FM": "dV2_FM_stencil_check_V", "Cprime": "dCprime2_stencil_check_F_per_m",
               "Csecond": "dCsecond2_stencil_check_F_per_m2"}
        for i, r in enumerate(out_v):
            for q, (tot, part) in cols.items():
                r[tot] += float(X2[q][i]); r[part] = float(X2[q][i])
            for q, col in chk.items():
                if q+"_stencil_check" in X2:
                    r[col] = float(X2[q+"_stencil_check"][i])
            r["second_order_half_nm"] = float(half)
            r["second_order_window_status"] = window["status"]
            r["second_order_window_error"] = window["estimated_error"]
            r["second_order_window_tolerance"] = window["tolerance"]
            r["method"] = "second_order_fft"
        if nh > 3 and out_v:
            # stencil check against the size of the effect: an estimate of the error that 3 heights
            # would make; with 5 heights the stencil error was ~40-300 times smaller in the studies
            ref = {"AM": ("Vrough_AM_V", "VB_AM_V"), "FM": ("Vrough_FM_V", "VB_FM_V"),
                   "Cprime": ("Cprime_rough_F_per_m", "Cprime_B_F_per_m"),
                   "Csecond": ("Csecond_rough_F_per_m2", "Csecond_B_F_per_m2")}
            ratio = {}
            for q, (a, b) in ref.items():
                s = max(abs(r[a]-r[b]) for r in out_v)
                if s > 0 and np.isfinite(s):
                    ratio[q] = max(abs(r[chk[q]]) for r in out_v)/s
            worst = max(ratio.values(), default=0.0)
            if verbose:
                print(f"second order: stencil check of the vertical derivatives ({nh} vs {nh-2} heights), max |check| / max |V_rough - V_B|: "
                      + ", ".join(f"{q} {100*v:.2f}%" for q, v in ratio.items()), flush=True)
            warn = float(cfg.get("second_order_stencil_warn", 0.03))
            if worst > warn:
                print(f"WARNING: second order: the stencil check reaches {100*worst:.1f}% of the effect "
                      f"(> {100*warn:g}%, SECOND_ORDER_STENCIL_WARN): "
                      + ("use SECOND_ORDER_HEIGHTS = 7" if nh < 7 else
                         "the z-derivatives are poorly resolved even with 7 heights"), flush=True)
        wall = time.perf_counter()-t0
        for r in out:
            r["runtime_s"] = wall/len(pts)
        if verbose:
            print(f"second order: {len(pts)} points, window +-{float(half):.0f} nm, step {d2/NM:.4g} nm, "
                  f"{time.perf_counter()-t2:.1f} s", flush=True)
    for i in np.where(~valid)[0]:
        r = out[i]; r["valid"] = False; r["error"] = "rough zone outside the topography raster"
        for k, v in list(r.items()):
            if isinstance(v, float) and k not in ("x_nm", "y_nm", "runtime_s"):
                r[k] = np.nan
    if verbose:
        print(f"first order (FFT): {len(pts)} points from a {nx}x{ny} grid of step {d:g} nm in {wall:.1f} s "
              f"(tip frame, kernels and grids {t_setup:.1f} s, correlations {t_img:.1f} s)", flush=True)
    return out, wall
