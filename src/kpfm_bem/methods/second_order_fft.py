# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Second order in the topography (batched points, Fourier film part).

On a local window of step delta around each tip position, the first-order interface sources of
the unit-bias state w0 and of the charge state p0 are propagated through the flat system (film +
grounded tip) and contracted with R[f; .].  The computation is fast because:

  * film part: the window products f grad w0, f D_w, f E_p0 ... are transformed once (rfft2 on
    a zero-padded grid) and R is evaluated in Fourier space by Parseval, without inverse
    transforms;
  * tip part: the window is fixed in the tip frame, so the tip response is a set of matrices
    precomputed once per tip height k: Gs, Gj (potential at the tip collocation points of
    unit charge / dipole cells), Z (induced panel densities per collocation potential, from
    the flat-system LU) and E (field of the panels on the window).  R_tip is a bilinear form
    s . Gs^T c + j . Gj^T c with c = Z^T W_k f, so per point and height only matrix-vector
    products (GEMM over a batch of points) are needed.

Per point inputs (see point_inputs for the per-point version used in validation, and
run_image for images): f = w h - h_p on the window, the cell-averaged charge density, the film
field of the charge on the window and the panel densities sc_k that the charge induces on the
grounded tip at each height.
"""
from __future__ import annotations

import sys
import time
import numpy as np
import numba as nb
import scipy.fft as sfft
from scipy.linalg import lu_solve

from kpfm_bem.methods.first_order import NM, EPS0, K4, taper


@nb.njit(parallel=True, cache=True)
def _bound_matrix(xy, tgt, zI, ff, depth, cn):
    """[t, a]: potential at 3D target t of a unit charge bound to the interface at xy[a]
    (transmitted ff/r plus images n >= 1).  1/(4 pi eps0) omitted."""
    n = tgt.shape[0]; m = xy.shape[0]; ni = depth.shape[0]
    out = np.empty((n, m))
    for i in nb.prange(n):
        hz = tgt[i, 2]-zI
        for a in range(m):
            dx = tgt[i, 0]-xy[a, 0]; dy = tgt[i, 1]-xy[a, 1]; r2p = dx*dx+dy*dy
            s = ff/np.sqrt(r2p+hz*hz)
            for k in range(ni):
                d = hz+depth[k]; s += cn[k]/np.sqrt(r2p+d*d)
            out[i, a] = s
    return out


@nb.njit(parallel=True, cache=True)
def _dipole_matrix(xy, tgt, zI, depth, cn):
    """[t, a]: potential at target t of a unit dipole layer (jump times area) at xy[a]:
    sum_n cn_n (hz + depth_n)/(2 pi r^3)."""
    n = tgt.shape[0]; m = xy.shape[0]; ni = depth.shape[0]
    out = np.empty((n, m))
    for i in nb.prange(n):
        hz = tgt[i, 2]-zI
        for a in range(m):
            dx = tgt[i, 0]-xy[a, 0]; dy = tgt[i, 1]-xy[a, 1]; r2p = dx*dx+dy*dy
            s = 0.0
            for k in range(ni):
                d = hz+depth[k]; r2 = r2p+d*d
                s += cn[k]*d/(2.0*np.pi*r2*np.sqrt(r2))
            out[i, a] = s
    return out


@nb.njit(parallel=True, cache=True)
def _panel_field_matrix(qp, wq, xc, obs, zI, c0, depth, cn):
    """[c, i, t]: field (x, y, z) on the plane at obs[i] of panel t at unit density: its
    quadrature points with their mirror image (strength c0), plus the deep images n >= 1 of
    the panel charge at its centroid.  1/(4 pi eps0) omitted."""
    nt = qp.shape[0]; nq = qp.shape[1]; n = obs.shape[0]; ni = depth.shape[0]
    E = np.zeros((3, n, nt))
    for i in nb.prange(n):
        for t in range(nt):
            ex = 0.0; ey = 0.0; ez = 0.0; Qt = 0.0
            for g in range(nq):
                dx = obs[i, 0]-qp[t, g, 0]; dy = obs[i, 1]-qp[t, g, 1]; hs = qp[t, g, 2]-zI
                r2 = dx*dx+dy*dy+hs*hs; f = wq[t, g]/(r2*np.sqrt(r2))
                ex += f*dx*(1.0+c0); ey += f*dy*(1.0+c0); ez += f*hs*(c0-1.0)
                Qt += wq[t, g]
            dx = obs[i, 0]-xc[t, 0]; dy = obs[i, 1]-xc[t, 1]; r2p = dx*dx+dy*dy; hs = xc[t, 2]-zI
            for k in range(ni):
                d = hs+depth[k]; r2 = r2p+d*d; f = Qt*cn[k]/(r2*np.sqrt(r2))
                ex += f*dx; ey += f*dy; ez += f*d
            E[0, i, t] = ex; E[1, i, t] = ey; E[2, i, t] = ez
    return E


@nb.njit(cache=True)
def _r_film(Gw, FD, S, J, As, Aj, K, pw, ea, ed, beta):
    """Fused Fourier-space contraction of _R_film (one pass, no temporaries)."""
    B, ny, nx = Gw.shape
    out = np.zeros(B)
    c1 = -(ea-ed); c3 = beta*ea
    for b in range(B):
        acc = 0.0
        for i in range(ny):
            for j in range(nx):
                g = Gw[b, i, j]; fd = FD[b, i, j]; sv = S[b, i, j]; jv = J[b, i, j]
                P = As[i, j]*sv+Aj[i, j]*jv
                gr = g.real; gi = g.imag; fr = fd.real; fi = fd.imag
                t = c1*(gr*P.real+gi*P.imag)-ed*(gr*jv.real+gi*jv.imag) \
                    + c3*K[i, j]*(fr*P.real+fi*P.imag)-(fr*sv.real+fi*sv.imag)/ed
                acc += pw[0, j]*t
        out[b] = acc
    return out


class SecondOrderFFT:
    """Window of half size half_m and step delta_m in the tip frame TF (first_order.TipFrame)
    with the precomputed tip matrices of the 7 heights.  Memory: 6 nt n^2 doubles per height."""

    def __init__(self, TF, delta_m=1e-9, half_m=100e-9, pad=2, verbose=False, heights=5):
        t0 = time.perf_counter()
        self.TF = TF; fl = TF.film
        ea = self.ea = EPS0; ed = self.ed = fl.eps*EPS0; self.beta = 1/ed-1/ea
        self.d = d = float(delta_m); h = int(round(half_m/d)); self.half = h; n = self.n = 2*h+1
        N = self.N = sfft.next_fast_len(pad*n, real=True)
        ky = 2*np.pi*sfft.fftfreq(N, d); kx = 2*np.pi*sfft.rfftfreq(N, d)
        self.KX, self.KY = np.meshgrid(kx, ky)                     # [iy, ix] half spectrum
        K = np.hypot(self.KX, self.KY); t = fl.t
        with np.errstate(divide="ignore", invalid="ignore"):
            As = 1.0/(K*(ea+ed/np.tanh(K*t)))
        As[0, 0] = t/ed
        self.As = As; self.Aj = 1.0/(1.0+(ea/ed)*np.tanh(K*t)); self.K = K
        wcol = np.full(kx.size, 2.0); wcol[0] = 1.0
        if N % 2 == 0:
            wcol[-1] = 1.0                                          # Nyquist column
        self.pw = wcol[None, :]*(d*d/(N*N))                        # Parseval weights (times cell area)
        j = (np.arange(n)-h)*d
        X, Y = np.meshgrid(j, j)
        self.U = np.ascontiguousarray(np.column_stack([X.ravel(), Y.ravel()]))
        self.taper = taper(TF, np.hypot(X, Y))
        bp = (ed-ea)/(ed+ea); nimg = len(fl.cn)
        dip_pref = ed/(ea+ed)
        dip_c = np.array([1.0]+[(-bp)**(m-1)*(1-bp) for m in range(1, nimg)])
        dip_depth = np.concatenate([[0.0], 2*t*np.arange(1, nimg)])
        dA = d*d
        self.ks = stencil_heights(heights)
        self.k = [None]*len(TF.sys); Zall = tip_Z(TF)
        for k, s in enumerate(TF.sys):
            if k not in self.ks:
                continue
            nt = s["nt"]; ns = s["ns"]
            F = TF.F(k, self.U)
            gx, gy, Dw = -F[:, 0], -F[:, 1], ea*F[:, 2]
            xc = np.ascontiguousarray(s["xc"])
            Gs = _bound_matrix(self.U, xc, TF.zI, fl.ff, fl.depth, fl.cn)*(K4*dA)
            Gj = _dipole_matrix(self.U, xc, TF.zI, dip_depth, dip_c)*(dip_pref*dA)
            Z = Zall[k]
            E = _panel_field_matrix(np.ascontiguousarray(s["qp"]), np.ascontiguousarray(s["wq"]), xc, self.U,
                                    TF.zI, -fl.beta, fl.depth, fl.cn)*K4                  # (3, n^2, nt)
            # R_tip = sc . (W f): traces of the tip field gx = -Ex, gy = -Ey, D_a = eps_a Ez
            W = dA*(-(ea-ed)*(gx[:, None]*E[0]+gy[:, None]*E[1])+self.beta*ea*Dw[:, None]*E[2])   # (n^2, nt)
            Y = np.ascontiguousarray((W@Z).T)                                           # Z^T W: (nt, n^2)
            self.k[k] = (dict(gx=gx.reshape(n, n), gy=gy.reshape(n, n), Dw=Dw.reshape(n, n), Z=Z,
                               GsT=np.ascontiguousarray(Gs.T), GjT=np.ascontiguousarray(Gj.T), Y=Y,
                               E=np.ascontiguousarray(E.reshape(3*n*n, nt)), nt=nt))
        if verbose:
            print(f"second order FFT: window {n}x{n} (step {d/NM:g} nm), {TF.sys[3]['nt']} panels, "
                  f"{time.perf_counter()-t0:.1f} s", flush=True)

    # ---- spectral helpers on the zero-padded grid (batch axis first).  The window transforms run
    # in single precision (they are bound by memory bandwidth: ~1.8x faster on many processes);
    # the spectra are used, and every sum accumulated, in double precision.  Effect on the
    # results <= 1e-5 of the effect, also for 501 x 501 windows.
    def _r(self, A):
        return sfft.rfft2(np.asarray(A, np.float32), s=(self.N, self.N)).astype(np.complex128)

    def _ir(self, A):
        """Window part (n x n) of the inverse transform of the half spectra A."""
        n = self.n
        return sfft.irfft2(np.asarray(A, np.complex64), s=(self.N, self.N))[:, :n, :n]

    def _dot(self, A, B):
        """Parseval: sum over the grid of a b (times the cell area) from half spectra."""
        return np.einsum("bij,ij->b", np.real(np.conj(A)*B), self.pw)

    def _grad(self, a):
        A = self._r(a)
        return self._ir(1j*self.KX*A), self._ir(1j*self.KY*A)

    def _window(self, A):
        """Half spectrum of the window part of the field with half spectrum A."""
        return self._r(self._ir(A))

    def _R_film(self, Gw, FD, S, J):
        """R[f; phi] for the film field of (S, J) (half spectra), with Gw = FFT div(f grad w0),
        FD = FFT(f D_w):  -(ea-ed) <Gw, P> - ed <Gw, J> + beta ea <FD, K P> - <FD, S>/ed.
        The charge layer S is restricted to the window before it is propagated: the spectral
        divergence of the products cut at the window edge contains a spurious line charge there
        (f -> -h_p does not vanish at the edge), which changes R by up to ~15% at the window
        size; the restricted source gives results independent of the window size."""
        return _r_film(Gw, FD, self._window(S), J, self.As, self.Aj, self.K, self.pw, self.ea, self.ed, self.beta)

    # ---- a batch of tip positions
    def batch(self, f, sig, Ef, sc, far=None):
        """f, sig: (B, n, n) window arrays (m, C/m^2); Ef: film field of the charge on the
        window, (Ex, Ey, Ez_regular) each (B, n, n) (Ez without the sheet jump); sc: (7, B, nt)
        panel densities induced by the charge.  far: (S1, J1, Tx, Ty, TD, c) for the part of the
        charge state outside the window, where f = c = -h_p: window cuts of the unit sources
        S1 = (eps_d - eps_a) div(-E), J1 = -(beta D_a - sigma/eps_d) and of the traces of their
        film field over the whole sample (see far_sources).  Returns C2, U2 of shape (B, 7)."""
        ea, ed, beta, d = self.ea, self.ed, self.beta, self.d
        B = f.shape[0]; n = self.n
        C2 = np.zeros((B, 7)); U2 = np.zeros((B, 7))
        sx, sy = self._grad(sig)
        F2 = f*f
        Exf, Eyf, Ezf = Ef
        fr = f.reshape(B, -1).T                                      # (n^2, B)
        if far is not None:
            # traces of the field of the sources outside the window: all minus the window part
            S1, J1, Tx, Ty, TD, cf = far
            Pw = self.As*self._r(S1)+self.Aj*self._r(J1)
            Hx = Tx-self._ir(1j*self.KX*Pw); Hy = Ty-self._ir(1j*self.KY*Pw)
            HD = TD-self._ir(ea*self.K*Pw)
            Hx *= cf[:, None, None]; Hy *= cf[:, None, None]; HD *= cf[:, None, None]
        for k, P in enumerate(self.k):
            if P is None:
                continue
            gx, gy, Dw = P["gx"], P["gy"], P["Dw"]
            # tip part: R_tip = s . g_s + j . g_j with c = Z^T W f
            c = P["Y"]@fr                                            # (nt, B)
            g_s = (P["GsT"]@c).T.reshape(B, n, n); g_j = (P["GjT"]@c).T.reshape(B, n, n)
            Gs_hat = self._r(g_s)
            # unit-bias state
            Fx = self._r(f*gx); Fy = self._r(f*gy); FD = self._r(f*Dw)
            Gw = 1j*(self.KX*Fx+self.KY*Fy)
            Sw = (ed-ea)*Gw; Jw = -beta*FD; jw = -beta*f*Dw
            C2[:, k] = -(self._R_film(Gw, FD, Sw, Jw)+self._dot(Gs_hat, Sw)/(d*d)+np.einsum("bij,bij->b", g_j, jw))
            # charge state: film field + field of the induced tip charges
            Et = (P["E"]@sc[k].T).reshape(3, n, n, B).transpose(0, 3, 1, 2)
            Ex = Exf+Et[0]; Ey = Eyf+Et[1]
            Dpa = ea*(Ezf+Et[2])+sig/(1.0+self.TF.film.eps)
            Gp = 1j*(self.KX*self._r(-f*Ex)+self.KY*self._r(-f*Ey))
            Sp = (ed-ea)*Gp
            jp = -f*(beta*Dpa-sig/ed); Jp = self._r(jp)
            loc = 0.5*d*d*np.einsum("bij,bij->b", F2, gx*sx+gy*sy)
            U2[:, k] = -(self._R_film(Gw, FD, Sp, Jp)+self._dot(Gs_hat, Sp)/(d*d)+np.einsum("bij,bij->b", g_j, jp))+loc
            if far is not None:
                # R[f; phi_far]: only the trace terms (the far sources vanish in the window)
                U2[:, k] -= d*d*np.einsum("bij,bij->b", f, (ea-ed)*(gx*Hx+gy*Hy)+beta*Dw*HD)
        return C2, U2

    # ---- per-point inputs, as in the reference (validation)
    def point_inputs(self, hfun, charge_ctx, cells, rs_m):
        """f, sig, film field (window charge only, as the reference) and sc_k at rs_m."""
        from kpfm_bem.sample.charge import charge_density_at
        from scipy.signal import fftconvolve
        from kpfm_bem.methods.first_order_fft import _cell_field_kernels
        TF = self.TF; n, d = self.n, self.d
        j = (np.arange(n)-self.half)*d
        X, Y = np.meshgrid(rs_m[0]+j, rs_m[1]+j)
        hp = float(hfun(np.array([rs_m[0]]), np.array([rs_m[1]]))[0])
        f = self.taper*hfun(X.ravel(), Y.ravel()).reshape(n, n)-hp
        o = ((np.arange(8)+0.5)/8-0.5)*d/NM
        sig = sum(charge_density_at(charge_ctx, X/NM+a, Y/NM+b) for a in o for b in o)/64.0
        if not hasattr(self, "_cf"):
            self._cf = _cell_field_kernels(2*self.half, d, TF.film.ff, TF.film)
        (Kdx, Kdy), (Kix, Kiy, Kiz) = self._cf
        q = sig*d*d
        conv = lambda A, Bk: fftconvolve(A, Bk, mode="same")
        Ef = (conv(q, Kdx)+conv(q, Kix), conv(q, Kdy)+conv(q, Kiy), conv(q, Kiz))
        sc = np.stack([TF.induced(k, cells["xy"], cells["q"], rs_m, cells["agg_xy"], cells["agg_q"]) for k in range(7)])
        return f, sig, Ef, sc, hp


# ----------------------------------------------------------------------------- images

def _smooth_cut(r, r1, r2):
    """1 for r < r1, 0 for r > r2, cosine in between."""
    t = np.clip((r-r1)/(r2-r1), 0.0, 1.0)
    return 0.5*(1.0+np.cos(np.pi*t))


def _channels(G, tol=1e-8):
    """SVD of a kernel matrix G (offsets x panels): left vectors scaled by the singular values
    and right vectors, truncated at tol relative to the largest singular value."""
    U, S, Vt = np.linalg.svd(G, full_matrices=False)
    r = max(1, int(np.sum(S > tol*S[0])))
    return U[:, :r]*S[None, :r], Vt[:r]


def tip_Z(TF):
    """Z_k = -eps0/R A_k^-1 [tip, tip]: panel densities per collocation potential (7 heights)."""
    out = []
    for s in TF.sys:
        nt = s["nt"]; I = np.zeros((nt+s["ns"], nt)); I[np.arange(nt), np.arange(nt)] = 1.0
        out.append(lu_solve(s["fac"], I, check_finite=False)[:nt, :]*(-EPS0*TF.rs))
    return out


class InducedOnGrid:
    """Panel densities that the bound charges of a grid (cells of step d) induce on the grounded
    tip at every node, for the 7 heights: correlations with the kernels
    G_k(u) = Z_k phi(x_t; u) (phi: potential at the collocation points of a unit bound charge
    at the plane offset u).  The kernel is split smoothly at r1..r2: near part on the grid
    (cell-averaged at the nearest offsets), far part on coarse cells (smooth there, evaluated at
    the coarse centres and interpolated): cells of ~coarse_nm up to r3..r4 and of ~coarse2_nm
    beyond (a 4 nm grid over a 1 um box would be 270 000 offsets); all compressed by SVD."""

    def __init__(self, TF, Zs, d, extent_nodes, r1_nm=60.0, r2_nm=160.0, coarse_nm=4.0, near_avg=3, combos=None,
                 r3_nm=300.0, r4_nm=450.0, coarse2_nm=16.0):
        """combos: weights over the 7 heights of the outputs (default: one output per height);
        the first order needs only the D0, D1, D2 combinations."""
        from kpfm_bem.methods.first_order_fft import _colloc_potential, _offsets
        fl = TF.film
        W = np.eye(len(TF.sys)) if combos is None else np.asarray(combos, float)
        self.d = d; self.extent_nodes = int(extent_nodes)
        self.Kf, levels, two = self.levels_for(d, extent_nodes, r2_nm, coarse_nm, r3_nm, r4_nm, coarse2_nm)
        need = self.bytes_needed(max(s["nt"] for s in TF.sys), len(W), self.Kf, levels)
        from kpfm_bem.runtime import check_memory
        check_memory(need, f"the induced-charge kernels of the FFT methods (they cover the FFT grid, "
                           f"{self.extent_nodes} x {self.extent_nodes} nodes of {d/NM:g} nm)")
        Uf = np.ascontiguousarray(_offsets(self.Kf, d))
        chi_f = _smooth_cut(np.hypot(Uf[:, 0], Uf[:, 1]), r1_nm*NM, r2_nm*NM)
        # far levels: (cell size in nodes, offset radius in cells, weight of the offsets)
        (m1, K1), = levels[:1]
        spec = [(m1, K1, lambda r: (1.0-_smooth_cut(r, r1_nm*NM, r2_nm*NM))*(_smooth_cut(r, r3_nm*NM, r4_nm*NM) if two else 1.0))]
        if two:
            m2, K2 = levels[1]
            spec.append((m2, K2, lambda r: 1.0-_smooth_cut(r, r3_nm*NM, r4_nm*NM)))
        Uc = [np.ascontiguousarray(_offsets(K, m*d)) for m, K, _ in spec]
        chi_c = [w(np.hypot(U[:, 0], U[:, 1])) for U, (_, _, w) in zip(Uc, spec)]
        g = (np.arange(4)+0.5)/4-0.5
        sub = np.array([(a*d, b*d) for a in g for b in g])
        near = np.where((np.abs(Uf[:, 0]) <= near_avg*d*1.0001) & (np.abs(Uf[:, 1]) <= near_avg*d*1.0001))[0]
        Gf = [0.0]*len(W); Gc = [[0.0]*len(W) for _ in spec]
        for k, s in enumerate(TF.sys):
            if not np.any(W[:, k]):
                continue
            xc = np.ascontiguousarray(s["xc"]); Z = Zs[k]
            Phi = _colloc_potential(xc, Uf, TF.zI, fl.ff, fl.depth, fl.cn)
            On = np.ascontiguousarray((Uf[near][:, None, :]+sub[None, :, :]).reshape(-1, 2))
            Phi[near] = _colloc_potential(xc, On, TF.zI, fl.ff, fl.depth, fl.cn).reshape(len(near), len(sub), -1).mean(1)
            Fk = (Phi*(K4*chi_f[:, None]))@Z.T
            Ck = [(_colloc_potential(xc, U, TF.zI, fl.ff, fl.depth, fl.cn)*(K4*c[:, None]))@Z.T for U, c in zip(Uc, chi_c)]
            for o in range(len(W)):
                if W[o, k]:
                    Gf[o] = Gf[o]+W[o, k]*Fk
                    for l in range(len(spec)):
                        Gc[l][o] = Gc[l][o]+W[o, k]*Ck[l]
        self.fine = [_channels(G) for G in Gf]
        self.levels = [(m, K, [_channels(G) for G in Gc[l]]) for l, (m, K, _) in enumerate(spec)]

    @staticmethod
    def levels_for(d, extent_nodes, r2_nm=160.0, coarse_nm=4.0, r3_nm=300.0, r4_nm=450.0, coarse2_nm=16.0):
        """Kf (fine offsets radius in nodes), the far levels [(cell size in nodes, radius in cells)] and
        whether there are two of them, for a grid step d (m) and a charge extent in nodes."""
        Kf = int(np.ceil(r2_nm*NM/d))
        m1 = max(1, int(round(coarse_nm*NM/d))); m2 = max(m1, int(round(coarse2_nm*NM/d)))
        two = extent_nodes*d > r3_nm*NM and m2 > m1
        K1 = int(np.ceil((min(extent_nodes*d, r4_nm*NM) if two else extent_nodes*d)/(m1*d)))+2
        levels = [(m1, K1)] + ([(m2, int(np.ceil(extent_nodes/m2))+2)] if two else [])
        return Kf, levels, two

    @staticmethod
    def bytes_needed(nt, n_out, Kf, levels):
        """Peak memory of the construction (bytes): n_out kernel matrices (offsets x panels) per level,
        the level results of one height, two temporaries of the largest level and its SVD (measured:
        3.2 and 31 GB for the 10 um cone with 2 and 8 um charge rasters; estimated 3.3 and 31 GB)."""
        n = [(2*Kf+1)**2]+[(2*K+1)**2 for _, K in levels]
        return 8.0*nt*((n_out+1)*sum(n)+3*max(n))

    @staticmethod
    def _corr_at(q, L, K, iy, ix, chunk=24):
        """sum_u q[node + u] L_c[u] at the nodes, for every column c of L (kernel offsets |u| <= K):
        one transform of q, one per kernel and one inverse per kernel."""
        n = 2*K+1; ny, nx = q.shape
        s = (sfft.next_fast_len(ny+n-1, real=True), sfft.next_fast_len(nx+n-1, real=True))
        Qh = sfft.rfft2(q, s)
        out = np.empty((len(iy), L.shape[1]))
        for c0 in range(0, L.shape[1], chunk):
            ker = L[:, c0:c0+chunk].T.reshape(-1, n, n)[:, ::-1, ::-1]
            full = sfft.irfft2(Qh[None]*sfft.rfft2(ker, s), s)
            out[:, c0:c0+chunk] = full[:, iy+K, ix+K].T
        return out

    def __call__(self, qgrid, iy, ix):
        """sc[o, p, t] (o: height or combination) at the nodes (iy[p], ix[p]) of the grid of cell
        charges qgrid (C)."""
        from scipy.ndimage import map_coordinates
        iy = np.asarray(iy); ix = np.asarray(ix)
        ny, nx = qgrid.shape; K = self.Kf
        # near part: only the charge within K nodes of the requested nodes
        y0 = max(0, iy.min()-K); y1 = min(ny, iy.max()+K+1); x0 = max(0, ix.min()-K); x1 = min(nx, ix.max()+K+1)
        qn = np.zeros((iy.max()-iy.min()+2*K+1, ix.max()-ix.min()+2*K+1))
        qn[y0-(iy.min()-K):y1-(iy.min()-K), x0-(ix.min()-K):x1-(ix.min()-K)] = qgrid[y0:y1, x0:x1]
        jy = iy-iy.min()+K; jx = ix-ix.min()+K                                # node indices in the cropped grid
        out = [self._corr_at(qn, Lf, K, jy, jx)@Vf for Lf, Vf in self.fine]
        for m, Kc, chans in self.levels:
            cy, cx = -(-ny//m), -(-nx//m)
            Qc = np.zeros((cy*m, cx*m)); Qc[:ny, :nx] = qgrid
            Qc = Qc.reshape(cy, m, cx, m).sum((1, 3))                         # charges of the coarse cells
            Yc, Xc = np.meshgrid(np.arange(cy), np.arange(cx), indexing="ij")
            cyx = np.vstack([(iy-(m-1)/2)/m, (ix-(m-1)/2)/m])                  # nodes in coarse-centre units
            for o, (Lc, Vc) in enumerate(chans):
                Bc = self._corr_at(Qc, Lc, Kc, Yc.ravel(), Xc.ravel()).reshape(cy, cx, -1)
                # cubic spline interpolation from the coarse centres to the nodes, channel by channel
                B = np.stack([map_coordinates(Bc[:, :, c], cyx, order=3, mode="nearest") for c in range(Bc.shape[2])], 1)
                out[o] = out[o]+B@Vc
        return np.stack(out)


def _lattice(points_m, delta_m):
    """Window step close to delta_m commensurate with the point spacing, and the groups of
    points sharing a lattice of that step (offset modulo the step)."""
    P = np.asarray(points_m, float)
    sp = []
    for c in (0, 1):
        du = np.diff(np.unique(P[:, c])); du = du[du > 1e-12]
        if len(du):
            sp.append(du.min())
    s = min(sp) if sp else delta_m
    d = s/max(1, round(s/delta_m)) if s >= delta_m else s*max(1, round(delta_m/s))
    return d, _groups(P, d)


def _groups(P, d):
    """Groups of points sharing a lattice of step d (offset modulo the step)."""
    o = (P-P[0])/d; o = np.round((o-np.round(o))*1e4).astype(np.int64)        # offset in the cell
    keys = {}
    for i, key in enumerate(map(tuple, o)):
        keys.setdefault(key, []).append(i)
    return list(keys.values())


_G = {}                                      # state shared with the forked window workers
# fork() shares the large window state without copying it; it is only safe on Linux (macOS
# system libraries are not fork-safe, Windows has no fork)
_CAN_FORK = sys.platform.startswith("linux")
_FORK_WARNED = False


def far_sources(SO, sig, Ex, Ey, Ez):
    """Unit sources of the charge state for a uniform interface displacement (f = 1) over a
    whole grid, S1 = (eps_d - eps_a) div(-E), J1 = -(beta D_a - sigma/eps_d) (film fields of the
    charge), and the traces (grad_x, grad_y, D_a at 0+) of their film field: S1, J1, Tx, Ty, TD.
    Outside a window f = -h_p, so the field there is -h_p (T - window part)."""
    ea, ed, beta = SO.ea, SO.ed, SO.beta; d = SO.d; ny, nx = sig.shape
    s = (sfft.next_fast_len(2*ny, real=True), sfft.next_fast_len(2*nx, real=True))
    ky = 2*np.pi*sfft.fftfreq(s[0], d); kx = 2*np.pi*sfft.rfftfreq(s[1], d)
    KX, KY = np.meshgrid(kx, ky); K = np.hypot(KX, KY); t = SO.TF.film.t
    with np.errstate(divide="ignore", invalid="ignore"):
        As = 1.0/(K*(ea+ed/np.tanh(K*t)))
    As[0, 0] = t/ed
    Aj = 1.0/(1.0+(ea/ed)*np.tanh(K*t))
    S1 = (ed-ea)*sfft.irfft2(1j*(KX*sfft.rfft2(-Ex, s)+KY*sfft.rfft2(-Ey, s)), s)[:ny, :nx]
    Dpa = ea*Ez+sig/(1.0+SO.TF.film.eps)
    J1 = -(beta*Dpa-sig/ed)
    Pf = As*sfft.rfft2(S1, s)+Aj*sfft.rfft2(J1, s)
    Tx = sfft.irfft2(1j*KX*Pf, s)[:ny, :nx]; Ty = sfft.irfft2(1j*KY*Pf, s)[:ny, :nx]
    TD = sfft.irfft2(ea*K*Pf, s)[:ny, :nx]
    return S1, J1, Tx, Ty, TD


def _windows_job(sel, threads=1):
    """C2, U2 of the points sel of the current group (forked worker: single-threaded)."""
    from threadpoolctl import threadpool_limits
    g = _G; SO = g["SO"]; h = SO.half; iy, ix = g["iy"][sel], g["ix"][sel]
    win = lambda A: np.stack([A[a-h:a+h+1, c-h:c+h+1] for a, c in zip(iy, ix)])
    with threadpool_limits(threads), sfft.set_workers(threads):
        f = SO.taper[None]*win(g["h"])-g["hp"][sel][:, None, None]
        far = None if g.get("far") is None else tuple(win(A) for A in g["far"])+(-g["hp"][sel],)
        return SO.batch(f, win(g["sig"]), tuple(win(E) for E in g["E"]), g["sc"][:, sel], far=far)


def _run_windows(n, nproc, chunk=16):
    """All the points of the current group, over nproc forked processes (chunks of points:
    the tip matrices are read once per chunk)."""
    chunk = max(1, min(chunk, -(-n//max(1, nproc))))
    sls = [np.arange(i, min(i+chunk, n)) for i in range(0, n, chunk)]
    if nproc <= 1 or n <= chunk:
        res = [_windows_job(s) for s in sls]
    elif not _CAN_FORK:
        # no safe fork (Windows, macOS): the windows run in this process, with threaded FFTs
        # and BLAS only (slower than one process per core)
        global _FORK_WARNED
        if not _FORK_WARNED:
            print("second order: no fork() on this system, windows run in one process "
                  f"with {nproc} FFT/BLAS threads (slower than on Linux)", flush=True)
            _FORK_WARNED = True
        res = [_windows_job(s, nproc) for s in sls]
    else:
        import multiprocessing as mp
        from kpfm_bem.runtime import watch_parent
        with mp.get_context("fork").Pool(min(nproc, len(sls)), initializer=watch_parent) as pool:
            res = pool.map(_windows_job, sls, chunksize=1)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def second_order_points(points_nm, cfg, TF, spline, charge_ctx, delta_nm=2.0, half_nm=200.0, nproc=None,
                        verbose=True, step_m=None, cache=None, coarse_nm=4.0, headroom=1.0, far=True,
                        heights=5, two_step=None):
    """C^(2)_k and U^(2)_k (k = 0..6) at the points (nm), shape (n, 7) each, h_p and the window
    step.  The windows run on nproc forked processes (default: the scipy.fft workers).
    step_m: window step (default: from delta_nm and the point spacing); cache: dict keeping the
    window matrices (per half size) and the induced-charge kernels between calls (built for
    headroom times the grid size, so that larger windows reuse them; far cells of coarse_nm).
    two_step = (coarse step nm, fine half nm): the window is computed with a coarse step m d
    (m = round(coarse/d) >= 2) and corrected near the tip with the fine step d,
        Q = Q(m d, half) + Q(d, fine half) - Q(m d, fine half),
    since the coarse step is accurate away from the tip (~2x faster; differences ~0.2 % of the
    effect in the realistic case)."""
    P = np.asarray(points_nm, float).reshape(-1, 2)*NM
    if step_m is None:
        d, groups = _lattice(P, delta_nm*NM)
    else:
        d = float(step_m); groups = _groups(P, d)
    cache = {} if cache is None else cache
    kw = dict(nproc=nproc, verbose=verbose, coarse_nm=coarse_nm, headroom=headroom, far=far, heights=heights)
    m = 0 if two_step is None else int(round(float(two_step[0])*NM/d))
    if m < 2 or float(two_step[1]) >= float(half_nm):
        R, HP = _points_at_step(P, cfg, TF, spline, charge_ctx, d, groups, [half_nm], cache, **kw)
        return R[0][0], R[0][1], HP, d
    fine = float(two_step[1]); t0 = time.perf_counter()
    if verbose:
        print(f"second order: two steps, {m*d/NM:.4g} nm over +-{half_nm:g} nm and {d/NM:.4g} nm over +-{fine:g} nm",
              flush=True)
    Rc, HP = _points_at_step(P, cfg, TF, spline, charge_ctx, m*d, _groups(P, m*d), [half_nm, fine],
                             cache.setdefault("coarse", {}), **kw)
    Rf, _ = _points_at_step(P, cfg, TF, spline, charge_ctx, d, groups, [fine], cache, **kw)
    if verbose:
        print(f"second order: two steps done in {time.perf_counter()-t0:.1f} s", flush=True)
    return Rc[0][0]+Rf[0][0]-Rc[1][0], Rc[0][1]+Rf[0][1]-Rc[1][1], HP, d


def _points_at_step(P, cfg, TF, spline, charge_ctx, d, groups, halves_nm, cache, nproc=None, verbose=True,
                    coarse_nm=4.0, headroom=1.0, far=True, heights=5):
    """C2, U2 at the points P (m) for windows of step d and each half size in halves_nm, sharing
    the grids, the charge fields and the induced tip charges of every group.  Returns
    ([(C2, U2) per half], h_p)."""
    from kpfm_bem.sample.charge import charge_density_at
    from kpfm_bem.methods import first_order as fo
    from kpfm_bem.methods.first_order_fft import _cell_field_kernels
    from scipy.signal import fftconvolve
    t0 = time.perf_counter()
    if cache.get("d") != d or cache.get("heights") != heights:
        sub = cache.get("coarse")
        cache.clear(); cache["d"] = d; cache["heights"] = heights
        if sub is not None:
            cache["coarse"] = sub
    SOs = []
    for half_nm in halves_nm:
        key = int(round(half_nm*NM/d))
        if key not in cache:
            cache[key] = SecondOrderFFT(TF, d, half_nm*NM, verbose=verbose, heights=heights)
        SOs.append(cache[key])
    h = max(SO.half for SO in SOs)
    nproc = int(nproc or max(1, sfft.get_workers()))
    if verbose:
        nt = max(s["nt"] for s in TF.sys)
        for SO in SOs:
            est = len(P)*_core_seconds_per_point(SO.n, nt, nproc, len(SO.ks))/nproc
            print(f"second order: {len(P)} points, window {SO.n}x{SO.n} (+-{SO.half*d/NM:.0f} nm, step {d/NM:.4g} nm), "
                  f"{nt} panels: window matrices {_matrix_bytes(TF, SO.half*d, d, len(SO.ks))/1e9:.1f} GB, "
                  f"estimated ~{est/60:.1f} min for the windows on {nproc} processes", flush=True)
    cells = fo.charge_cells(charge_ctx, cfg, cell_nm=max(d/NM, 1.0))
    cxy = cells["xy"]
    out = [(np.zeros((len(P), 7)), np.zeros((len(P), 7))) for _ in SOs]; HP = np.zeros(len(P))
    IND = cache.get("IND")
    for gi, idx in enumerate(groups):
        tg = time.perf_counter()
        Q = P[idx]
        lo = np.minimum(Q.min(0)-(h+2)*d, cxy.min(0)-2*d); hi = np.maximum(Q.max(0)+(h+2)*d, cxy.max(0)+2*d)
        x0, y0 = Q[0]+np.floor((lo-Q[0])/d)*d; x1, y1 = hi
        nx = int(np.ceil((x1-x0)/d))+1; ny = int(np.ceil((y1-y0)/d))+1
        xs = x0+np.arange(nx)*d; ys = y0+np.arange(ny)*d
        ix = np.round((Q[:, 0]-x0)/d).astype(int); iy = np.round((Q[:, 1]-y0)/d).astype(int)
        X, Y = np.meshgrid(xs, ys)
        # topography only where some window needs it
        need = np.zeros((ny, nx), bool)
        for a, b in zip(iy, ix):
            need[a-h:a+h+1, b-h:b+h+1] = True
        hg = np.zeros((ny, nx)); hg[need] = spline.h(X[need], Y[need])
        o = ((np.arange(8)+0.5)/8-0.5)*d/NM
        sig = sum(charge_density_at(charge_ctx, X/NM+a, Y/NM+b) for a in o for b in o)/64.0
        q = sig*d*d
        K = max(nx, ny)
        (Kdx, Kdy), (Kix, Kiy, Kiz) = _cell_field_kernels(K, d, TF.film.ff, TF.film)
        conv = lambda A, B: fftconvolve(A, B, mode="full")[K:K+ny, K:K+nx]
        Ex = conv(q, Kdx)+conv(q, Kix); Ey = conv(q, Kdy)+conv(q, Kiy); Ez = conv(q, Kiz)
        t1 = time.perf_counter()
        if IND is None or IND.extent_nodes < K:
            IND = cache["IND"] = InducedOnGrid(TF, tip_Z(TF), d, int(np.ceil(headroom*K)), coarse_nm=coarse_nm,
                                               combos=np.eye(len(TF.sys))[list(SOs[0].ks)])
        t2 = time.perf_counter()
        sc = np.zeros((len(TF.sys), len(idx), max(s_["nt"] for s_ in TF.sys)))      # (7, np, nt)
        sc[list(SOs[0].ks)] = IND(q, iy, ix)
        t3 = time.perf_counter()
        hp = hg[iy, ix]; HP[idx] = hp
        for SO, (C2, U2) in zip(SOs, out):
            FAR = far_sources(SO, sig, Ex, Ey, Ez) if far else None
            _G.update(SO=SO, iy=iy, ix=ix, h=hg, hp=hp, sig=sig, E=(Ex, Ey, Ez), sc=sc, far=FAR)
            C2[idx], U2[idx] = _run_windows(len(idx), nproc)
            _G.clear()
        if verbose:
            print(f"second order: group {gi+1}/{len(groups)}, {len(idx)} points, grid {nx}x{ny}: grids {t1-tg:.1f} s, "
                  f"induced-charge kernels {t2-t1:.1f} s, correlations {t3-t2:.1f} s, windows {time.perf_counter()-t3:.1f} s "
                  f"(total {time.perf_counter()-t0:.1f} s)", flush=True)
    return out, HP


def stencil_heights(heights):
    """Tip heights (indices into the 7 of the tip frame, d0 + (k-3) h) used by the second order:
    3 (d0 +- h), 5 (d0 +- 2h) or 7 (d0 +- 3h, the stencils of the first order)."""
    h = int(heights)
    if h not in (3, 5, 7):
        raise ValueError(f"SECOND_ORDER_HEIGHTS must be 3, 5 or 7 (got {heights!r})")
    return tuple(range(3-h//2, 4+h//2))


def stencils(heights):
    """D1, D2 (times h^-j) over the 7 heights for the second order (3, 5 or 7 points)."""
    from kpfm_bem.methods.first_order import DS
    h = int(heights)
    if h == 7:
        return DS[1], DS[2]
    if h == 5:
        return (np.array([0, 1, -8, 0, 8, -1, 0])/12.0, np.array([0, -1, 16, -30, 16, -1, 0])/12.0)
    return np.array([0, 0, -0.5, 0, 0.5, 0, 0]), np.array([0, 0, 1.0, -2.0, 1.0, 0, 0])


def corrections(TF, C2, U2, fo1, heights=5, check=False):
    """Second-order corrections (arrays over points) of V_AM, V_FM, C, C', C'' from the
    per-height pieces C2, U2 (n, 7) and the first-order ones at the same points, fo1: dict of
    arrays AM, FM (first-order dV), Cprime, Csecond (first-order dC', dC''), V0_AM, V0_FM:
    V2 = (N2 - D1 V1 - D2 V0)/D0 with N = D_j(-U)/h^j, D = D_j C/h^j."""
    def with_stencils(nh):
        D = dict(zip((1, 2), stencils(nh)))
        h = TF.h; out = {}
        for m, j, dC1 in (("AM", 1, fo1["Cprime"]), ("FM", 2, fo1["Csecond"])):
            s = h**j
            out[m] = ((-U2)@D[j]/s-dC1*fo1[m]-(C2@D[j]/s)*fo1["V0_"+m])/TF.Cj[j]
        out["C"] = C2[:, 3]; out["Cprime"] = C2@D[1]/h; out["Csecond"] = C2@D[2]/h**2
        return out
    out = with_stencils(heights)
    if check and int(heights) > 3:
        # the same values with the next smaller stencil (5 heights: the inner 3; 7: the inner 5):
        # the difference estimates the stencil error of that smaller stencil: an indicator of the
        # error of the vertical derivatives, not a bound, and blind to the other errors of the result
        lo = with_stencils(int(heights)-2)
        for q in ("AM", "FM", "Cprime", "Csecond"):
            out[q+"_stencil_check"] = out[q]-lo[q]
    return out


def _core_seconds_per_point(n, nt, nproc=36, heights=5):
    """Measured cost of one window (core seconds, measured on a 2.3 GHz Xeon): ~0.33 s at 201 x 201 with
    190 panels on few processes, ~ n^2, growing with the panels (matrix products) as
    0.6 + 0.4 nt/190, with the number of processes (memory bandwidth) as 1 + nproc/18 and with
    the tip heights as (2 + heights)/9 (the film part does not depend on them)."""
    return 0.33*(n/201.0)**2*(0.6+0.4*nt/190.0)*(1.0+nproc/18.0)*(2.0+heights)/9.0


def _matrix_bytes(TF, half_m, d, heights=5):
    n = 2*int(round(half_m/d))+1
    return heights*6*max(s["nt"] for s in TF.sys)*n*n*8.0


def _window_bytes(TF, half_m, d, heights=5, two_step=None):
    """Window matrices that second_order_points keeps for a window of half size half_m and step d:
    with the two-step window (coarse step m d, m >= 2, fine half size below half_m), the whole
    window and the fine part at the coarse step plus the fine part at the step d."""
    m = 0 if two_step is None else int(round(float(two_step[0])*NM/d))
    fine = None if two_step is None else float(two_step[1])*NM
    if m < 2 or fine >= half_m:
        return _matrix_bytes(TF, half_m, d, heights)
    return (_matrix_bytes(TF, half_m, m*d, heights)+_matrix_bytes(TF, fine, m*d, heights)
            +_matrix_bytes(TF, fine, d, heights))


def auto_window(points_nm, cfg, TF, spline, charge_ctx, delta_nm, fo1, scale, tol=1e-3, nproc=None,
                cache=None, verbose=True, start_nm=100.0, growth=1.5, n_pilot=6, coarsen=2, heights=5,
                two_step=None):
    """SECOND_ORDER_HALF_NM = "auto": smallest window half size R (start_nm, x growth, ...)
    whose error, estimated at a few pilot points from R and growth R with the 1/R^2 law of
    the truncation (err(R) = |X(gR) - X(R)| g^2/(g^2 - 1)), is below tol times scale[X] for
    every quantity X (V_AM, V_FM, C, C', C''); scale: max over the image of |V_rough - V_B|
    (first order).  fo1: first-order pieces at all the points (see corrections).  Limited by
    memory (half of the available RAM for the window matrices, counted as they are computed: two
    pilot windows at the pilot step, and the image window with two_step as in
    second_order_points); returns (R in nm, report), with
    report = {"status", "estimated_error", "tolerance", "log"}: status "within_tolerance" (estimated
    at the pilot points, not a bound), "memory_limit" or "raster_edge" (stopped before reaching
    the tolerance); estimated_error: last estimate, as a fraction of scale (None: no estimate).
    The pilots are computed with coarsen times the window step (the truncation error comes from
    the far part of the window, where the integrands are smooth): ~coarsen^4 times cheaper."""
    P = np.asarray(points_nm, float).reshape(-1, 2)
    d, groups = _lattice(P*NM, delta_nm*NM)
    g0 = np.asarray(max(groups, key=len))
    dp = d*coarsen
    if coarsen > 1:                                       # points of g0 on the coarse lattice
        j = np.round((P[g0]*NM-P[g0[0]]*NM)/d).astype(int)
        on = np.all(j % coarsen == 0, axis=1)
        if on.sum() >= 2:
            g0 = g0[on]
        else:
            dp = d
    hp = spline.h(P[g0, 0]*NM, P[g0, 1]*NM)
    # pilots: spread over the scan, the point of most unusual height and (nearest to) the points of
    # largest first-order effect, where the window error is largest
    big = [int(np.argmax(np.abs(np.asarray(fo1[m])))) for m in ("AM", "FM") if m in fo1 and len(fo1[m])]
    near = [g0[int(np.argmin(np.hypot(*(P[g0]-P[i]).T)))] for i in big]
    pil = np.unique(np.concatenate([g0[np.linspace(0, len(g0)-1, max(1, n_pilot-1)).round().astype(int)],
                                    [g0[int(np.argmax(np.abs(hp-np.median(hp))))]], near]).astype(int))
    f1 = {k: np.asarray(v)[pil] for k, v in fo1.items()}
    from kpfm_bem.runtime import available_memory_bytes
    budget = 0.5*available_memory_bytes()
    pcache = {}
    def corr_at(R):
        C2, U2, _, _ = second_order_points(P[pil], cfg, TF, spline, charge_ctx, delta_nm, R, nproc=nproc,
                                           verbose=False, step_m=dp, cache=pcache,
                                           coarse_nm=8.0, heights=heights)
        for k in [k for k in pcache if isinstance(k, int) and k != int(round(R*NM/dp))]:
            del pcache[k]                                                 # keep only the last window
        return corrections(TF, C2, U2, f1, heights)
    # distance from the pilots to the edge of a charge raster (outside it sigma = 0 is an assumption:
    # a window reaching it would show a spurious convergence)
    edge = np.inf
    from kpfm_bem.sample.charge import get_charge_type
    if get_charge_type(charge_ctx["kind"]).RASTER:
        ys, xs = charge_ctx["interp"].grid
        Q = P[pil]; hx = 0.5*(xs[1]-xs[0]); hy = 0.5*(ys[1]-ys[0])            # the raster ends at the pixel edges
        edge = float(np.min(np.minimum.reduce([Q[:, 0]-xs[0]+hx, xs[-1]+hx-Q[:, 0], Q[:, 1]-ys[0]+hy, ys[-1]+hy-Q[:, 1]])))
    lines = []; d_prev = None; status = None; last_err = None
    R = float(start_nm); X0 = corr_at(R)
    while True:
        R1 = R*growth; last = False
        need = max(_matrix_bytes(TF, R*NM, dp, heights)+_matrix_bytes(TF, R1*NM, dp, heights),
                   _window_bytes(TF, R1*NM, d, heights, two_step))
        if need > budget:
            lines.append(f"window +-{R:.0f} nm: the next size (+-{R1:.0f} nm) exceeds the memory budget "
                         f"({budget/1e9:.0f} GB); WARNING: window error not verified below tolerance")
            status = "memory_limit"
            break
        if R1 > edge:
            # the largest window inside the charge raster, if it is a real step beyond R
            if np.floor(edge) < 1.15*R:
                lines.append(f"window +-{R:.0f} nm: the next size reaches the edge of the charge raster "
                             f"({edge:.0f} nm from the pilots); WARNING: window error not verified below tolerance")
                status = "raster_edge"
                break
            R1 = float(np.floor(edge)); last = True
        g = R1/R
        X1 = corr_at(R1)
        dif = {q: np.abs(X1[q]-X0[q]).max()/scale[q] for q in X1 if scale.get(q, 0) > 0}
        err = {q: (g**2/(g**2-1))*v for q, v in dif.items()}
        worst = max(err, key=err.get); last_err = float(err[worst])
        # the 1/R^2 law (ratio of successive differences ~ g^2) must hold before accepting
        ratio = None if d_prev is None else d_prev[worst]/max(dif[worst], 1e-300)
        note = "" if ratio is None else f", ratio of successive differences {ratio:.2f} (1/R^2: {g_prev**2:.2f})"
        lines.append(f"window +-{R:.0f} nm: estimated error {100*err[worst]:.4f}% of max|V_rough - V_B| ({worst})"
                     f", tolerance {100*tol:.2g}%"+note)
        if err[worst] <= tol and ratio is not None and ratio >= 1.5:
            status = "within_tolerance"
            break
        if err[worst] <= tol and ratio is not None:
            lines[-1] += " -- slow convergence (charge spread over the sample?): the window keeps growing"
        d_prev = dif; g_prev = g; R, X0 = R1, X1
        if last:
            lines.append(f"window +-{R:.0f} nm: limited by the edge of the charge raster ({edge:.0f} nm from the "
                         f"pilots); WARNING: window error not verified below tolerance")
            status = "raster_edge"
            break
    pcache.clear()
    if verbose:
        print(f"second order: SECOND_ORDER_HALF_NM = auto, {len(pil)} pilot points, pilot step {dp/NM:.4g} nm", flush=True)
        for l in lines:
            print("  "+l, flush=True)
        print(f"  -> window +-{R:.0f} nm", flush=True)
    return R, {"status": status, "estimated_error": last_err, "tolerance": float(tol), "log": lines}


def cubic_stencils(points_nm, d_nm):
    """Nodes (nm) of the lattice of step d_nm (anchored at 0) covering the 4 x 4 cubic Lagrange
    stencils of the points, with the weights W (n, 16) and node indices J (n, 16)."""
    P = np.asarray(points_nm, float).reshape(-1, 2)/d_nm
    i0 = np.floor(P).astype(np.int64)-1; t = P-np.floor(P)
    def lag(t):
        return np.stack([-t*(t-1)*(t-2)/6, (t+1)*(t-1)*(t-2)/2, -(t+1)*t*(t-2)/2, (t+1)*t*(t-1)/6], -1)
    wx, wy = lag(t[:, 0]), lag(t[:, 1])
    o = np.arange(4)
    IX = i0[:, 0, None, None]+o[None, None, :]; IY = i0[:, 1, None, None]+o[None, :, None]
    IX, IY = np.broadcast_arrays(IX, IY)
    keys = np.stack([IX.reshape(len(P), -1), IY.reshape(len(P), -1)], -1)
    u, inv = np.unique(keys.reshape(-1, 2), axis=0, return_inverse=True)
    W = (wy[:, :, None]*wx[:, None, :]).reshape(len(P), -1)
    return u*d_nm, W, inv.reshape(len(P), -1)
