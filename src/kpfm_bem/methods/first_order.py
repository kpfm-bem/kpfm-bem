# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""First-order KPFM signal in the topography, evaluated in real space, point by point
(SOLUTION_METHOD = "first_order_real_space").  Slow (seconds per point): it is mainly the
reference for validating the FFT version (src/kpfm_bem/methods/first_order_fft.py, "first_order_fft"), which
shares its tip frame (TipFrame) and physics.

Linearisation of the pair "rough - local flat at h_p" (both with the tip at h_p + d0):

    V_rough ~ V_B + [V_A(h_p) - V_A(0)] + L[eta],   eta(r) = w(|r - r_s|) h(r) - h_p,

L[eta] is integrated over the sample domain with the same flat-film discretization for both
parts of eta (as the full BEM pair), so that their cancellation under the tip does not amplify
discretization errors.  L follows the u1 shape derivative (notes on u1):

    dW_k = -[ (eps - eps0) int eta (E_par . F_par + E_z F_z / eps_r) dA + ff int sigma eta F_z dA ]
    dV_AM = D1 dW / C' - V_AM dC'/C',   dV_FM = D2 dW / C'' - V_FM dC''/C'',
    dC_k  = int eta K_C,   K_C = (eps - eps0)(|F_par|^2 + F_z^2/eps_r),

where F is the field of the tip at 1 V over the flat film, E the zeroth-order field of the
charge sigma (charge in the flat film + charges it induces on the grounded tip), k = 0..6
the tip heights d0 + (k-3) h of the derivative stencils.  E separates into a film part
(function of r - r_q only) and a tip part sum_t q_t(r_q - r_s) E_t(r - r_s): the induced
tip charges are one solve of the flat system per tip height.  Validated for point charges
against finite differences of the rough solve.
"""
from __future__ import annotations

import numpy as np
import numba as nb
from scipy.interpolate import CubicSpline
from scipy.linalg import lu_factor, lu_solve
from kpfm_bem.run.state import _WORKER

NM = 1e-9
EPS0 = 8.8541878128e-12
K4 = 1.0/(4*np.pi*EPS0)
ST = np.arange(-3, 4)                                         # stencil tip heights (units of h)
D1 = np.array([-1, 9, -45, 0, 45, -9, 1])/60.0                # 7-point derivatives (times h^-j)
D2 = np.array([2, -27, 270, -490, 270, -27, 2])/180.0
D3 = np.array([-1, 8, -13, 0, 13, -8, 1])/8.0
DS = {1: D1, 2: D2, 3: D3}


class Film:
    """Film eps_r of thickness t on a grounded plane: image coefficients of a source above
    the interface (c_0 = -beta mirror, c_n at depth 2 n t) and of a charge bound to it."""
    def __init__(self, t, eps_r, nimg=60):
        self.t = float(t); self.eps = float(eps_r)
        self.beta = (eps_r-1.0)/(eps_r+1.0); self.ff = 1.0-self.beta
        b = self.beta
        self.cn = np.array([-(1-b*b)*(-b)**(n-1) for n in range(1, nimg+1)])
        self.depth = 2*self.t*np.arange(1, nimg+1)


# ----------------------------------------------------------------------------- Numba kernels

@nb.njit(parallel=True, cache=True)
def _field_on_plane(src, q, obs, zI, c0):
    """E at obs (x, y) on z = zI+ from point charges q at src (above the plane) and their
    mirror image (strength c0).  1/(4 pi eps0) omitted."""
    n = obs.shape[0]; m = src.shape[0]
    E = np.zeros((n, 3))
    for i in nb.prange(n):
        ex = 0.0; ey = 0.0; ez = 0.0
        for j in range(m):
            dx = obs[i, 0]-src[j, 0]; dy = obs[i, 1]-src[j, 1]; hs = src[j, 2]-zI
            r2 = dx*dx+dy*dy+hs*hs; f = q[j]/(r2*np.sqrt(r2))
            ex += f*dx*(1.0+c0); ey += f*dy*(1.0+c0); ez += f*hs*(c0-1.0)
        E[i, 0] = ex; E[i, 1] = ey; E[i, 2] = ez
    return E


@nb.njit(parallel=True, cache=True)
def _deep_images_field(xy, q, hs, obs, depth, cn):
    """Field on the plane of the images n >= 1 (depth hs + depth_n, strength cn) of charges q
    at lateral xy, height hs above the plane.  1/(4 pi eps0) omitted."""
    n = obs.shape[0]; m = xy.shape[0]; ni = depth.shape[0]
    E = np.zeros((n, 3))
    for i in nb.prange(n):
        ex = 0.0; ey = 0.0; ez = 0.0
        for j in range(m):
            dx = obs[i, 0]-xy[j, 0]; dy = obs[i, 1]-xy[j, 1]; r2p = dx*dx+dy*dy
            for k in range(ni):
                d = hs[j]+depth[k]; r2 = r2p+d*d; f = q[j]*cn[k]/(r2*np.sqrt(r2))
                ex += f*dx; ey += f*dy; ez += f*d
        E[i, 0] = ex; E[i, 1] = ey; E[i, 2] = ez
    return E


@nb.njit(parallel=True, cache=True)
def _cells_inplane_field(cx, cy, hx, hy, sig, obs, near):
    """In-plane field (x, y) at obs of uniformly charged rectangles (centre cx, cy, half sizes
    hx, hy, density sig) lying in the plane: exact for |offset| < near * cell, point
    charge beyond.  Principal value at the cell itself.  1/(4 pi eps0) omitted."""
    n = obs.shape[0]; m = cx.shape[0]
    E = np.zeros((n, 2))
    for i in nb.prange(n):
        ex = 0.0; ey = 0.0
        X = obs[i, 0]; Y = obs[i, 1]
        for j in range(m):
            dx = X-cx[j]; dy = Y-cy[j]
            if abs(dx) < near*hx[j] and abs(dy) < near*hy[j]:
                # int (X-x')/r^3 dx'dy' = sum over corners of asinh terms
                x1 = X-(cx[j]-hx[j]); x2 = X-(cx[j]+hx[j]); y1 = Y-(cy[j]-hy[j]); y2 = Y-(cy[j]+hy[j])
                ax1 = max(abs(x1), 1e-30); ax2 = max(abs(x2), 1e-30); ay1 = max(abs(y1), 1e-30); ay2 = max(abs(y2), 1e-30)
                Ix = (np.arcsinh(y1/ax2)-np.arcsinh(y2/ax2))-(np.arcsinh(y1/ax1)-np.arcsinh(y2/ax1))
                Iy = (np.arcsinh(x1/ay2)-np.arcsinh(x2/ay2))-(np.arcsinh(x1/ay1)-np.arcsinh(x2/ay1))
                ex += sig[j]*Ix; ey += sig[j]*Iy
            else:
                r2 = dx*dx+dy*dy; f = sig[j]*4.0*hx[j]*hy[j]/(r2*np.sqrt(r2))
                ex += f*dx; ey += f*dy
        E[i, 0] = ex; E[i, 1] = ey
    return E


@nb.njit(parallel=True, cache=True)
def _potential_bound(xy, q, tgt, zI, ff, depth, cn):
    """Potential at 3D targets (above the plane) of charges q bound to the interface at xy:
    transmitted ff q plus the images n >= 1.  1/(4 pi eps0) omitted."""
    n = tgt.shape[0]; m = xy.shape[0]; ni = depth.shape[0]
    out = np.zeros(n)
    for i in nb.prange(n):
        acc = 0.0; hz = tgt[i, 2]-zI
        for j in range(m):
            dx = tgt[i, 0]-xy[j, 0]; dy = tgt[i, 1]-xy[j, 1]; r2p = dx*dx+dy*dy
            s = ff/np.sqrt(r2p+hz*hz)
            for k in range(ni):
                d = hz+depth[k]; s += cn[k]/np.sqrt(r2p+d*d)
            acc += q[j]*s
        out[i] = acc
    return out


# ----------------------------------------------------------------------------- tip frame

class TipFrame:
    """Flat-film systems at the 7 tip heights of the derivative stencils, on one fixed tip
    mesh and one fixed sample quadtree, and the tip-frame functions built from them."""

    def __init__(self, cfg, physics, pixel_nm, origin_m, step_rel=0.08, kappa=None, rho_max_nm=None):
        from kpfm_bem.bem import sample_mesh as pm
        from kpfm_bem.bem import solver as bem_solver
        from kpfm_bem.bem import tip_surface
        from kpfm_bem.bem import panels as bem
        if not bem.analytic_z_derivatives_available():
            bem_solver.prepare_bem_fast()                       # compiled kernels, no adaptive near quadrature
        self.cfg = cfg
        R = float(physics["tip_radius_nm"])*NM; gap = float(physics["gap_nm"])*NM
        z0 = float(cfg["thickness_nm"])*NM; self.zI = z0
        self.film = Film(z0, float(cfg["epsilon_r"]))
        self.h = step_rel*gap
        rin = float(cfg["bem_rough_inner_nm"]); rout = float(cfg["bem_rough_outer_nm"])
        ell, dmin = pm.scaled_ell(None, (0.0, 0.0), 0.0, R, gap, rin*NM, rout*NM, z0, pixel_nm*NM, target=0.0)
        kap = float(cfg["pixel_kappa"]) if kappa is None else float(kappa)
        from kpfm_bem.config.options import sample_radius_nm
        opts = pm.scaled_mesh_options(pixel_nm, ell/NM, kap, float(cfg["pixel_max_block_nm"]), sample_radius_nm(cfg),
                                      far_radius_nm=(rin, rout), kappa_far=tuple(cfg.get("pixel_far_growth", (0.3, 0.8))),
                                      far_max_block_nm=float(cfg.get("pixel_far_max_block_nm", 2048.0)))
        self.mesh_opts = dict(opts); self.ell = ell; self.pixel = pixel_nm*NM; self.origin = origin_m
        smp = pm.build_pixel_sample(base_thickness=z0, eps_r=float(cfg["epsilon_r"]), surface=None, tip_xy=(0.0, 0.0),
                                    hp=0.0, pixel=pixel_nm*NM, origin=origin_m, rough_inner=rin*NM,
                                    rough_outer=rout*NM, **opts)
        phys = dict(physics, tip_h_apex_rel=min(float(physics.get("tip_h_apex_gap", 0.25))*dmin, 0.25*R)/R,
                    tip_far_growth=(300e-9, 0.5, 1.6), far_rule=6.0)
        rs = 1.0/R
        self.sys = []
        for k in ST:
            ph = dict(phys, gap_nm=(gap+k*self.h)/NM)
            zero, _, _ = bem_solver._assemble_moving_tip_analytic_derivatives(smp, ph)
            nt = int(zero["n_tip"]); ns = len(smp["surface_areas"])
            A0T = np.empty((nt+ns, nt+ns)); A0 = A0T.T
            A0[:nt, :nt] = zero["A_tt"]; A0[:nt, nt:] = zero["A_ts"]; A0[nt:, :nt] = zero["A_st"]
            smp["A_ss_fill_T"](A0T[nt:, nt:]); A0[:nt, :] *= rs
            fac = lu_factor(A0, overwrite_a=True, check_finite=False)
            geom = tip_surface._tip_mesh_state(smp, ph, 0.0)["tip_curved"]
            rhs = np.zeros(nt+ns); rhs[:nt] = EPS0*rs
            x = lu_solve(fac, rhs, check_finite=False)
            qp = np.ascontiguousarray(geom["qp"]); wq = np.ascontiguousarray(geom["wq"])
            xc = (qp*wq[..., None]).sum(1)/wq.sum(1)[:, None]
            self.sys.append({"fac": fac, "nt": nt, "ns": ns, "qp": qp, "wq": wq, "xc": np.ascontiguousarray(xc),
                             "area": np.asarray(geom["areas"], float),
                             "sig1": x[:nt], "C": float(x[:nt]@geom["areas"])})
        self.rs = rs
        self.C = np.array([s["C"] for s in self.sys])
        self.Cj = {j: DS[j]@self.C/self.h**j for j in (1, 2, 3)}
        # tip field per volt on the plane, averaged over 8 azimuths, tabulated in rho
        rho_max_nm = 1.5*float(opts["domain_radius_nm"]) if rho_max_nm is None else rho_max_nm
        rho = np.concatenate([np.linspace(0.0, 20.0, 81), np.geomspace(20.25, rho_max_nm, 260)])*NM
        th = np.arange(8)*np.pi/4
        self.rho = rho; self.F_r = []; self.F_z = []
        for s in self.sys:
            obs = np.stack([np.outer(rho, np.cos(th)).ravel(), np.outer(rho, np.sin(th)).ravel()], 1)
            E = self.tip_field(s, s["sig1"], obs).reshape(len(rho), len(th), 3)
            Er = E[..., 0]*np.cos(th)[None, :]+E[..., 1]*np.sin(th)[None, :]
            self.F_r.append(CubicSpline(rho, Er.mean(1))); self.F_z.append(CubicSpline(rho, E[..., 2].mean(1)))

    def tip_field(self, s, sig, obs):
        """Field on the plane (V/m per unit of sig) of tip panel densities sig, with all images."""
        q = np.ascontiguousarray((sig[:, None]*s["wq"]).ravel()); src = np.ascontiguousarray(s["qp"].reshape(-1, 3))
        obs = np.ascontiguousarray(obs, float)
        E = _field_on_plane(src, q, obs, self.zI, -self.film.beta)
        # deep images (depth >= 2 t): the charge of every panel at its centroid.  (All the tip charge at one
        # point of the axis is accurate for a sphere, not for a 10 um cone, whose charge extends over
        # micrometres: with charge everywhere the terms in h_p, integrated over the domain, were off by
        # 0.4-0.5 mV/nm x h_p, 15-25 % of the FM effect.)
        qp = (sig[:, None]*s["wq"]).sum(1)
        E += self._deep_field(s, np.ascontiguousarray(qp), obs)
        return E*K4

    DEEP_ALPHA = 0.07        # node spacing of the polar grid / distance scale of the deep images
    DEEP_NTH = 48            # azimuths of the polar grid

    def _deep_field(self, s, qp, obs):
        """Field on the plane of the deep images (depth >= 2 t) of the tip panel charges qp.
        It varies on the scale sqrt(rho^2 + (2 t)^2) or slower, so with many observation points it
        is evaluated exactly on a polar grid in the tip frame (radial step DEEP_ALPHA times that
        scale, DEEP_NTH azimuths) and interpolated with bicubic splines."""
        f = self.film
        xy = np.ascontiguousarray(s["xc"][:, :2]); hs = np.ascontiguousarray(s["xc"][:, 2]-self.zI)
        exact = lambda o: _deep_images_field(xy, qp, hs, np.ascontiguousarray(o), f.depth, f.cn)
        r = np.hypot(obs[:, 0], obs[:, 1]); rmax = float(r.max()) if len(r) else 0.0
        L = 2.0*f.t; a = float(self.DEEP_ALPHA)
        nodes = [0.0]
        while nodes[-1] < rmax:
            nodes.append(nodes[-1]+a*np.hypot(nodes[-1], L))
        nth = int(self.DEEP_NTH)
        if len(nodes) < 4 or 3*len(nodes)*nth > len(obs):
            return exact(obs)
        from scipy.interpolate import RectBivariateSpline
        rn = np.array(nodes); th = 2*np.pi*np.arange(nth)/nth
        G = exact(np.stack([np.outer(rn, np.cos(th)).ravel(), np.outer(rn, np.sin(th)).ravel()], 1)).reshape(len(rn), nth, 3)
        pad = 3
        thp = np.concatenate([th[-pad:]-2*np.pi, th, th[:pad]+2*np.pi])
        Gp = np.concatenate([G[:, -pad:], G, G[:, :pad]], 1)
        tho = np.mod(np.arctan2(obs[:, 1], obs[:, 0]), 2*np.pi)
        out = np.empty((len(obs), 3))
        for c in range(3):
            out[:, c] = RectBivariateSpline(rn, thp, Gp[..., c], kx=3, ky=3, s=0).ev(r, tho)
        return out

    def F(self, k, U):
        """Tip field per volt (x, y, z) at plane points U relative to the tip axis."""
        r = np.hypot(U[:, 0], U[:, 1]); rr = np.minimum(r, self.rho[-1]); Fr = self.F_r[k](rr)
        c = np.where(r > 0, U[:, 0]/np.maximum(r, 1e-30), 0.0); sn = np.where(r > 0, U[:, 1]/np.maximum(r, 1e-30), 0.0)
        return np.stack([Fr*c, Fr*sn, self.F_z[k](rr)], 1)

    def induced(self, k, cells_xy, cells_q, rs_m, agg_xy=None, agg_q=None):
        """Tip panel densities induced on the grounded tip (at r_s) by the bound charges
        (transmitted part from the cells, deep images from the aggregates)."""
        if agg_xy is None:
            agg_xy, agg_q = cells_xy, cells_q
        s = self.sys[k]; tgt = s["xc"].copy(); tgt[:, 0] += rs_m[0]; tgt[:, 1] += rs_m[1]
        phi = (_potential_bound(cells_xy, cells_q, tgt, self.zI, self.film.ff, self.film.depth[:0], self.film.cn[:0])
               + _potential_bound(agg_xy, agg_q, tgt, self.zI, 0.0, self.film.depth, self.film.cn))*K4
        rhs = np.zeros(s["nt"]+s["ns"]); rhs[:s["nt"]] = -EPS0*phi*self.rs
        return lu_solve(s["fac"], rhs, check_finite=False)[:s["nt"]]


# ----------------------------------------------------------------------------- charge cells

def charge_cells(charge_ctx, cfg, cell_nm=1.0, image_block_nm=8.0):  # 1 nm: <0.1% of L vs 0.5 nm
    """Charge as uniform square cells (centres m, half size m, density C/m^2, charge C), and
    coarse aggregates for the deep images.  Analytic charges: cell averages of 4x4 samples."""
    from kpfm_bem.sample.charge import charge_density_at, get_charge_type
    ctype = get_charge_type(charge_ctx["kind"])
    if ctype.POINT:
        raise NotImplementedError("first order: point charges are not supported (use a small disk)")
    c = float(cell_nm)
    if ctype.RASTER:
        X0 = float(cfg["charge_file_lx_nm"]); Y0 = float(cfg["charge_file_ly_nm"])
        x = np.arange(-X0/2+c/2, X0/2, c); y = np.arange(-Y0/2+c/2, Y0/2, c)
    else:
        x0 = float(cfg["charge_x_nm"]); y0 = float(cfg["charge_y_nm"])
        ext = ctype.cell_extent_nm(cfg)+2*c
        x = x0+np.arange(-ext, ext+1e-9, c); y = y0+np.arange(-ext, ext+1e-9, c)
    X, Y = np.meshgrid(x, y); X = X.ravel(); Y = Y.ravel()
    o = ((np.arange(4)+0.5)/4-0.5)*c
    s = np.zeros_like(X)
    for dy in o:
        for dx in o:
            s += charge_density_at(charge_ctx, X+dx, Y+dy)
    s /= 16.0
    keep = np.abs(s) > 1e-8*np.abs(s).max()
    X, Y, s = X[keep], Y[keep], s[keep]
    xy = np.ascontiguousarray(np.column_stack([X, Y])*NM)
    q = s*(c*NM)**2
    # aggregates for the deep images (depth >= 2 t): charge-weighted positions per block
    b = float(image_block_nm)
    key = np.floor(X/b).astype(np.int64)*1000003+np.floor(Y/b).astype(np.int64)
    u, inv = np.unique(key, return_inverse=True)
    Qb = np.bincount(inv, weights=q); wabs = np.bincount(inv, weights=np.abs(q))
    xb = np.bincount(inv, weights=np.abs(q)*xy[:, 0])/wabs; yb = np.bincount(inv, weights=np.abs(q)*xy[:, 1])/wabs
    return {"xy": xy, "q": q, "sig": s, "half": np.full(len(q), 0.5*c*NM),
            "agg_xy": np.ascontiguousarray(np.column_stack([xb, yb])), "agg_q": Qb}


# ----------------------------------------------------------------------------- one scan point

def integration_points(TF, rs_m, n_gauss=6, n_far=3):
    """Gauss points (m) and weights (m^2) of the quadtree blocks around r_s over the whole
    sample domain (as in the full BEM).  Inside the rough zone the integrand varies on the
    pixel and charge scales: 3x3 points per block give errors of ~10% of L, 6x6 0.6%, 8x8
    converged.  Beyond it eta = -h_p is constant: n_far."""
    from kpfm_bem.bem import sample_mesh as pm
    o = TF.mesh_opts; pix = TF.pixel; origin = TF.origin
    kmax = int(o["kmax"])
    cx = origin[0]+np.floor((rs_m[0]-origin[0])/pix)*pix; cy = origin[1]+np.floor((rs_m[1]-origin[1])/pix)*pix
    half_top = (2.0**(kmax-1) if kmax > 0 else 0.0)*pix
    org = (cx-half_top, cy-half_top)
    blocks = pm.quadtree_blocks(rs_m, pix, org, 0.0, o["kappa"], o["domain_radius_nm"]*NM, kmax, int(o["kmin"]), 0.0,
                                ell=TF.ell, gap_cap=o.get("gap_cap"), far=o.get("far_growth"),
                                near_cap=None if o.get("near_cap_nm") is None else (o["near_cap_nm"][0]*NM, o["near_cap_nm"][1]*NM))
    rout = float(TF.cfg["bem_rough_outer_nm"])*NM
    dist = np.hypot(blocks[:, 0]-rs_m[0], blocks[:, 1]-rs_m[1])-np.sqrt(2)*blocks[:, 2]
    P, A = [], []
    for ng, sel in ((n_gauss, dist < rout), (n_far, dist >= rout)):
        if not np.any(sel):
            continue
        g, w = np.polynomial.legendre.leggauss(ng)
        gx, gy = np.meshgrid(g, g); ww = np.outer(w, w).ravel(); b = blocks[sel]
        P.append(np.stack([b[:, 0, None]+b[:, 2, None]*gx.ravel()[None, :],
                           b[:, 1, None]+b[:, 2, None]*gy.ravel()[None, :]], -1).reshape(-1, 2))
        A.append((b[:, 2, None]**2*ww[None, :]).ravel())
    return np.ascontiguousarray(np.concatenate(P)), np.concatenate(A), len(blocks)


def taper(TF, r):
    rin = float(TF.cfg["bem_rough_inner_nm"])*NM; rout = float(TF.cfg["bem_rough_outer_nm"])*NM
    t = np.clip((r-rin)/(rout-rin), 0.0, 1.0)
    return 0.5*(1.0+np.cos(np.pi*t))


def first_order_pair(TF, hfun, cells, rs_m, hp_m=0.0, n_gauss=6, near=3.0):
    """L[eta] at tip position r_s (m), eta = w(|r - r_s|) h(r) - h_p over the sample domain:
    first-order change of V_AM, V_FM, C, C', C'' of the pair "rough - local flat at h_p"
    (the tip frame is the flat film with the tip at d0, translated by h_p).  Like the full
    BEM pair, both parts of eta are integrated with the same discretization, so that the
    large cancellation under the tip does not amplify discretization errors.
    hfun(x, y) in m.  Returns a dict and diagnostics."""
    P, A, nblk = integration_points(TF, rs_m, n_gauss)
    U = P-np.asarray(rs_m)[None, :]
    eta = taper(TF, np.hypot(U[:, 0], U[:, 1]))*hfun(P[:, 0], P[:, 1])-hp_m
    keep = eta != 0; P, A, U, eta = P[keep], A[keep], U[keep], eta[keep]
    f = TF.film; eps = f.eps; e0 = EPS0
    # zeroth-order field of the charge without the tip: transmitted in-plane part (PV) + deep images
    Edir = _cells_inplane_field(cells["xy"][:, 0], cells["xy"][:, 1], cells["half"], cells["half"],
                                cells["sig"], P, near)*K4*f.ff
    Eimg = _deep_images_field(cells["agg_xy"], cells["agg_q"], np.zeros(len(cells["agg_q"])), P, f.depth, f.cn)*K4
    # local term at the charges
    Uq = cells["xy"]-np.asarray(rs_m)[None, :]
    eta_q = taper(TF, np.hypot(Uq[:, 0], Uq[:, 1]))*hfun(cells["xy"][:, 0], cells["xy"][:, 1])-hp_m
    eta_q[np.hypot(Uq[:, 0], Uq[:, 1]) > TF.mesh_opts["domain_radius_nm"]*NM] = 0.0
    W = np.zeros(7); dC = np.zeros(7); V0 = np.zeros(7)
    for k in range(7):
        Fk = TF.F(k, U)
        sc = TF.induced(k, cells["xy"], cells["q"], rs_m, cells["agg_xy"], cells["agg_q"])
        V0[k] = -float(sc@TF.sys[k]["area"])                    # reciprocity: Q_induced = -sum_q Q phi_1V(r_q)
        Etip = TF.tip_field(TF.sys[k], sc, U)                    # tip frame: U relative to the tip axis
        Er = Eimg+Etip
        reg = np.sum(A*eta*(Er[:, 0]*Fk[:, 0]+Er[:, 1]*Fk[:, 1]+Er[:, 2]*Fk[:, 2]/eps))
        sing = np.sum(A*eta*(Edir[:, 0]*Fk[:, 0]+Edir[:, 1]*Fk[:, 1]))
        loc = np.sum(cells["q"]*eta_q*TF.F(k, Uq)[:, 2])
        W[k] = -(e0*(eps-1)*(reg+sing)+f.ff*loc)
        dC[k] = np.sum(A*eta*e0*(eps-1)*(Fk[:, 0]**2+Fk[:, 1]**2+Fk[:, 2]**2/eps))
    h = TF.h; Cp, Cpp = TF.Cj[1], TF.Cj[2]
    dCp = D1@dC/h; dCpp = D2@dC/h**2
    vam = (D1@V0/h)/Cp; vfm = (D2@V0/h**2)/Cpp
    out = {"AM": (D1@W/h)/Cp-vam*dCp/Cp, "FM": (D2@W/h**2)/Cpp-vfm*dCpp/Cpp,
           "C": dC[3], "Cprime": dCp, "Csecond": dCpp}
    return out, {"n_blocks": nblk, "n_points": int(len(P)), "V0_AM": vam, "V0_FM": vfm, "W": W, "dC": dC, "V0": V0}


# ----------------------------------------------------------------------------- uniform lift (BOR)

class LiftResponse:
    """d V_A / d h at h = 0 (flat film lifted with the tip following it, i.e. the change of the
    film thickness), from the axisymmetric solver: least-squares slopes over +-1 nm (+-d0/4 at
    small gaps; its FM kernel carries ~1e-4 relative noise) of the kernels (radial tables in
    a = |r_q - r_s|) and of C, C', C''.  Used by FIRST_ORDER_REFERENCE = "nominal"."""

    def __init__(self, physics, n=9, a_max_nm=20000.0):
        from kpfm_bem.bem import axisymmetric as bs
        d0 = float(physics["gap_nm"]); step = min(1.0, 0.25*d0)
        self.lifts = np.linspace(-step, step, n)
        a = np.concatenate([np.linspace(0.25, 30.0, 120), np.geomspace(30.5, a_max_nm, 160)])
        self.a = a*NM
        V = np.vander(self.lifts, 3); pinv = np.linalg.pinv(V)[1]          # slope at 0 of a quadratic fit
        def solve(gap, off):
            sysm, sol = bs.flat_solution(dict(physics, gap_nm=gap), off)
            K = np.array([sysm.density(sol, m, self.a) for m in ("AM", "FM")])
            return K, np.array([sol["C"], sol["Cprime"], sol["Csecond"]])
        Kt, Ct = zip(*[solve(d0, o) for o in self.lifts])                  # tip follows the plane
        dKA = np.tensordot(pinv, np.array(Kt), 1)/NM                       # per m
        self.Cfollow = np.tensordot(pinv, np.array(Ct), 1)/NM
        self.KA = {m: CubicSpline(self.a, dKA[i]) for i, m in enumerate(("AM", "FM"))}

    def _sum(self, tab, cells, rs_m):
        a = np.hypot(cells["xy"][:, 0]-rs_m[0], cells["xy"][:, 1]-rs_m[1])
        a = np.clip(a, self.a[0], self.a[-1]); far = np.hypot(cells["xy"][:, 0]-rs_m[0], cells["xy"][:, 1]-rs_m[1]) > self.a[-1]
        return {m: float(cells["q"]@np.where(far, 0.0, tab[m](a))) for m in ("AM", "FM")}


    def KA_sum(self, cells, rs_m):
        """d V_A / d h at h = 0 for the charge (V per m)."""
        return self._sum(self.KA, cells, rs_m)


def _init_first_order_worker(cfg):
    """Tip-frame tables, charge cells and uniform-lift responses (once per worker)."""
    from kpfm_bem.methods import first_order as fo
    P = _WORKER["pixel"]; physics = _WORKER["physics"]
    _WORKER["fo"] = {"TF": fo.TipFrame(cfg, physics, P["pixel_nm"], P["origin_m"]),
                     "cells": fo.charge_cells(_WORKER["charge"], cfg, cell_nm=float(cfg.get("first_order_cell_nm", 1.0))),
                     "lift": fo.LiftResponse(physics), "mod": fo}


def point_delta(px_nm, py_nm, hp_m, physics, cfg, modes, save_kernel=False):
    """Point solver of SOLUTION_METHOD = "first_order_real_space"."""
    if save_kernel:
        raise ValueError("first-order methods do not provide kernels (SAVE_KERNEL_INDICES)")
    return first_order_deltaV(px_nm, py_nm, hp_m, cfg, modes)


def first_order_deltaV(px_nm, py_nm, hp_m, cfg, modes):
    """First-order counterpart of pixel_deltaV: L[w h - h_p] over the sample domain, the linear
    response of V (and C, C', C'') to the rough surface about the local flat film at h_p."""
    P = _WORKER["pixel"]; F = _WORKER["fo"]
    x0, x1, y0, y1 = P["extent_nm"]
    margin = float(cfg["bem_rough_outer_nm"])
    if min(px_nm-x0, x1-px_nm, py_nm-y0, y1-py_nm) < margin-1e-9:
        raise ValueError(f"the first-order integral needs {margin:g} nm of topography around the tip")
    rs = (px_nm*1e-9, py_nm*1e-9)
    out, diag = F["mod"].first_order_pair(F["TF"], P["spline"].h, F["cells"], rs, hp_m=hp_m,
                                          n_gauss=int(cfg.get("first_order_gauss", 6)))
    res = {"n_blocks": diag["n_blocks"], "flat_quadtree": "first_order", "dK": {},
           "dV": {m: out[m] for m in modes}}
    res["dC"] = {"C_F": out["C"], "Cprime_F_per_m": out["Cprime"],
                 "Csecond_F_per_m2": out["Csecond"] if "FM" in modes else np.nan}
    return res
