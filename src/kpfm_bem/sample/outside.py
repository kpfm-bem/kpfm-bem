# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""The raster charge beyond the kernel grid of the full BEM, and the uncertainties of the charge and
topography outside the rasters (OUTSIDE_RASTER = "model").

A measured image covers a finite field of view, but V_KPFM at a tip position depends on the
charge far away (over a film of thickness t on a grounded plane the flat kernel decays as
1/rho up to rho ~ t, so a uniform charge within 750 nm gives only ~60% of its response) and,
much less, on the topography within BEM_ROUGH_OUTER_NM of the tip.

The full BEM and the zero order work on a kernel grid (+-KERNEL_HALF_WIDTH_NM); the raster charge
beyond it is added with the flat kernel K_B (and, for V_rough, the lift inside the sample domain:
sample/far.py).  Outside the rasters the charge is zero: the code assumes that the unknown charge
there is random with zero mean, and does not support a uniform charge (it would not cancel at
large distances, see sample/far.py).  With OUTSIDE_RASTER = "model":

  charge      the random part gives the uncertainty  u = sqrt(S_sigma int_outside K^2 dA),
              S_sigma = int C_sigma(u) d2u (the sum of ~A/xi^2 independent patches, xi the
              correlation length);
  topography  the raster is extended by reflection (so every method can run near the edges);
              the unknown heights there give  u = sqrt(S_h int_outside w^2 <Lambda^2> dA),
              Lambda the first-order response per unit height (tip fields F of TipFrame and the
              mean squares of sigma and of its film field E over the image; cross terms and the
              tip-charge term neglected).

S_sigma and S_h are estimated from the rasters (correlation_S: the autocorrelation of the
detrended raster integrated up to its first zero; CHARGE_OUTSIDE_S / TOPOGRAPHY_OUTSIDE_S override
them).  Everything is a correlation of the raster masks with radial kernels.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve

from kpfm_bem.sample.charge import get_charge_type

NM = 1e-9
EPS0 = 8.8541878128e-12


def _acf(f):
    ny, nx = f.shape
    F = np.fft.rfft2(f, s=(2*ny, 2*nx)); M = np.fft.rfft2(np.ones_like(f), s=(2*ny, 2*nx))
    acf = np.fft.irfft2(np.abs(F)**2, s=(2*ny, 2*nx))/np.maximum(np.fft.irfft2(np.abs(M)**2, s=(2*ny, 2*nx)), 1.0)
    jy = np.fft.fftfreq(2*ny, 1.0/(2*ny)); jx = np.fft.fftfreq(2*nx, 1.0/(2*nx))
    R = np.hypot(jy[:, None], jx[None, :])
    rb = np.arange(0, int(min(ny, nx)//4))
    prof = np.array([acf[(R >= r-0.5) & (R < r+0.5)].mean() for r in rb])
    return acf, R, prof


def correlation_S(field, pixel_m):
    """S = int C(u) d2u of the random (stationary) part of a raster.  The correlation length xi
    is the 1/e radius of the autocorrelation; the trend at scales above 6 xi is removed (steps,
    islands and other macroscopic features would dominate S, and are not part of the random
    field), and the autocorrelation is integrated up to its first zero (at most 4 xi)."""
    from scipy.ndimage import gaussian_filter
    f = np.asarray(field, float)-np.mean(field)
    scale = min(f.shape)/8.0                    # first detrending scale (pixels), then 6 xi
    for _ in range(6):
        g = f-gaussian_filter(f, scale, mode="reflect")
        acf, R, prof = _acf(g)
        xi = max(1.0, float(np.argmax(prof < prof[0]/np.e)) if np.any(prof < prof[0]/np.e) else scale/2)
        if abs(6.0*xi-scale) < 0.5:
            break
        scale = 6.0*xi
    cut = int(np.argmax(prof <= 0)) if np.any(prof <= 0) else len(prof)
    cut = min(cut, int(np.ceil(4.0*xi)))
    return float(np.sum(acf[R < cut])*pixel_m**2), xi*pixel_m


class FlatTail:
    """Axisymmetric flat-film kernels (V per C/m^2 per m^2, i.e. dV = K sigma dA) on a radial
    grid: K_B (gap d0) and K(d0 + o) for a few gap offsets o (polynomial in o)."""

    def __init__(self, physics, gap_offsets_nm, degree=2, rmax_nm=30000.0):
        from kpfm_bem.bem import axisymmetric as bs
        self.a = np.concatenate([[0.0], np.geomspace(0.25, rmax_nm, 600)])*NM
        d0 = float(physics["gap_nm"])
        offs = np.asarray(gap_offsets_nm, float)
        dens = {m: [] for m in ("AM", "FM")}
        for o in offs:
            sysm, sol = bs.flat_solution(dict(physics, gap_nm=d0+float(o)), 0.0)
            for m in ("AM", "FM"):
                dens[m].append(sysm.density(sol, m, np.maximum(self.a, 0.25*NM)))
        sysm, sol = bs.flat_solution(physics, 0.0)
        self.KB = {m: sysm.density(sol, m, np.maximum(self.a, 0.25*NM)) for m in ("AM", "FM")}
        # polynomial in the offset of K(d0 + o) - K(d0), powers >= 1: the constant term is K_B itself, so
        # that a point with h_p = 0 gets exactly the flat value whatever the other heights of the scan
        V = np.vander(offs*NM, degree+1, increasing=True)[:, 1:]
        P = np.linalg.pinv(V)
        self.coef = {m: np.vstack([self.KB[m][None], P@(np.array(dens[m])-self.KB[m][None])])
                     for m in ("AM", "FM")}                                   # [power, r]

    def radial(self, values, decay=3):
        """The radial function on the table, continued beyond its last radius with the 1/r^3 decay of
        the far kernel (decay = 6 for a product of two kernels); a cubic spline must not be
        extrapolated (charge rasters wider than the table)."""
        sp = CubicSpline(self.a, values); a1 = float(self.a[-1]); v1 = float(values[-1])

        def fun(r):
            r = np.asarray(r, float)
            return np.where(r <= a1, sp(np.minimum(r, a1)), v1*(a1/np.maximum(r, a1))**decay)
        return fun

    def integral(self, values, power=1):
        """int over the plane of values(r)^power dA."""
        v = np.asarray(values, float)**power
        return float(trapezoid(2*np.pi*self.a*v, self.a))


def _kernel_on_grid(fun, K, d, near_cells=24, sub=8):
    """The kernel on the cells of a raster of step d (half size K cells): its mean over each cell
    (sub x sub samples) within near_cells of the centre, where it varies over a cell (near the
    tip it is peaked on the scale of the gap and the apex), and its value at the cell centre
    beyond."""
    j = np.arange(-K, K+1)*d
    X, Y = np.meshgrid(j, j)
    r = np.hypot(X, Y)
    out = np.where(r <= j[-1], fun(np.minimum(r, j[-1])), 0.0)
    n = min(K, int(near_cells))
    g = ((np.arange(sub)+0.5)/sub-0.5)*d
    sx, sy = np.meshgrid(g, g)
    c = np.arange(-n, n+1)*d
    rc = np.hypot((c[None, :, None, None]+sx[None, None]), (c[:, None, None, None]+sy[None, None]))
    out[K-n:K+n+1, K-n:K+n+1] = fun(rc.ravel()).reshape(rc.shape).mean((2, 3))
    # the cells next to the centre hold the peak of the kernel (width of the order of the gap and the
    # apex radius): samples at most 0.5 nm apart, whatever the size of the raster cells
    fine = int(min(400, np.ceil(d/(0.5*NM))))
    if fine > sub:
        m = min(K, 2)
        g = ((np.arange(fine)+0.5)/fine-0.5)*d
        sx, sy = np.meshgrid(g, g)
        for iy in range(-m, m+1):
            for ix in range(-m, m+1):
                out[K+iy, K+ix] = float(np.mean(fun(np.hypot(ix*d+sx, iy*d+sy).ravel())))
    return out


def _corr_at(A, B, fy, fx, K):
    """sum_u A[s + u] B[u] (B of half size K) at the fractional node positions (fy, fx) of A:
    bilinear interpolation between the nodes, where the correlation is computed."""
    full = fftconvolve(A, B[::-1, ::-1], mode="full")
    fy = np.clip(np.asarray(fy, float)+K, 0, full.shape[0]-1-1e-9)
    fx = np.clip(np.asarray(fx, float)+K, 0, full.shape[1]-1-1e-9)
    iy = np.floor(fy).astype(int); ix = np.floor(fx).astype(int); wy = fy-iy; wx = fx-ix
    return ((1-wy)*(1-wx)*full[iy, ix]+(1-wy)*wx*full[iy, ix+1]
            + wy*(1-wx)*full[iy+1, ix]+wy*wx*full[iy+1, ix+1])


def outside_terms(points_nm, hp_nm, cfg, physics, charge_ctx, raster_extent_nm, topo_raster=None,
                  tip_frame=None, V0=None, full_bem=False, verbose=True, uncertainties=True, tables=None,
                  far=None):
    """Per point: dV (the deterministic part, to add) and the uncertainties of the charge and
    topography outside the rasters, for AM and FM.  Returns dict of arrays:
      dVB_{m}, dVrough_{m}  (V), uq_{m} (charge, on V_B and V_rough), uqe_{m} (charge, on the
      effect V_rough - V_B), uh_{m} (topography, on V_rough and on the effect) (V).
    uncertainties=False (OUTSIDE_RASTER = "unknown"): dV only.
    full_bem (the methods on the kernel grid): tables (sample/far.py: FarTables) and far = {mode: array},
    the lift of far_lift at every point (None: none)."""
    import time
    t0 = time.perf_counter()
    P = np.asarray(points_nm, float).reshape(-1, 2); hp = np.asarray(hp_nm, float)
    out = {}
    # ---------------------------------------------------------------- charge
    file_charge = get_charge_type(charge_ctx["kind"]).RASTER
    if file_charge:
        it = charge_ctx["interp"]; ys, xs = it.grid; sig = np.asarray(it.values, float)
        dq = float(xs[1]-xs[0])
        S_s = cfg.get("charge_outside_s")
        if not uncertainties:
            S_s = None
        elif S_s is not None:
            S_s = float(S_s)
        else:
            S_s, _ = correlation_S(sig, dq*NM)
        FT = None
        if uncertainties:
            hmax = float(np.max(np.abs(hp))) if len(hp) else 0.0
            # gap offsets of the polynomial: the heights of the scan, but never beyond 60 % of the gap (a
            # tip height h_p >= GAP_NM would mean a gap <= 0 in the flat solve)
            offs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])*min(max(hmax, 1.0), 0.6*float(physics["gap_nm"]))
            FT = FlatTail(physics, offs)
        # the kernels reach every raster cell from every point, also from a corner to the opposite one
        # (radius: the diagonal), and the zero padding of the full correlation stands for the outside
        ny, nx = sig.shape
        mask = np.ones((ny, nx))
        ix = (P[:, 0]-xs[0])/dq; iy = (P[:, 1]-ys[0])/dq                  # fractional nodes
        Kg = int(np.ceil(np.hypot(nx, ny)))
        A = (dq*NM)**2
        if full_bem:
            from scipy.ndimage import convolve1d
            from kpfm_bem.sample import far as fr
            # the kernel grid stands for cells of its step dk: it covers +-(hw + dk/2)
            hw = float(cfg["kernel_half_width_nm"]); dk = 2.0*hw/(int(cfg["kernel_n"])-1)
            half = (hw+0.5*dk)*NM
            # the mean density over every pixel cell of the raster interpolant (bilinear between the pixel
            # centres, constant over the outer half pixel), as the kernel grid and the blocks of the pair see it
            st = np.array([1.0, 6.0, 1.0])/8.0
            sig_cell = convolve1d(convolve1d(sig, st, axis=0, mode="nearest"), st, axis=1, mode="nearest")
        for m in ("AM", "FM"):
            dVB = dVR = np.zeros(len(P))
            if full_bem:
                # the raster charge beyond the kernel grid, with the flat kernel (V_B and V_rough), plus for
                # V_rough the lift of the part of it inside the sample domain (sample/far.py)
                W = fr.region_kernel(tables.radial(tables.KB[m]), Kg, dq*NM, fr.outside_square(half))*A
                dVB = _corr_at(sig_cell, W, iy, ix, Kg)
                dVR = dVB+(far[m] if far is not None and m in far else 0.0)
            uq = np.zeros(len(P)); ue = np.zeros(len(P))
            if uncertainties:
                IB2 = FT.integral(FT.KB[m], 2)
                g2 = _kernel_on_grid(FT.radial(FT.KB[m]**2, 6), Kg, dq*NM)*A
                uq = np.sqrt(np.maximum(S_s*(IB2-_corr_at(mask, g2, iy, ix, Kg)), 0.0))
                # the effect V_rough - V_B: far charges enter with K(d0 + h_p) - K(d0), an upper bound of the
                # change of the far kernel by the topography (3-10 times larger in AM, about the same in FM)
                #   int (sum_{p>=1} h^p c_p)^2 = sum_{p,q>=1} h^(p+q) int c_p c_q
                npw = FT.coef[m].shape[0]; ue2 = np.zeros(len(P))
                for p_ in range(1, npw):
                    for q_ in range(1, npw):
                        cc = FT.coef[m][p_]*FT.coef[m][q_]
                        Ipq = FT.integral(cc)-_corr_at(mask, _kernel_on_grid(FT.radial(cc, 6), Kg, dq*NM)*A, iy, ix, Kg)
                        ue2 += (hp*NM)**(p_+q_)*Ipq
                ue = np.sqrt(np.maximum(S_s*ue2, 0.0))
            out[f"uqe_{m}"] = ue
            out[f"dVB_{m}"] = dVB; out[f"dVrough_{m}"] = dVR; out[f"uq_{m}"] = uq
        out["S_sigma"] = S_s
    else:
        for m in ("AM", "FM"):
            out[f"dVB_{m}"] = np.zeros(len(P)); out[f"dVrough_{m}"] = np.zeros(len(P)); out[f"uq_{m}"] = np.zeros(len(P))
            out[f"uqe_{m}"] = np.zeros(len(P))
    # ---------------------------------------------------------------- topography
    for m in ("AM", "FM"):
        out[f"uh_{m}"] = np.zeros(len(P))
    if topo_raster is not None:
        xs_h, ys_h, H = topo_raster                       # the original (measured) raster, mean removed
        x0, x1, y0, y1 = raster_extent_nm
        rout = float(cfg["bem_rough_outer_nm"])
        near = (P[:, 0]-rout < x0) | (P[:, 0]+rout > x1) | (P[:, 1]-rout < y0) | (P[:, 1]+rout > y1)
        if np.any(near):
            out.update(_topography_uncertainty(P, near, cfg, physics, charge_ctx, (xs_h, ys_h, H),
                                               raster_extent_nm, tip_frame, V0))
    if verbose and uncertainties:
        print("outside the rasters: charge of zero mean" + (f" (S_sigma {out.get('S_sigma', 0):.3g} C^2/m^2)" if file_charge else "")
              + f", topography uncertainty at {int(np.sum(out.get('_near', np.zeros(0))))} points; "
              f"{time.perf_counter()-t0:.1f} s", flush=True)
    elif verbose and file_charge and full_bem:
        print(f"charge raster beyond the kernel grid: flat kernel; {time.perf_counter()-t0:.1f} s", flush=True)
    out.pop("_near", None)
    return out


def _topography_uncertainty(P, near, cfg, physics, charge_ctx, raster, extent, TF, V0):
    """u_h = sqrt(S_h int_outside w^2 <Lambda^2> dA) at the points whose rough zone leaves the
    raster (first-order response per unit height, see the module docstring)."""
    from kpfm_bem.methods import first_order as fo
    from kpfm_bem.methods.first_order_fft import _cell_field_kernels
    from kpfm_bem.sample.charge import charge_density_at
    xs, ys, H = raster
    dh = float(xs[1]-xs[0])
    S_h = cfg.get("topography_outside_s")
    S_h = float(S_h) if S_h is not None else correlation_S(H*NM, dh*NM)[0]
    eps = float(cfg["epsilon_r"]); ff = 2.0/(1.0+eps)
    # mean squares of sigma and of its film field over the charge raster
    if get_charge_type(charge_ctx["kind"]).RASTER:
        it = charge_ctx["interp"]; cys, cxs = it.grid; sig = np.asarray(it.values, float); dq = float(cxs[1]-cxs[0])
    else:
        X, Y = np.meshgrid(xs, ys); sig = charge_density_at(charge_ctx, X, Y); dq = dh
    s2 = float(np.mean(sig**2))
    K = 64
    (Kdx, Kdy), (Kix, Kiy, Kiz) = _cell_field_kernels(K, dq*NM, TF.film.ff, TF.film)
    q = sig*(dq*NM)**2
    c = lambda B: fftconvolve(q, B, mode="same")
    Epar2 = float(np.mean((c(Kdx)+c(Kix))**2+(c(Kdy)+c(Kiy))**2)); Ez2 = float(np.mean(c(Kiz)**2))
    rout = float(cfg["bem_rough_outer_nm"])
    r = np.linspace(0.0, rout, 1201)*NM
    w = fo.taper(TF, r)
    U = np.column_stack([r, np.zeros_like(r)])
    F = [TF.F(k, U) for k in range(7)]
    out = {"_near": near}
    for m, j in (("AM", 1), ("FM", 2)):
        Dj = fo.DS[j]; den = TF.h**j*TF.Cj[j]
        Fr = sum(Dj[k]*F[k][:, 0] for k in range(7)); Fz = sum(Dj[k]*F[k][:, 2] for k in range(7))
        KC = sum(Dj[k]*EPS0*(eps-1)*(F[k][:, 0]**2+F[k][:, 2]**2/eps) for k in range(7))
        lam2 = (EPS0*(eps-1))**2*(0.5*Epar2*Fr**2+Ez2*Fz**2/eps**2)+(ff**2)*s2*Fz**2
        base = (w**2*lam2)/den**2
        v0 = np.zeros(len(P)) if V0 is None else np.asarray(V0[m], float)
        kc2 = (w**2*KC**2)/den**2
        sp_b = CubicSpline(r, base); sp_k = CubicSpline(r, kc2)
        # inside-raster part by a grid sum around each near point
        u = np.zeros(len(P))
        g = np.arange(-int(rout/dh), int(rout/dh)+1)*dh
        GX, GY = np.meshgrid(g, g); RR = np.hypot(GX, GY)*NM
        Wb = np.where(RR <= rout*NM, sp_b(np.minimum(RR, rout*NM)), 0.0)*(dh*NM)**2
        Wk = np.where(RR <= rout*NM, sp_k(np.minimum(RR, rout*NM)), 0.0)*(dh*NM)**2
        x0, x1, y0, y1 = extent
        for i in np.where(near)[0]:
            outside = ~((P[i, 0]+GX >= x0) & (P[i, 0]+GX <= x1) & (P[i, 1]+GY >= y0) & (P[i, 1]+GY <= y1))
            vb = float(np.sum(Wb[outside])); vk = float(np.sum(Wk[outside]))
            u[i] = np.sqrt(max(S_h*(vb+v0[i]**2*vk), 0.0))
        out[f"uh_{m}"] = u
    out["S_h"] = S_h
    return out
