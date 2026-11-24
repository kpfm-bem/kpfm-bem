# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Axisymmetric (body-of-revolution) BEM: conducting probe above a dielectric film.

Same physics and formulation as the 3D solver (full_bem): grounded plane
at z = 0, dielectric film eps_r of thickness t (interface z = t), conducting
probe at potential 1 V with its apex at z = t + d.  Unknowns: surface charge
density q on the probe and polarization charge mu on the interface,

    A_tt q + A_ts mu = eps0                (probe potential = 1 V)
    A_st q + (I + 2 lambda K'_ss) mu = 0   (interface condition),

with G = 1/(4 pi |x-y|) - 1/(4 pi |x-y*|) (image in the ground plane).  For a
body of revolution and an axisymmetric solution every panel is a ring; the
azimuthal integrals are done exactly with complete elliptic integrals,

    I0 = int dphi / R   = 4 K(m) / sqrt(A+B),
    I1 = int dphi / R^3 = 4 E(m) / ((A-B) sqrt(A+B)),
    A = rho^2 + rho'^2 + dz^2,  B = 2 rho rho',  m = 2B/(A+B),

and the meridian integrals with Gauss-Legendre rules, geometrically graded
towards the closest point for near (and self) pairs, which also handles the
logarithmic self singularity.  Collocation is at the area-weighted centroid of
every ring (second-order constant elements).

Vertical tip derivatives (C', C'', AM/FM kernels) are obtained from the
discrete system at seven rigidly shifted tip positions (all quadrature rules
frozen at the nominal position), which is the derivative of the same discrete
system that the 3D analytic/adjoint path differentiates:
    K_AM = -ff y'_s / C',  K_FM = -ff y''_s / C'',  A0^T y = (tip areas),
    ff = 2 / (1 + eps_r).
Problem sizes are a few hundred rings, so the cost is milliseconds.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ellipkm1, ellipe

from kpfm_bem.bem import panels as bem
from kpfm_bem.tips import resolve_tip, tip_profile

_G8, _W8 = leggauss(8)
_INV4PI = 1.0/(4.0*np.pi)


# ----------------------------------------------------------------------------
# Ring kernels
# ----------------------------------------------------------------------------

def ring_integrals(rho, z, rho_s, z_s):
    """I0 = int dphi/R and I1 = int dphi/R^3 over a full ring (broadcasting)."""
    dz = z-z_s
    sp = (rho+rho_s)**2+dz*dz
    sm = (rho-rho_s)**2+dz*dz
    p = sm/sp
    sq = np.sqrt(sp)
    I0 = 4.0*ellipkm1(p)/sq
    I1 = 4.0*ellipe(1.0-p)/(sm*sq)
    return I0, I1


def _kernel(kind, rho, z, rho_s, z_s):
    """Integrand per unit meridian length of the source (times rho_s, 1/4pi),
    direct minus ground-plane image.
    kind 'S': single layer G; kind 'Dz': d/dz_obs of G."""
    I0, I1 = ring_integrals(rho, z, rho_s, z_s)
    J0, J1 = ring_integrals(rho, z, rho_s, -z_s)
    if kind == "S":
        return rho_s*(I0-J0)*_INV4PI
    return rho_s*(-(z-z_s)*I1+(z+z_s)*J1)*_INV4PI


# ----------------------------------------------------------------------------
# Meridian geometry
# ----------------------------------------------------------------------------

class Meridian:
    """Panels on a meridian curve (rho(s), z(s)) given segment-wise."""

    def __init__(self, segments, nodes):
        self.segments = segments            # [(s0, s1, fn(u) -> (rho, z))]
        self.nodes = np.asarray(nodes, float)
        self.a = self.nodes[:-1]; self.b = self.nodes[1:]
        self.n = len(self.a)
        # area-weighted centroid in s and ring areas (16-point Gauss)
        g, w = leggauss(16)
        s = 0.5*(self.a+self.b)[:, None]+0.5*(self.b-self.a)[:, None]*g[None, :]
        rho, _ = self.eval(s)
        ww = 0.5*(self.b-self.a)[:, None]*w[None, :]*rho
        self.area = 2.0*np.pi*ww.sum(axis=1)
        self.sc = (ww*s).sum(axis=1)/ww.sum(axis=1)
        self.rho_c, self.z_c = self.eval(self.sc)

    def eval(self, s):
        s = np.asarray(s, float)
        rho = np.empty_like(s); z = np.empty_like(s)
        for k, (s0, s1, fn) in enumerate(self.segments):
            last = k == len(self.segments)-1
            m = (s >= s0) & ((s <= s1) if last else (s < s1))
            if np.any(m):
                r_, z_ = fn(s[m]-s0)
                rho[m] = r_; z[m] = z_
        return rho, z


def probe_meridian(geometry, R, d, interface_z, kappa, tip_params=None, edge_kappa=None, h_edge=None):
    """Probe panels with size h(s) = kappa*sqrt(l^2 + s^2), l = sqrt(2 R d),
    refined towards profile kinks (cone/lid edge) as h_edge + edge_kappa*|s - s_e|.
    geometry: a tip type of kpfm_bem.tips; tip_params: its options (config units)."""
    prof = tip_profile(geometry, R, tip_params or {})
    z0 = interface_z+d
    segs = []
    for s0, s1, kind, fn in prof.segments:
        segs.append((s0, s1, (lambda f: (lambda u: (lambda r, zz: (r, z0+zz))(*f(u)[:2])))(fn)))
    l = np.sqrt(2.0*R*d)
    he = (0.05*l if h_edge is None else h_edge)
    ke = (kappa if edge_kappa is None else edge_kappa)

    def size(s):
        h = kappa*np.sqrt(l*l+s*s)
        for se in prof.kinks:
            h = min(h, he+ke*abs(s-se))
        return h
    nodes = [0.0]
    for s0, s1, kind, fn in prof.segments:
        s = s0
        while s1-s > 1e-12*prof.L:
            h = size(s); h = size(min(s+0.5*h, s1))
            if s+1.3*h >= s1:
                h = s1-s if s+h >= s1 else 0.5*(s1-s)
            s = min(s+h, s1); nodes.append(s)
    return Meridian(segs, nodes), prof


def film_meridian(R_tip, d, interface_z, kappa, domain_radius, dr_max=None):
    """Interface rings with h(r) = kappa*sqrt(l^2 + r^2) (capped at dr_max)."""
    l = np.sqrt(2.0*R_tip*d)
    cap = np.inf if dr_max is None else dr_max
    nodes = [0.0]; r = 0.0
    while r < domain_radius*(1-1e-12):
        h = min(kappa*np.sqrt(l*l+r*r), cap)
        h = min(kappa*np.sqrt(l*l+(r+0.5*h)**2), cap)
        if r+1.3*h >= domain_radius:
            h = domain_radius-r
        r += h; nodes.append(r)
    seg = [(0.0, domain_radius, lambda u: (u, np.full_like(u, interface_z)))]
    return Meridian(seg, nodes)


# ----------------------------------------------------------------------------
# Quadrature rules (frozen at the nominal geometry)
# ----------------------------------------------------------------------------

def _graded_rule(a, b, s_star, delta, L, q=0.25, tiny=1e-11):
    """Nodes/weights on [a,b] graded geometrically towards s_star (closest point,
    at distance delta from the observation point)."""
    nodes = []; weights = []
    d0 = max(0.5*delta, tiny*L)
    for lo, hi, sign in ((a, s_star, -1.0), (s_star, b, 1.0)):
        span = hi-lo
        if span <= 0:
            continue
        cuts = [0.0]
        x = min(d0, span)
        while x < span:
            cuts.append(x); x /= q
        cuts.append(span)
        cuts = np.asarray(cuts)
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            mid = 0.5*(c0+c1); half = 0.5*(c1-c0)
            u = mid+half*_G8
            nodes.append(s_star+sign*u); weights.append(half*_W8)
    return np.concatenate(nodes), np.concatenate(weights)


def build_rules(obs_rho, obs_z, mer, near_factor=3.0, image=False):
    """Per-pair rules: far pairs use 8-point Gauss per panel (shared);
    near pairs (distance < near_factor * panel length) get graded rules."""
    g = 0.5*(mer.a+mer.b)[:, None]+0.5*(mer.b-mer.a)[:, None]*_G8[None, :]
    w = 0.5*(mer.b-mer.a)[:, None]*_W8[None, :]
    L = mer.b-mer.a
    # distance estimate from obs to each panel (dense samples)
    t = np.linspace(0, 1, 17)
    sd = mer.a[:, None]+L[:, None]*t[None, :]
    rd, zd = mer.eval(sd)
    if image:
        zd = -zd
    near = []
    for i in range(len(obs_rho)):
        dist = np.sqrt((rd-obs_rho[i])**2+(zd-obs_z[i])**2)
        k = np.argmin(dist, axis=1)
        dmin = dist[np.arange(mer.n), k]
        for j in np.flatnonzero(dmin < near_factor*L):
            # refine the closest point on panel j
            lo = sd[j, max(k[j]-1, 0)]; hi = sd[j, min(k[j]+1, 16)]
            ss = np.linspace(lo, hi, 65)
            r_, z_ = mer.eval(ss)
            if image:
                z_ = -z_
            dd = np.sqrt((r_-obs_rho[i])**2+(z_-obs_z[i])**2)
            kk = int(np.argmin(dd))
            nodes, wts = _graded_rule(mer.a[j], mer.b[j], ss[kk], dd[kk], L[j])
            near.append((i, j, nodes, wts))
    return {"far_s": g, "far_w": w, "near": near}


def assemble(kind, obs_rho, obs_z, mer, rules, z_shift=0.0, image_rules=None):
    """Matrix of int_panel kernel ds for observation points vs panels of mer.

    z_shift moves the SOURCE panels vertically (rigid tip motion)."""
    rs, zs = mer.eval(rules["far_s"])
    zs = zs+z_shift
    M = np.einsum("pq,ipq->ip", rules["far_w"],
                  _kernel(kind, obs_rho[:, None, None], obs_z[:, None, None], rs[None], zs[None]))
    # near pairs: replace the direct part (and the image part if near too)
    for i, j, nodes, wts in rules["near"]:
        r_, z_ = mer.eval(nodes); z_ = z_+z_shift
        exact = np.sum(wts*_kernel(kind, obs_rho[i], obs_z[i], r_, z_))
        r8, z8 = rs[j], zs[j]
        approx = np.sum(rules["far_w"][j]*_kernel(kind, obs_rho[i], obs_z[i], r8, z8))
        M[i, j] += exact-approx
    if image_rules is not None:
        for i, j, nodes, wts in image_rules["near"]:
            # image-near pairs: the kernel already contains the image; redo the whole pair
            r_, z_ = mer.eval(nodes); z_ = z_+z_shift
            exact = np.sum(wts*_kernel(kind, obs_rho[i], obs_z[i], r_, z_))
            r8, z8 = rs[j], zs[j]
            approx = np.sum(rules["far_w"][j]*_kernel(kind, obs_rho[i], obs_z[i], r8, z8))
            M[i, j] += exact-approx
    return M


# ----------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------

class BORSystem:
    """Probe + film system; solve(dz) gives the state at a vertical tip shift."""

    def __init__(self, geometry, R, d, t, eps_r, kappa_tip=0.1, kappa_film=0.1,
                 domain_radius=50e-6, dr_max=None, tip_params=None, edge_kappa=None, h_edge=None,
                 near_factor=3.0):
        self.R, self.d, self.t, self.eps_r = float(R), float(d), float(t), float(eps_r)
        self.tip, self.profile = probe_meridian(geometry, R, d, t, kappa_tip, tip_params, edge_kappa, h_edge)
        self.film = film_meridian(R, d, t, kappa_film, domain_radius, dr_max)
        self.lam = bem.dielectric_lambda(bem.EPS0, self.eps_r*bem.EPS0)
        tp, fm = self.tip, self.film
        nf = near_factor
        self.r_tt = build_rules(tp.rho_c, tp.z_c, tp, nf)
        self.ri_tt = build_rules(tp.rho_c, tp.z_c, tp, nf, image=True)
        self.r_ts = build_rules(tp.rho_c, tp.z_c, fm, nf)
        self.ri_ts = build_rules(tp.rho_c, tp.z_c, fm, nf, image=True)
        self.r_st = build_rules(fm.rho_c, fm.z_c, tp, nf)
        self.ri_st = build_rules(fm.rho_c, fm.z_c, tp, nf, image=True)
        self.ri_ss = build_rules(fm.rho_c, fm.z_c, fm, nf, image=True)
        # film-film: the direct part of K' vanishes on the flat interface (also
        # the principal value of the self term); only the image contributes
        self.K_ss = self._film_image_kprime()

    def _film_image_kprime(self):
        fm = self.film
        rs, zs = fm.eval(self.ri_ss["far_s"])
        I0, I1 = ring_integrals(fm.rho_c[:, None, None], fm.z_c[:, None, None], rs[None], -zs[None])
        val = rs[None]*(fm.z_c[:, None, None]+zs[None])*I1*_INV4PI
        K = np.einsum("pq,ipq->ip", self.ri_ss["far_w"], val)
        for i, j, nodes, wts in self.ri_ss["near"]:
            r_, z_ = fm.eval(nodes)
            I0, I1 = ring_integrals(fm.rho_c[i], fm.z_c[i], r_, -z_)
            exact = np.sum(wts*r_*(fm.z_c[i]+z_)*I1)*_INV4PI
            I0, I1 = ring_integrals(fm.rho_c[i], fm.z_c[i], rs[j], -zs[j])
            approx = np.sum(self.ri_ss["far_w"][j]*rs[j]*(fm.z_c[i]+zs[j])*I1)*_INV4PI
            K[i, j] += exact-approx
        return K

    def matrix(self, dz=0.0):
        """System matrix with the probe shifted vertically by dz."""
        tp, fm = self.tip, self.film
        nt = tp.n
        zt = tp.z_c+dz
        A_tt = assemble("S", tp.rho_c, zt, tp, self.r_tt, dz, self.ri_tt)
        A_ts = assemble("S", tp.rho_c, zt, fm, self.r_ts, 0.0, self.ri_ts)
        K_st = assemble("Dz", fm.rho_c, fm.z_c, tp, self.r_st, dz, self.ri_st)
        n = nt+fm.n
        A = np.empty((n, n))
        A[:nt, :nt] = A_tt; A[:nt, nt:] = A_ts
        A[nt:, :nt] = 2.0*self.lam*K_st
        A[nt:, nt:] = np.eye(fm.n)+2.0*self.lam*self.K_ss
        return A

    def solve(self, step_rel=0.08):
        """C, C', C'' and the AM/FM kernels per film unknown (K_row) and per area (w).

        Vertical derivatives: 7-point central differences of the discrete
        system (sixth order) with step step_rel*d.  The probe rows and columns
        are ~1e7 times smaller than the film ones (condition number ~1e10), so
        the system is equilibrated (rows and columns scaled by their largest
        entry of A(0), condition ~1e3) before the LU; without it the rounding
        noise, amplified by the second difference, reached 1e-2 in the FM
        kernel on the axis."""
        from scipy.linalg import lu_factor, lu_solve
        nt = self.tip.n
        h = step_rel*self.d
        ta = self.tip.area
        A0 = self.matrix(0.0); n = A0.shape[0]
        rs = 1.0/np.abs(A0).max(axis=1)
        cs = 1.0/np.abs(A0*rs[:, None]).max(axis=0)
        rhs = np.zeros(n); rhs[:nt] = bem.EPS0
        l = np.zeros(n); l[:nt] = ta
        C = []; Y = []
        for k in (-3, -2, -1, 0, 1, 2, 3):
            A = A0 if k == 0 else self.matrix(k*h)
            f = lu_factor(A*rs[:, None]*cs[None, :])
            x = cs*lu_solve(f, rs*rhs); y = rs*lu_solve(f, cs*l, trans=1)
            C.append(float(ta@x[:nt])); Y.append(y)
            if k == 0:
                x0 = x
        C = np.asarray(C); Y = np.asarray(Y)
        d1 = np.array([-1, 9, -45, 0, 45, -9, 1])/(60*h)
        d2 = np.array([2, -27, 270, -490, 270, -27, 2])/(180*h*h)
        Cp = float(d1@C); Cpp = float(d2@C)
        y1 = d1@Y; y2 = d2@Y
        ff = 2.0/(1.0+self.eps_r)
        Kam = -ff*y1[nt:]/Cp; Kfm = -ff*y2[nt:]/Cpp
        fa = self.film.area if len(Kam) == self.film.n else np.ones_like(Kam)
        return {"C": C[3], "Cprime": Cp, "Csecond": Cpp, "x0": x0,
                "AM": {"K_row": Kam, "w": Kam/fa}, "FM": {"K_row": Kfm, "w": Kfm/fa},
                "film_r_c": self.film.rho_c, "film_a": self.film.a, "film_b": self.film.b,
                "n_tip": nt, "n_film": self.film.n}

    def apply_radial(self, sol, mode, sigma_of_r, n_gauss=8):
        """V = sum_j w_j int_ring sigma dA for a radial charge density sigma(r)."""
        g, w = leggauss(n_gauss)
        a, b = self.film.a, self.film.b
        r = 0.5*(a+b)[:, None]+0.5*(b-a)[:, None]*g[None, :]
        q = np.sum(0.5*(b-a)[:, None]*w[None, :]*2*np.pi*r*sigma_of_r(r), axis=1)
        return float(np.sum(sol[mode]["w"]*q))


# ----------------------------------------------------------------------------
# Nystrom film: polarization sampled at Gauss nodes of every ring
# ----------------------------------------------------------------------------

def _lagrange_matrix(xn, x):
    """L[k, p] = l_k(x_p) for nodes xn (Lagrange basis)."""
    xn = np.asarray(xn, float); x = np.asarray(x, float)
    L = np.ones((len(xn), len(x)))
    for k in range(len(xn)):
        for m in range(len(xn)):
            if m != k:
                L[k] *= (x-xn[m])/(xn[k]-xn[m])
    return L


class BORNystrom(BORSystem):
    """Probe (constant ring panels) + film (Nystrom, n_gauss nodes per ring).

    The interface polarization is represented by its values at the Gauss
    nodes of every ring; far integrals use the Gauss rule itself, near ones
    integrate the panel's Lagrange interpolant with graded rules (product
    integration).  Rows: probe potential at the probe centroids, interface
    condition at every film node.  Accuracy is set by the Gauss order on the
    film and by the constant panels on the probe.
    """

    def __init__(self, geometry, R, d, t, eps_r, kappa_tip=0.05, kappa_film=0.15, n_gauss=6,
                 domain_radius=50e-6, dr_max=None, tip_params=None, edge_kappa=None, h_edge=None,
                 near_factor=3.0):
        self.R, self.d, self.t, self.eps_r = float(R), float(d), float(t), float(eps_r)
        self.tip, self.profile = probe_meridian(geometry, R, d, t, kappa_tip, tip_params, edge_kappa, h_edge)
        fm = film_meridian(R, d, t, kappa_film, domain_radius, dr_max)
        self.film = fm
        self.lam = bem.dielectric_lambda(bem.EPS0, self.eps_r*bem.EPS0)
        g, w = leggauss(n_gauss)
        self.ng = n_gauss; self.gu = g
        half = 0.5*(fm.b-fm.a); mid = 0.5*(fm.a+fm.b)
        self.node_r = (mid[:, None]+half[:, None]*g[None, :]).ravel()
        self.node_ws = (half[:, None]*w[None, :]).ravel()          # weight in r (meridian length)
        self.node_W = 2*np.pi*self.node_r*self.node_ws             # area weight
        self.node_z = np.full_like(self.node_r, t)
        self.node_panel = np.repeat(np.arange(fm.n), n_gauss)
        tp = self.tip; nf = near_factor
        self.r_tt = build_rules(tp.rho_c, tp.z_c, tp, nf)
        self.ri_tt = build_rules(tp.rho_c, tp.z_c, tp, nf, image=True)
        self.r_st = build_rules(self.node_r, self.node_z, tp, nf)
        self.ri_st = build_rules(self.node_r, self.node_z, tp, nf, image=True)
        # near film panels for probe observers (direct) and film observers (image)
        self.near_ts = self._near_list(tp.rho_c, tp.z_c, image=False, nf=nf)
        self.near_ss = self._near_list(self.node_r, self.node_z, image=True, nf=nf)
        self.A_tt_direct = None
        self.K_ss = self._film_kss()

    def _near_list(self, orho, oz, image, nf):
        fm = self.film; L = fm.b-fm.a
        zf = -self.t if image else self.t
        out = []
        for i in range(len(orho)):
            dz = abs(oz[i]-zf)
            dr = np.maximum(0.0, np.maximum(fm.a-orho[i], orho[i]-fm.b))
            dist = np.hypot(dr, dz)
            for j in np.flatnonzero(dist < nf*L):
                s_star = float(np.clip(orho[i], fm.a[j], fm.b[j]))
                nodes, wts = _graded_rule(fm.a[j], fm.b[j], s_star, max(dist[j], 0.0), L[j])
                u = (nodes-0.5*(fm.a[j]+fm.b[j]))/(0.5*L[j])
                out.append((i, j, nodes, wts, _lagrange_matrix(self.gu, u)))
        return out

    def _film_block(self, kind, orho, oz, z_shift_src, near, image_only=False):
        """Columns = film nodes; kernel 'S' (probe rows) or image-only K' (film rows)."""
        rn = self.node_r[None, :]; zn = self.node_z[None, :]
        if image_only:
            I0, I1 = ring_integrals(orho[:, None], oz[:, None], rn, -zn)
            M = rn*(oz[:, None]+zn)*I1*_INV4PI*self.node_ws[None, :]
        else:
            M = _kernel(kind, orho[:, None], oz[:, None], rn, zn)*self.node_ws[None, :]
        ng = self.ng
        for i, j, nodes, wts, Lm in near:
            cols = slice(j*ng, (j+1)*ng)
            zf = np.full_like(nodes, self.t)
            if image_only:
                I0, I1 = ring_integrals(orho[i], oz[i], nodes, -zf)
                kv = nodes*(oz[i]+zf)*I1*_INV4PI
            else:
                kv = _kernel(kind, orho[i], oz[i], nodes, zf)
            M[i, cols] = Lm@(wts*kv)
        return M

    def _film_kss(self):
        return self._film_block("Dz", self.node_r, self.node_z, 0.0, self.near_ss, image_only=True)

    def matrix(self, dz=0.0):
        tp = self.tip; nt = tp.n; nN = len(self.node_r)
        zt = tp.z_c+dz
        A_tt = assemble("S", tp.rho_c, zt, tp, self.r_tt, dz, self.ri_tt)
        A_ts = self._film_block("S", tp.rho_c, zt, 0.0, self.near_ts)
        K_st = assemble("Dz", self.node_r, self.node_z, tp, self.r_st, dz, self.ri_st)
        A = np.empty((nt+nN, nt+nN))
        A[:nt, :nt] = A_tt; A[:nt, nt:] = A_ts
        A[nt:, :nt] = 2.0*self.lam*K_st
        A[nt:, nt:] = np.eye(nN)+2.0*self.lam*self.K_ss
        return A

    def solve(self, step_rel=0.08):
        sol = BORSystem.solve(self, step_rel=step_rel)
        for m in ("AM", "FM"):
            sol[m]["w"] = sol[m]["K_row"]/self.node_W
        sol["node_r"] = self.node_r
        return sol

    def apply_radial(self, sol, mode, sigma_of_r, n_gauss=None):
        """V = sum_n K_row_n sigma(r_n) (Nystrom quadrature of the free charge)."""
        return float(np.sum(sol[mode]["K_row"]*sigma_of_r(self.node_r)))

    def density(self, sol, mode, r):
        """Kernel density w(r) (per unit area) by panel-wise Lagrange interpolation."""
        r = np.asarray(r, float); fm = self.film; ng = self.ng
        j = np.clip(np.searchsorted(fm.b, r), 0, fm.n-1)
        u = (r-0.5*(fm.a[j]+fm.b[j]))/(0.5*(fm.b[j]-fm.a[j]))
        W = sol[mode]["w"].reshape(fm.n, ng)
        out = np.zeros_like(r)
        for k in range(ng):
            lk = np.ones_like(r)
            for m in range(ng):
                if m != k:
                    lk *= (u-self.gu[m])/(self.gu[k]-self.gu[m])
            out += lk*W[j, k]
        out[r > fm.b[-1]] = 0.0
        return out


# ----------------------------------------------------------------------------
# Flat-film kernel cache (same schema as bem/flat_cache.py)
# ----------------------------------------------------------------------------

BOR_DEFAULTS = {"solver": "bor_nystrom", "kappa_tip": 0.05, "kappa_film": 0.2, "n_gauss": 6,
                "domain_radius_nm": 50000.0, "step_rel": 0.08}


def bor_system_for(physics, offset_nm=0.0, settings=None):
    s = dict(BOR_DEFAULTS); s.update(settings or {})
    NM = 1e-9
    tip, params = resolve_tip(physics.get("tip_geometry", "sphere"), physics)
    s["domain_radius_nm"] = tip.axisymmetric_domain_radius_nm(params, s["domain_radius_nm"])
    return BORNystrom(str(physics.get("tip_geometry", "sphere")), float(physics["tip_radius_nm"])*NM,
                      float(physics["gap_nm"])*NM, (float(physics["thickness_nm"])+float(offset_nm))*NM,
                      float(physics["epsilon_r"]), kappa_tip=s["kappa_tip"], kappa_film=s["kappa_film"],
                      n_gauss=int(s["n_gauss"]), domain_radius=s["domain_radius_nm"]*NM,
                      tip_params=physics), s


def flat_solution(physics, offset_nm=0.0, settings=None):
    """Axisymmetric flat-film solution at film thickness t0 + offset."""
    sysm, s = bor_system_for(physics, offset_nm, settings)
    return sysm, sysm.solve(step_rel=s["step_rel"])


def kernel_grid(sysm, sol, mode, xk_nm, yk_nm):
    """K on the regular kernel grid: w(r) * pixel area (same convention as 3D)."""
    xk = np.asarray(xk_nm, float); yk = np.asarray(yk_nm, float)
    pixA = (float(xk[1]-xk[0])*1e-9)*(float(yk[1]-yk[0])*1e-9)
    X, Y = np.meshgrid(xk, yk)
    r = np.hypot(X, Y)*1e-9
    return sysm.density(sol, mode, r.ravel()).reshape(r.shape)*pixA


def build_flat_cache_bor(physics, xk_nm, yk_nm, offsets_nm, settings=None, degree=2):
    from kpfm_bem.bem.kernels import fit_flat_kernel_basis
    offsets = np.asarray(offsets_nm, float)
    am_k = []; fm_k = []; meta = []
    for h in offsets:
        sysm, sol = flat_solution(physics, h, settings)
        am_k.append(kernel_grid(sysm, sol, "AM", xk_nm, yk_nm))
        fm_k.append(kernel_grid(sysm, sol, "FM", xk_nm, yk_nm))
        meta.append({"h_nm": float(h), "n_tip": int(sol["n_tip"]), "n_film_nodes": int(len(sysm.node_r)),
                     "C_F": float(sol["C"]), "Cprime": float(sol["Cprime"]), "Csecond": float(sol["Csecond"])})
    am_basis, am_fit = fit_flat_kernel_basis(offsets, np.asarray(am_k), degree=degree)
    fm_basis, fm_fit = fit_flat_kernel_basis(offsets, np.asarray(fm_k), degree=degree)
    fit = lambda key: np.polynomial.polynomial.polyfit(offsets, [m[key] for m in meta], deg=degree)
    s = dict(BOR_DEFAULTS); s.update(settings or {})
    return {"schema_version": 2, "offsets_nm": offsets,
            "xk_nm": np.asarray(xk_nm, float), "yk_nm": np.asarray(yk_nm, float),
            "AM_basis": np.asarray(am_basis, float), "FM_basis": np.asarray(fm_basis, float),
            "AM_fit_metadata": am_fit, "FM_fit_metadata": fm_fit,
            "C_poly_F": fit("C_F"), "Cprime_poly_F_per_m": fit("Cprime"),
            "Csecond_poly_F_per_m2": fit("Csecond"),
            "physics": dict(physics), "settings": s, "solve_metadata": meta,
            "joint_derivative_step_nm": float(s["step_rel"])*float(physics["gap_nm"])}
