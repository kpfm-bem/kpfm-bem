# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Independent high-accuracy reference: conducting sphere above a dielectric
film on a grounded plane (axisymmetric), by the method of fundamental
solutions (MFS) with the exact layered Green function.

Geometry (nm): air z > 0, dielectric film -t < z < 0 (eps_r), grounded plane
z = -t.  Sphere of radius R centred at z_c = d + R (gap d to the interface).

Green function in air of a unit charge at (0,0,s), s > 0, eps0 = 1:
    G = 1/(4 pi |x - s z|)
        - lam/(4 pi |x + s z|)
        + sum_{n>=1} (lam^2 - 1)(-lam)^(n-1) / (4 pi |x + (s + 2 n t) z|)
with lam = (eps_r - 1)/(eps_r + 1).  This is the image expansion of the
exact planar reflection coefficient -(lam + e^{-2kt})/(1 + lam e^{-2kt}).

The sphere potential is imposed (= 1) by least squares at collocation points
on one meridian, with N axial source charges inside the sphere; the
capacitance is the total source charge (images lie outside the air region).
Vertical derivatives are obtained by rigidly translating the sphere and the
source charges and differentiating with a high-order stencil.

Units: lengths in nm and eps0 = 1, so C is returned in units of eps0*nm;
multiply by EPS0*1e-9 for farads.
"""
import numpy as np


def image_series(z_src, lam, t, tol=1e-17, nmax=2000):
    """Axial positions and strengths of the source + all images (air side)."""
    pos = [z_src, -z_src]
    q = [1.0, -lam]
    if t is not None and np.isfinite(t):
        for n in range(1, nmax+1):
            a = (lam*lam-1.0)*(-lam)**(n-1)
            if abs(a) < tol:
                break
            pos.append(-z_src-2.0*n*t)
            q.append(a)
    return np.asarray(pos), np.asarray(q)


def _green_axis_matrix(obs_r, obs_z, src_z, lam, t):
    """G[i,k]: potential at (r_i, z_i) of a unit axial charge at src_z[k]."""
    G = np.zeros((len(obs_r), len(src_z)))
    for k, s in enumerate(src_z):
        pz, pq = image_series(s, lam, t)
        dz = obs_z[:, None]-pz[None, :]
        G[:, k] = np.sum(pq[None, :]/np.sqrt(obs_r[:, None]**2+dz*dz), axis=1)/(4*np.pi)
    return G


class SphereFilmMFS:
    def __init__(self, R, d, eps_r, t, n_src=120, n_col=800, src_frac=0.98, cluster=3.0):
        self.R, self.d, self.t = float(R), float(d), float(t)
        self.lam = (eps_r-1.0)/(eps_r+1.0)
        self.n_src, self.n_col, self.src_frac, self.cluster = n_src, n_col, src_frac, cluster

    def _layout(self, d):
        R = self.R
        zc = d+R
        # source charges on the axis, clustered towards the lower pole
        u = (np.arange(self.n_src)+0.5)/self.n_src
        zs = zc-self.src_frac*R*np.cos(np.pi*u**(1.0/self.cluster))
        # collocation on one meridian, clustered towards the lower pole (theta from -z axis)
        v = np.linspace(0.0, 1.0, self.n_col)
        th = np.pi*v**self.cluster
        cr = R*np.sin(th); cz = zc-R*np.cos(th)
        return zs, cr, cz

    def solve(self, d=None):
        d = self.d if d is None else float(d)
        zs, cr, cz = self._layout(d)
        A = _green_axis_matrix(cr, cz, zs, self.lam, self.t)
        q, *_ = np.linalg.lstsq(A, np.ones(len(cr)), rcond=None)
        # boundary residual on an independent, finer meridian
        th = np.linspace(0.0, np.pi, 4001)
        rr = self.R*np.sin(th); zz = d+self.R-self.R*np.cos(th)
        res = np.max(np.abs(_green_axis_matrix(rr, zz, zs, self.lam, self.t)@q-1.0))
        return {"C": float(np.sum(q)), "q": q, "zs": zs, "residual": float(res), "d": d}

    def potential_at_interface(self, sol, r):
        """Phi_hat(r, z=0+) of the unit-voltage sphere."""
        r = np.asarray(r, float)
        return _green_axis_matrix(r, np.zeros_like(r), sol["zs"], self.lam, self.t)@sol["q"]

    def derivatives(self, r_eval=None, h=0.02):
        """C, dC/dz, d2C/dz2 and (optionally) Phi_hat, dPhi/dz, d2Phi/dz2 at z=0+."""
        ds = self.d+h*np.arange(-2, 3)
        sols = [self.solve(x) for x in ds]
        Cs = np.array([s["C"] for s in sols])
        w1 = np.array([1, -8, 0, 8, -1])/(12*h)
        w2 = np.array([-1, 16, -30, 16, -1])/(12*h*h)
        out = {"C": Cs[2], "Cp": float(w1@Cs), "Cpp": float(w2@Cs),
               "residual": max(s["residual"] for s in sols)}
        if r_eval is not None:
            P = np.array([self.potential_at_interface(s, r_eval) for s in sols])
            out.update({"phi": P[2], "dphi": w1@P, "d2phi": w2@P})
        return out
